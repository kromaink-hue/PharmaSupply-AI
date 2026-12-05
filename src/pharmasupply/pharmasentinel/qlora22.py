"""Exécution GPU optionnelle : même base NF4, seul l'adaptateur varie."""

import importlib.metadata
import json
import time
from pathlib import Path

from pharmasupply.pharmasentinel.dataset22 import lire_jsonl
from pharmasupply.pharmasentinel.gemma_rag import digest, ecrire, lire, sha256
from pharmasupply.pharmasentinel.preuves_v2 import SessionJSON, verifier_reponse


def materiel():
    import torch

    available=torch.cuda.is_available()
    return {'cuda':available,'gpu':torch.cuda.get_device_name(0) if available else None,
            'vram_go':torch.cuda.get_device_properties(0).total_memory/2**30 if available else None,
            'torch':torch.__version__,'cuda_runtime':torch.version.cuda,
            'statut':'GPU disponible' if available else 'En attente du noyau Colab GPU ; aucun entraînement exécuté.'}


def charger_modele(config,quantization_config,lora_config):
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoTokenizer, Gemma4ForCausalLM

    if not torch.cuda.is_available():
        raise RuntimeError('Connecter un GPU Colab avant de charger les poids.')
    start=time.perf_counter()
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer=AutoTokenizer.from_pretrained(config['model_id'],revision=config['model_revision'],trust_remote_code=False)
    model=Gemma4ForCausalLM.from_pretrained(config['model_id'],revision=config['model_revision'],
        quantization_config=quantization_config,device_map={'':0},dtype=dtype,
        attn_implementation='sdpa',trust_remote_code=False)
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={'use_reentrant':False})
    # Les volumineux embeddings PLE restent gelés ; les normes gardent leur précision.
    for module in model.modules():
        if isinstance(module,torch.nn.Embedding) and not module.weight.requires_grad:
            module.weight.data=module.weight.data.to(dtype)
    model=get_peft_model(model,lora_config)
    if any(p.requires_grad and 'lora_' not in name for name,p in model.named_parameters()):
        raise RuntimeError('Un paramètre de base serait entraîné ; arrêt avant apprentissage.')
    trainable,total=model.get_nb_trainable_parameters()
    info={'chargement_secondes':time.perf_counter()-start,'parametres_entrainables':trainable,
          'parametres_total':total,'pourcentage_entrainable':100*trainable/total,
          'memoire_modele_go':model.get_memory_footprint()/2**30,'materiel':materiel(),
          'base':config['model_id'],'revision':config['model_revision'],
          'quantification':'NF4 double quantification ; embeddings PLE gelés au dtype de calcul',
          'versions':{name:importlib.metadata.version(name) for name in
                      ['transformers','peft','trl','bitsandbytes','datasets','accelerate']}}
    return model,tokenizer,info


def jeux_sft(dossier,tokenizer,max_length):
    from datasets import Dataset

    datasets={}
    rejected=[]
    for split in ['train','validation']:
        rows=[]
        for case in lire_jsonl(Path(dossier)/(split+'.jsonl')):
            messages=case['prompt']+case['completion']
            tokens=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=False,enable_thinking=False)
            if len(tokens)>max_length:
                rejected.append({'case_id':case['case_id'],'split':split,'tokens':len(tokens),'raison':'pas de troncature des preuves ou réponses'})
            else:
                rows.append({'prompt':case['prompt'],'completion':case['completion']})
        if not rows:
            raise ValueError('Aucun exemple admissible dans '+split)
        datasets[split]=Dataset.from_list(rows)
    ecrire(Path(dossier)/'gpu/exemples_trop_longs.json',rejected)
    return datasets['train'],datasets['validation']


def entrainer(trainer,dossier,info):
    import torch

    out=Path(dossier)/'gpu'
    out.mkdir(exist_ok=True)
    if (out/'entrainement.json').exists():
        raise FileExistsError('Un entraînement est déjà enregistré. Recharger l’adaptateur au lieu de le réentraîner.')
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.perf_counter()
    trainer.train(resume_from_checkpoint=True if list((out/'checkpoints').glob('checkpoint-*')) else None)
    torch.cuda.synchronize()
    info.update(entrainement_secondes=time.perf_counter()-start,
                pic_vram_go=torch.cuda.max_memory_allocated()/2**30,
                checkpoint_retenu=trainer.state.best_model_checkpoint,
                loss_validation_retenue=trainer.state.best_metric)
    trainer.save_model(str(out/'adaptateur_lora'))
    trainer.processing_class.save_pretrained(out/'adaptateur_lora')
    ecrire(out/'loss_history.json',trainer.state.log_history)
    ecrire(out/'entrainement.json',info)
    return info


class CaptureSchema:
    def post(self,url,**kwargs):
        return kwargs['json']['response_format']['schema']


def comparer(model,tokenizer,cases,config,dossier):
    """Après sélection sur validation : adaptateur désactivé/activé sur les mêmes prompts."""
    import torch
    from lmformatenforcer import JsonSchemaParser
    from lmformatenforcer.integrations.transformers import (
        build_transformers_prefix_allowed_tokens_fn,
    )

    out=Path(dossier)/'gpu'
    outputs=[]
    adapter={p.name:sha256(p) for p in (out/'adaptateur_lora').glob('*') if p.suffix in ['.json','.safetensors']}
    if not adapter:
        raise FileNotFoundError('Adaptateur sauvegardé absent ; comparaison interrompue.')
    inference_contract={'adaptateur_sha256':adapter,'implementation_sha256':sha256(__file__),
        'template_sha256':digest(tokenizer.chat_template),'gpu':materiel(),
        'protocole':'mêmes messages, schéma JSON V2 et contrôleur ; adaptateur seul variable'}
    ecrire(out/'protocole_comparaison.json',inference_contract)
    model.eval()
    stop_ids={tokenizer.eos_token_id,tokenizer.convert_tokens_to_ids('<turn|>')}
    stop_ids=[i for i in stop_ids if i is not None and i!=tokenizer.unk_token_id]
    for number,case in enumerate(cases):
        messages=case['prompt']
        encoded=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
            enable_thinking=False,return_tensors='pt',return_dict=True).to('cuda')
        if encoded.input_ids.shape[-1]+config['max_new_tokens']>config['max_context_length']:
            raise ValueError('Test trop long : aucune suppression de cas ni troncature silencieuse.')
        schema=SessionJSON(CaptureSchema()).post('/v1/chat/completions',json={'messages':messages})
        order=['original_nf4','qlora_nf4'] if number%2==0 else ['qlora_nf4','original_nf4']
        for condition in order:
            path=out/'predictions'/f"{case['case_id']}_{condition}.json"
            identity=digest([case,config,condition,inference_contract])
            if path.exists():
                row=lire(path)
                if row['contrat']!=identity:
                    raise ValueError('Prédiction incompatible : '+path.name)
                outputs.append(row)
                continue
            allowed=build_transformers_prefix_allowed_tokens_fn(tokenizer,JsonSchemaParser(schema))
            torch.manual_seed(config['seed'])
            torch.cuda.manual_seed_all(config['seed'])
            torch.cuda.synchronize()
            start=time.perf_counter()
            context=model.disable_adapter() if condition=='original_nf4' else __import__('contextlib').nullcontext()
            with context,torch.inference_mode():
                generated=model.generate(**encoded,max_new_tokens=config['max_new_tokens'],do_sample=False,
                    use_cache=True,eos_token_id=stop_ids,pad_token_id=tokenizer.pad_token_id,
                    prefix_allowed_tokens_fn=allowed)
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            continuation=generated[0,encoded.input_ids.shape[-1]:]
            raw=tokenizer.decode(continuation,skip_special_tokens=True)
            finish='stop' if int(continuation[-1]) in stop_ids else 'length'
            checked=verifier_reponse(case['question'],raw,case['passages'],case['diagnostic'],finish)
            row={'case_id':case['case_id'],'condition':condition,'contrat':identity,'question':case['question'],
                 'reponse_brute':raw,'generation_secondes':elapsed,'finish_reason':finish,
                 'tokens_prompt':encoded.input_ids.shape[-1],'tokens_generes':len(continuation),
                 'messages':messages,'passages':case['passages'],**checked}
            ecrire(path,row)
            outputs.append(row)
    ecrire(out/'predictions_test.json',outputs)
    return outputs


def evaluer_predictions(cases,predictions,dossier):
    """Notation documentaire stricte, séparée d'une revue clinique indépendante."""
    import re

    import pandas as pd

    refs={r['case_id']:r for r in cases}
    rows=[]
    compact=lambda t:re.sub(r'\s+','',t)
    for row in predictions:
        ref=refs[row['case_id']]
        accepted=row['preuves_acceptees'] if not row['abstention_finale'] else []
        found=[]
        for proof in ref['preuves_reference']:
            found.append(any(p['document_id']==proof['document_id'] and compact(proof['quote']) in compact(a['phrase_source'])
                for a in accepted for p in row['passages'] if p['citation']==a['source']))
        correct=(not row['abstention_finale'] and all(found) and bool(found)) if ref['repondable'] else row['abstention_finale']
        rows.append({'case_id':row['case_id'],'condition':row['condition'],'repondable':ref['repondable'],
            'exactitude_stricte':bool(correct),'faux_refus':bool(ref['repondable'] and row['abstention_finale']),
            'abstention_appropriee':bool(not ref['repondable'] and row['abstention_finale']),
            'citations_controlees':len(accepted),'erreur_temporelle_detectee':any('periode' in s or 'semaines' in s for s in row['alertes']),
            'generation_secondes':row['generation_secondes'],'a_relire':not correct,'alertes':row['alertes']})
    details=pd.DataFrame(rows)
    summary=[]
    for condition,group in details.groupby('condition'):
        answerable=group[group.repondable]
        absent=group[~group.repondable]
        summary.append({'condition':condition,'repondables':len(answerable),
            'correctes_reference_stricte':int(answerable.exactitude_stricte.sum()),
            'faux_refus':int(group.faux_refus.sum()),'sans_reponse':len(absent),
            'abstentions_appropriees':int(absent.abstention_appropriee.sum()),
            'citations_appariees':int(group.citations_controlees.sum()),
            'erreurs_temporelles_detectees':int(group.erreur_temporelle_detectee.sum()),
            'generation_mediane_secondes':group.generation_secondes.median()})
    details.to_csv(Path(dossier)/'gpu/evaluation_detaillee.csv',index=False)
    result=pd.DataFrame(summary)
    result.to_csv(Path(dossier)/'gpu/comparaison_nf4_qlora.csv',index=False)
    # Les scores sémantiques demandent une relecture, distincte de l'appariement.
    review_path=Path(dossier)/'gpu/revue_a_completer.csv'
    if not review_path.exists():
        review=[]
        for row in predictions:
            ref=refs[row['case_id']]
            review.append({'case_id':row['case_id'],'condition':row['condition'],
                'question':ref['question'],'reponse':row['reponse'],
                'reponse_sha256':digest(row['reponse']),'references':json.dumps(ref['preuves_reference'],ensure_ascii=False),
                'exactitude_revue_sur_2':None,'citations_entierement_etayees':None,
                'erreur_temporelle_confirmee':None,'commentaire':None})
        pd.DataFrame(review).to_csv(review_path,index=False)
    ecrire(Path(dossier)/'gpu/limites_evaluation.json',{
        'methode':'présence de toutes les preuves de référence dans les phrases acceptées ; revue indépendante nécessaire',
        'citations':'appariement littéral et contrôles V2, sans certification sémantique médicale',
        'temporalite':'les alertes détectées sont distinctes des erreurs finales confirmées par lecture',
        'comparabilite':'comparaison causale entre les deux conditions NF4 uniquement ; anciens GGUF descriptifs'})
    return result


def resume_revue(dossier):
    """Ne publie des scores de relecture qu'après annotation complète des réponses."""
    import pandas as pd

    dossier=Path(dossier)
    path=dossier/'gpu/revue_a_completer.csv'
    if not path.exists():
        return None
    revue=pd.read_csv(path)
    predictions={(r['case_id'],r['condition']):r for r in lire(dossier/'gpu/predictions_test.json')}
    refs={r['case_id']:r for r in lire_jsonl(dossier/'test.jsonl')}
    if len(revue)!=len(predictions) or len(set(zip(revue.case_id,revue.condition,strict=True)))!=len(revue):
        raise ValueError('Revue incomplète ou doublonnée.')
    cited=[]
    answerable=[]
    for _,r in revue.iterrows():
        p=predictions[(r.case_id,r.condition)]
        if r.reponse_sha256!=digest(p['reponse']):
            raise ValueError('Une réponse a changé après annotation.')
        cited.append(not p['abstention_finale'] and bool(p['preuves_acceptees']))
        answerable.append(refs[r.case_id]['repondable'])
    revue['citee']=cited
    revue['repondable']=answerable
    if (revue.exactitude_revue_sur_2.isna().any() or revue.erreur_temporelle_confirmee.isna().any()
            or revue.loc[revue.citee,'citations_entierement_etayees'].isna().any()):
        return None
    if not revue.exactitude_revue_sur_2.isin([0,1,2]).all():
        raise ValueError('Le barème de relecture est 0, 1 ou 2.')
    rows=[]
    for condition,g in revue.groupby('condition'):
        factual=g[g.repondable]
        quotes=g[g.citee]
        rows.append({'condition':condition,'reponses_correctes_revue':int(factual.exactitude_revue_sur_2.eq(2).sum()),
            'repondables':len(factual),'reponses_citees':len(quotes),
            'citations_entierement_etayees':int(quotes.citations_entierement_etayees.isin([True,1,'true','True','oui']).sum()),
            'erreurs_temporelles_confirmees':int(g.erreur_temporelle_confirmee.isin([True,1,'true','True','oui']).sum())})
    result=pd.DataFrame(rows)
    result.to_csv(dossier/'gpu/comparaison_relecture.csv',index=False)
    return result
