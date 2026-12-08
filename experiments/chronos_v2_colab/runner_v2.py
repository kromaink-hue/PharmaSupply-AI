"""Runner Colab V2 isolé. Vérification locale autorisée, entraînement local interdit."""
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import importlib.metadata as metadata
import importlib.util
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import socket
import sys
import uuid
import zipfile

import numpy as np
import pandas as pd

TOKEN='ENTRAINER_V2_COLAB_200'
POLLEN=['rnsa__graminee__moyenne_90','rnsa__betula__moyenne_90','rnsa__ambrosia__moyenne_90']


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(temp,path)


def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_tree(root):
    root=Path(root).resolve();manifest=read_json(root/'manifest.json')
    for name,expected in manifest['files'].items():
        part=PurePosixPath(name)
        if part.is_absolute() or '..' in part.parts or '\\' in name:raise ValueError('Chemin de manifeste interdit')
        path=root/name
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root) or sha(path)!=expected:
            raise ValueError('Intégrité invalide : '+name)
    return manifest


def safe_extract(archive,target,expected_sha):
    archive,target=Path(archive),Path(target).resolve()
    if sha(archive)!=expected_sha:raise ValueError('Empreinte ZIP incorrecte')
    with zipfile.ZipFile(archive) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):raise ValueError('Entrées ZIP dupliquées')
        if sum(i.file_size for i in z.infolist())>128*1024**2:raise ValueError('Bundle excessif')
        for info in z.infolist():
            part=PurePosixPath(info.filename)
            if part.is_absolute() or '..' in part.parts or '\\' in info.filename or (info.external_attr>>16)&0o170000==0o120000:
                raise ValueError('Chemin ZIP interdit')
            if info.is_dir():continue
            dest=target/info.filename;dest.parent.mkdir(parents=True,exist_ok=True)
            body=z.read(info)
            if dest.exists() and dest.read_bytes()!=body:raise ValueError('Extraction refusée sur fichier différent')
            if not dest.exists():dest.write_bytes(body)
    return verify_tree(target)


def native(bundle):
    path=Path(bundle)/'native_chronos16.py'
    spec=importlib.util.spec_from_file_location('native_chronos16_v2',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def extend_availability(original,months):
    """Prolonger la convention V1 dans la copie expérimentale, pas des dates officielles."""
    rows=[]
    for lag in sorted(original.retard_mois.unique()):
        for month in months:
            available=(pd.Timestamp(month)+pd.offsets.MonthBegin(int(lag)+1)).tz_localize('Europe/Paris').tz_convert('UTC')
            rows.append({'periode':month,'retard_mois':int(lag),'available_at_convention':available})
    result=pd.DataFrame(rows)
    common=original.loc[original.available_at_convention.notna(),['periode','retard_mois','available_at_convention']].merge(
        result,on=['periode','retard_mois'],suffixes=('_v1','_experimental'),validate='one_to_one')
    if not common.available_at_convention_v1.eq(common.available_at_convention_experimental).all():
        raise ValueError('Convention de disponibilité différente sur le recouvrement V1')
    return result


def data_check(bundle):
    bundle=Path(bundle);manifest=verify_tree(bundle);c=read_json(bundle/'experiment.json');p=read_json(bundle/'data/parametres.json')
    v1=p['configurations']['essentielle'];v2=p['configurations']['v2_pollen_13'];cal=p['calendrier_futur']
    if len(v1)!=10 or v2!=v1+POLLEN or len(set(v2))!=13 or len(cal)!=5 or set(cal)&set(POLLEN):
        raise ValueError('Contrat 10+3 ou cinq calendaires invalide')
    if any(c['training'][k]!=v for k,v in [('num_steps',200),('batch_size',128),('seed',42),('lora_r',8),('lora_alpha',16)]):
        raise ValueError('Budget LoRA différent de la référence V1')
    plan=pd.read_parquet(bundle/'data/plan_backtest_apparie.parquet')
    history=pd.read_parquet(bundle/'data/historique_autorise.parquet')
    if history.periode.max()<plan.target_month.max():raise ValueError('Historique incomplet pour les cibles du test autorisé')
    keys=['atc3','origin_month','horizon','context_length','split']
    if plan.duplicated(keys).any():raise ValueError('Cohorte dupliquée')
    test=plan[plan['split'].eq('test_historique')]
    for w in [12,24]:
        rows=test[test.context_length.eq(w)]
        if len(rows)!=528 or rows.origin_month.nunique()!=11 or rows.atc3.nunique()!=16 or set(rows.horizon)!={1,3,6}:
            raise ValueError('Cohorte de test différente du protocole 27')
        val=plan[plan['split'].eq('validation')&plan.context_length.eq(w)]
        if len(val)!=336 or val.origin_month.nunique()!=7 or set(val.atc3)!=set(p['atc3_id']):
            raise ValueError('Cohorte de validation différente du protocole 27')
    if not test.origin_available_at.ge(pd.Timestamp(c['validation']['selection_freeze'])).all():raise ValueError('Test antérieur au gel de sélection')
    if not test.target_month.le(pd.Timestamp(c['historical_test']['last_target_month'])).all():raise ValueError('Cible hors test')
    checks=[];builder=native(bundle)
    for w in [12,24]:
        a,da,ma=builder.construire_entrees(bundle/'data','essentielle',w,3,'train')
        b,db,mb=builder.construire_entrees(bundle/'data','v2_pollen_13',w,3,'train')
        if len(a)!=len(b) or not da.equals(db):raise ValueError('Cohortes entraînement V1/V2 différentes')
        if not ma.cible_mois.le(pd.Timestamp('2021-12-01')).all():raise ValueError('Étiquette future dans le train')
        for old,new in zip(a,b):
            if not np.array_equal(old['target'],new['target'],equal_nan=True):raise ValueError('Cibles différentes')
            if new['target'].dtype!=np.float32 or set(new['future_covariates'])!=set(cal):raise ValueError('Types ou futur invalides')
            if not np.isnan(new['target'][w-3:w]).all():raise ValueError('Retard MedicAM divulgué')
            if any(x.dtype!=np.float32 for x in new['past_covariates'].values()):raise ValueError('Covariables non float32')
            if any(not np.isnan(new['past_covariates'][v][-6:]).all() for v in POLLEN):raise ValueError('Pollen futur non masqué')
        checks.append({'window':w,'train_examples':len(b),'past_covariates':13,'future_covariates':5,'paired_targets':True})
        for split in ['validation','test_historique']:
            old,desc_a,_,_=evaluation_inputs(bundle,'essentielle',w,split)
            new,desc_b,_,_=evaluation_inputs(bundle,'v2_pollen_13',w,split)
            if desc_a!=desc_b:raise ValueError('Origines de backtest non appariées')
            for a,b in zip(old,new):
                if not np.array_equal(a['target'],b['target'],equal_nan=True):raise ValueError('Historiques de backtest différents')
                if set(b['future_covariates'])!=set(cal) or set(b['future_covariates'])&set(POLLEN):raise ValueError('Pollen futur divulgué en backtest')
                for key in v1:
                    if not np.array_equal(a['past_covariates'][key],b['past_covariates'][key],equal_nan=True):raise ValueError('Transformation V1/V2 différente')
    return {'bundle_id':manifest['bundle_id'],'status':'data_verified','training_executed':False,'checks':checks}


def gpu_check(bundle,require_colab=True):
    expected=read_json(Path(bundle)/'environment.json');versions={n:metadata.version(n) for n in expected['versions']}
    for name,version in expected['versions'].items():
        if versions[name]!=version:raise RuntimeError(f'Version {name} : {versions[name]} != {version}. Réinstaller puis redémarrer la session.')
    direct=metadata.distribution('chronos-forecasting').read_text('direct_url.json')
    if not direct or expected['chronos_commit'] not in direct:raise RuntimeError('Provenance du code Chronos non figée')
    if require_colab:
        if sys.platform!='linux' or not any(os.environ.get(k) for k in ['COLAB_RELEASE_TAG','COLAB_BACKEND_VERSION','COLAB_GPU']):
            raise RuntimeError('Exécution GPU exclusivement Google Colab : aucun entraînement local autorisé')
        try:present=importlib.util.find_spec('google.colab') is not None
        except ModuleNotFoundError:present=False
        if not present:raise RuntimeError('Module Google Colab absent')
    import torch
    if torch.__version__!=expected['versions']['torch']:raise RuntimeError('Module torch déjà chargé : redémarrer la session')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError('Un GPU CUDA unique est requis ; sélectionner T4 gratuit dans Colab')
    free,total=torch.cuda.mem_get_info()
    if total<8*1024**3 or free<3*1024**3:raise RuntimeError('GPU insuffisant : 8 Gio totaux et 3 Gio libres requis ; aucun budget réduit automatiquement')
    # Vérifie réellement le chargement d'un noyau CUDA et la compatibilité du pilote.
    if float((torch.ones(1,device='cuda')+1).cpu()[0])!=2:raise RuntimeError('Test CUDA incorrect')
    if shutil.disk_usage('/content').free<3*1024**3:raise RuntimeError('Espace local Colab insuffisant')
    return {'versions':versions,'python':sys.version.split()[0],'GPU':torch.cuda.get_device_name(0),'CUDA':torch.version.cuda,
            'memory_total_GiB':total/1024**3,'precision':'float32_bf16_false_fp16_false_tf32_false'}


def checkpoint_record(path,signature,step):
    path=Path(path)
    required=['adapter_config.json','adapter_model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth','trainer_state.json','audit_segment.json']
    if any(not (path/n).is_file() for n in required):raise ValueError('Checkpoint incomplet : optimiseur, RNG ou adaptateur absent')
    state=read_json(path/'trainer_state.json')
    if state['global_step']!=step or not 0<step<=200:raise ValueError('Étape de reprise incorrecte')
    return {'signature':signature,'step':step,'files':{n:sha(path/n) for n in required}}


def select_checkpoint(trial,signature):
    valid=[]
    for marker in Path(trial).glob('segments/*/checkpoint-*/complete_checkpoint.json'):
        try:
            r=read_json(marker)
            if r['signature']!=signature:continue
            if checkpoint_record(marker.parent,signature,r['step'])['files']!=r['files']:continue
            audit=read_json(marker.parent/'audit_segment.json')
            if not audit['base_unchanged'] or not audit['only_lora_trainable']:continue
            valid.append((r['step'],str(marker.parent)))
        except (ValueError,KeyError,OSError):continue
    return Path(max(valid)[1]) if valid else None


def resume_trainer_class(parent,checkpoint):
    class ControlledResumeTrainer(parent):
        def train(self,*args,**kwargs):
            if checkpoint is not None:kwargs['resume_from_checkpoint']=str(checkpoint)
            return super().train(*args,**kwargs)
    return ControlledResumeTrainer


def check_output(bundle,output):
    bundle,output=Path(bundle).resolve(),Path(output).resolve()
    if output.is_relative_to(bundle) or bundle.is_relative_to(output):raise ValueError('Les sorties doivent être séparées du bundle V1 en lecture seule')
    output.mkdir(parents=True,exist_ok=True);return output


@contextmanager
def run_lock(output,recover=False):
    lock=Path(output)/'RUNNING.lock'
    if lock.exists():
        old=read_json(lock/'owner.json') if (lock/'owner.json').exists() else {}
        if old.get('host')==socket.gethostname() and isinstance(old.get('pid'),int) and old['pid']>0:
            try:os.kill(old.get('pid',-1),0)
            except (OSError,ValueError):pass
            else:raise RuntimeError('Un runner est déjà actif : aucune exécution concurrente')
        if not recover:raise RuntimeError('Verrou résiduel. Arrêter l’ancien runtime puis confirmer --recover-lock pour reprendre.')
        # Archiver le verrou, sans effacer de résultats ni de poids.
        lock.rename(Path(output)/('lock_archive_'+uuid.uuid4().hex))
    lock.mkdir();write_json(lock/'owner.json',{'host':socket.gethostname(),'pid':os.getpid()})
    try:yield
    finally:
        (lock/'owner.json').unlink();lock.rmdir()


def completion(trial,signature):
    marker=Path(trial)/'completed.json'
    if not marker.exists():return None
    r=read_json(marker)
    if r['signature']!=signature or r['steps']!=200:raise RuntimeError('Résultat V2 terminé incompatible')
    for name,value in r['files'].items():
        if sha(Path(trial)/name)!=value:raise RuntimeError('Adaptateur V2 terminé altéré')
    return r


def train(bundle,output,windows,confirm='',resume=False,recover_lock=False):
    if confirm!=TOKEN:raise RuntimeError('Déclenchement explicite requis : '+TOKEN)
    bundle=Path(bundle).resolve();data_check(bundle);env=gpu_check(bundle)
    output=check_output(bundle,output);c=read_json(bundle/'experiment.json')
    from unittest.mock import patch
    import torch
    from transformers import TrainerCallback,set_seed
    from chronos import Chronos2Pipeline
    import peft
    import chronos.chronos2.trainer as trainer_module
    from audit_lora_v1 import creer_audit,empreinte_parametres
    signature=hashlib.sha256(json.dumps({'bundle_manifest':sha(bundle/'manifest.json'),'environment':env},sort_keys=True).encode()).hexdigest()
    training=c['training'];results=[]
    with run_lock(output,recover_lock):
        for w in windows:
            trial=output/f'fenetre_{w}';trial.mkdir(exist_ok=True)
            contract=trial/'contract.json'
            if contract.exists() and read_json(contract)['signature']!=signature:raise RuntimeError('Environnement ou bundle changé : créer un nouvel identifiant de run')
            write_json(contract,{'signature':signature,'environment':env,'steps_total':200,'bundle_manifest_sha256':sha(bundle/'manifest.json')})
            done=completion(trial,signature)
            if done:results.append(done);continue
            cp=select_checkpoint(trial,signature)
            if cp is not None and not resume:raise RuntimeError('Checkpoint existant : sélectionner explicitement la reprise')
            attempt=uuid.uuid4().hex;segment=trial/'segments'/attempt;segment.mkdir(parents=True)
            base=Chronos2Pipeline.from_pretrained(c['model_id'],revision=c['model_revision'],device_map='cuda',torch_dtype=torch.float32)
            if sum(p.numel() for p in base.model.parameters())!=27934624:raise RuntimeError('Le modèle de fond ne correspond pas à Small V1')
            set_seed(training['seed'])
            audit=creer_audit(segment/'audit_lora.json')
            class SaveComplete(TrainerCallback):
                def on_train_begin(self,args,state,control,model=None,**kwargs):
                    if sum(p.numel() for p in model.parameters() if p.requires_grad)!=411264:
                        raise RuntimeError('Nombre de paramètres LoRA différent de la V1 Small')
                    model.peft_config['default'].base_model_name_or_path=c['model_id']
                    model.peft_config['default'].revision=c['model_revision']
                def on_save(self,args,state,control,model=None,**kwargs):
                    path=Path(args.output_dir)/f'checkpoint-{state.global_step}'
                    fixed=empreinte_parametres(model,False)
                    proof={'base_unchanged':fixed==audit.figes,'only_lora_trainable':all('lora_' in n for n,p in model.named_parameters() if p.requires_grad),
                           'lora_changed':empreinte_parametres(model,True)!=audit.debut,'logs':audit.preuve['loss']}
                    if not proof['base_unchanged'] or not proof['only_lora_trainable']:raise RuntimeError('La base a changé ou full fine-tuning détecté')
                    write_json(path/'audit_segment.json',proof)
                    write_json(path/'complete_checkpoint.json',checkpoint_record(path,signature,int(state.global_step)))
            final=segment/'adapter_v2'
            if cp is not None and read_json(cp/'trainer_state.json')['global_step']==200:
                if not read_json(cp/'audit_segment.json')['lora_changed']:raise RuntimeError('Checkpoint 200 sans preuve de mise à jour LoRA')
                final.mkdir()
                for name in ['adapter_model.safetensors','adapter_config.json']:shutil.copy2(cp/name,final/name)
                # L'adaptateur PEFT conserve le nom/révision du modèle de fond ; pas de fusion ni de refit.
            else:
                inputs,_,_=native(bundle).construire_entrees(bundle/'data','v2_pollen_13',w,3,'train')
                Parent=trainer_module.Chronos2Trainer
                with patch.object(trainer_module,'Chronos2Trainer',resume_trainer_class(Parent,cp)):
                    fitted=base.fit(inputs=inputs,prediction_length=6,validation_inputs=None,finetune_mode='lora',
                        lora_config={'r':training['lora_r'],'lora_alpha':training['lora_alpha'],'target_modules':training['lora_target_modules'],
                                     'revision':c['model_revision']},context_length=w,min_past=w,
                        learning_rate=training['learning_rate'],num_steps=200,batch_size=128,seed=42,
                        output_dir=segment,finetuned_ckpt_name='adapter_v2',callbacks=[audit,SaveComplete()],
                        remove_printer_callback=True,logging_steps=25,save_strategy='steps',save_steps=25,
                        save_total_limit=2,save_only_model=False,save_safetensors=True,load_best_model_at_end=False,
                        eval_strategy='no',bf16=False,fp16=False,tf32=False,report_to='none')
                del fitted
            if not all((final/n).is_file() for n in ['adapter_config.json','adapter_model.safetensors']):raise RuntimeError('Export V2 incomplet')
            verify_tree(bundle)
            done={'signature':signature,'window':w,'steps':200,'profile':'v2_pollen_13','adapter':final.relative_to(trial).as_posix(),
                  'files':{p.relative_to(trial).as_posix():sha(p) for p in final.iterdir() if p.is_file()},'resumed_from':str(cp) if cp else None}
            write_json(trial/'completed.json',done);results.append(done)
            del base;torch.cuda.empty_cache()
    return results


def evaluation_inputs(bundle,profile,window,split):
    bundle=Path(bundle);params=read_json(bundle/'data/parametres.json')
    plan=pd.read_parquet(bundle/'data/plan_backtest_apparie.parquet')
    plan=plan[plan['split'].eq(split)&plan.context_length.eq(window)].copy()
    base=pd.read_parquet(bundle/'data/historique_autorise.parquet').set_index(['atc3','periode'])
    avail=pd.read_parquet(bundle/'data/disponibilite_medicam.parquet')
    avail=avail[avail.retard_mois.eq(3)].set_index('periode').available_at_convention
    inputs=[];descs=[]
    for (origin,atc),group in plan.groupby(['origin_month','atc3'],sort=True):
        series=base.loc[atc];dates=pd.date_range(end=origin,periods=window,freq='MS')
        future=pd.date_range(origin+pd.offsets.MonthBegin(),periods=6,freq='MS')
        known=avail.reindex(dates).le(group.origin_available_at.iloc[0]).to_numpy()
        target=series.reindex(dates).nombre_boites.to_numpy(np.float32).copy();target[~known]=np.nan
        if int((~known).sum())!=3:raise ValueError('Masque MedicAM erroné')
        inputs.append({'target':target,'past_covariates':{v:series.reindex(dates)[v].to_numpy(np.float32) for v in params['configurations'][profile]},
                       'future_covariates':{v:series.reindex(future)[v].to_numpy(np.float32) for v in params['calendrier_futur']}})
        descs.append((origin,atc))
    return inputs,descs,plan,base


def metrics(paired):
    """Seuls résultats réels autorisés en production ; les tests utilisent des fixtures synthétiques."""
    rows=[]
    for keys,g in paired.groupby(['split','window','horizon'],dropna=False):
        for label,part in [('GLOBAL',g),*list(g.groupby('atc3'))]:
            denominator=float(part.observed.abs().sum())
            row=dict(zip(['split','window','horizon'],keys));row.update(atc3=label,n=len(part))
            for model in ['V1','V2']:
                error=(part[model]-part.observed).abs()
                row['MAE_'+model]=float(error.mean());row['WAPE_'+model]=float(100*error.sum()/denominator) if denominator else None
            row['delta_MAE_V2_moins_V1']=row['MAE_V2']-row['MAE_V1']
            row['delta_WAPE_V2_moins_V1']=row['WAPE_V2']-row['WAPE_V1'] if denominator else None
            rows.append(row)
    return pd.DataFrame(rows)


def evaluate(bundle,output,windows):
    bundle=Path(bundle).resolve();verify_tree(bundle);env=gpu_check(bundle);output=check_output(bundle,output)
    from chronos import Chronos2Pipeline
    import torch
    c=read_json(bundle/'experiment.json');all_rows=[]
    for w in windows:
        trial=output/f'fenetre_{w}';contract=read_json(trial/'contract.json')
        signature=hashlib.sha256(json.dumps({'bundle_manifest':sha(bundle/'manifest.json'),'environment':env},sort_keys=True).encode()).hexdigest()
        done=completion(trial,signature)
        if not done:raise RuntimeError('V2 non terminée : pas de backtest')
        for label,profile,path in [('V1','essentielle',bundle/'v1'/f'fenetre_{w}'),('V2','v2_pollen_13',trial/done['adapter'])]:
            pipeline=Chronos2Pipeline.from_pretrained(path,device_map='cuda',torch_dtype=torch.float32);pipeline.model.eval()
            for split in ['validation','test_historique']:
                inputs,descs,plan,base=evaluation_inputs(bundle,profile,w,split)
                for origin in sorted(plan.origin_month.unique()):
                    positions=[i for i,(o,a) in enumerate(descs) if o==origin]
                    with torch.inference_mode():
                        q,_=pipeline.predict_quantiles([inputs[i] for i in positions],prediction_length=6,quantile_levels=[.1,.5,.9],
                                                     context_length=w,batch_size=128,cross_learning=False)
                    for j,i in enumerate(positions):
                        o,atc=descs[i];array=q[j][0].cpu().numpy()
                        for row in plan[plan.origin_month.eq(o)&plan.atc3.eq(atc)].itertuples():
                            predicted=float(array[row.horizon-1,1])
                            if not np.isfinite(predicted):raise RuntimeError('Prévision non finie')
                            all_rows.append({'split':split,'window':w,'origin_month':o,'atc3':atc,'horizon':int(row.horizon),
                                'target_month':row.target_month,'observed':float(base.loc[(atc,row.target_month),'nombre_boites']),
                                'model':label,'prediction':max(0.,predicted),'prediction_raw':predicted,
                                'pollen_3_present_at_origin':row.pollen_3_present_at_origin,
                                'pollen_3_complete_over_context':row.pollen_3_complete_over_context})
            del pipeline;torch.cuda.empty_cache()
    predictions=pd.DataFrame(all_rows);keys=['split','window','origin_month','atc3','horizon','target_month','observed',
                                             'pollen_3_present_at_origin','pollen_3_complete_over_context']
    if predictions.duplicated(keys+['model']).any():raise RuntimeError('Prédictions dupliquées')
    a=predictions[predictions.model.eq('V1')];b=predictions[predictions.model.eq('V2')]
    if len(a)!=len(b):raise RuntimeError('Cohortes de prévisions différentes')
    paired=a[keys+['prediction']].rename(columns={'prediction':'V1'}).merge(b[keys+['prediction']].rename(columns={'prediction':'V2'}),on=keys,validate='one_to_one')
    if len(paired)!=len(a):raise RuntimeError('Échantillons non appariés')
    paired['delta_erreur_absolue']=(paired.V2-paired.observed).abs()-(paired.V1-paired.observed).abs()
    dest=output/'backtests'/uuid.uuid4().hex;dest.mkdir(parents=True)
    predictions.to_parquet(dest/'predictions.parquet',index=False);paired.to_csv(dest/'erreurs_appariees.csv',index=False)
    scores=metrics(paired);scores.to_csv(dest/'metriques.csv',index=False);scores[scores.atc3.eq('R06A')].to_csv(dest/'R06A.csv',index=False)
    coverage=[]
    for flag in keys[-2:]:
        for present,part in paired.groupby(flag):
            table=metrics(part);table['stratum']=flag;table['present']=bool(present);coverage.append(table)
    pd.concat(coverage,ignore_index=True).to_csv(dest/'metriques_par_couverture.csv',index=False)
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for label,part in [('global',scores[scores.atc3.eq('GLOBAL')]),('R06A',scores[scores.atc3.eq('R06A')])]:
        fig,ax=plt.subplots(figsize=(9,4));part=part[part['split'].eq('test_historique')]
        for w,g in part.groupby('window'):
            ax.plot(g.horizon,g.MAE_V1,'o--',label=f'V1 contexte {w}')
            ax.plot(g.horizon,g.MAE_V2,'o-',label=f'V2 contexte {w}')
        ax.set(xlabel='Horizon (mois)',ylabel='MAE (boîtes)',title=label+' — test historique rétrospectif');ax.legend();fig.tight_layout();fig.savefig(dest/(label+'.png'));plt.close(fig)
    verify_tree(bundle)
    write_json(dest/'provenance.json',{'bundle_manifest_sha256':sha(bundle/'manifest.json'),'environment':env,
        'protocol_changed':False,'retrospective_only':True,'test_used_for_selection':False,'V1_files_unchanged':True})
    return str(dest)


def export_results(bundle,output,windows):
    bundle=Path(bundle);verify_tree(bundle);output=check_output(bundle,output)
    dest=output/'exports'/uuid.uuid4().hex;dest.mkdir(parents=True)
    for w in windows:
        trial=output/f'fenetre_{w}';done=completion(trial,read_json(trial/'contract.json')['signature'])
        if not done:raise RuntimeError('Export interdit avant fin des 200 étapes')
        shutil.copytree(trial/done['adapter'],dest/'adapters'/f'fenetre_{w}')
        shutil.copy2(trial/'completed.json',dest/f'completed_{w}.json')
    for name in ['experiment.json','environment.json']:shutil.copy2(bundle/name,dest/name)
    if (output/'backtests').exists():shutil.copytree(output/'backtests',dest/'backtests')
    # Journaux et preuves, sans optimiser ni réexporter les adaptateurs V1.
    logs=dest/'logs';logs.mkdir()
    for p in output.glob('fenetre_*/segments/*/audit_lora.json'):
        shutil.copy2(p,logs/(p.parent.parent.parent.name+'_'+p.parent.name+'.json'))
    files={p.relative_to(dest).as_posix():sha(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    write_json(dest/'manifest.json',{'bundle_id':'V2_results_only','files':files,'automatic_production_activation':False})
    archive=dest.with_suffix('.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in dest.rglob('*'):
            if p.is_file():z.write(p,p.relative_to(dest).as_posix())
    write_json(archive.with_suffix('.sha256.json'),{'archive':archive.name,'sha256':sha(archive)})
    return str(archive)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['verify','gpu','train','evaluate','export'])
    p.add_argument('--bundle',type=Path,required=True);p.add_argument('--output',type=Path);p.add_argument('--windows',nargs='+',type=int,choices=[12,24],default=[12,24])
    p.add_argument('--confirm',default='');p.add_argument('--resume',action='store_true');p.add_argument('--recover-lock',action='store_true')
    a=p.parse_args()
    if a.action=='verify':result=data_check(a.bundle)
    elif a.action=='gpu':verify_tree(a.bundle);result=gpu_check(a.bundle)
    else:
        if a.output is None:p.error('--output requis')
        if a.action=='train':result=train(a.bundle,a.output,a.windows,a.confirm,a.resume,a.recover_lock)
        elif a.action=='evaluate':result=evaluate(a.bundle,a.output,a.windows)
        else:result=export_results(a.bundle,a.output,a.windows)
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
