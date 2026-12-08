import importlib.util
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import pytest

PATH=Path(__file__).resolve().parents[1]/'experiments/chronos_v2_colab/runner_v2.py'
spec=importlib.util.spec_from_file_location('colab_v2',PATH);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def tree(path):
    path.mkdir();(path/'data.txt').write_text('fictif')
    r.write_json(path/'manifest.json',{'bundle_id':'test','files':{'data.txt':r.sha(path/'data.txt')}})
    return path


def test_integrite_detecte_alteration(tmp_path):
    root=tree(tmp_path/'b');assert r.verify_tree(root)['bundle_id']=='test'
    (root/'data.txt').write_text('altéré')
    with pytest.raises(ValueError,match='Intégrité'):r.verify_tree(root)


def test_extension_disponibilite_recouvrement_et_masque_trois_mois():
    months=pd.date_range('2023-01-01','2023-08-01',freq='MS')
    source=pd.DataFrame({'periode':months,'retard_mois':3,
        'available_at_convention':pd.to_datetime(['2023-04-30T22:00:00Z']+[None]*7,utc=True)})
    result=r.extend_availability(source,months).set_index('periode').available_at_convention
    assert result.loc[pd.Timestamp('2023-01-01')]==source.available_at_convention.iloc[0]
    assert int((~result.le(pd.Timestamp('2023-08-31T22:00:00Z'))).sum())==3
    source.loc[0,'available_at_convention']=pd.Timestamp('2023-04-29T22:00:00Z')
    with pytest.raises(ValueError,match='recouvrement'):r.extend_availability(source,months)


def test_extraction_verifie_hash_et_refuse_traversee(tmp_path):
    z=tmp_path/'mal.zip'
    with zipfile.ZipFile(z,'w') as f:f.writestr('../outside','non')
    with pytest.raises(ValueError,match='Empreinte'):r.safe_extract(z,tmp_path/'out','faux')
    with pytest.raises(ValueError,match='ZIP interdit'):r.safe_extract(z,tmp_path/'out',r.sha(z))
    assert not (tmp_path/'outside').exists()


def test_chemins_manifeste_et_sorties_proteges(tmp_path):
    b=tree(tmp_path/'b');r.write_json(b/'manifest.json',{'files':{'../outside':'faux'}})
    with pytest.raises(ValueError):r.verify_tree(b)
    with pytest.raises(ValueError):r.check_output(b,b/'v1')
    with pytest.raises(ValueError):r.check_output(b,tmp_path)


def make_checkpoint(folder,step=25,signature='s'):
    folder.mkdir(parents=True)
    for n in ['adapter_config.json','adapter_model.safetensors','optimizer.pt','scheduler.pt','rng_state.pth']:
        (folder/n).write_text('fixture synthétique')
    r.write_json(folder/'trainer_state.json',{'global_step':step})
    r.write_json(folder/'audit_segment.json',{'base_unchanged':True,'only_lora_trainable':True,'lora_changed':True})
    r.write_json(folder/'complete_checkpoint.json',r.checkpoint_record(folder,signature,step))


def test_reprise_dernier_checkpoint_complet_non_altere(tmp_path):
    a=tmp_path/'segments/a/checkpoint-25';b=tmp_path/'segments/b/checkpoint-50'
    make_checkpoint(a,25);make_checkpoint(b,50)
    assert r.select_checkpoint(tmp_path,'s')==b
    (b/'optimizer.pt').write_text('interrompu')
    assert r.select_checkpoint(tmp_path,'s')==a
    assert r.select_checkpoint(tmp_path,'autre_environnement') is None


def test_reprise_garde_etat_et_budget_total_sans_train_local():
    class Parent:
        def train(self,**kwargs):return kwargs
    cls=r.resume_trainer_class(Parent,Path('checkpoint-175'))
    assert cls().train()['resume_from_checkpoint']==str(Path('checkpoint-175'))
    assert r.resume_trainer_class(Parent,None)().train()=={}
    with pytest.raises(RuntimeError,match='Déclenchement explicite'):r.train('.', '.',[12])


def test_sauvegarde_finale_immutable(tmp_path):
    trial=tmp_path/'trial';trial.mkdir();(trial/'adapter').write_text('poids_v2')
    r.write_json(trial/'completed.json',{'signature':'s','steps':200,'files':{'adapter':r.sha(trial/'adapter')}})
    assert r.completion(trial,'s')['steps']==200
    with pytest.raises(RuntimeError):r.completion(trial,'nouveau')
    (trial/'adapter').write_text('corrompu')
    with pytest.raises(RuntimeError):r.completion(trial,'s')


def test_metriques_synthetiques_appariees_et_wape_zero():
    # Fixtures de test seulement : aucun score d'expérience réelle n'est créé.
    d=pd.DataFrame({'split':'test','window':12,'horizon':1,'atc3':['R06A','A02B'],
                    'observed':[10.,20.],'V1':[8.,24.],'V2':[9.,22.]})
    m=r.metrics(d).set_index('atc3');assert m.loc['GLOBAL','MAE_V1']==3
    assert m.loc['GLOBAL','WAPE_V2']==10
    assert m.loc['R06A','delta_MAE_V2_moins_V1']==-1
    d['observed']=0.;assert r.metrics(d).WAPE_V1.isna().all()


def test_entrainement_bloque_avant_modele_si_gpu_ou_versions_incompatibles(monkeypatch,tmp_path):
    monkeypatch.setattr(r,'data_check',lambda p:{})
    def blocked(p):raise RuntimeError('CUDA incompatible')
    monkeypatch.setattr(r,'gpu_check',blocked)
    with pytest.raises(RuntimeError,match='CUDA incompatible'):
        r.train(tmp_path,tmp_path/'out',[12],confirm=r.TOKEN)
    assert not (tmp_path/'out').exists()


def test_erreur_entree_pas_de_masque_pollen_futur(tmp_path):
    # Le contrôle doit s'arrêter dès le contrat, sans modèle ni GPU.
    b=tmp_path/'bundle';(b/'data').mkdir(parents=True)
    r.write_json(b/'experiment.json',{})
    r.write_json(b/'data/parametres.json',{'configurations':{'essentielle':list(range(10)),
        'v2_pollen_13':list(range(10))+r.POLLEN},'calendrier_futur':r.POLLEN+['a','b']})
    r.write_json(b/'manifest.json',{'bundle_id':'test','files':{p.relative_to(b).as_posix():r.sha(p) for p in b.rglob('*.json')}})
    with pytest.raises(ValueError,match='calendaires'):r.data_check(b)


def test_historique_limite_a_validation_est_refuse_pour_test(tmp_path):
    b=tmp_path/'bundle';(b/'data').mkdir(parents=True)
    c={'training':{'num_steps':200,'batch_size':128,'seed':42,'lora_r':8,'lora_alpha':16}}
    r.write_json(b/'experiment.json',c)
    v1=['cal'+str(i) for i in range(5)]+['x'+str(i) for i in range(5)]
    r.write_json(b/'data/parametres.json',{'configurations':{'essentielle':v1,'v2_pollen_13':v1+r.POLLEN},'calendrier_futur':v1[:5]})
    pd.DataFrame({'target_month':[pd.Timestamp('2024-12-01')]}).to_parquet(b/'data/plan_backtest_apparie.parquet')
    pd.DataFrame({'periode':[pd.Timestamp('2023-04-01')]}).to_parquet(b/'data/historique_autorise.parquet')
    r.write_json(b/'manifest.json',{'bundle_id':'test','files':{p.relative_to(b).as_posix():r.sha(p) for p in b.rglob('*') if p.is_file()}})
    with pytest.raises(ValueError,match='Historique incomplet'):r.data_check(b)
