"""Vérifier les artefacts pollen, sans chargement des modèles ni modification V1."""
import argparse
import json
from pathlib import Path
import sqlite3
import sys
import shutil

import numpy as np
import pandas as pd

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from pharmasupply.ingestion.pollen_validation import POLLEN,inspect_checkpoints,monthly_historical,normalize_gru
from pharmasupply.ingestion.public_archive import Archive,atomic_json,utcnow,digest

parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--root',type=Path,required=True)
args=parser.parse_args();root=args.root.resolve();folder=root/'data/processed/validation_pollen_v1';folder.mkdir(parents=True,exist_ok=True)
report={'cree_le':utcnow(),'entrainement_execute':False,'inference_executee':False,'checkpoint_actif_modifie':False}
report['checkpoints']=inspect_checkpoints(root)
registry=json.loads((root/'data/metadata/rnsa_export_courant.json').read_text(encoding='utf-8'));eda=root/registry['dossier']
daily=pd.read_parquet(eda/'observations_quotidiennes.parquet',columns=['station','taxon','date','valeur'],filters=[('taxon','in',list(POLLEN))])
stations,national=monthly_historical(daily,pd.Timestamp.now(tz='UTC'))
reference=pd.read_parquet(eda/'indicateurs_nationaux.parquet')
comparison=national.merge(reference[['taxon','periode','moyenne_90','stations_90']],on=['taxon','periode'],validate='one_to_one',suffixes=('_recalcule','_v1'))
conforme=np.isclose(comparison.valeur,comparison.moyenne_90,rtol=1e-12,atol=1e-10,equal_nan=True)
if not conforme.all() or not comparison.stations_90_recalcule.eq(comparison.stations_90_v1).all():
    raise ValueError('Agrégation pollen différente du contrat historique')
comparison.to_parquet(folder/'comparaison_mensuelle_v1.parquet',index=False)
stations.to_parquet(folder/'stations_mensuelles_90.parquet',index=False)
prep=json.loads((root/'data/metadata/preparation_modeles_export_courant.json').read_text(encoding='utf-8'))
params=json.loads((root/prep['dossier']/'parametres_pretraitements.json').read_text(encoding='utf-8'))
normalize_gru(national,params).to_parquet(folder/'pollen_historique_normalise_gru.parquet',index=False)
report['agregations']={'comparaisons':len(comparison),'conformes':int(conforme.sum()),
    'valeurs_non_manquantes':int(comparison.valeur.notna().sum()),
    'ecart_max':float((comparison.valeur-comparison.moyenne_90).abs().max()),
    'stations_90_identiques':True,'seuil':.9,'ancienne_etiquette_unite':'nombre_compte_par_jour',
    'conversion_unite_effectuee':False}
# Recouvrement brut borné, indépendant des tables mensuelles déjà préparées.
csv=next((root/'data/raw/pollens').rglob('Annual_File_AGEN_2012.csv'))
d=pd.read_csv(csv,sep=';',dtype=str);d=d.rename(columns={d.columns[0]:'date_source',d.columns[2]:'taxon'})
d['date']=pd.to_datetime(d.date_source,format='%d/%m/%Y').dt.strftime('%Y-%m-%d');d['total']=pd.to_numeric(d.Total,errors='coerce')
d=d[d.taxon.isin(POLLEN)]
with sqlite3.connect((root/'data/processed/pollen_actualise/historique.sqlite').as_uri()+'?mode=ro',uri=True) as conn:
    x=pd.read_sql_query("SELECT date,taxon,valeur FROM observations WHERE source='rnsa' AND territoire='AGEN' AND date>='2012-01-01' AND date<'2013-01-01' AND taxon IN ('GRAMINEE','BETULA','AMBROSIA')",conn).drop_duplicates()
j=d.merge(x,on=['date','taxon'],validate='one_to_one').dropna(subset=['total','valeur'])
report['recouvrement_csv_xls']={'station':'AGEN','annee':2012,'comparaisons':len(j),
    'identiques':int(np.isclose(j.total,j.valeur,atol=1e-10,rtol=1e-12).sum()),
    'ecart_max':float((j.total-j.valeur).abs().max()),'generalisation_autres_fichiers':False,'csv_sha256':digest(csv)}
archive=Archive(root/'data/raw/actualisation_publique/pollen/documentation')
catalog,cp=archive.json('https://www.data.gouv.fr/api/1/datasets/donnees-historiques-de-surveillance-des-pollens-et-des-moisissures/')
resources=[r for r in catalog['resources'] if r['title'].strip().lower()=='documentation.xlsx']
if len(resources)!=1:raise ValueError('Documentation RNSA absente ou ambiguë')
doc,proof=archive.fetch(resources[0]['url']);book=pd.ExcelFile(doc,engine='openpyxl')
texts={sheet:pd.read_excel(book,sheet_name=sheet,header=None).fillna('').values.tolist() for sheet in book.sheet_names}
source_copy=folder/'Documentation_RNSA_source.xlsx';shutil.copyfile(doc,source_copy)
if digest(source_copy)!=proof['sha256']:raise ValueError('Copie de documentation différente du document source')
report['documentation']={'preuve':proof,'contenu':texts,'copie_lisible':str(source_copy)}
report['unites']={'statut':'unite_physique_non_documentee_dans_archive',
    'constat':'Le classeur officiel décrit BDD (2 heures) et BDD_daily (jour), sans préciser grains/m3, spores/m3 ou facteur de conversion.',
    'etiquettes_historiques':'nombre_compte_total_quotidien_fourni / nombre_compte_par_jour : étiquettes du projet, non confirmation physique',
    'conversion_autorisee':False}
report['compatibilite_atmo']={'statut':'non_demontree','unite_atmo':'grains/m3 modélisés',
    'taxons_communs':list(POLLEN),'nature_rnsa':'mesures capteurs','nature_atmo':'estimations communales et prévisions',
    'recouvrement_temporel_local':False,'remplacement_autorise':False}
atomic_json(folder/'validation.json',report)
print(json.dumps({k:report[k] for k in ['agregations','recouvrement_csv_xls','unites','compatibilite_atmo']},ensure_ascii=False,indent=2))
print('Chronos entraîné avec pollen :',report['checkpoints']['chronos_pollen_entraine_trouve'])
print('Autres familles :',report['checkpoints']['autres_familles'])
