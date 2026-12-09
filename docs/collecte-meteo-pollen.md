# Collecte automatique météo et pollen

La branche `feat/actualisation-covariables-v1` contient trois commandes autonomes.
Depuis la racine du projet privé, remplacer `$code` par le chemin de ce checkout :

```powershell
$code = 'tmp\actualisation_covariables'
.\.venv-pharmademand\Scripts\python.exe "$code\scripts\actualiser_meteo.py" --root .
.\.venv-pharmademand\Scripts\python.exe "$code\scripts\actualiser_pollen.py" --root .
.\.venv-pharmademand\Scripts\python.exe "$code\scripts\actualiser_meteo_pollen.py" --root .
```

Ces commandes ne chargent aucun modèle. L'appel explicite à
`actualiser_covariables_v1.py` collecte également la météo, puis l'ajoute aux
entrées d'inférence existantes. Le pollen n'est jamais ajouté aux dix covariables.

## Météo

Découverte du catalogue quotidien Météo-France via l'API data.gouv.fr, puis
fichiers `RR-T-Vent` des 95 groupes départementaux métropolitains de la V1.
Les fenêtres temporelles couvrent le dernier millésime V1 jusqu'à l'année
courante. Les anciennes stations ne sont pas figées artificiellement : la V1
utilise précisément un panel variable de stations complètes par mois.

Filtres identiques à l'étape 05 : QTM/QTN/QTX dans 0/1, températures entre
−60 et 60 °C, latitude 41–52, longitude −6–10, altitude −100–5000 m,
cohérence TN ≤ TM ≤ TX à 0,2 °C près. TM doit être présente chaque jour
du mois pour chaque station. Moyenne station, département, puis départements
équipondérés ; aucun mois courant n'est accepté.

Deux comparaisons sont conservées : nouveaux bruts contre le socle V1 et
reproduction du calcul avec les bruts V1 figés. Cette dernière doit réussir
avant toute intégration. Les révisions de la source publique restent visibles ;
aucune ancienne valeur V1 n'est remplacée. Le pointeur du dernier agrégat
accepté est préservé si un contrôle échoue.

Passage réel du 7 décembre 2026 : reproduction exacte sur les 19 mois communs
avec les bruts figés. Les bruts publics révisent ces 19 mois, au maximum de
0,0019684193 °C ; le bilan le signale explicitement. Quatre nouveaux mois,
août–novembre 2026, sont acceptés. Un second passage n'a téléchargé aucun
nouveau fichier départemental. Le test de préparation Chronos a conservé les
ventes et toutes les anciennes valeurs météo sans charger les poids.

## Pollen

Le catalogue Atmo fournit le WFS ; ses capacités sont interrogées et la couche
`ind_pol:ind_pol` est paginée. Les six taxons, concentrations modélisées en
grains/m³ et indices ordinaux sont archivés séparément. Une émission du jour J
pour J est une estimation ; J+1/J+2 restent des prévisions et sont exclus des
agrégations mensuelles. Les anciens instantanés restent disponibles même si
le serveur retire des jours. La pagination WFS n'est pas transactionnelle :
un changement de nombre d'entités est signalé dans le bilan.

Le catalogue RNSA est interrogé automatiquement pour son archive quotidienne.
Les fichiers déjà normalisés sont reconnus par leur SHA-256, même lorsqu'une
nouvelle version du ZIP est publiée. Un import interrompu reprend par fichier.
Les CSV avec `Total` conservent leurs comptes fournis. Les matrices Excel
historiques conservent leurs valeurs natives sous un indicateur distinct,
avec `unite_xls_source_non_documentee` : aucune équivalence d'unité avec les
CSV ou Atmo n'est supposée. Les totaux inter-taxons ne sont pas pris pour un
taxon. Les cellules vides ne deviennent jamais zéro. Le lecteur Excel utilise
`xlrd`, déjà déclaré dans l'extra `sources` du projet.

La base SQLite distingue source, date, territoire, taxon, indicateur, unité,
émission et version. Les insertions sont idempotentes ; les révisions sont
préservées. Des valeurs RNSA contradictoires le même jour sont exclues et
signalées. Les valeurs mensuelles ne sont publiées que pour un mois clos
complet sans conflit ; les mois incomplets gardent leur couverture et leurs
statistiques descriptives. Les indices ordinaux n'ont aucune moyenne : seul
leur maximum est proposé pour les mois complets.

La collecte Atmo initiale ne reconstitue pas les journées disparues du flux.
Un historique mensuel complet se constitue uniquement avec les prochaines
collectes quotidiennes. Les mesures RNSA historiques ne deviennent pas des
observations récentes et ne sont jamais remplacées par Atmo.

Vérifications réelles initiales : 104 418 entités Atmo (commune/échéance),
soit 1 253 016 valeurs versionnées pour les six taxons et deux indicateurs.
Estimation du 7 décembre 2026 et prévisions des 8–9 décembre archivées.
Le test mensuel limité à Agen produit 5 292 séries mensuelles RNSA,
dont 170 complètes ; leur unité reste à vérifier. L'import initial des
2 127 classeurs de l'archive publique est terminé : dernière mesure le
27 mai 2024 ; les unités restent à vérifier.

## Automatisation Windows et traçabilité

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$code\scripts\installer_collecte_meteo_pollen.ps1" -Root . -Heure '09:00'
```

La tâche `PharmaSupply-Collecte-Meteo-Pollen-V1` utilise le fuseau Windows Paris,
le Python local existant et ce checkout, chaque jour à 9 h. PC allumé, session utilisateur ouverte
et accès Internet requis ; un passage manqué est repris au retour. Aucun mot
de passe n'est enregistré. La tâche refuse les exécutions simultanées et ne
change pas les autres tâches de veille. Conserver ce checkout tant qu'elle
l'utilise. La commande d'installation refuse d'écraser une tâche différente.
Elle collecte aussi la pollution ; voir [le contrôle Geod'air](collecte-pollution-v1.md).
Le déclencheur conserve l'heure locale sans décalage UTC fixe, selon le
[contrat Windows StartBoundary](https://learn.microsoft.com/en-us/windows/win32/api/taskschd/nf-taskschd-itrigger-put_startboundary).

Toutes les données restent sous `data/`, hors Git :

- `raw/actualisation_publique/` : corps HTTP immuables, SHA-256, ETag,
  Last-Modified, première observation et dernier contrôle.
- `processed/meteo_actualisee_v1/` : comparaison V1, preuve figée,
  mois acceptés et `bilan.json`.
- `processed/pollen_actualise/` : historique SQLite, `mensuels.parquet`
  et `bilan.json` avec rejets et couverture réelle.
- `processed/collecte_meteo_pollen/dernier_passage.json` : état du passage combiné.

La date de disponibilité est celle du premier constat local, jamais une date
historique inventée. Les tests ciblés couvrent les filtres météo, le poids égal
des départements, le cache conditionnel, les doublons, l'exclusion du futur,
les unités séparées, les indices ordinaux et les conflits RNSA.
