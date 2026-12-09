# Pollution Geod'air : collecte et raccordement V1

Le collecteur existant `scripts/collecter_geodair_mois.py` est complété ; la
découverte de l'index, les contrôles CSV et le stockage public direct sont
réutilisés depuis `scripts/telecharger_geodair_brut.py`. Aucun appel à l'API
authentifiée ni aucune lecture de clé n'est effectué.

```powershell
.\.venv-pharmademand\Scripts\python.exe tmp\actualisation_covariables\scripts\collecter_geodair_mois.py --root .
```

`--mois AAAA-MM` borne un contrôle particulier. Sans cet argument, le passage
collecte le dernier mois V1 pour comparaison et les nouvelles périodes après
les derniers journaliers qualifiés locaux. Les périodes déjà qualifiées ne
sont pas remplacées par le flux horaire. Les journées inachevées sont exclues.

Les fichiers horaires sont téléchargés depuis le stockage public déjà utilisé
par le collecteur mensuel. Les versions brutes sont immuables, horodatées et
empreintées. Les sept derniers jours sont recontrôlés conditionnellement ; les
anciens fichiers archivés sont réutilisés. Les préparations sont mises en cache
par empreintes du fichier, du référentiel de stations et du code de traitement.
Un passage interrompu reprend les jours manquants.

## Transformations et contrôle bloquant

Le traitement des journaliers reprend l'étape 07 : validité ≥1, unités µg/m³
reconnues, valeurs négatives exclues, durée quotidienne 24 h, couverture ≥75 %,
coordonnées valides, conflits exclus et valeurs >500 mises en quarantaine.
Les configurations quotidiennes multiples ne sont pas fusionnées. Les stations
fixes métropolitaines doivent couvrir ≥90 % des jours d'un mois terminé et
garder une influence unique. Les stations de fond sont moyennées par organisme,
puis les organismes sont équipondérés.

La reproduction sur les bruts journaliers V1 figés doit réussir pour les deux
covariables. Les observations postérieures au socle V1, présentes dans ces mêmes
exports locaux, sont alors publiées avec une provenance **journaliers qualifiés
locaux** et une disponibilité conservatrice au moment de leur préparation.
Les valeurs historiques du socle ne sont jamais réécrites.

Les candidats E2 utilisent les heures valides disponibles, au moins 18/24 par
jour, puis exactement les filtres journaliers et mensuels précédents.
Les coordonnées viennent du Dataset D public du même catalogue ; les stations
sans coordonnées sont explicitement dénombrées et exclues. Les instruments
parallèles ne sont jamais moyennés arbitrairement. Aucun arrondi quotidien
supposé n'est appliqué aux moyennes horaires publiées.

La comparaison E2/V1 exige l'égalité numérique des deux covariables sur les
mois communs (tolérance flottante 1e-10, rtol 1e-12). Un écart ne déclenche
ni correction statistique ni remplacement des valeurs V1. Les journaliers
qualifiés locaux et les candidats E2 restent identifiables séparément.

## Vérifications réelles du 7 décembre 2026

Les bruts journaliers qualifiés reproduisent les mois communs de 2026 à la
précision flottante. Ils permettent de raccorder **août–octobre 2026** aux deux
entrées pollution de Chronos. Le test de préparation R06A confirme les ventes,
l'historique pollution et les empreintes des poids inchangés ; seules les cinq
covariables calendaires sont futures. Aucun modèle n'est chargé et aucune
prévision supplémentaire n'est calculée.

Sur juillet 2026, les moyennes horaires E2 publiées donnent un écart national
de **+0,0042051693 µg/m³ pour NO₂** et **+0,0031959140 pour PM2.5** par rapport
aux journaliers de la V1. Le raccordement E2 reste donc bloqué. Les valeurs
journalières source présentent notamment des arrondis que cette reconstruction
ne reproduit pas : ce point doit être démontré, pas remplacé par un arrondi
choisi pour faire coïncider une moyenne mensuelle.

L'import historique RNSA est terminé : 2 127 classeurs, 9 919 598 valeurs
versionnées, dernière date le 27 mai 2024. Les unités Excel restent
`unite_xls_source_non_documentee`. Aucune assimilation à Atmo ou injection
de pollen dans R06A.

Collecte E2 terminée : **67 fichiers** (juillet pour contrôle, puis novembre
et décembre), journées complètes jusqu'au **6 décembre 2026** ; l'index public
annonce aussi le 7 décembre, laissé incomplet. Dernier agrégat mensuel candidat :
novembre 2026, non injecté. Les 134 lignes station/jour/polluant dépourvues de
coordonnées publiques sont exclues. Les journaliers qualifiés locaux s'arrêtent
au 4 novembre 2026 ; leur dernier mois exploitable est octobre.

## Tâche quotidienne et sorties

La tâche Windows existante `PharmaSupply-Collecte-Meteo-Pollen-V1`, à **9 h,
heure de Paris**, appelle maintenant météo, pollution et pollen. Une collecte
réussie avec E2 bloqué reste signalée `termine_raccordement_pollution_partiel` :
elle ne signifie pas que le flux E2 est autorisé pour Chronos. Un échec réseau
ou de collecte reste un échec distinct. PC allumé, session ouverte et Internet
requis ; le passage manqué est repris au retour.

Sous `data/processed/geodair_actualise_v1/`, hors Git :

- `bilan.json` : dates disponibles, résultat E2 et origine des mois acceptés ;
- `comparaison_v1.csv` : écarts E2/V1 ;
- `preuve_v1_figee.json`, `reproduction_v1_figee.csv` : reproduction des journaliers ;
- `mensuels_candidats.parquet` : agrégats E2 conservés séparément ;
- `courant.json` et `mensuels_acceptes_*.parquet` : seules entrées autorisées ;
- `verification_preparation_chronos.json` : test d'entrées, sans inférence.

Les sources officielles et leurs documents sont accessibles depuis le
[catalogue LCSQA](https://www.data.gouv.fr/datasets/donnees-temps-reel-de-mesure-des-concentrations-de-polluants-atmospheriques-reglementes-1).
