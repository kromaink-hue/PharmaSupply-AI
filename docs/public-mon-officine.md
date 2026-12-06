# Mon officine : préparation de la démonstration publique

Branche : `feat/public-mon-officine`. Cette préparation ne déploie pas l'application et ne fusionne pas vers `main`.

## Comportement

Le mode public affiche « Mon officine » et une information de confidentialité avant l'import. La confirmation « données fictives uniquement » conditionne la lecture du fichier. L'installation locale conserve son activation explicite et son parcours existant.

Le parseur et le moteur de calcul existants sont réutilisés. Les colonnes supplémentaires de tout nom sont acceptées en CSV/XLSX et ignorées : seuls les champs reconnus rejoignent les lignes de session et les calculs. CIP13 et stock restent obligatoires ; les doublons de champs reconnus restent refusés pour éviter une interprétation ambiguë. Limites : 5 Mo, 10 000 lignes, CIP13 avec clé de contrôle, valeurs numériques finies et non négatives ; les macros, liens externes, objets incorporés, formules Excel et archives excessives sont refusés. Un CIP13 valide mais absent du référentiel reste sans association, sans rapprochement approximatif. Aucune donnée personnelle ou confidentielle ne doit être ajoutée aux fichiers de démonstration, y compris dans les colonnes ignorées.

Les calculs restent en mémoire de session. Les seuls échanges observés durant l'analyse sont `GET /v1/referentiels/cip13` et `GET /v1/decision` ; aucun fichier ni stock envoyé au backend, à un modèle ou au RAG. Le cache partagé contient exclusivement le référentiel public. Le bouton d'effacement vide l'état privé et le gestionnaire d'uploads de cette seule session, change la clé du sélecteur et remet la confirmation à zéro. Aucune suppression des copies techniques de l'hébergeur n'est garantie.

## Vérifications exécutées

- Image locale existante : openpyxl 3.1.5 et Streamlit 1.68.0 disponibles ; aucune reconstruction Docker.
- Parcours Docker AppTest sur le code existant : Excel et CSV réels en mémoire, références CIP13/ATC3 et contexte national fournis par FastAPI.
- Sept cas : XLSX valide, CSV valide, colonnes obligatoires absentes, CIP13 inconnu, stock négatif, fichier vide et XLSX corrompu. Aucun plantage ; les fichiers invalides affichent une erreur sans résultat personnalisé.
- Fixture : 10 boîtes, 60 ventes en 30 jours et délai de 7 jours donnent 2 boîtes/jour, 5 jours de couverture et un besoin potentiel à vérifier. Les prévisions nationales ne modifient pas les ventes locales.
- Tests de session : confirmation obligatoire, effacement, absence de réapparition au rerun, nouvel import, révocation de confirmation et isolation de deux sessions, y compris les fichiers en mémoire.
- Les 16 classes nationales restent accessibles ; aucun recalcul de prévisions ni synchronisation n'est lancé par ces contrôles.
- Les sept cas passent également en mode public avec le client distant et de vrais GET HTTPS via la nouvelle URL Cloudflare fournie par l'éditeur. Aucun secret ni tunnel modifié ; aucun module IA importé.

AppTest injecte le sélecteur de fichier ; la sélection dans un navigateur et le transfert HTTP d'upload ne sont pas validés par ces tests. Les fichiers sont réellement décodés et analysés jusqu'aux résultats affichés.

## Limites avant production

La préproduction en mode public a été testée successivement avec le backend HTTP local et avec le backend HTTPS distant via Cloudflare. Il s'agit d'AppTest dans Docker : aucun succès d'upload par navigateur sur Streamlit Cloud n'est revendiqué. L'ancienne URL enregistrée ne se résolvait plus ; la nouvelle URL fournie a permis la validation HTTPS, sans modifier les secrets ni le tunnel.

Le contact de confidentialité est [k.romain@ymail.com](mailto:k.romain@ymail.com) ; les demandes d'exercice des droits peuvent lui être adressées. L'identité juridique du responsable du traitement n'est pas renseignée. Les durées et copies techniques de l'hébergeur restent à documenter ; cette notice et sa case de confirmation ne constituent pas une preuve de conformité RGPD. Voir [CNIL : informer les personnes](https://www.cnil.fr/fr/informer-les-personnes).

## Préproduction Streamlit distincte

Créer une nouvelle application Community Cloud, sans modifier l'application de production : dépôt `kromaink-hue/PharmaSupply-AI`, branche `feat/public-mon-officine`, entrée `cloud/streamlit_app.py`, Python 3.11, sous-domaine suggéré `pharmasupply-ai-test` (selon disponibilité).

Dans les paramètres de cette seule application de test, prévoir `PHARMASUPPLY_API_URL` (URL HTTPS Cloudflare active) et `PHARMASUPPLY_API_KEY` (clé existante, jamais dans Git). Aucun secret existant ne doit être changé. Si ces valeurs ne sont pas accessibles à l'opérateur, leur saisie dans les secrets de l'application de test reste nécessaire ; ne pas les transmettre dans une conversation ou un rapport.

Parcours navigateur restant : Smart Reorder → Mon officine → confirmation des données fictives → upload d'un petit XLSX fictif → vérifier stocks, couverture et recommandations → « Effacer mes données » → vérifier l'absence de résultats après rerun puis revenir au mode national. Les résultats AppTest existants ne prouvent pas ce parcours navigateur.

Avant publication : revue de cette branche, complétion des informations de confidentialité, test d'upload par navigateur en préproduction, contrôle de la configuration Streamlit active puis accord explicite de mise en production. Aucun merge automatique.
