# Fusion de news-dashboard dans Panovist : proposition

État au 2026-12-30 : étapes 1 à 4 en service ; l'étape 5 reste à faire. L'app autonome est hors périmètre.

## Décision proposée

Garder Panovist (Python, FastAPI, SQLite, un seul conteneur) et y porter la collecte GDELT de news-dashboard.
Le code Node n'est pas repris ; le dépôt news-dashboard est archivé (lecture seule)
depuis le 30 décembre 2026.

| Option | Avis |
|---|---|
| Porter GDELT en Python dans Panovist | **Retenue** : une base, une connexion, un déploiement, les tests et la CI existants |
| Deux conteneurs reliés par un lien | Écartée : pas de vraie fusion, et le second n'a ni connexion, ni tests, ni stockage |
| Tout réécrire en TypeScript | Écartée : on perd un code testé sans rien gagner |

## Constats mesurés

Mesures sur 4 exports GDELT réels (29 et 30 décembre 2026, 4 590 événements).

1. **news-dashboard ne reçoit plus de données.** GDELT redirige HTTP vers HTTPS (301) ; `poller.ts` ne suit pas la
   redirection et abandonne sans rien journaliser. `/api/health` répond quand même `ok: true`.
2. **35 % des événements de conflit sont perdus** : 599 trouvés sur 925. Le parseur devine la position des colonnes
   alors que le format en a 61, fixes.
3. **30 % des événements affichés sont mal placés** : 180 sur 599. Exemple : une ligne située en Floride est placée
   au centre des États-Unis.
4. **La table des pays est incomplète.** Les codes FIPS non traduits passent pour des codes ISO : `CH`, la Chine en
   FIPS, s'affiche « Switzerland ».
5. **GDELT Events est presque aveugle à la presse suisse et française** : 279 domaines, un seul en `.ch`, aucun en
   `.fr`. Il complète les flux, il ne les remplace pas.
6. **Un article produit plusieurs événements** : 910 événements de conflit localisés pour 287 URL. Il faut compter
   les articles, pas les événements.
7. **La base de Panovist ne purge rien** : articles, textes et vecteurs s'accumulent. À régler avant d'y ajouter GDELT.

## Ce qu'on reprend, ce qu'on laisse

| news-dashboard | Dans Panovist |
|---|---|
| Collecte GDELT et filtre conflit (quad 3/4, Goldstein ≤ -3) | Réécrits : HTTPS, colonnes fixes, table FIPS → ISO complète |
| Carte mondiale | Carte SVG produite par le serveur, contours Natural Earth embarqués |
| Filtres pays, type, intensité, recherche | Gardés, en paramètres d'URL |
| Distinction Goldstein (conflit) et tonalité | Gardée, dans l'aide de la page |
| Instantané des 15 dernières minutes | Remplacé par un historique : 24 h, 7 jours, 30 jours |
| SSE, CORS ouvert, Leaflet par CDN, tuiles CARTO | Abandonnés : inutiles à cette cadence, ou contraires à la CSP |

La carte SVG garde Panovist sans JavaScript et sans appel à un tiers. On y perd le zoom et le déplacement libres ;
un zoom par région, par lien, en couvre l'essentiel.

## Axes d'intégration

1. **Page « Monde »** : carte par pays, liste des articles les plus repris, filtres, derrière la connexion existante.
2. **Du briefing vers le monde** : le modèle donne aussi les pays d'un sujet ; un sujet géopolitique affiche l'activité
   récente de ces pays. Rien pour les sujets locaux ou économiques, où le lien ne serait que du bruit.
3. **Du monde vers le briefing** : un clic sur un pays montre les sujets du briefing qui en parlent.
4. **Boutons existants sur les articles GDELT** : Vérifier, Couverture et Approfondir. Vérifier demande d'abord
   d'enregistrer l'article, qui n'est pas dans FreshRSS.
5. **Pays qui s'agitent** : signaler un pays nettement au-dessus de sa médiane sur 30 jours, avec un plancher, en
   comptant les articles distincts. Possible seulement après 30 jours d'historique.

Écarté : une catégorie de briefing écrite à partir des URL GDELT (sources anglophones non choisies, extraction
incertaine). Pour une catégorie « Monde », mieux vaut ajouter des flux internationaux dans FreshRSS.

## Améliorations de Panovist lui-même

| Priorité | Amélioration | Pourquoi |
|---|---|---|
| Haute | Rétention réglable et compactage de la base | Voir constat 7 ; le disque du conteneur fait 8 Go |
| Haute | Brancher une surveillance sur `/health/briefings` | La sonde existe, rien ne l'interroge |
| Moyenne | Suivre les recherches approfondies en arrière-plan | Elles restent « en cours » tant que leur page n'est pas ouverte |
| Moyenne | Garder les versions de 6 h et de 18 h (fait) | Le passage du soir écrasait celui du matin |
| Moyenne | Recherche dans les anciens briefings (SQLite FTS5) | On ne peut que naviguer jour par jour |
| Moyenne | Suivi d'un sujet d'un jour à l'autre | Les vecteurs sont déjà en base |
| Basse | Découper `web.py` (1 134 lignes) en modules de routes | À faire avant d'y ajouter la page « Monde » |

## Étapes, livrables une par une

1. **Socle** (fait) : rétention, migrations numérotées (`PRAGMA user_version`), routes découpées. Seul changement visible : un
   briefing de plus de 90 jours ne peut plus être comparé à un autre modèle.
2. **Collecte GDELT** (codée) : `gdelt.py`, tables, tâche séparée du planificateur, désactivable (`PANOVIST_GDELT=false`), état
   dans une sonde. Critère : GDELT en panne ne change rien au briefing.
3. **Page « Monde »** (codée) : carte, liste, filtres. Les articles y sont regroupés par titre, lu dans leur adresse, et
   classés par nombre de sites : les compteurs de GDELT placent en tête des bulletins météo locaux. Dépôt news-dashboard archivé.
4. **Liens entre les deux** (codés) : pays des sujets, dans les deux sens. Jugés sur les 222 sujets du 24 au 30 décembre
   2026, avec le modèle en service : 13 reliés, tous à propos, aucun oubli net ; un seul change d'un passage à l'autre.
   Demander des codes ISO donnait `GE` (Géorgie) à un accord de l'OSCE : le modèle écrit donc des noms.
   Ajout demandé ensuite : titres de la page « Monde » traduits par le modèle, la source en dessous.
   Le même appel corrige le type, puis le pays : GDELT donne souvent plusieurs pays à un article, et le plus grave des
   événements désignait parfois un pays sans rapport.
5. **Pays qui s'agitent**, après 30 jours de collecte.

Les étapes 1 à 3 tiennent dans le conteneur actuel, avec le même script de déploiement et le même retour arrière.

## Règles techniques

- Ne garder que les événements de conflit, clé `GLOBALEVENTID`, 30 jours de détail, puis des totaux par pays et par jour.
- La collecte a sa propre tâche : le planificateur actuel attend la fin d'un passage avant de reprendre.
- Un échec de collecte est journalisé et visible ; l'âge des dernières données est affiché sur la page.
- Après un arrêt, rattraper les fichiers manqués par leur horodatage, avec une limite.
- Les exports viennent uniquement de `data.gdeltproject.org`, en HTTPS, avec une taille maximale après décompression.
- Les liens venant de GDELT ne sont pas fiables : `Fetcher` et `_safe_url` s'appliquent.
