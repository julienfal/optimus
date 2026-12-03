# viewer — le site

Trois choses : le serveur HTTP, le traitement de chaque robot, la page web.

| Fichier | Rôle |
|---|---|
| `server.py` | Sert la page et l'API, choisit la scène (robots en direct ou démo) |
| `stream_worker.py` | `RobotWorker` : un par robot, du scan reçu à la carte publiée |
| `light.py` | Nuages compactés pour une machine du réseau |
| `shared_map.py` | La carte d'un robot donnée à un autre Optimus, et le robot « distant » qui la reçoit (carte commune de plusieurs robots) |
| `web/index.html`, `web/style.css` | La page et sa mise en forme |
| `web/app.js` | Caméra, dessin, robots, tâches, poste gardé et contacts, mini-carte, commandes |
| `web/cloud_renderer.js` | Rendu WebGL des nuages et du relief, couleurs partagées |

Lancement : `python3 -m viewer.server [fichier de configuration]`, depuis la racine
(c'est ce que font `run_local.sh` et `start.sh`, et le service `optimus` du Patrol).

## Le serveur (`server.py`)

**Scènes.** Le serveur montre une scène à la fois : `live` (les robots de
`robots.json`), `irl` (les robots physiques de `robots.irl.json`, conduits lentement et seulement sur ordre), `demo` (le quartier de `robots.demo.json`), `camp` (le bivouac
de `robots.camp.json`) ou `front` (zone alliée et zone non identifiée, `robots.front.json`). `POST /api/scene` passe de l'une à l'autre sans relancer : les robots que le programme conduisait sont
arrêtés, les threads de l'ancienne scène terminés et ses cartes libérées, puis la
nouvelle démarre.

**API.**

| Requête | Réponse |
|---|---|
| `GET /api/state` | État de chaque robot (pose, trajet, objets, compteurs), de l'exploration (tâches, zones), de la surveillance s'il y a un poste (`watch` : poste, cercles, contacts, alerte), scène et scènes proposées, spectateur ou non |
| `GET /api/cloud/<id>/scan` | Scan en direct : N × 4 float32 (x, y, z, classe) |
| `GET /api/cloud/<id>/map` | Carte cumulée, même format |
| `GET /api/cloud/<id>/elevation` | Carte d'élévation : N × 4 float32 (indice x, indice y, sol, sommet) |
| `GET /api/camera/<id>` | Image en direct de la caméra, réduite : octets rouge, vert, bleu (largeur dans `X-Width`). Machine du site seulement |
| `GET /api/cloud/<id>/rgb` | Carte aux couleurs de la caméra : N × 4 float32 (x, y, z, couleur). Machine du site seulement |
| `POST /api/semantic` | `{"robot": id, "since": instant du dernier masque reçu}` : une inférence au plus. Réponse : un en-tête JSON (masque en PNG, légende, classes présentes, état) long de `X-Metadata-Bytes` octets, puis le nuage classé — voir « Visualisation sémantique » |
| `GET /api/explore/map` | Carte de traversabilité : N × 4 float32 (indice x, indice y, hauteur, classe). La carte commune, et autour de chaque robot sa propre vue (`local_radius_m` dans `/api/state`, cercle pointillé sur la page) |
| `GET /api/explore/importance` | Scènes à secteurs : importance du terrain encore à identifier, un octet par carré (255 : la priorité la plus haute), rangée après rangée depuis le sud. Origine, taille du carré, forme et version dans `exploration.sectors` de `/api/state`, avec les zones, leur avancement et la ligne de front |
| `GET /api/shared/<id>` | La carte d'un robot pour un autre Optimus qui la fusionne avec d'autres ([sources/README.md](../sources/README.md), « Carte commune ») : un en-tête JSON (pose, trace, sol absent, `task` — ce que fait le robot, `busy` s'il peut bouger —, `placed` — faux tant qu'il n'est pas posé dans le repère commun : aucune colonne n'est alors envoyée —, `moved` — nombre de fois où sa carte entière a été déplacée ici : une copie faite avant ne vaut plus —, `latest`, `epoch` ; sa longueur dans `X-Metadata-Bytes`) puis les colonnes d'élévation en float32, champ après champ. `?since=<latest reçu>&epoch=<epoch reçu>` : seulement les colonnes regardées depuis |
| `GET /api/heatmap` | Où retourner voir : la chaleur de chaque case de 25 cm autour de chaque robot, dans le repère de sa carte (`viewer/heatmap.py`). Une case que son LiDAR vient de voir est froide, puis elle se réchauffe : 1 − exp(−âge / `time_s`) ; une case jamais vue est au plus chaud. Le JSON fournit la scène, la taille de case et, pour chaque robot, son époque, `field` (`x`, `y`, `z` du sol sous le capteur, `inner_m` : où son anneau le plus bas touche le sol, `outer_m` : la portée d'un regard) et `heat` (`null` avant le premier scan) : `time_s`, `range_m` et une image `width` × `height` dont la case (`i0`+a, `j0`+b) est l'octet b·`width`+a de `levels` (0 rien à montrer, 1 vue à l'instant … 255 pleine chaleur ou jamais vue) et de `heights` (hauteur, en pas de `z_step_m` au-dessus de `z0`), tous deux en base64 |
| `POST /api/explore` | `{"action": "start" \| "stop" \| "reset"}` ; `{"action": "goto", "robot": id, "x": m, "y": m}` envoie un robot à un point du repère commun ; `{"action": "release", "robot": id}` annule cet ordre ; `{"action": "explore" \| "park", "robot": id}` : ce robot seul explore, ou s'arrête où il est. Pour un robot `remote` à `"command": true`, l'ordre est passé à l'Optimus qui le conduit. Dans la réponse et dans `/api/state`, `driving` dit qu'au moins un robot peut bouger (un robot arrêté à la main ne compte pas) |
| `POST /api/scene` | `{"scene": "live" \| "irl" \| "demo" \| "camp" \| "front"}` |
| `GET /api/assistant` | Réglages de l'assistant ([assistant/](../assistant/README.md)) : modèles, voix, `configured`, `key_hint` — jamais la clé |
| `GET /api/assistant/models` | Modèles auxquels la clé donne accès : `{chat, stt, tts}` |
| `POST /api/assistant/settings` | `{key, chat_model, stt_model, tts_model, voice, speak}` ; la clé seulement depuis la machine du site |
| `POST /api/assistant/message` | `{text, history}` → `{reply, actions: [{tool, arguments, ok, result}]}` : la phrase devient des ordres |
| `POST /api/assistant/transcribe` | L'enregistrement en corps de requête (`Content-Type: audio/…`) → `{text}` |
| `POST /api/assistant/speech` | `{text}` → MP3 |

Classes des points : 0 indéterminé, 1 sol, 2 statique, 3 dynamique. Les en-têtes
`X-Version` et `X-Epoch` disent à la page si ce qu'elle a est encore à jour.

**Qui commande.** Avec `"host": "0.0.0.0"`, toute machine du réseau voit le site.
Commandent (Explorer, Arrêter, réinitialiser, changer de scène, et demander une
inférence de la vue sémantique, qui occupe le processeur du site) :

- la machine qui le fait tourner (requête venue par la boucle locale, ou de sa propre
  adresse vers elle-même) ;
- les adresses de la variable d'environnement `OPTIMUS_OPERATORS`, séparées par des
  espaces : le PC de l'opérateur, quand le site tourne sur un calculateur du robot sans
  écran. Vide (le défaut) : personne d'autre.

Pour les autres, les `POST` sont refusés (403) et les boutons de commande absents. Le
filtre porte sur l'adresse IP : c'est le réseau du robot qui est le périmètre, comme
pour la console et la page du téléphone.

**Données allégées.** Toute machine autre que celle du site, opérateur ou non, reçoit
des données réduites pour ne pas saturer le WiFi (`LIGHT_*` dans `stream_worker.py`) :
un point sur trois dans le scan, une carte de 150 000 points au plus renouvelée toutes
les 3 s, une carte d'exploration sur deux, l'état redemandé 0,1 s après chaque réponse
(environ quatre fois par seconde sur le WiFi du Patrol).

Le scan et la carte lui arrivent compactés (`light.py`) : x, y, z en pas de 2 cm autour
du milieu du nuage, sur 16 bits, puis gzip, que le navigateur défait seul ; la page
refait des nombres flottants (`unpackCloud` dans `web/app.js`). Les autres données
binaires passent par gzip aussi. Mesuré sur le Patrol le 2 décembre 2026 (WiFi de 3 à
7 Mbit/s, partagé avec la manette et les caméras) : la carte passe de 1,75 Mo à 0,49 Mo,
le scan de 136 ko à 33 ko. Avant, la carte mettait 5,4 s à arriver et n'était renouvelée
que toutes les 8 s. Un client qui n'accepte pas gzip reçoit l'ancien format.

### Visualisation sémantique

Le réseau SegFormer-B0 (150 classes d'ADE20K) classe l'image de la caméra du robot. Ses
classes sont regroupées selon la scène (`"semantic_classes"` à la racine du fichier de
scène) : `"outdoor"`, le défaut, en dix (sol, herbe, arbre, plante, roche et relief,
chemin et route, eau, construction, ciel, autre) ; `"indoor"` en treize (sol, mur,
plafond, porte, vitre, garde-corps, escalier, personne, mobilier, écran et panneau,
objet, véhicule, autre). C'est le même réseau : dehors, une personne tombe dans
« Autre », un escalier ou une balustrade dans « Construction ». Mesuré sur sept images
du Patrol dans un hall et 26 photos publiques (3 déc. 2026, PC, 2 threads) :

- hall : sol, murs et personnes sont trouvés ; des plaques de sol brillant passent en
  « Mur » et la balustrade vitrée aussi (ni vitre ni garde-corps). Face à SegFormer-B5
  (640 px, 3,5 s l'image, pris comme référence), B0 8 bits est d'accord sur 76 % des
  pixels (sol : 78 % de recouvrement). B1 et B2, 8 bits ou non, ne font pas mieux sur le
  sol avec l'image écrasée en 512 × 512 (60 à 69 %) pour 1,7 à 4 fois le temps ; seul B1
  en 640 × 360 égale B0 sur le sol et le dépasse sur les personnes (87 % contre 76 %) ;
- escaliers : ceux vus de face, montants, sont trouvés par tous (3 photos sur 3). Vus
  d'en haut, descendants, B0 en trouve 2 sur 8 et B5 4 sur 8 : la caméra ne suffit pas
  pour le vide d'un escalier qui descend, c'est le lidar qui le garde (une case sans sol
  vu n'est pas roulée). Photos de bâtiments prises à hauteur d'homme, pas la caméra du
  robot : à refaire devant un vrai escalier.

`perception/semantic.py` le fait tourner avec
onnxruntime sur 2 threads du processeur, et `perception/camera.py` reporte les classes
sur les points du lidar que la caméra voit. Sources :
[modèle](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512),
[poids ONNX](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512).

- **À la demande.** Seules les requêtes `POST /api/semantic` de l'onglet ouvert lancent
  une inférence, une image par requête. Changer d'onglet ou masquer la page arrête les
  demandes ; un calcul déjà lancé finit. Le réseau est chargé à la première demande
  (0,4 s de plus sur un PC). Les topics de la caméra ne sont écoutés qu'à ce moment-là, et
  lâchés 15 s après la dernière demande : onglet fermé, la caméra ne coûte rien.
- **Une inférence à la fois** dans tout le programme, quel que soit le nombre de pages
  ouvertes ou de caméras : une seconde demande pour la même caméra reçoit aussitôt
  « Prédiction en cours… », sans attendre. La page laisse 0,7 s entre deux demandes
  (2,5 s depuis une autre machine).
- **Du masque aux points.** Pour colorer un point il faut la calibration de la caméra
  (`camera_info`), sa position par rapport au lidar (transformations du robot, ou fichier
  `lidar_calibration`) et
  une image à moins de 120 ms du scan. La distorsion de l'objectif est appliquée ; un
  point hors du champ, ou trop au bord pour que le modèle de distorsion vaille, reste
  sans classe. Si plusieurs retours tombent sur un pixel, le plus proche reçoit la
  classe, et la carte garde l'observation la plus proche par voxel de 5 cm. Les scans
  sont appariés aux images pendant 8 s après une demande, pas au-delà. L'export PLY
  écrit la classe dans `classification`.
- **Depuis une autre machine** (l'opérateur, quand le site tourne sur l'Orin) : le
  masque arrive tel quel (un PNG de 128 × 128 à palette, quelques ko au plus), le
  nuage classé
  est réduit à 60 000 points au plus et compacté comme les autres (`packed` dans
  l'en-tête, 16 bits par coordonnée), et toute la réponse passe par gzip. Sur un PC
  avec un faux Patrol : 7 ko au lieu de 34 pour 2 000 points. L'image de la caméra et
  la carte RGB ne sont pas servies à une autre machine (404) : une image brute pèse
  0,7 Mo, trop pour le WiFi du robot.
- **Quand cela ne marche pas**, l'onglet dit pourquoi sous le nom du robot : aucune
  image reçue, `camera_info` sans calibration, onnxruntime, OpenCV ou le modèle
  absent, image d'une autre taille que la calibration, image trop loin du scan dans le
  temps, nuage dans un autre repère que celui de la calibration, aucun point dans le
  champ. Une calibration
  introuvable au démarrage laisse le robot sans caméra (message dans le journal du
  service) et la carte lidar continue.

## Le traitement d'un robot (`stream_worker.py`)

Chaque scan reçu est compté, et finit traité, en erreur, retenu, ou écarté parce
qu'il a trop attendu (étape 1).

1. **Réception** : la source appelle `receive(scan)` ; le scan attend dans une file.
   Tant que la machine suit, tous les scans sont traités. Quand elle ne suit plus,
   un scan qui a attendu plus de `scan_age_max_s` (0,5 s) cède sa place au suivant,
   s'il y en a un : il est compté écarté (`late_scans`). Le retard reste ainsi borné —
   sans cela la file grossissait sans fin sur une machine chargée (20 s de retard
   mesurées le 3 déc. 2026), et les robots s'arrêtaient, LiDAR jugé muet.
   `"scan_age_max_s": null` garde tous les scans, quel que soit leur retard (rejeu).
2. **Pose** : `transform()` demande à la source la pose du capteur à l'instant du
   scan, puis applique le recalage du robot (`alignment`) et les corrections de
   repère trouvées depuis. Sans pose au bout de 4 s, le scan est compté en erreur.
3. **Sol** : `calculate_ground()` tourne dans des processus séparés
   (`ground_workers`), plusieurs scans en parallèle.
4. **Dans l'ordre d'acquisition**, `finish()` :
   - fait contrôler le scan par `consistency.Monitor` avant toute insertion ;
   - met à jour la carte native (dynamique, élévation, obstacles) ;
   - met à jour le suivi des objets mobiles ;
   - si une caméra est écoutée (vue sémantique ouverte), projette les points du scan
     dans son image la plus proche en temps et garde cette paire pour l'inférence.
5. **Publication** : le scan classé est disponible aussitôt ; la carte complète et
   la carte d'élévation sont recopiées par un second thread, une fois par seconde
   tant que la carte est petite. Cette copie tient le verrou dont chaque scan a
   besoin (385 ms pour 4 millions de points) : elle n'occupe jamais plus d'un
   sixième du temps, donc s'espace quand la carte grossit — sans quoi les scans
   prennent du retard et les robots s'arrêtent, LiDAR jugé muet. `map_points_max`
   plafonne ce qui est envoyé à la page (un point sur *n*).

`reset_map()` efface la carte du robot ; `reanchor(move)` la déplace en bloc quand
la comparaison entre robots a montré qu'elle était mal placée ; `stop()` termine
le robot lors d'un changement de scène.

## La page (`web/`)

Pas de bibliothèque, pas d'étape de compilation : recharger la page suffit après
une modification.

- **Rendu.** `cloud_renderer.js` dessine en WebGL (points, relief ombré avec
  courbes de niveau, carte de traversabilité). Si WebGL manque, `app.js` retombe sur
  un rendu logiciel à tampon de profondeur, plus lent mais équivalent.
- **Couleurs.** Le rouge vif est réservé à ce qui bouge maintenant (boîte, vitesse,
  flèche, trajectoire) ; avec un poste gardé, aux ennemis. Les traces d'objets
  passés sont en rouge sombre.
- **Modes.** *Classes* (sol, statique, dynamique), *Élévation* (relief coloré par
  l'altitude), *Exploration* (libre, obstacle, pente, frontière ; l'inconnu reste
  noir), *RGB* (les points aux couleurs de la caméra, machine du site seulement),
  *Visualisation sémantique* (le masque de la caméra et les points à la couleur de
  leur classe ; onglet absent pour un spectateur), *Robots* (une couleur par robot).
- **Heat map.** Le bouton *Heat map* montre **où retourner voir**, vu de dessus : en
  bleu ce qui est sûr, en rouge ce qui ne l'est pas. Une case de 25 cm que le LiDAR d'un
  robot vient de voir est bleue ; laissée de côté, elle se réchauffe avec une constante
  de temps (`heat_time_s` du robot, 120 s par défaut : chaleur = 1 − exp(−âge / temps),
  soit 63 % après ce temps, 95 % après trois fois ce temps) et passe par le violet
  jusqu'au rouge ; ce qui n'a jamais été vu est rouge d'emblée. Les zones rouges sont
  donc les zones inconnues et celles qu'aucun robot n'a inspectées depuis longtemps.
  - *Vu* veut dire, à moins de `heat_range_m` du LiDAR (10 m par défaut : plus loin ses
    anneaux sont trop espacés pour parler d'inspection, même quand un mur répond) : les
    cases qui ont renvoyé un retour (le sol, et ce qui est posé dessus jusqu'à 2,5 m) et
    celles que ses rayons ont survolées, entre lui et le retour le plus lointain de
    chaque direction. Derrière ce qui arrête les rayons (un mur, un pilier, une
    personne), rien n'est vu : cela continue de se réchauffer.
  - *Jamais vu* couvre le liseré d'un mètre autour de ce qui a été vu (derrière les
    murs, au-delà des portes, au-delà de la portée) et les poches entourées de cases
    vues, quelle que soit leur taille.
  - Là où plusieurs robots visibles ont regardé, la plus froide des chaleurs compte : un
    endroit qu'un robot vient de voir n'a pas besoin d'un regard.
  - Les âges sont comptés sur l'horloge monotone du programme : une mise à l'heure de
    l'ordinateur ne réchauffe ni ne refroidit rien. Un scan sur cinq est pris. La carte
    de chaleur repart de zéro quand la carte du robot est réinitialisée ou recalée.
  - Les deux cercles en pointillé autour de chaque LiDAR : la portée d'un regard, et à
    l'intérieur l'endroit où son anneau le plus bas touche le sol (`sensor_height_m` et
    `lowest_ring_deg` ; 2,76 m pour le Patrol) : plus près, il voit ce qui est posé sur
    le sol, pas le sol.
  Un robot reçu d'un autre Optimus (`"source": "remote"`) n'a pas de carte de chaleur
  ici : elle se lit sur la page de son propre Optimus. Jusqu'au 3 déc. 2026 cette vue
  comptait les retours du LiDAR depuis le début de la carte (les couloirs clairs
  étaient ceux où le robot était passé, l'inverse de là où aller) ; avant, elle
  s'appelait *Passages*.
- **Caméra de la vue.** Elle suit la carte qui grandit tant qu'on ne l'a pas
  déplacée ; le bouton Recentrer (touche F) relance ce suivi.
- **Tâches.** Le trajet de chaque robot est en pointillés animés à sa couleur, son
  objectif étiqueté ; les zones restantes sont en petits points.
- **Ordres à la main.** Un clic sur un robot que la page peut conduire (sur la
  carte, ou sur sa fiche) le choisit ; le clic suivant sur la carte est son ordre
  (`goto`), et les boutons **Explorer** et **Arrêter** de la pastille valent pour lui
  seul (`explore`, `park`). Un clic se distingue d'un glisser à ce que le pointeur n'a pas bougé de
  plus de 4 pixels. Le point visé est celui du terrain sous le curseur : la vue
  n'ayant pas de perspective, un pixel est une droite à travers la scène, parcourue
  de haut en bas jusqu'à passer sous le sol de la carte d'exploration (`pick`).
  Le point demandé reste marqué d'un losange ; le bouton Explorer affiche
  « Arrêter » tant qu'un robot est en route, même si la flotte n'explore pas.
- **Poste gardé.** Quand l'état contient `watch`, la page dessine le poste, son
  périmètre et son cercle d'alerte posés sur le terrain, et remplace les objets
  suivis robot par robot par les *contacts* de la flotte : chaque personne une
  seule fois, dans sa couleur (rouge ennemi, vert allié, orange en cours
  d'identification), avec une marque estompée là où un contact a été perdu de
  vue. La liste sous la mini-carte et l'alerte en haut de page en découlent.
- **Réinitialiser** demande un second clic dans les trois secondes.

### Visualisation sémantique

Dans le Python qui exécute le serveur, installer les dépendances et les poids une fois depuis la racine du dépôt.

```sh
python -m pip install 'onnxruntime>=1.20,<2' 'Pillow>=10'
python tools/install_semantic_model.py
```

Ouvrir **Visualisation sémantique** sur la machine du visualiseur. Chaque caméra RGB affiche son masque indexé. Les couleurs de la légende correspondent aux mêmes classes dans le nuage et l’export PLY conserve leur identifiant dans `classification`. Les démos LiDAR intégrées ne fournissent pas d’images RGB.

Le serveur charge SegFormer-B0 à la première prédiction. Seules les requêtes `POST /api/semantic` de la vue active lancent une inférence. Changer de vue ou masquer la page arrête les nouvelles demandes. Un calcul déjà lancé peut finir. Les images restent sur la machine. [Modèle SegFormer-B0 ADE20K](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) · [Poids ONNX](https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512)

La caméra peut afficher son masque avant l’arrivée du LiDAR. Pour colorer un point, il faut une calibration, une transformation vers le repère optique et une image à moins de 120 ms du scan. Les points hors champ gardent la couleur de fond du nuage. Si plusieurs retours tombent sur un pixel, le plus proche reçoit la classe. La carte conserve l’observation la plus proche par voxel de 5 cm.
