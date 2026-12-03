# Optimus — flotte LiDAR : carte commune, objets mobiles, exploration, surveillance

Un site web local qui montre en direct ce que voient plusieurs robots équipés
d'un LiDAR, fusionne leurs cartes, repère ce qui bouge, et peut envoyer les
robots explorer d'eux-mêmes ce qui n'a pas encore été vu, puis faire des rondes
autour d'un poste pour signaler qui s'en approche.

- **Voir** : nuage de points cumulé par robot, classé en sol / statique /
  dynamique ; carte d'élévation ; objets mobiles suivis avec leur vitesse.
- **Fusionner** : les cartes des robots dans un repère commun, contrôlées en
  continu pour qu'un changement de repère ne les dédouble pas.
- **Explorer** : une carte de traversabilité partagée qui ne garde que ce qui
  reste, et pour chaque robot sa propre vue, faite de ses derniers scans, de ce qu'il
  peut franchir maintenant ; des zones à découvrir
  réparties entre les robots, des trajets et des commandes de vitesse ; pour un robot
  voiture (le Patrol), des trajets qui respectent son rayon de braquage, marche
  arrière comprise.
- **Diriger** : un clic sur un robot, un clic sur la carte, et il y va.
- **Parler** : « Optimus, fais avancer le scout d'un mètre », « lance Alpha en
  exploration » — un assistant (OpenAI) transforme la phrase, dite ou écrite, en
  ordres pour les robots, et répond à voix haute.
- **Surveiller** : des rondes dans un rayon donné autour d'un poste ; les
  personnes vues par les robots deviennent des contacts, identifiés comme alliés
  ou ennemis, avec une alerte quand un ennemi entre dans le cercle intérieur.
- **Explorer d'abord ce qui compte** : la scène dit quel terrain l'équipe connaît
  déjà et lequel reste à identifier, et où sont les points clés (une porte, un
  carrefour, un dépôt). Les robots ne perdent pas de temps dans ce qui est connu
  et vont d'abord où l'importance est la plus forte ; la carte montre cette
  importance.
- **Montrer** : trois démos locales lancées d'un bouton, sans aucun robot réel —
  un quartier simulé à explorer (Démo 1), un bivouac en forêt à surveiller
  (Démo 2), une zone alliée connue et une zone non identifiée à explorer par
  ordre d'importance (Démo 3).

## Démarrer

Machine prévue : Linux ARM64 (NVIDIA Jetson / Thor), Python 3.12, `g++`, NumPy.

```bash
python3 tools/install_dependencies.py    # une fois : SciPy et Zenoh dans vendor/
./run_local.sh robots.demo.json          # démo 1, le quartier, sans robot : http://localhost:8091
./run_local.sh robots.camp.json          # démo 2, le bivouac en forêt
./run_local.sh robots.front.json         # démo 3, zone alliée connue et zone non identifiée
./run_local.sh robots.demo.car.json      # démo 1 avec des robots voiture (Hybrid A*, marche arrière)
./run_local.sh robots.irl.json           # les robots physiques : http://localhost:8092
./run_local.sh robots.fusion.json        # carte commune du Patrol et du Scout : http://localhost:8093
./run_local.sh robots.duo.json           # les mêmes, commandés d'une seule page : http://localhost:8094
OPTIMUS_HOST=192.168.14.55 ./run_local.sh robots.duo.json   # idem, ouvert à l'Optimus du Patrol qui y prend la carte du Scout
./run_local.sh                           # les robots de robots.json : http://localhost:8090
PORT=8091 ./run_local.sh                 # idem sur un autre port
./start.sh                               # dans le conteneur ROS 2, pour les robots reçus par ROS
```

`run_local.sh` compile le module natif au besoin, puis lance `python3 -m
viewer.server`. Les boutons de la page passent d'une scène à l'autre sans
relancer : les robots en direct (ici **Isaac Sim**, le nom donné par `"label"`
dans `robots.json`), **IRL**, **Démo 1**, **Démo 2** et **Démo 3**.

**Démo 3** : à gauche la zone alliée, que l'équipe connaît (sa carte est là dès le
départ, en vert) ; à droite, au-delà de la ligne de front, la zone non identifiée.
Le terrain encore à identifier est coloré selon son importance, de l'ambre au
rouge : plus c'est rouge, plus tôt un robot y va. Quatre points clés y sont
cerclés — les deux portes du mur, le carrefour, le dépôt — et listés à droite avec
leur avancement ; ils passent au vert une fois identifiés. Détail :
[exploration/README.md](exploration/README.md), « Secteurs ».

**IRL** montre les robots physiques de `robots.irl.json`, reçus par Zenoh : le
LiDAR en direct et la carte. Ils ne bougent que sur ordre — **Explorer**, ou un
clic sur un robot puis sur la carte — et lentement (`"exploration"` : 0,3 m/s,
0,5 rad/s, 20 m autour du départ). Retirer `cmd_vel_topic` et `explore` d'un
robot le remet en lecture seule. Attention : les routeurs Zenoh du réseau sont
reliés entre eux, donc une commande publiée sur `scout/cmd_vel` atteint tout ce
qui écoute cette clé, simulateur comme robot physique.

## Organisation

Chaque dossier a son propre README, qui explique sa partie en détail.

| Dossier | Rôle | À lire |
|---|---|---|
| [viewer/](viewer/) | Le serveur HTTP, le traitement de chaque robot, la page web | [viewer/README.md](viewer/README.md) |
| [perception/](perception/) | Du scan à la carte : sol, dynamique, élévation, objets, cohérence, caméra | [perception/README.md](perception/README.md) |
| [sources/](sources/) | D'où viennent les scans : ROS 2, Zenoh, monde simulé de la démo | [sources/README.md](sources/README.md) |
| [assistant/](assistant/) | Optimus, l'assistant à qui l'on parle : OpenAI, outils, réglages | [assistant/README.md](assistant/README.md) |
| [exploration/](exploration/) | Carte commune et vue de chaque robot, répartition des zones, trajets, conduite, rondes | [exploration/README.md](exploration/README.md) |
| [surveillance/](surveillance/) | Garde d'un poste : contacts de la flotte, alliés et ennemis, alerte | [surveillance/README.md](surveillance/README.md) |
| [tools/](tools/) | Outils en ligne de commande : dépendances, enregistrement, évaluation, vidéo | [tools/README.md](tools/README.md) |
| [tests/](tests/) | Tests automatiques de chaque partie | [tests/README.md](tests/README.md) |
| [docs/](docs/) | Rapport de stage et documents historiques | [docs/README.md](docs/README.md) |

À la racine : `robots.json` (les robots en direct), `robots.irl.json` (les robots
physiques), `robots.fusion.json` (la carte commune du Patrol et du Scout), `robots.duo.json`
(les mêmes, commandés d'une seule page), `robots.demo.json` (démo 1, le quartier), `robots.demo.car.json` (la démo 1
avec des robots voiture), `robots.camp.json` (démo 2, le bivouac), `robots.front.json`
(démo 3, zone alliée et zone non identifiée), `robots.patrol.json`
(le Patrol), `robots.patrol.duo.json` (le Patrol, plus la carte du Scout reçue du PC qui le
conduit ; `"extends"` : la scène d'un autre fichier, les clés de celui-ci par-dessus), `bodies.json` (les gabarits des modèles de robots, ci-dessous), `run_local.sh`
et `start.sh` (lancement), `project.py` (chemins du projet et dépendances de `vendor/`).

## Comment ça marche

```
  source (Zenoh, ROS 2, démo)                                   sources/
        │  scan + pose du robot à l'instant du scan
        ▼
  RobotWorker, un par robot                                     viewer/stream_worker.py
        │  1. repère commun (alignment, corrections)
        │  2. sol                         terrain_ground        perception/
        │  3. contrôle de cohérence       consistency.Monitor
        │  4. carte : dynamique, élévation, obstacles   native.cpp
        │  5. objets mobiles              objects.Tracker
        ▼
  Explorer, un pour la flotte                                   exploration/explore.py
        │  carte de traversabilité commune → zones, puis rondes
        │  vue de chaque robot (ses derniers scans) → trajets → cmd_vel
        │
  Watch, si la scène a un poste à garder                        surveillance/watch.py
        │  objets suivis par tous les robots → contacts → allié / ennemi → alerte
        ▼
  serveur HTTP → page web                                       viewer/server.py, viewer/web/
```

Chaque robot a sa propre carte, construite sur sa propre odométrie ; ce n'est pas
un SLAM. Les cartes sont réunies par un recalage par robot (`alignment`), vérifié
en continu ([perception/README.md](perception/README.md), « Cohérence »).

## Configuration : `robots.json`

Réglages généraux :

| Clé | Rôle |
|---|---|
| `host` | `127.0.0.1` : site visible de cette machine seulement ; `0.0.0.0` : visible du réseau local, en lecture seule pour les autres machines |
| `port` | port du site (remplacé par la variable `PORT`) |
| `label`, `title` | nom et infobulle du bouton de cette scène dans la page (« Isaac Sim ») |
| `ground_workers` | processus de calcul du sol (3) |
| `exploration` | réglages de l'exploration, voir [exploration/README.md](exploration/README.md) |
| `surveillance` | présent : un poste est gardé ; voir [surveillance/README.md](surveillance/README.md) |
| `robots` | la liste des robots, ci-dessous |

Par robot, l'essentiel :

| Clé | Rôle |
|---|---|
| `id`, `name`, `color` | identifiant, nom affiché, couleur |
| `source` | `ros` (défaut), `zenoh`, `demo` ou `remote` (un robot dont la carte est construite par un autre Optimus) — voir [sources/README.md](sources/README.md) |
| `endpoint`, `key_prefix` | routeur Zenoh et espace de noms du robot |
| `topic`, `odom_topic`, `tf_topic`, `tf_static_topic` | topics du nuage, de l'odométrie, des transformations |
| `frame`, `base_frame` | repère de la carte et repère du robot |
| `aligned`, `alignment` | robot recalé dans le repère commun, et son recalage `[x m, y m, angle °]` |
| `beside` | où le robot se tient, au lancement, à côté d'un autre : `{"robot": id, "offset": [m devant lui, m à sa gauche, cap en ° par rapport au sien]}`, de milieu à milieu, au mètre ruban. Sa carte est posée une fois dans le repère de cet autre robot ; la comparaison des cartes reprend ensuite ce que le ruban a laissé (jusqu'à 3 m et 12°). Voir [sources/README.md](sources/README.md), « Carte commune » |
| `command` | pour un robot `remote` : `true` passe les ordres de la page (Explorer, Arrêter, un point de la carte) à l'Optimus qui le conduit ; sans cette clé, rien ne lui est jamais envoyé |
| `recheck` | `false` : la carte de ce robot ne prend pas part à la comparaison des cartes ici — pour un robot `remote` que son Optimus a déjà posé dans le repère commun |
| `blind_radius_m` | pour ce robot, le disque sous lui que son LiDAR ne voit pas et qui est tenu pour du sol (défaut : celui de `exploration`) |
| `explore`, `cmd_vel_topic` | robot ouvert à l'exploration, et topic de commande |
| `base_to_centre_m` | distance du repère du robot au milieu du robot, vers l'avant (0,325 : le `base_link` du Patrol est au sol sous l'essieu arrière ; la carte et l'exploration placent un robot par son milieu) |
| `min_range_m` | les retours plus proches du lidar que cette distance sont ignorés (0,7 pour le Patrol : en 80 tours mesurés en roulant, son lidar ne donne aucun retour à moins de 0,78 m et ne voit rien du robot lui-même ; la limite de 1,0 m d'avant, reprise de son odométrie, écartait 930 retours par tour entre 0,9 et 1,0 m, tous d'objets réels) |
| `blind_range_m` | distance sous laquelle le lidar ne donne aucun retour (0,8 pour le Patrol) : en marche arrière, le contrôle en direct d'un robot voiture regarde le long du trajet jusqu'à 0,4 m au-delà de ce que le lidar ne voit pas (`seen_from_m`). Sans ce réglage, le couloir habituel |
| `deskew`, `point_time_field`, `point_time_unit_s` | chaque point du tour de lidar placé avec la pose qu'avait le capteur à son instant, au lieu de la pose à la date du scan. Un tour dure 0,1 s : à 0,4 m/s en braquant, un mur à 5 m se décalait de 15 cm d'un bout du tour à l'autre, et un objet fixe passait pour mobile. L'heure de chaque point vient du champ `point_time_field` du nuage (`time`, en secondes : Velodyne ; un Ouster : `t`, en nanosecondes, `point_time_unit_s` 1e-9). Nuage daté à la fin du tour (Velodyne) ou à son début (Ouster : chaque scan attend alors la pose de la fin de son tour). Sans `deskew`, rien ne change. 2 ms par tour sur un PC |
| `sensor_height_m` | hauteur du lidar au-dessus du sol (0,74) : le sol sous le robot est connu, il n'est plus deviné dans le scan. Sans ce réglage il est deviné, ce qui suppose un lidar qui voit le sol tout près ; celui du Patrol ne le voit pas à moins de 2,8 m |
| `ground_max_rise_deg`, `ground_rise_margin_m` | robot sur un sol construit (hall, parking) : n'est « sol » que ce qui reste à moins de `ground_rise_margin_m` (0,06 m) du plan sous le robot, plus ce qu'une inclinaison de `ground_max_rise_deg` (0,5°) ajoute avec la distance. Sans ces réglages, un objet vu là où le lidar ne voit pas le sol (avant 2,8 m, entre deux nappes, au-delà de 14 m) est pris pour une butte, et la carte se couvre de fausses pentes. Le prix : une rampe plus raide que cette inclinaison devient un obstacle ; sur un site à rampes ou en terrain naturel, monter `ground_max_rise_deg` ou retirer les deux réglages |
| `ground_floor_band_m` | un point à moins de cette distance (0,15 m) du sol trouvé reste « sol » même au pied d'un objet : dans un hall, chaque nappe au sol finit contre un mur ou un meuble, et un quart du vrai sol était écarté |
| `drop_max_fall_deg`, `drop_margin_m` | robot sur un sol de niveau : repère **où le sol manque** (escalier qui descend, bord de quai, fosse), `perception/floor_watch.py`. Le sol est le plan sous le robot, autorisé à descendre de `drop_max_fall_deg` (3° pour le Patrol) ; un retour plus de `drop_margin_m` (0,20 m) sous ce plan a traversé le sol. Sans `drop_max_fall_deg` (dehors, où le terrain descend vraiment), rien n'est surveillé. Demande `sensor_height_m` |
| `lowest_ring_deg` | angle de l'anneau le plus bas du lidar (−15 pour un VLP-16) : le cercle intérieur de la vue *Heat map* (plus près, le lidar ne voit pas le sol) |
| `heat_time_s`, `heat_range_m` | vue *Heat map* (où retourner voir) : constante de temps du réchauffement d'une zone qui n'est plus regardée (120 s : 63 % de chaleur après ce temps), et distance jusqu'à laquelle un regard du lidar compte (10 m) |
| `body` | le gabarit du modèle de robot dans `bodies.json` (`hunter_2`, `scout_2`, `unitree_a2`) : le robot en reçoit toutes les clés, celles écrites dans son entrée passent devant |
| `robot_radius_m`, `body_radius_m`, `safety_m`, `width_m` | taille du robot pour la carte : cercle autour de lui, cercles d'un robot voiture, distance gardée aux obstacles au-delà, largeur (couloir des contrôles en direct). À défaut, ceux de `exploration` |
| `max_step_m`, `height_m`, `max_slope_deg` | ce que le robot franchit (il roule ou marche sur ce qui est plus bas), ce sous quoi il passe (ce qui pend plus haut), la pente qu'il monte. Voir « Gabarits » ci-dessous |
| `speed_mps` | vitesse de ce robot en exploration (à défaut, celle de `exploration`) |
| `steering`, `turn_radius_m`, `full_lock_radius_m`, `axle_to_centre_m`, `reverse_speed_mps`, `body_circles_m`, `steer_at_rest`, `wheelbase_m` | robot voiture : voir [exploration/README.md](exploration/README.md), § 4 |
| `camera` | active la caméra à la demande. Robot Zenoh : `true` (Scout et Husky dans Isaac Sim). Robot ROS : `{"image_topic", "info_topic", "lidar_calibration", "image_delay_s"}` (le Patrol, voir [sources/README.md](sources/README.md)) |
| `scan_age_max_s` | sur une machine qui ne suit plus, un scan qui a attendu plus longtemps que cela (0,5 s) cède sa place au suivant : le robot roule sur ce que son lidar voit maintenant. `null` : tous les scans sont traités, quel que soit leur retard |
| `voxel_m`, `map_points_max` | finesse de la carte conservée (5 cm) ; plafond des points envoyés à la page (aucun par défaut) |

Les réglages de détection (`ground_*`, `dynamic_ratio`, `track_*`, `check_*`…) sont
décrits dans [perception/README.md](perception/README.md).

### Gabarits : `bodies.json`

La carte est commune à la flotte, mais chaque robot la lit avec sa taille. Chaque colonne de
la carte garde, par tranche de hauteur au-dessus du sol (0,10 / 0,20 / 0,35 / 0,50 / 0,70 /
1,00 / 1,30 / 1,80 / 2,50 m), l'évidence qu'il s'y trouve quelque chose. Un robot n'est
gêné que par les tranches comprises entre `max_step_m` et `height_m` : le quadrupède passe
sous une table qui arrête le Patrol, le Patrol s'arrête devant un chemin de câbles que le
quadrupède enjambe. Une tranche à cheval sur la limite compte en entier (une marche de
0,15 m se lit à partir de 0,10 m). Chaque robot a sa propre carte de coût et sa propre vue
locale, et la page montre celle du robot choisi, avec deux classes de plus : « Passe
dessous » et « Franchissable ».

Un gabarit par modèle, à corriger d'après la fiche du constructeur ou une mesure :

| Gabarit | Ce qu'il contient |
|---|---|
| `hunter_2` | AgileX Hunter 2.0 (le Patrol) : manuel (0,98 × 0,745 m, garde au sol 0,105 m) et rayon de braquage mesuré. `height_m` est dans l'entrée du robot, avec son mât |
| `scout_2` | AgileX Scout 2.0 : fiche du constructeur, à vérifier sur votre modèle |
| `unitree_a2` | Unitree A2 : fiche du constructeur (0,82 × 0,44 × 0,57 m, marche de 30 cm, 45°), ramenée à des valeurs d'exploitation |

Un robot sans `max_step_m` ni `height_m` garde la bande unique d'avant (0,2 à 1,3 m) : les
scènes de simulation ne changent pas.

## Interface

- **Optimus** (en haut à gauche) : affiche ou masque la liste des robots. Chaque
  carte montre le scan en direct du robot et sa tâche ; un clic la suit.
- En bas, choisissez la scène **Isaac Sim**, **IRL**, **Démo 1**, **Démo 2** ou **Démo 3**.
- La rangée juste au-dessus regroupe **Explorer / Arrêter**, **Vocal** et les modes d’affichage de la carte.
- En haut, la légende suit l’affichage choisi. Les boutons à sa droite permettent de recentrer la carte, de l’exporter en PLY et de la réinitialiser.
- **Mini-carte** (en haut à droite) : tout le terrain vu de dessus ; un clic y
  centre la vue. **m² explorés** en bas à gauche.
- **Envoyer un robot à un point** : un clic sur un robot — sur la carte, ou sur sa
  fiche dans la liste — le choisit (anneau en pointillés, pastille au-dessus de la
  barre) ; un clic sur la carte l'y envoie, que la flotte explore ou non. Il
  contourne les obstacles, s'arrête sur le point (losange à sa couleur) et y reste.
  Un point dans un mur ou hors de la carte connue : il s'en approche au plus près.
  Un autre clic change de point ; **Annuler l'ordre**, dans la pastille, le rend à
  l'exploration ; **Explorer** y rend toute la flotte ; **Arrêter** arrête tout.
  Dans la pastille, **Explorer** et **Arrêter** valent pour le robot choisi seul : il
  explore pendant que les autres continuent ce qu'ils faisaient, ou il s'arrête où il
  est jusqu'au prochain ordre.
- **Poste gardé** (démo 2) : le poste et ses deux cercles sur la carte, chaque
  personne dans une boîte à sa couleur (rouge : ennemi, vert : allié, orange : en
  cours d'identification), la liste des contacts sous la mini-carte (distance et
  direction depuis le poste, robot qui le voit ; un clic y centre la vue) et une
  alerte en haut de page.
- Souris : glisser pour tourner, Maj + glisser ou clic droit pour déplacer,
  molette pour zoomer. Échap arrête les robots et lâche le robot choisi.

Détails dans [viewer/README.md](viewer/README.md).

## Commander des robots : ce qui est garanti

- Rien ne bouge sans `"explore": true` et `"cmd_vel_topic"` sur le robot, ni
  avant un clic sur **Explorer** ou un ordre donné à la main (un robot choisi,
  puis un point de la carte). Un robot que le programme ne conduit pas ne
  reçoit aucun message, pas même un zéro.
- Un robot `remote` (sa carte vient d'un autre Optimus, qui le conduit) ne reçoit rien
  non plus sans `"command": true`. Avec, les ordres de la page sont passés à cet
  Optimus, qui garde ses propres contrôles et doit compter cette machine parmi ses
  `OPTIMUS_OPERATORS` ([sources/README.md](sources/README.md), « Commander les robots
  d'une seule page »).
- Seule la machine qui fait tourner le site peut commander et changer de scène,
  qu'elle ouvre le site par `localhost` ou par sa propre adresse réseau ; les
  autres machines du réseau sont spectatrices.
- Le simulateur garde la dernière commande reçue : le programme envoie des zéros
  à chaque arrêt, et un processus séparé arrête les robots s'il meurt en pleine
  conduite ([exploration/README.md](exploration/README.md), « Sécurité »).

## Tests

```bash
python3 -m unittest discover -s tests -t .     # tout (environ une minute)
python3 -m unittest tests.test_explore         # une seule partie
```

## Le Patrol (AgileX Hunter 2.0, ROS 2)

Le robot voiture du hackathon Adopt AI, réglé dans `robots.patrol.json`. Il tourne dans le service Docker `optimus` du dépôt du Patrol (`ros2_ws/tools/optimus` en est une copie) ; ce qui suit renvoie à ce dépôt. Sans robot, `robots.demo.car.json` fait explorer le quartier de la démo 1 par trois robots voiture.

Optimus tourne dans le conteneur `optimus` de `ros2_ws/docker/robot/compose.yaml`, sur
le second Orin (192.168.13.22). Le calculateur du robot (192.168.13.21) garde les
capteurs, le châssis et l'odométrie, et son processeur n'est pas chargé davantage.

```
  Orin du robot (.21)                         second Orin (.22)
  lidar ── velodyne_packets ────────────────► bev_lidar ── bev/velodyne_points ─┐
  odometry (RKO-LIO) ── tf odom→base_link ──────────────────────────────────────┤
  chassis ◄── twist_mux ◄── nav_vel (priorité 10) ◄──────────────── optimus ◄──┘
                 ▲ manette (100), téléphone (90)                        │
                                                    site http://192.168.13.22:8090
```

Réglages dans `docker/robot/.env` du second Orin :

```
PATROL_SERVICES="bev_lidar optimus"
OPTIMUS_CLOUD=bev/velodyne_points       # le nuage reconstruit par bev_lidar
OPTIMUS_OPERATORS=192.168.14.55         # qui peut cliquer Explorer ; vide : personne
```

puis `scripts/orin_up.sh` sur cet Orin (ou `scripts/deploy_orin.sh` depuis le PC).
Le site : `http://192.168.13.22:8090` (port `OPTIMUS_PORT`).

**Vue sémantique.** Elle lit la caméra Axis avant (`axis_81`), que le second Orin
reçoit par le service `bev_cameras` ; deux lignes changent dans son `docker/robot/.env` :

```
PATROL_SERVICES="bev_lidar bev_cameras optimus"
OPTIMUS_CAMERAS=bev/cameras             # les images de bev_cameras ; défaut : cameras
```

Lus alors : `bev/cameras/axis_81/image_raw/compressed` (JPEG 1280 × 720) et
`bev/cameras/axis_81/camera_info` (focale, centre et distorsion, tirés de
`config/calibration/axis_81_1280x720.yaml`). La position de la caméra par rapport au
lidar n'est pas dans `tf` : elle vient de `config/calibration/axis_81_lidar.yaml`
(8 poses de mire, écart de 5 mm). Les topics ne sont écoutés que pendant qu'un
opérateur a l'onglet ouvert, et 15 s après. Sans `bev_cameras`, l'onglet reste sur
« En attente des images de la caméra… » et la carte continue comme avant.

Le réseau (SegFormer-B0, 4,4 Mo) et onnxruntime ne se téléchargent pas sur l'Orin, qui
n'a pas internet : `scripts/fetch_optimus_semantic.sh` les rapporte une fois sur le PC
(`docker/robot/wheels/`, `tools/optimus/downloads/`, hors de git), et `deploy_orin.sh`
refuse de partir sans eux.

**Avant de cliquer Explorer, ou d'envoyer le robot à un point de la carte** (un clic
sur le robot, puis un clic sur la carte : c'est un ordre de mouvement au même titre
qu'Explorer) — le robot roule seul :

- arrêt d'urgence matériel en main, zone dégagée, frein de parc desserré ;
- la manette et la page du téléphone gardent la priorité : gâchette tenue, la manette
  reprend la main aussitôt ; **Arrêter** ou Échap sur le site arrête l'exploration
  comme un ordre donné à la main ;
- vitesse : `speed_mps` dans `robots.patrol.json` (0,4 m/s), rayon exploré : `radius_m` (30 m
  autour du point de départ) ;
- sans `"odometry"` sur le calculateur du robot, il n'y a pas de pose : le site reste
  sur « En attente du LiDAR » et rien ne bouge.

Jamais en même temps que le service `navigation` : les deux publieraient `nav_vel`.

Ce qui a été vu sur le vrai robot :

- Le robot voiture a surtout roulé en simulation (démo, et un faux Patrol sur ROS). Sur
  le vrai robot (2 décembre 2026) : un premier clic sur « Explorer », 0,4 m parcourus,
  puis l'arrêt à cause des fausses pentes corrigées depuis (voir plus bas). L'ordre à
  la main (`goto`) n'a pas encore été essayé sur le vrai robot.
- La vue sémantique n'a pas encore tourné sur le Patrol : essayée sur un PC avec un
  faux robot (images de synthèse, vraies calibrations). Restent à voir sur le robot :
  le temps d'une inférence sur l'Orin (0,15 s sur le PC), le décalage entre la date
  des images et celle des scans (`image_delay_s`), et si les classes tombent bien sur
  les bons points. Le réseau a appris sur des photos de scènes d'intérieur et
  d'extérieur (ADE20K), pas sur les images de ce robot. Caméra avant seulement : la
  calibration de la caméra arrière avec le lidar ne repose que sur 2 poses de mire.
- Les résultats chiffrés de la perception viennent de scènes simulées à 32 nappes. Sur
  le vrai VLP-16 (2 décembre 2026, robot dans un hall) : la carte suit le lidar à 9,9 Hz,
  67 ms par scan sur le second Orin (sol 42 ms, carte 25 ms), un cœur sur huit.
- Corrigé le 2 décembre 2026 : le lidar, à 0,74 m, ne voit le sol qu'à partir de 2,8 m,
  puis une nappe sur deux mètres environ, et plus rien au-delà de 14 m. Ce que ses
  nappes touchaient ailleurs (un carton, des jambes, un mur lointain) était pris pour
  une butte : la moitié des points « sol » étaient faux (1 300 à 1 750 par scan), et la
  carte d'exploration se couvrait de fausses pentes (287 cellules « Pente » à moins de
  10 m du robot sur la vraie carte). Avec `ground_max_rise_deg`, `ground_rise_margin_m`
  et `ground_floor_band_m` (tableau des réglages) : 25 à 28 faux points par scan, 99 %
  du vrai sol reconnu, aucune cellule « Pente » sur le sol plat du hall. Le prix : une
  rampe de plus de 0,5° est un obstacle pour ce robot.
- Vu sur ces données réelles, non corrigé :
  - un sol brillant renvoie des points sous le sol (le reflet des murs) ; ils ne sont
    plus classés sol, mais restent dans la carte ;
  - le modèle du corps (trois cercles de 0,45 m, plus 0,25 m de sécurité) demandait une
    allée de 1,4 m : le robot (0,75 m de large) refusait des passages où il tiendrait, par
    exemple entre un autre robot garé et le garde-corps vitré du hall. Depuis le 3 déc. 2026,
    0,10 m de sécurité (gabarit `hunter_2`) : sur la carte réelle de ce jour-là, 43 % de
    terrain libre en plus (28 → 40 m²). Le couloir surveillé devant lui suit sa largeur
    (0,47 m de chaque côté au lieu de 0,55). Le même jour, plus tard : quatre cercles de
    0,40 m et 0,05 m de sécurité sur le Patrol (obstacles tenus à 0,45 m, couloir de 0,42 m
    de chaque côté), pour une allée de 1,0 m entre obstacles au lieu de 1,25 m ; les roues
    avant braquées à fond n'ont alors plus de marge (`exploration/README.md`) ;
  - les retours à moins de 1 m du lidar sont ignorés (`min_range_m`, le corps du robot) :
    rien n'est vu à moins de 0,25 m devant le pare-chocs, de 0,8 m derrière, de 0,6 m sur
    les côtés ; et un objet plus bas que 0,74 m − 0,27 × sa distance au lidar passe sous
    la nappe la plus basse (0,47 m à 1 m, 0,2 m à 2 m) ;
  - les personnes qui passent laissent une trace « dynamique » dans la carte, et comptent
    comme obstacles tant qu'elles sont là.
## Limites connues

- Pas de fermeture de boucle : une odométrie qui dérive lentement déforme la carte
  du robot entre deux passages en terrain connu.
- Le recalage entre robots est en plan, plus un décalage vertical ; des robots sur
  plusieurs niveaux demanderaient un recalage 3D complet.
- Les cartes sont en mémoire : elles repartent de zéro quand le serveur redémarre
  (l'export PLY conserve un nuage).
- Le rendu WebGL de la page n'a été vérifié qu'en compilant ses shaders sur le GPU
  et par le rendu logiciel de secours.
- Les résultats chiffrés viennent de scènes simulées ; ils restent à confirmer sur
  des enregistrements de vrais robots.
- Un LiDAR ne distingue pas un allié d'un ennemi. Dans la démo 2, les alliés
  portent une balise simulée ; sur de vrais robots il faudrait de vraies balises,
  ou une caméra et un classifieur.
