# sources — d'où viennent les scans

Une source reçoit les scans d'un robot et connaît ses repères. Le reste du
programme ne sait pas d'où ils viennent.

| Fichier | Rôle |
|---|---|
| `base.py` | Ce que toute source remet au reste : `Scan`, `TransformUnavailable` |
| `zenoh_source.py` | Robot distant, publié par un `zenoh-bridge-ros2dds` |
| `ros_source.py` | Robot reçu par ROS 2 local (CycloneDDS), dans un conteneur : `start.sh`, ou le service `optimus` du Patrol |
| `demo_source.py` | Robot simulé de la démo, et le monde qu'il partage avec les autres |
| `../viewer/shared_map.py` | Robot dont la carte est construite par un autre Optimus (`remote`) |
| `synthetic_lidar.py` | Le simulateur de LiDAR : scènes, lancer de rayons, étiquettes exactes |

## Le contrat d'une source

- Elle appelle `worker.receive(Scan(...))` à chaque scan. Les points restent dans
  le repère du capteur.
- Elle répond à `lookup(repère cible, repère source, instant)` par la rotation et la
  translation entre deux repères à cet instant, ou lève `TransformUnavailable` si
  la pose n'est pas encore connue.
- Si elle peut conduire son robot : `can_command`, `command(vitesse avant, lacet)`
  et `latest_pose()`. Sans cela, le robot est en lecture seule.

`"source"` dans la configuration du robot choisit laquelle : `ros` (défaut),
`zenoh` ou `demo`. Un robot `remote` n'a pas de source : sa carte arrive toute faite
d'un autre Optimus (« Carte commune », plus bas). Une source injoignable laisse son robot dans la liste, avec la
raison ; les autres continuent.

## Zenoh (`zenoh_source.py`)

Le pont transmet les messages ROS 2 tels quels (CDR) : les quelques types utiles
(PointCloud2, TFMessage, Odometry, Twist, Image, CameraInfo) sont décodés
directement, sans ROS ni Docker.

```json
{ "id": "sim-husky", "source": "zenoh", "endpoint": "tcp/192.168.1.104:7447",
  "key_prefix": "husky", "topic": "point_cloud", "odom_topic": "odom",
  "tf_topic": "tf", "tf_static_topic": "/tf_static",
  "frame": "world", "base_frame": "husky/base_link",
  "cmd_vel_topic": "cmd_vel", "explore": true }
```

- `key_prefix` est l'espace de noms du robot : `husky` → `husky/point_cloud`. Un
  topic écrit avec `/` en tête (`/tf_static`) est commun à la flotte.
- Chaque robot a son propre arbre de transformations ; la pose à l'instant du scan
  y est interpolée. `tf_static` est demandé avec son historique, sinon un abonné
  tardif ne le reçoit jamais.
- Si l'horloge du robot recule de plus d'une seconde, le simulateur a redémarré :
  la carte du robot est remise à zéro.
- `cmd_vel_topic` rend le robot commandable (`geometry_msgs/Twist`).
- `"camera": true` cherche une caméra sous `camera_topic` (`rgb`) et
  `camera_info_topic` (`camera_info`). Option éteinte par défaut : voir
  [perception/README.md](../perception/README.md), « Caméra ».

**La simulation Isaac** (état de décembre 2026) : deux robots, `scout/…` et
`husky/…`, un repère commun `world` dans le `tf_static` global, des nuages à
environ 5 Hz. Elle tourne à 0,2 × le temps réel et **garde la dernière commande de
vitesse reçue**. Sa configuration change parfois (adresse, noms de repères, topics
routés) : en cas de robot muet, lister les topics du pont avant de chercher
ailleurs — jamais avec un abonnement à `**`, qui tire aussi les images.

**Robots physiques** (`robots.irl.json`). Le Scout publie sous `scout/…` : le nuage
de l'Ouster (`scout/ouster/points`, repère `os_lidar`), deux odométries du même
lien `odom → base_link` — celle des roues (`scout/tf`, `scout/odom`) et celle du
LiDAR-inertiel rko_lio (`tf` global, `scout/rko_lio/odom`) — et un `tf_static`
global. La configuration ne lit que la seconde (`"tf_topic": "/tf"`,
`"odom_topic": "rko_lio/odom"`) : mélanger les deux ferait trembler la carte.
`"min_range_m": 0.7` (valable pour toute source) écarte les retours à moins de
70 cm du capteur : l'Ouster voit le châssis et le mât du robot (près de 3 000
points par scan, tous à moins de 0,6 m), qui encerclaient le robot d'obstacles
sur la carte d'exploration. `reset_topic` (`rko_lio/reset_count`) efface la carte quand l'odométrie repart de
zéro, comme en ROS. `endpoint` peut être une liste de routeurs à essayer : ceux du réseau sont reliés
entre eux, et leurs adresses changent. Les commandes partent sur `scout/cmd_vel` (le robot écoute aussi
`scout/cmd_vel_stamped`) ; sans `cmd_vel_topic`, rien n'est publié vers le robot.

## Carte commune de plusieurs robots (`"source": "remote"`, `viewer/shared_map.py`)

Chaque robot compte ses distances depuis l'endroit où son odométrie a démarré : deux
robots ont deux repères, et rien ne dit où l'un est dans le repère de l'autre. Une carte
commune demande donc trois choses.

1. **Réunir les données.** Le nuage d'un robot ne quitte pas toujours son ordinateur
   (34 Mbit/s pour le VLP-16 du Patrol, plus que son WiFi). L'Optimus du robot donne alors
   sa carte : `GET /api/shared/<id>` rend ses colonnes d'élévation (celles que lit
   l'explorateur), sa pose, sa trace, le sol absent ; avec `since`, seulement les colonnes
   regardées depuis. Un second Optimus, sur une machine qui joint tous les robots, le
   montre comme un des siens :

   ```json
   { "id": "patrol", "source": "remote", "url": "http://192.168.13.22:8090",
     "remote_id": "patrol", "body": "hunter_2", "aligned": true, "elevation_cell_m": 0.125 }
   ```

   Il ne fait que des `GET` : rien n'est jamais envoyé au robot (sauf avec
   `"command": true`, plus bas). `poll_s` (2 s) et
   `map_poll_s` (10 s, 0 pour ne jamais demander le nuage de la carte, qui ne sert qu'à
   la page) règlent le débit. Tous les robots d'une scène ont la même `elevation_cell_m`.
2. **Dire où un robot est par rapport à l'autre, une fois.** On pose les robots côte à
   côte sur le même sol, on mesure au mètre ruban, et on l'écrit dans la scène du robot
   à placer : `"beside": {"robot": "patrol", "offset": [0.0, 1.5, 0.0]}` — son milieu est
   0 m devant le milieu du Patrol, 1,5 m à sa gauche, même cap. Au lancement, dès que les
   deux poses et le sol sous les deux sont connus, sa carte est posée dans le repère de
   l'autre (hauteur comprise : même sol sous les deux). Les robots doivent être en place
   **au lancement de cet Optimus** ; leur odométrie peut avoir démarré n'importe où.

   **Sans mètre ruban** : `"beside": {"robot": "patrol"}`, sans `"offset"`. La place est
   alors cherchée sur les deux cartes elles-mêmes (`perception/consistency.py`, `locate`) :
   le robot est d'abord supposé posé sur l'autre, puis tous les caps (de 2° en 2°) et tous
   les décalages jusqu'à 15 m sont essayés, et le meilleur est affiné comme à l'étape 3.
   Une place n'est retenue que si elle est nette : la moitié au moins des cases d'obstacle
   du robot tombent sur celles de l'autre carte, et 10 points de mieux que partout ailleurs
   (à plus de 1,5 m, ou tourné de plus de 10°). Sinon rien n'est posé, le robot reste « Pas
   encore placé » et ne roule pas ; la recherche reprend toutes les 5 s, à mesure que les
   cartes grandissent (une demi-seconde par essai), et dit ce qu'elle trouve (« rien de net
   (meilleur essai 60 % en commun, un autre endroit à 55 %) »). Une fois la place trouvée,
   la ligne affichée donne l'`"offset"` équivalent, à recopier si on veut le figer. Poser
   les robots près l'un de l'autre aide : ils voient alors les mêmes choses. Une halle qui
   se répète (des poteaux tous les 1,5 m) ou qui se ressemble une fois retournée ne donne
   pas de place nette par les cartes seules (le 4 déc. 2026, le long de la balustrade : 95 %
   et 95 %). Les places aussi bonnes l'une que l'autre (à moins de 10 points de la meilleure,
   regardées tous les 0,75 m) sont alors départagées par la vue : est gardée la seule où
   chaque robot voit l'autre, c'est-à-dire où chacune des deux cartes tient à l'instant
   (trouvé depuis moins de 5 s) trois cases au moins de quelque chose debout à moins de
   0,6 m de la place de l'autre robot, que la carte de l'autre n'a pas (son propre corps
   n'est sur aucune carte à lui ; le mur d'à côté est sur les deux). Aucune telle place, ou
   plusieurs : rien n'est posé, comme avant. La ligne affichée dit alors « départagée :
   chaque robot voit l'autre à cet endroit », et l'affinage reste à 0,3 m (à 1 m il glissait
   jusqu'au poteau suivant). Limite : si les robots ne se voient pas et que deux personnes se
   tiennent juste aux endroits qu'il faut près de chacun, une mauvaise place passerait ; elle
   serait de celles que les cartes ne distinguent pas, et la ligne affichée permet de la
   contrôler sur la page. Sinon donner `"offset"`. Tant qu'un robot n'est pas placé, sa carte
   n'entre pas dans la carte commune. Essayé en simulation (deux robots à 12 m : placé à
   0,1 m du vrai après 30 s) et, hors ligne, sur les deux cartes réelles du 3 déc. 2026
   (robots à 6 m, face à face) : la bonne place arrive en tête (58 %), mais une autre,
   1,5 m plus loin dans l'allée, fait 54 % — pas assez net, elle aurait été refusée. Pas
   encore essayé en direct sur les robots réels.
3. **Laisser les cartes s'ajuster.** Toutes les `recheck_s` (20 s), les cartes sont
   comparées deux à deux ; un écart vu deux fois de suite déplace la carte du robot local
   sur celle de référence. La comparaison rattrape 3 m et 12° autour du robot, au
   centimètre et à la fraction de degré, s'il y a assez d'obstacles communs (120 cases, la
   moitié qui concordent). La carte d'un robot `remote` n'est jamais déplacée ici : elle
   est la référence, et le repère commun est celui de ce robot.
4. **Mettre les sols l'un sur l'autre.** Le repère d'odométrie d'un robot n'est pas
   forcément de niveau : mesuré le 3 déc. 2026, le sol du Scout était penché de 2,6° dans
   le repère du Patrol, soit 0,3 à 0,45 m d'écart à dix mètres, et la carte commune se
   couvrait de pentes. La même comparaison ajuste donc un plan sur l'écart entre les deux
   sols, là où les deux robots ont vu du sol nu (200 cases au moins, étalées sur plus d'un
   mètre dans chaque direction ; les cases loin du plan sont écartées), et redresse la
   carte du robot local dès qu'une case sur dix est à plus de 5 cm — qu'il y ait ou non
   des obstacles communs. Sur une bande trop étroite pour dire une pente, seule la hauteur
   est reprise (au-delà de 10 cm). La comparaison a lieu juste après le placement
   `beside`, et un écart vu une fois est revu 3 s plus tard au lieu de 20.

Les colonnes fusionnées gardent, case par case, l'avis du robot qui a regardé en dernier.
L'instant de chaque regard est compté depuis le lancement du programme (une date en
secondes n'a que 128 s de résolution dans un float32) ; celui d'un robot `remote` est
replacé sur l'horloge d'ici par son âge, sans que les deux ordinateurs aient la même date.

`robots.fusion.json` : le Patrol par la carte de son Orin, le Scout par Zenoh (son nuage
brut), en lecture seule — ni `cmd_vel_topic` ni `explore`.

Mesuré en simulation (deux Optimus sur un PC, 3 déc. 2026) : un robot posé avec 0,3 m et
4° d'erreur de ruban est recalé à 8 cm et 0,2° en 15 s, cartes concordantes à 86 % ;
5 800 colonnes en vue font 34 Ko compressés toutes les 2 s.

Sur le Patrol réel à l'arrêt, par son WiFi (3 déc. 2026) : 53 Ko pour la carte entière
(6 256 colonnes), puis 37 Ko toutes les 2 s (4 400 colonnes en vue, 0,15 Mbit/s), 0,3 à
0,5 s par requête. Les deux robots réels reçus ensemble sur un PC : 10 400 colonnes du
Patrol, 6 500 du Scout à 2 nuages par seconde, une carte commune de 10 600 cases en 50 ms.
Ils n'étaient pas côte à côte : le placement `beside` sur les vrais robots reste à essayer.

### Commander les robots d'une seule page (`robots.duo.json`)

La même scène, où la page conduit les deux robots : un robot choisi, puis **Explorer**,
**Arrêter** ou un clic sur la carte ; le bouton principal et Échap valent pour tous.

- **Le robot `remote`** reste conduit par son propre Optimus : la boucle de conduite et
  les contrôles sur le scan en direct ne quittent pas l'ordinateur de son LiDAR. Avec
  `"command": true`, les ordres donnés ici lui sont passés par son `POST /api/explore`
  (`explore`, `park`, `goto`, `release`), et ce qu'il en fait (état, trajet, objectif)
  revient avec sa carte (`task` dans l'en-tête de `/api/shared/<id>`). **Effacer la carte**
  lui est passé aussi (`reset`) : sa carte et son trajet vivent chez lui, et sans cela ils
  reviendraient tels quels deux secondes après. Son `reset` efface toutes les cartes qu'il
  tient. Une carte effacée ne met jamais un robot en mouvement : un robot qui explorait
  continue (il attend les premiers scans), un robot arrêté à la main ou envoyé à un point
  reste arrêté où il est. Un robot distant qui ne bougeait pas reçoit en plus un `park`
  juste après le `reset` (un Optimus d'avant le 4 décembre 2026 levait l'arrêt en effaçant
  sa carte, et le robot repartait si son exploration était restée active). Son Optimus doit
  compter la machine d'ici parmi ses `OPTIMUS_OPERATORS`. Le point d'un `goto` est passé
  tel quel : le repère commun est celui de ce robot (pas d'`alignment` sur lui).
- **L'autre robot** (`cmd_vel_topic`, `explore`) est conduit d'ici, sur la carte commune.
  Tant qu'il n'est pas placé par `beside`, il ne roule pas (« Pas encore placé à côté de
  l'autre robot ») ; si son odométrie repart de zéro, il s'arrête (« Odométrie relancée,
  repère perdu ») : le reposer à côté de l'autre et relancer cet Optimus.
- **Retour au départ** (bouton du bas pour tous les robots, ou dans la barre du robot
  choisi ; `{"action": "home"}`, avec ou sans `"robot"`) : chaque robot repart vers
  l'endroit où il se tenait à son premier ordre de mouvement donné d'ici (à défaut, le
  début de sa trace), marqué d'une petite maison sur la carte, et y reste. Pour le robot
  `remote`, c'est un `goto` vers ce point, passé à son Optimus. En fin d'exploration, les
  robots revoient ainsi du même endroit ce qu'ils ont vu au début : c'est là que les
  cartes de l'aller et du retour se comparent. Avec `"patrol": true` un robot ne s'arrête
  jamais seul : c'est ce bouton, ou « Arrêter », qui met fin à sa ronde.
- **Ce que ce montage ne fait pas.** Seul, il laisse le robot `remote` explorer sur sa
  propre carte : son Optimus ne connaît pas celle de l'autre robot (la section suivante
  la lui donne). Un ordre passé tient si cette machine s'éteint ou perd
  le réseau : le robot `remote` continue sous son Optimus (l'arrêter depuis sa page, ou
  par son arrêt d'urgence) ; à une fermeture propre, les robots mis en mouvement d'ici
  reçoivent `park`. Pour le robot conduit d'ici, un réseau perdu n'est couvert que par
  son propre chien de garde sur `cmd_vel`.

Essayé en simulation seulement (deux Optimus sur un PC, 3 déc. 2026) : un point, un arrêt,
l'exploration d'un seul robot, celle des deux et l'arrêt général arrivent au bon robot,
et aucun ne bouge après un arrêt. Pas encore essayé sur les robots réels.

### Chaque robot connaît la carte commune (`robots.patrol.duo.json`)

L'Optimus qui conduit un robot ne planifie que sur ce qu'il fusionne. Pour que le robot
`remote` (le Patrol, conduit par son Orin) roule lui aussi sur la carte commune, son
Optimus prend en retour la carte de l'autre robot, par le même `GET /api/shared/<id>` :

```json
{ "extends": "robots.patrol.json",
  "robots": [{ "id": "scout", "source": "remote", "url": "http://192.168.14.55:8094",
               "body": "scout_2", "aligned": true, "recheck": false, "blind_radius_m": 1.2,
               "elevation_cell_m": 0.125, "map_poll_s": 0 }] }
```

- **Un seul des deux place les cartes.** La carte du Scout arrive déjà posée dans le
  repère du Patrol par le PC (`beside`, puis la comparaison des cartes là-bas).
  `"recheck": false` l'écarte de la comparaison ici : sans cela chaque Optimus recalerait
  sa carte sur celle de l'autre. Tant que le PC ne l'a pas placée (`placed` faux dans
  l'en-tête), rien n'en est utilisé (« Pas encore placé dans le repère commun par son
  Optimus ») ; à chaque recalage là-bas (`moved`), la copie est jetée et redemandée entière.
- **Le PC doit être joignable par l'Orin** : `OPTIMUS_HOST=<adresse du PC sur le réseau du
  robot> ./run_local.sh robots.duo.json`. La page est alors à cette adresse
  (http://192.168.14.55:8094), toujours commandée par cette seule machine.
- **Les mêmes `id` dans les deux scènes** (`patrol`, `scout`).
- **Partage des zones.** Chaque Optimus dit, avec sa carte, où va son robot ; l'autre lui
  laisse cette zone (un objectif à moins de 1,5 m d'elle) et écarte ses propres objectifs
  de `separation_m`, comme entre deux robots conduits ici. Pour que les deux ne cèdent pas
  en même temps, la zone reste au robot dont l'`id` vient en premier : le Patrol garde la
  sienne, le Scout va ailleurs.
- **Les autres robots gênent là où ils se tiennent**, ceux qu'un autre Optimus conduit
  aussi : leur carrosserie est retirée de la carte, et sans cela un trajet pouvait les
  traverser. Leur pose a jusqu'à 2 ou 3 s de retard : le contrôle sur le scan en direct
  reste ce qui arrête un robot devant l'autre.
- **Une carte reçue qui ne tient pas debout est écartée.** L'Optimus du robot ne recale
  pas la carte reçue (`"recheck": false`), mais il compare son sol au sien à chaque
  période : si une case de sol sur dix est à plus de 10 cm, cette carte sort de la carte
  commune (« carte écartée : son sol est à 34 cm de celui de Patrol (penché de 2.6°) »)
  jusqu'à ce que les sols concordent de nouveau. Le robot lui-même reste un obstacle là
  où il se tient. Sans cela, la carte penchée d'un robot remplissait de pentes celle de
  l'autre, qui ne trouvait plus de passage.
- **Si le PC s'arrête**, l'Optimus du robot garde la dernière copie de la carte reçue (elle
  vieillit) et la dernière position de l'autre robot, et travaille comme seul. `map_poll_s`
  à 0 : le nuage de la carte du Scout, qui ne sert qu'à la page, n'est pas demandé.
- `"extends"` : la scène d'un autre fichier, avec les clés de celui-ci par-dessus
  (`exploration` clé par clé, `robots` ajoutés ; un robot de même `id` est complété).
  Sur le Patrol, `OPTIMUS_SCENE=robots.patrol.duo.json` dans le `.env` du service Docker.

En simulation (deux Optimus sur un PC qui prennent chacun la carte de l'autre, 3 déc.
2026) : les deux annoncent la même surface explorée (745 et 745 m² au départ, 1 405 et
1 435 après 30 s d'exploration), et sur dix relevés les objectifs des deux robots sont
à 3,3 – 37 m l'un de l'autre, jamais dans la même zone.

Premier essai sur les deux robots réels (3 déc. 2026, lecture seule de ma part) : les deux
Optimus ont bien la même carte (16 923 et 16 933 cases), mais aucun robot ne bouge
(« Plus rien à explorer ici »). Trois causes, mesurées sur les cartes de ce moment :
- les robots étaient garés au milieu de personnes et d'objets : sur un scan du Patrol,
  quelque chose à moins de 1,5 m du LiDAR dans 10 directions sur 18, tout son flanc gauche
  à 0,7 m ; le Scout n'atteignait que 8 m² de sa carte, le Patrol rien. Le message était
  trompeur : « Plus rien à explorer ici » au lieu de « Aucun passage — attend que la voie
  se dégage », qui n'était donné que si une zone restait atteignable par un autre robot ;
- le sol du Scout penché de 2,6° (point 4 ci-dessus) : sur les 1 314 cases de sol nu
  communes, une sur dix à plus de 0,34 m. La comparaison, rejouée hors ligne sur ces deux
  cartes, trouve la pente et laisse 1 cm d'écart médian ; la carte commune reconstruite
  passe de 774 à 581 cases en pente vue du PC, de 596 à 466 vue de l'Orin ;
- un ordre « explore » non transmis une fois (le WiFi : 25 requêtes sur 25 réussies
  ensuite, 87 ms) : un ordre est maintenant tenté deux fois.
Les réglages de sol du Scout (ceux du Patrol pour un sol construit, `ground_*`) ne sont
pas faits : à mesurer sur ses scans une fois sa carte de niveau.

## ROS 2 (`ros_source.py`)

Importé seulement si un robot l'utilise, donc seulement dans un conteneur ROS :
`start.sh`, ou le service `optimus` du Patrol (`ros2_ws/docker/robot/compose.yaml` du
dépôt du Patrol, réglages dans `robots.patrol.json`). Un nœud `optimus` pour tous les
robots ROS.

```json
{ "id": "patrol", "topic": "velodyne_points", "frame": "odom", "base_frame": "base_link",
  "cmd_vel_topic": "nav_vel", "explore": true, "steering": "ackermann" }
```

- **Entrées** : le nuage (`sensor_msgs/PointCloud2`, repère du capteur) et `tf`. La pose
  à l'instant de chaque scan vient de `frame` → `base_frame` et de `base_frame` → repère
  du nuage : sur le Patrol, `odom` → `base_link` publié par RKO-LIO, et le lidar monté à
  l'envers décrit par l'URDF. Rien d'autre n'est lu.
- **Heure de chaque point** : avec `"deskew": true`, le champ `point_time_field` du nuage
  est lu aussi (`time` par défaut, en secondes, celui du pilote Velodyne, qui date le
  nuage à la fin du tour : ses points vont de −0,1 s à 0 ; un Ouster : `t`, en
  nanosecondes, `"point_time_unit_s": 1e-9`, nuage daté au début du tour). Le worker
  place chaque point avec la pose du capteur à son instant (`deskewed` dans
  `viewer/stream_worker.py`). Un nuage sans ce champ est gardé tel quel.
- **Commande** : avec `cmd_vel_topic`, le robot est commandable
  (`geometry_msgs/Twist`). Sur le Patrol c'est `nav_vel`, l'entrée « navigation » de
  twist_mux : la manette et la page du téléphone passent devant, et l'entrée tombe après
  0,5 s de silence. Rien n'est publié tant que l'exploration ne conduit pas le robot.
- **Pose la plus récente** : lue dans `tf` dix fois par seconde, en conduite ou non ;
  son âge est le temps réel écoulé depuis que l'odométrie a parlé. Au-delà de 2 s, le
  robot s'arrête (« Position perdue »).
- **Caméra** (option, `"camera"` dans la configuration du robot), pour la vue
  sémantique. `image_topic` (`sensor_msgs/CompressedImage`, JPEG) et `info_topic`
  (`sensor_msgs/CameraInfo`) ne sont écoutés que pendant qu'une page les demande : le
  nœud crée les deux abonnements à la première demande et les détruit 15 s après la
  dernière (une image du Patrol pèse 100 à 200 ko, et il en vient jusqu'à 25 par
  seconde). Abonnements « best effort », 5 images en file : mieux vaut une image
  perdue qu'une image en retard. La position de la caméra par rapport au lidar est
  lue une fois, au démarrage, dans le fichier `lidar_calibration` du dossier
  `config/calibration/` (ou de `PATROL_CALIBRATION_DIR`) : `tf` ne contient pas les
  repères des caméras du Patrol. Un `camera_info` vide, ou d'un autre modèle que
  `plumb_bob`, est refusé : aucune valeur n'est inventée. Fichier de calibration
  introuvable : le robot reste sans caméra (« caméra indisponible » dans le journal)
  et le reste marche.
- `reset_topic` (`std_msgs/UInt32`, option) : un compteur de remises à zéro de
  l'odométrie ; la carte du robot est effacée quand il change.
- `ROBOT_NAME` (variable d'environnement) : l'espace de noms ROS du robot, comme dans
  les fichiers de lancement du Patrol ; les topics relatifs et `tf` passent sous
  `/<ROBOT_NAME>`.
- Le topic du nuage se change sans toucher au fichier, par un renommage ROS : c'est ce
  que fait `OPTIMUS_CLOUD` dans le service Docker (`bev/velodyne_points` sur le second
  Orin). De même pour les deux topics de la caméra : `OPTIMUS_CAMERAS` (`bev/cameras`
  sur le second Orin, où le service `bev_cameras` les publie).

## La démo (`demo_source.py`, `synthetic_lidar.py`)

`synthetic_lidar.py` simule un LiDAR tournant à 32 nappes dans une scène faite d'un
terrain (une fonction de hauteur), de boîtes, de cylindres, de feuillages poreux et
d'objets mobiles. Chaque point porte sa vraie étiquette, ce qui sert à mesurer la
détection (`tools/evaluate_detection.py`).

`demo_source.py` en fait des robots :

- **Le monde** (`World`) est partagé par tous les robots de la démo. Piétons et
  voitures (`Patrol`) y suivent des circuits fermés à virages réguliers, sans jamais
  sauter ; ils s'arrêtent quand un robot est sur leur chemin, puis repartent.
  Chaque robot voit les autres robots et ne peut pas les traverser.
- **Quatre mondes**, choisis par `"scene"` sur les robots :
  - `campus` (défaut, démo 1) : un quartier de 90 × 60 m avec six bâtiments, une
    avenue et son rond-point, quatre rues, un périphérique, deux voitures et
    quatre piétons ;
  - `camp` (démo 2) : une tente dans une clairière, au milieu d'une forêt ouverte
    — 520 arbres, 70 rochers, 14 troncs couchés jusqu'à 95 m, aucun mur. Deux
    personnes du bivouac (la Sentinelle, l'Éclaireur) et trois étrangers y font
    chacun leur ronde. Les arbres sont semés au hasard (graine fixe), jamais sur
    un chemin ni dans la clairière, et assez espacés pour qu'un robot passe ;
  - `front` (démo 3) : 112 × 60 m clos d'un mur. À l'ouest de x = −8, la base de
    l'équipe (deux bâtiments, un magasin, des véhicules garés, une sentinelle). À
    l'est, 26 m de terrain ouvert (rochers, épaves, murets), puis un mur du nord au
    sud que seules deux portes de 6 m laissent franchir (y = 16 et y = −17), et
    derrière lui deux rues qui se croisent en (40, 0), trois pâtés de maisons et un
    dépôt clos dont la cour s'ouvre au sud. Deux personnes à pied et un véhicule y
    circulent ;
  - `yard` : une cour de 64 × 22 m, gardée pour les tests.
- **Ce que l'équipe connaît déjà** : `World.survey(zones, cell)` donne la carte
  d'une zone comme si l'équipe y était passée — le sol et ce qui ne bouge pas (murs,
  troncs, véhicules garés), au format des colonnes d'un robot. L'exploration s'en
  sert pour les zones `known` de ses secteurs
  ([exploration/README.md](../exploration/README.md), « Secteurs »).
- **Balises** : les personnes du bivouac portent une balise ; `World.badges()` donne
  leur position, et `DemoSource.badges()` la transmet. C'est ce qui permet à la
  surveillance de les reconnaître ([surveillance/README.md](../surveillance/README.md)).
- **Cadence** : `"rate_hz"` scans par seconde (5 par défaut ; 4 dans la forêt, pour
  garder de la marge quand la carte dépasse le million de points).
- **Les robots** obéissent aux commandes de vitesse (`"drive": true`, modèle
  unicycle, arrêtés par les murs) à partir de `"start": [x, y, cap en degrés]`.
  Une commande vieille d'une demi-seconde est abandonnée.
- **Robot voiture** : avec `"steering": "ackermann"`, le robot bouge comme le Patrol
  (`car_motion`) : l'angle de braquage est borné (`full_lock_radius_m`), et sans
  vitesse il ne tourne pas. Les trois robots de `robots.demo.car.json` sont réglés ainsi.

**Vitesse.** Un scan simulé coûtait 115 ms dans le quartier ; il en coûte 15, et
23 dans la forêt, si bien que les trois LiDAR tournent à leurs 5 scans par
seconde. Deux raccourcis, activés par scène (`Scene(slope=…, cull=True)`), qui ne
changent pas la géométrie (vérifié par un test) :

- chaque objet n'est essayé que contre les rayons qui pointent vers lui (une
  fenêtre d'azimut), et seulement s'il est à portée ;
- un rayon qui est à une hauteur *h* au-dessus d'un terrain de pente bornée ne
  peut pas toucher le sol avant une distance connue : il la franchit d'un coup au
  lieu d'avancer par pas de 20 cm.

Sans ces deux réglages, une scène est lancée comme avant, au point près : les
séquences étiquetées de `tools/evaluate_detection.py` n'ont pas bougé.
