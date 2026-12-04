# perception — du scan à la carte

Tout ce qui transforme un nuage de points en information : où est le sol, ce qui
bouge, la forme du terrain, les objets mobiles, la cohérence des cartes, la couleur
et les classes vues par la caméra.

| Fichier | Rôle |
|---|---|
| `terrain_ground.py` | Détection du sol (méthode par défaut) |
| `native.cpp`, `native_backend.py` | Carte en mémoire, écrite en C++ : points, votes dynamiques, élévation, obstacles, plus court chemin |
| `objects.py` | Regroupement des points dynamiques en objets, et suivi |
| `consistency.py` | Contrôle des scans avant insertion, recalage sur la carte, comparaison entre robots |
| `camera.py` | La caméra d'un robot : images gardées, points du lidar projetés dans l'image, couleurs et classes reportées sur ces points |
| `semantic.py`, `semantic_model.py` | Vue sémantique : le réseau qui classe l'image et son masque ; où sont ses poids, leur téléchargement |
| `stage/` | La méthode du rapport de stage (voir `docs/`), gardée comme référence et comme option |

`native.so` est compilé à partir de `native.cpp` par les scripts de lancement
(`g++ -O3 -fopenmp`) ; il n'est pas versionné.

## 1. Le sol (`terrain_ground.py`)

Le terrain est suivi depuis le robot vers l'extérieur, au lieu d'ajuster un plan :

1. grille polaire autour du capteur ; le retour le plus bas de chaque case est
   candidat ;
2. passe radiale : en s'éloignant, un candidat prolonge le sol si la pente depuis
   le dernier accepté reste sous `ground_max_slope_deg` (30°). La référence est le
   terrain déjà trouvé, donc une colline est suivie. Au-dessus du capteur, une
   colline se gravit nappe après nappe : toute nappe pointée entre le dernier sol
   et le candidat aurait rencontré la pente. Un candidat là-haut qui saute
   plusieurs nappes est suspendu en l'air — le dessous d'un houppier vu de loin —
   et n'est pas du sol. L'écart entre nappes est mesuré sur le scan lui-même ;
3. passe en anneau : un candidat loin de la médiane de ses voisins à la même
   distance est retiré (pied de mur, branche basse) ;
4. tout point proche du profil obtenu est du sol (`ground_tolerance_m`, 0,15 m) ;
5. végétation basse : jusqu'à `ground_vegetation_m` (0,35 m) au-dessus du profil,
   un point est du sol aussi, sauf si sa colonne de 20 cm contient un corps plus
   haut (jambes, roue, pied de mur). Sans cela, l'herbe passe d'une classe à
   l'autre d'un scan au suivant et finit classée « dynamique ».

`"ground_method": "stage"` choisit la méthode du rapport (normales par ACP et votes
angulaires, `stage/ground.py`) ; elle demande des voisinages denses et perd le sol
sur les pentes.

## 2. La carte native (`native.cpp`)

Une `SpatialCache` par robot, mise à jour à chaque scan par `update()`.

- **Points** : un point réel conservé par voxel de `voxel_m` (5 cm).
- **Dynamique** : les points hors sol sont regroupés en cellules de
  `prediction_voxel_m` (20 cm). Chaque cellule est comparée aux images de profondeur
  des scans des `history_seconds` dernières secondes (10 s, `history_max_scans`
  au plus) : vue à la même distance, elle est statique ; un rayon qui passe à
  travers et touche plus loin vote dynamique ; masquée ou sans retour, elle ne vote
  pas. Elle est dynamique au-delà de `dynamic_ratio` (0,25) avec au moins trois
  observations. Deux filtres (`motion_filter`) : une évidence qui alterne sans
  cesse est du feuillage ; une cellule dynamique isolée est du bruit.
  La dernière décision est gardée quand la cellule sort de la fenêtre
  (`latch_labels`).
- **Élévation** : une grille 2,5D de `elevation_cell_m` (25 cm ; 12,5 cm pour le Patrol, la
  même pour tous les robots d'une scène : leurs colonnes sont fusionnées case à case). Par colonne : la
  hauteur du sol, le sommet des objets statiques, et deux **évidences d'obstacle**
  de 0 à 8, pour deux usages (voir [exploration/README.md](../exploration/README.md), § 1).
  - **Ce qui s'y tient maintenant** (`live`). Elle monte quand un scan trouve des
    retours entre 0,2 m et `robot_clearance_m` (1,3 m) au-dessus du sol local, quel
    que soit leur vote dynamique ; elle baisse quand le scan n'y voit plus que du
    sol, ou quand un rayon traverse l'endroit et touche plus loin (jusqu'à 30 m).
    Au-delà de 3 m du capteur, il faut que rien n'y ait été touché depuis 4 scans
    (les feuillages ne doivent pas clignoter) et que 4 scans de suite aient vu à
    travers : un seul ne prouve rien à cette distance. Un rayon n'est connu qu'au
    demi-degré, et celui qui frôle un mur vu en enfilade touche loin derrière ; il
    suffit que ses deux ou trois voisins, qui touchent bien le mur, manquent dans
    un scan pour que le mur paraisse parti. Un robot garé dans l'axe d'une façade
    en effaçait ainsi 35 cellules en 2 min 30, et rien ne les lui rendait.
  - **Ce qui y reste** (`obstacle`, celle de la carte commune). Une colonne n'y
    entre que lorsque des retours y ont été trouvés pendant 2 s de temps capteur
    (6 s si le vote les dit tous dynamiques : ce qui ne quitte pas sa colonne aussi
    longtemps ne bouge pas, quel que soit son vote) : ce qui passe ne reste jamais
    aussi longtemps dans une colonne de 25 cm. La série tolère 3 s sans retour : un
    mur vu d'un robot qui roule n'est pas touché à chaque scan. Une fois entrée,
    la colonne suit la règle de la première : un mur vu de loin, un scan sur
    trois, ne doit pas s'user.
- **Hauteur du sol**. Le terrain ne bouge pas : une observation qui s'accorde à
  15 cm près avec la hauteur fusionnée y est moyennée ; sinon c'est une autre
  surface, mise de côté.
  - *Plus basse* : le vrai sol apparaît sous ce qu'on avait pris pour lui (le toit
    d'une voiture partie, un buisson). Deux scans d'accord suffisent.
  - *Plus haute* : c'est peut-être quelque chose qui passe. Elle ne devient le sol
    qu'après avoir été vue 4 s sans que rien de plus bas ne soit aperçu.
  - *Colonne encore inconnue* : prise aussitôt si elle prolonge le terrain connu
    autour (à 30 cm près) ou si la carte a moins de 2 s ; isolée, ou en saillie,
    elle attend 2 s. Là où le lidar ne voit pas le sol (au-delà de 15 m, entre deux
    nappes), le bas d'une voiture qui passe est le point le plus bas en vue, et il
    était pris pour une butte.

  Avant le 3 décembre 2026 toute observation « sol » était moyennée : le terrain
  montait jusqu'à un mètre sur le trajet des voitures et la carte se couvrait de
  fausses pentes.
- **Vue locale** (`local_columns(n)`). Le cache garde ce que chacun des 60 derniers
  scans a vu des colonnes à moins de 16 m du capteur (hauteur du sol, retours à
  hauteur de corps, colonnes traversées). `local_columns(n)` rend ce que les `n`
  derniers disent à eux seuls : la hauteur la plus basse sur laquelle ils
  s'accordent, et une évidence calculée comme `live` mais partie de zéro au plus
  ancien de ces scans. C'est la matière de la vue de chaque robot.
- **Tranches de hauteur** : les deux évidences, comptées aussi séparément dans huit
  tranches au-dessus du sol local (0,10 / 0,20 / 0,35 / 0,50 / 0,70 / 1,00 / 1,30 /
  1,80 / 2,50 m, `kSliceEdges`), pour que chaque robot lise ce qui le gêne (`max_step_m`,
  `height_m` ; exploration) : le Patrol s'arrête devant un câble de 0,15 m que la bande
  unique ne voit pas, un quadrupède passe sous une table. Mêmes règles, tranche par
  tranche : `live` monte et descend scan à scan, ce qui reste demande 2 s de retours dans
  la colonne, et un rayon qui traverse l'endroit les efface. Sans sol connu autour, un
  retour plus bas que le capteur compte dans toutes les tranches : un obstacle pour tous.
  `columns(score)` les rend en masques (bit k : tranche k au moins à `score`) ;
  `local_columns(n, score)` aussi, pour la vue locale. Ce qu'un objet bas demande en plus
  (un lidar à quelques mètres ne le touche qu'avec une nappe à la fois, le sol à côté est
  dans la même colonne, et plus près que 2,2 m aucune nappe ne l'atteint) : les tranches
  se mesurent depuis le sol le plus bas à 0,5 m autour (vu de loin, le dessus de l'objet
  passe pour du sol et soulève celui de sa colonne) ; `live` ne baisse sur du sol seul
  qu'après 4 scans sans retour ; ce qui reste y entre après 2 s de retours quel que soit
  le vote, et le sol ne l'efface que vu à hauteur du sol (sous la première tranche : le
  dessus d'un chemin de câbles vu de loin passe pour du sol) ; un rayon qui traverse
  l'endroit l'efface aussi, à moins de 3 m seulement si ce qui était là était haut
  (hauteur moyenne d'au moins 0,35 m : un rayon visé sur un objet bas passe par-dessus).
  Sur un essai simulé (le Patrol fonce à 0,4 m/s vers un chemin de câbles de 0,15 m),
  l'obstacle apparaît à 2,4 m du pare-chocs et reste entier jusqu'au bout ; avant, il
  n'apparaissait jamais, puis, avec les seules tranches, à moitié. Une première version
  ignorait tout sol pour ce qui reste et n'effaçait rien à moins de 3 m : une personne
  arrêtée 2 s devant le Patrol garé restait sur sa carte après son départ (simulé : 27
  cases 19 s après, 1 avec les deux règles ci-dessus).
- **Robot qui n'a pas encore bougé** : dans son disque aveugle il ne connaît aucun sol
  (le Patrol ne voit pas le sol à moins de 2,76 m), et « haut » ne se mesurait de rien :
  ce qui s'y était tenu 2 s n'était plus jamais effacé par les tranches. Mesuré sur le
  Patrol garé depuis son démarrage (4 déc. 2026) : six colonnes, toutes tranches, vieilles
  de 169 s à 2 216 s, entre 0,9 et 1,5 m derrière lui ; elles ne laissaient que 0,26 m de
  passage là où il lui en faut 0,45, devant 29 m² de sol libre : « Aucun passage ».
  Sans sol sous la colonne ni autour, la hauteur se mesure maintenant depuis le sol vu
  autour du capteur (`floor_around` : médiane sur 4,5 m). Ce qui était bas reste, comme
  avant (`test_low_thing_in_the_blind_disc_is_not_cleared_by_rays_that_pass_over_it`).
- **Ce qui était bas, près du robot** (moins de 0,35 m de haut, à moins de 3 m) : jamais
  effacé jusque-là, même regardé (4 déc. 2026, une colonne à 2,2 m du Scout : tranches
  0,10-0,35 m, plus aucun retour depuis 86 s, regardée à l'instant). L'image de profondeur
  ne peut pas en juger (un pixel fait 1° : le rayon pris pour celui qui vise l'objet passe
  au-dessus) ; ce sont donc les rayons eux-mêmes qui jugent (`rays_through`). Un rayon qui
  entre au milieu de la colonne entre le bas de la tranche la plus basse tenue et la
  hauteur moyenne de ce qui y a été trouvé se serait arrêté sur l'objet ; si son retour est
  au-delà de la colonne (0,1 m après son bord), l'objet n'y est plus. Deux tels rayons dans
  un scan, aucun retour dans les tranches depuis 4 scans : l'évidence baisse de 2, comme
  pour ce qui est haut. Plus haut, le rayon passe au-dessus et ne prouve rien ; plus bas,
  il peut passer sous une lisse. Un rayon de cette hauteur qui s'arrête dans la colonne ou
  juste devant, ailleurs que sur le sol, bloque l'effacement. Là où aucun rayon ne passe
  assez bas, rien n'est prouvé et la trace reste : sous l'anneau le plus bas du Patrol,
  une tranche de 0,10-0,20 m n'est vue qu'à partir de 2 m. Simulation (un VLP-16 à 0,74 m,
  300 objets de 0,3 m posés entre 1,2 et 2,9 m puis retirés) : 204 colonnes sur 210
  restaient après 5 s, 107 maintenant ; 0,5 à 1,4 ms de plus par scan sur le portable.
- **Vu à travers** : seules les colonnes qui ont une évidence sont visitées (l'ensemble
  `standing`), et non plus toutes celles d'un carré de 60 m de côté à chaque scan
  (58 000 recherches avec des cases de 25 cm, 231 000 avec des cases de 12,5 cm).
- **Correction du sol** (`ground_refine`) : un point « sol » 0,5 m au-dessus du
  terrain déjà établi est retiré, un point posé dessus est ajouté.
- **Publication** : à l'instantané, ce qui a été enregistré à hauteur de corps là où
  le sol est connu et où il ne reste aucune évidence d'obstacle est publié comme
  trace dynamique, quel qu'ait été le vote.
- `dijkstra()` : plus courts chemins sur une grille de coûts, pour l'exploration.

## 3. Les objets mobiles (`objects.py`)

Les points dynamiques du scan en direct deviennent des objets avec une identité,
une boîte, une vitesse et une trajectoire.

1. **Regroupement** : cellules de 35 cm connexes ; au moins 6 points, de 0,25 à
   `track_max_height_m` (3 m) de haut.
2. **Posé au sol** : la base de l'amas doit être à moins de
   `track_max_clearance_m` (0,7 m) du terrain de la carte d'élévation. Un houppier
   n'est pas un objet. Ce qui est à moins d'un mètre du capteur est le robot lui-même.
3. **Suivi** : filtre de Kalman à vitesse constante, association au plus proche
   dans une porte de `track_gate_m` (1,2 m).
4. **En mouvement** seulement après `track_confirm` (3) détections, `track_min_age_s`
   (0,8 s) de suivi, `track_min_travel_m` (0,6 m) parcourus, et une trajectoire
   droite sur 2 s : un feuillage oscille sur place.

## 4. La cohérence des cartes (`consistency.py`)

L'odométrie donne sa pose à chaque robot, mais rien ne garantit qu'elle reste dans
le même repère : après une remise à zéro du simulateur, son origine avait bougé de
0,5 m en plan et en hauteur, et les scans suivants s'empilaient à côté des anciens
(murs doublés, sol à deux hauteurs donc « obstacles » partout).

**Chaque scan, avant d'entrer dans la carte** (`Monitor.review`) :

- test vertical : le sol du scan contre le sol fusionné (0,2 % d'écart en temps
  normal, plus de 50 % après un saut de hauteur) ;
- saut de position : un robot ne se déplace pas de plusieurs mètres entre deux scans ;
- toutes les `check_every_scans` (20) images, contrôle complet contre un instantané
  antérieur de la carte.

Au moindre doute, le scan est **recalé** sur la carte (`register`) : corrélation 2D
des cellules d'obstacle sur ±12° et ±3 m, puis affinage cellule contre cellule
(environ 80 ms, précision de 2 à 13 cm).

- Il s'accroche au même décalage sur `check_confirm_scans` (3) scans de suite : le
  repère du robot est corrigé, la carte gardée. Un scan aberrant isolé (un à-coup de
  tangage, des arbres qui se ressemblent) ne change donc rien.
- Il ne s'accroche à rien alors que l'endroit est connu : il est retenu, jamais
  inséré ; au bout de `check_patience_scans` (20), la carte du robot est reconstruite.
- Rien n'est inséré pendant qu'un écart attend sa confirmation.

**Entre robots** (`compare`, appelé par l'exploration toutes les 20 s) : la carte de
chaque robot est recalée sur la plus ancienne ; un écart confirmé deux fois de suite
déplace toute la carte fautive. `"consistency": false` désactive le contrôle d'un robot.

## 5. La caméra et la vue sémantique (`camera.py`, `semantic.py`)

Une option du robot (`"camera"` dans sa configuration), sans effet sur la carte lidar :
rien ici ne tourne tant que personne n'ouvre l'onglet. Les images ne sont reçues que
pendant qu'une vue caméra, l'onglet RGB ou la vue sémantique est ouverte, et 15 s après.

Deux transports :

- **Zenoh** (la simulation Isaac) : `"camera": true` sur le robot. Une image brute fait
  2,7 Mo et elles ont saturé la liaison avec le simulateur, d'où l'option éteinte par
  défaut ; `"camera_keep": true` les garde en permanence. La pose de la caméra est lue
  une fois dans les transformations du robot ;
- **ROS 2** (le Patrol) : `"camera": {"image_topic", "info_topic", "lidar_calibration",
  "image_delay_s"}`. Les images arrivent en JPEG ; personne ne publie les repères des
  caméras du Patrol, la pose vient de son fichier de calibration lidar-caméra.

**Projection** (`project`). Un point du lidar passe dans le repère optique de la caméra
(rotation et translation lues dans les transformations ou dans `lidar_calibration`), puis dans l'image par le
modèle de `camera_info` : focales, centre, et la distorsion `plumb_bob` (k1, k2, p1,
p2, k3). Les Axis du Patrol déforment beaucoup (k1 ≈ −0,35) : loin de l'axe, le
polynôme de distorsion se replie et ramènerait dans l'image des points qui n'y sont
pas. `widest_radius2` cherche le rayon où il cesse de croître ; les points au-delà
sont écartés, comme ceux à moins de 0,3 m devant la caméra.

**Appariement** (`Camera.paint`, appelé à chaque scan tant que la caméra est écoutée).
Le scan prend l'image dont la date est la plus proche de la sienne, à 120 ms au plus
(`MAX_GAP_S`) ; `image_delay_s` retranche un retard connu de la date des images. Les
40 dernières images sont gardées en JPEG, telles que reçues : une image n'est décodée
que pour une inférence, l'aperçu ou la carte RGB.

**Classes** (`semantic.py`). L'image est ramenée à 512 × 512, normalisée et passée à
SegFormer-B0 (poids en 8 bits, onnxruntime sur le processeur, 2 threads). Ses 150
classes sont regroupées en dix (`CLASSES`). Le masque a 128 × 128 cases : chaque point
projeté prend la classe de la case où il tombe ; quand plusieurs retours tombent sur le
même pixel de l'image, seul le plus proche est classé. `ColourMap` garde, par voxel de
5 cm, l'observation faite de plus près. Un verrou du module laisse passer une seule
inférence à la fois.

**Poids** (`semantic_model.py`). `downloads/segformer-b0-ade-int8.onnx` (4,4 Mo, hors de
git), reconnu à son SHA-256. `python3 -m perception.semantic_model` le télécharge,
`--check` dit s'il est en place. Pour le Patrol, `scripts/fetch_optimus_semantic.sh`
l'appelle sur le PC, et la construction de l'image Docker fait une inférence pour
s'assurer que tout est là.

## 6. Le sol absent (`floor_watch.py`)

Un LiDAR ne reçoit rien d'un vide, et monté bas il ne voit pas non plus des marches
qui descendent : ses rayons passent au-dessus de chaque marche et touchent plus bas,
ou plus loin. Ce retour reste une mesure : en chemin, le rayon a **traversé le plan du
sol**, et il n'y avait pas de sol à cet endroit. `FloorWatch` garde ces endroits, par
case de la carte, pour un robot dont le sol est de niveau (`drop_max_fall_deg` et
`sensor_height_m` dans son entrée) :

- le sol est le plan sous le robot, autorisé à descendre de `drop_max_fall_deg` ; un
  retour plus de `drop_margin_m` (0,20 m) sous ce plan l'a traversé, là où le rayon
  coupe le plan (au plus à 6,5 m : plus loin les rayons sont trop rasants pour
  distinguer un vide du reflet d'un sol brillant) ;
- une case est tenue pour vide après **3 scans** qui y ont vu passer 3 rayons au
  moins, sans qu'aucun n'y voie le sol entre-temps ; elle redevient du sol après 3
  scans qui l'y voient (2 retours « sol » au moins), ou dès que le robot s'y tient ;
- une case où le même scan voit le sol et le vide (le bord) n'est pas comptée : la
  carte prend `drop_keep_m` de marge autour des cases vides.

Ce qu'il ne voit pas : un vide plus proche que l'endroit où l'anneau le plus bas
touche le sol (2,76 m pour le Patrol) quand le robot démarre à côté, et les rayons
qui ne reviennent pas du tout. Coût : 4,3 ms par scan sur l'Orin avant
l'accélération du comptage des cases (1,9 ms sur le portable après ; pas remesuré
sur l'Orin). Sur les vrais scans du Patrol à l'arrêt dans le hall (120 scans, 3 déc.
2026) : 218 cases, toutes dans un même secteur à gauche du robot, de 2,6 à 4,8 m,
derrière la rambarde vitrée (les obstacles de la carte à 0,12–0,25 m) ; aucune
ailleurs sur le sol brillant. La carte d'alors disait 35 de ces cases libres et 18
frontières. Une seule position mesurée.

## Résultats mesurés

Sur les scènes simulées étiquetées de `tools/evaluate_detection.py` (80 scans
chacune), par rapport à la version sans couche de végétation ni suivi :

| | parc en pente | forêt vallonnée |
|---|---|---|
| sol, F1 | 0,952 → 0,996 | 0,922 → 0,989 |
| points de sol pris pour dynamiques (direct) | 3 826 → 95 | 9 115 → 1 516 |
| dynamique en direct, précision | 0,898 → 0,932 | 0,739 → 0,824 |
| objets mobiles, précision / rappel | 0,99 / 1,00 | 0,87 / 0,95 |

La rue plate reste à 0,99. Ce sont des scènes simulées, à confirmer sur de vrais
enregistrements (`tools/capture_scans.py`, puis `evaluate_detection --replay`).
