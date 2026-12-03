# exploration — envoyer les robots voir ce qui n'a pas été vu

| Fichier | Rôle |
|---|---|
| `explore.py` | Carte de traversabilité, zones, répartition, trajets, conduite |
| `car_planner.py` | Trajets d'un robot voiture : rayon de braquage, marche arrière (Hybrid A*) |
| `car.py` | Conduite d'un robot voiture le long de ces trajets |
| `deadman.py` | Homme mort : arrête les robots si le programme meurt en conduisant |

Un `Explorer` pour toute la flotte, avec deux boucles : la **planification** (une
fois par seconde) et la **conduite** (dix fois par seconde).

## 1. Deux cartes : la carte commune (`build_map`) et la vue de chaque robot (`local_view`)

Deux questions, deux cartes.

**Où aller ?** La **carte commune**, celle de toute la flotte, qui s'accumule et
se garde : elle dit ce qui est exploré, où sont les frontières, et par où passer
loin du robot. Elle ne retient que **ce qui reste** : le sol, et ce qui s'est tenu
au même endroit deux secondes ([perception/README.md](../perception/README.md), § 2).
Ce qu'un robot voit tenir quelque part y figure aussi **tant qu'il le voit**
(`standing_s`, 3 s après le dernier retour) : un mur est sur la carte au premier
regard, une voiture qui passe y traîne trois secondes de sillage, puis plus rien.

**Où puis-je rouler maintenant ?** La **vue du robot** : dans un rayon de
`local_radius_m` (10 m) autour de lui, ce que disent ses `local_scans` (15) derniers
scans, et eux seuls.

- Ce qui s'y tient compte **tout de suite**, quoi que ce soit (mobile ou non,
  autre robot compris), dès que deux de ces scans l'ont touché.
- Là où deux de ces scans ont vu le sol et aucun n'a rien trouvé dessus, **il n'y a
  rien** pour le robot, même si la carte commune en a gardé une trace : rien ne
  s'y accumule.
- Les pentes viennent du sol vu par ces scans, là où ils en ont vu assez.
- Ailleurs (sous le robot, derrière un mur, endroit à peine entrevu), et au-delà du
  rayon, la vue est la carte commune : un muret trop bas et trop proche pour le
  lidar reste là où il a été vu de loin, et un mur dont on voit le pied à chaque
  scan mais la façade un scan sur trois reste un mur.

Le trajet de chaque robot est cherché sur sa vue ; la page affiche la carte commune
avec, autour de chaque robot, sa vue. `"local_radius_m": 0` revient à une seule
carte.

Jusqu'au 3 décembre 2026 il n'y avait qu'une carte pour les deux questions. Chaque
retour de tout ce qui était passé y était écrit, et n'en était effacé que si un
robot revoyait le sol au même endroit. Mesuré sur la démo 1 (`tools/evaluate_exploration.py`,
7 min, trois robots) : 100 à 380 faux obstacles et 130 à 300 fausses pentes en
permanence, presque tous sur le trajet des voitures et des piétons ; les routes se
bordaient d'obstacles qui n'existaient pas et les robots n'avaient plus où aller.

### La carte commune

Une carte 2D, en cellules de 25 cm, reconstruite à chaque cycle à partir des
colonnes d'élévation de tous les robots recalés.

- **Fusion** : la hauteur du sol est la moyenne pondérée par le nombre
  d'observations. Pour l'évidence d'obstacle, c'est le robot qui a **regardé la
  colonne en dernier et qui a un avis** qui compte : ce qu'un robot a vu il y a une
  minute ne tient pas contre ce qu'un autre voit maintenant, et le robot en retard
  efface son évidence périmée. Un robot a un avis quand quelque chose est là pour
  lui (resté, ou vu à l'instant) ou quand il voit qu'il n'y a rien ; le simple
  souvenir d'un objet entrevu n'efface pas ce qu'un autre a établi.
- **Exploré** : le sol y a été observé au moins deux fois, ou un robot y est passé.
  Les trous étroits entre deux anneaux du LiDAR sont comblés ; le disque aveugle
  sous le robot (2,6 m) est supposé libre.
- **Obstacle** : évidence d'au moins 3 (voir
  [perception/README.md](../perception/README.md)). **Pente** : terrain lissé à plus
  de `max_slope_deg` (22°) sur un mètre.
- **Ce que le LiDAR trouve reste sur la carte, y compris là où le robot est déjà
  passé** : seules ses données disent si la chose est encore là (`passages`).
  Jusqu'au 3 déc. 2026, tout ce qui était à moins du rayon du robot de sa trace
  entière, et à moins d'un mètre de lui, était effacé à chaque carte : sur le Patrol,
  un objet de 0,43 m de haut posé dans une allée déjà roulée était lu « libre » à 6 m
  (mesuré : 0 case obstacle sur 5 près de la trace, 10 sur 11 ailleurs), et ce qui
  passait sous l'anneau le plus bas de son LiDAR (un objet de 0,4 m : à moins de
  0,5 m du pare-chocs) disparaissait au moment où seule la carte le savait encore là.
  Deux choses ne sont pas des obstacles : ce que les colonnes d'un robot gardent sous
  sa propre carrosserie à l'instant (il y est), et ce que le LiDAR d'un **autre**
  robot trouve là où celui-ci se tient, ou a trouvé sur son passage jusqu'à 5 s après
  (`OTHER_BODY_S`) : sa carrosserie. La trace est datée pour cela (`trail_stamps`).
  Limite : un objet apparu moins de quelques secondes avant de passer sous l'anneau
  n'a pas le temps de « rester » et s'efface au bout de `standing_s`.
- **Sol absent** (`drops`, `void_mask`) : un escalier qui descend ne renvoie rien à
  un LiDAR monté bas (l'anneau le plus bas du VLP-16 plonge à 15°, un escalier à 30°),
  et le disque aveugle sous le robot était tenu pour du sol libre : à 2 m de la
  première marche la carte disait l'escalier libre, et son bord était une frontière à
  explorer. Pour un robot qui le demande (`drop_max_fall_deg`,
  [perception/README.md](../perception/README.md) § 6), les endroits où ses rayons ont
  traversé le plan du sol sont tenus pour du vide, `drop_keep_m` (0,15 m) autour
  aussi : ni sol, ni zone à explorer, affichés comme une pente ; le robot s'en tient à
  la même distance que d'un obstacle, et sa propre vue ne les rouvre pas. En direct,
  un robot voiture s'arrête (« Vide devant — arrêt ») si sa carrosserie, posée sur le
  prochain mètre de son trajet (`DROP_LOOK_M`), couvre un tel endroit, en avant comme
  en arrière ; le plan suivant constate que le trajet ne tient plus. En simulation
  (escalier de 31° approché à 1 m/s) : cage marquée dès 3 m avant la première marche,
  0 case libre sur les 110 du haut de l'escalier à toute distance (60 à 2 m et 110 à
  1 m avant). Pas d'arrêt en direct pour les robots qui tournent sur place.
- **Marche arrière d'un robot voiture** : le LiDAR du Patrol est 0,275 m derrière son
  milieu et ne donne rien à moins de 0,8 m (`blind_range_m`) : en arrière il ne voit
  qu'à partir de 0,59 m derrière le pare-chocs, et le couloir du contrôle en direct
  s'arrêtait à 0,61 m. Le contrôle regarde maintenant, le long du trajet, jusqu'à 0,4 m
  au-delà de ce que le LiDAR ne voit pas (0,99 m derrière le pare-chocs ; rien ne
  change en avant). Plus près, seule la carte sait : elle garde désormais ce que le
  LiDAR a trouvé autour du robot (voir « Ce que le LiDAR trouve reste »). Limites : le
  LiDAR ne voit derrière le robot que ce qui dépasse 0,53 m à 0,6 m du pare-chocs
  (0,4 m à 1,05 m), et rien de ce qui arrive dans la zone aveugle sans avoir été vu
  avant ; il n'y a pas de capteur arrière.
- **Libre** : exploré, à plus de `robot_radius_m + safety_m` (0,75 m) de tout
  obstacle. Le coût de passage monte près des obstacles et sur les pentes.
- **Un robot, sa carte** : obstacles, pentes, marge et coût dépendent du gabarit du robot
  (`robot_body` ; `bodies.json` et la section « Gabarits » du README principal). Le sol,
  l'exploré et les zones inconnues sont communs ; chaque gabarit a sa vue
  (`grid.views`), et les frontières de la carte sont celles de tous les gabarits : une zone
  que seul le quadrupède atteint (sous des tables) lui revient. Distances en cases de
  25 cm, mesurées de centre à centre : dans une allée droite, une marge de 0,55 m ou de
  0,70 m demande les mêmes trois cases libres de chaque côté du milieu ; entre des
  obstacles isolés, la plus petite ouvre des passages.
- **Frontière** : cellule libre au bord d'une zone inconnue d'au moins 3 m².

Deux règles évitent de tourner en rond :

- une cellule connue une fois le reste, même si son évidence d'obstacle s'efface
  (un feuillage ne redevient pas « à explorer ») ;
- ce qui est encore inconnu à moins de `inspect_radius_m` (3 m) d'un endroit où un
  robot est passé était à portée de son LiDAR : c'est inobservable (sous un
  houppier, derrière un tronc), pas une frontière.

## 2. Les tâches (`zones`, `assign`, `rounds`)

Les frontières sont découpées en **zones** d'environ `zone_m` (4 m). Chaque robot
reçoit la zone la moins coûteuse :

```
coût = trajet (m) − gain_weight × surface inconnue autour de la zone
     + rival_weight × (trajet − trajet du robot le plus proche de cette zone)
     − sticky_m si c'est la zone qu'il vise déjà
```

Une zone prise repousse les autres robots à moins de `separation_m` (6 m) : ils se
partagent le terrain au lieu de se suivre. Un robot garde le même point visé tant
que sa zone existe ; sans cela l'objectif change à chaque scan et le robot pivote
sur place. Une zone atteinte qui ne s'ouvre pas, ou dont le robot ne se rapproche
plus pendant `patience_s` (25 s de son horloge), est abandonnée.

**Rondes** (`"patrol": true`). Quand il ne reste plus de zone pour un robot, il
ne s'arrête pas : il retourne voir le sol qui s'est le plus réchauffé depuis qu'un
robot l'a regardé (« Ce qui a été vu se réchauffe », plus bas : les nombres de la carte
de chaleur de la page). Sont candidats les carrés de sol vu dont l'importance revenue
atteint `revisit_heat` (0,5 : 83 s sans regard avec `warm_s` à 120 s), et de chacun la
case que le robot atteint en premier. Chaque robot sans zone vise le plus avantageux :

```
coût = trajet (m) − revisit_m × importance revenue autour du carré (moyenne sur ce qu'un regard couvre)
     + éloignement des points visés par les autres robots
     − sticky_m si c'est l'endroit qu'il vise déjà
```

Le robot change d'objectif dès que le carré a été regardé, sans s'y arrêter : il
balaye. Une zone à explorer qui apparaît (une frontière découverte en chemin)
reprend la priorité. Un endroit que le robot n'arrive pas à approcher est laissé de
côté `revisit_retry_s` (120 s), avec ce qui est à moins de 3 m de lui. Tant que rien
n'est assez réchauffé, le robot attend sur place (« Tout vient d'être vu — repart quand
une zone se réchauffe ») et repart seul : avec `patrol`, seul « Arrêter » l'arrête.
Jusqu'au 3 déc. 2026 les rondes visaient des carrés de 6 m, « regardés » dès qu'un
robot passait à moins de 12 m, murs ou pas (`sweep_*`).

**Ordres pour un seul robot** (donnés par l'assistant, [assistant/](../assistant/README.md)).
`park(robot)` l'arrête où il est, quoi que fassent les autres ; `explore(robot)` le met
en exploration (si la flotte n'explorait pas, les autres restent à l'arrêt) ;
`step(robot, distance_m, turn_deg)` lui fait faire un petit déplacement depuis où il est :
la rotation d'abord, puis la ligne droite (négative : en marche arrière), 5 m et 360° au
plus, à 0,4 m/s au plus. Ce déplacement se mesure sur l'odométrie du robot et n'est pas
planifié sur la carte : seul le scan en direct l'arrête devant un obstacle, et il est
abandonné s'il n'a pas pu finir en 45 s. Avec `then`, il s'ajoute à la suite de celui en
cours. Un robot voiture ne tourne pas sur place : la rotation lui est refusée. Après un
`step` ou un `park`, le robot attend un ordre (« À l'arrêt — attend un ordre »).

**Ordre à la main** (`goto`, un robot choisi puis un clic sur la carte). Le robot
quitte le partage des zones et des rondes — les autres continuent sans lui — et
va à la cellule atteignable la plus proche du point demandé : le point lui-même
s'il est libre, sinon au plus près (au pied d'un mur, au bord de ce qui est
cartographié, et plus loin à mesure que la carte s'ouvre devant lui). Il s'arrête
à `goto_tolerance_m` (0,4 m) du point et y reste : l'ordre tient jusqu'à un autre
point, `release` (il reprend l'exploration, ou s'arrête si la flotte n'explore
pas), `start` (toute la flotte explore) ou `stop`. S'il ne s'en rapproche plus
pendant `patience_s`, il s'arrête là où il est. Un ordre vaut que la flotte
explore ou non, et se planifie tout de suite, sans attendre le cycle suivant.

Un robot voiture y va par un trajet de `car_planner.py`, comme vers une zone (§ 4) :
le trajet finit à 0,5 m de la cellule visée, la tolérance de ce planificateur. Une
différence : il est recalculé dès que la cellule visée change (pour une zone, quand
elle a bougé de plus de 1 m). Il est arrivé quand il est à `goto_tolerance_m` + 0,15 m
de la cellule, ou quand il a parcouru ce trajet jusqu'au bout : une voiture ne peut
pas se décaler de côté pour gagner les derniers centimètres. Si aucune manœuvre n'y
mène sur la carte du moment, il attend (« Aucune manœuvre possible ») que la carte
s'ouvre, jusqu'à `patience_s`.

### Secteurs : ce qui est connu, ce qui reste à identifier, ce qui compte le plus (`sectors.py`)

Tout le terrain d'une mission ne se vaut pas. `"sectors"`, dans le bloc
`"exploration"` d'une scène, le dit avec trois sortes de zones (`rect` ou `circle`,
dans le repère commun) :

| `kind` | Sens | Effet |
|---|---|---|
| `known` | l'équipe y est déjà passée | rien n'y est à explorer : aucune frontière n'y naît |
| `unknown` | à identifier, `priority` (1 par défaut) | son terrain a cette importance tant qu'aucun robot ne l'a vu |
| `key` | point clé : une porte, un carrefour, une enceinte | importance `priority` dedans, et autour d'elle la même qui décroît jusqu'à `pull_m` (40 m) : le terrain qui mène à une porte compte parce qu'il y mène |

De là vient un nombre par mètre carré, son **importance** : 0 dans une zone connue
et partout où un robot a déjà regardé, sinon la plus forte des valeurs ci-dessus.
Chaque zone de frontière reçoit l'importance de ce qu'elle révélerait (la plus forte
à moins de 3 m d'elle), et le coût ci-dessus devient :

```
coût = … − priority_m × importance de la zone          (priority_m : 25 m par point)
```

Un point clé est **identifié** quand `identified` (80 %) de sa surface a été vue ; il
cesse alors d'attirer. L'intérieur d'un bâtiment vu de tous les côtés compte comme vu
(`hole_m2`). La page reçoit les mêmes nombres (`GET /api/explore/importance`) : ce
qui est dessiné est ce sur quoi les robots décident.

**Ce qui a été vu se réchauffe** (`warm_s`, 120 s). Un sol vu ne reste pas sûr pour
toujours. Tant qu'un robot le regarde, son importance est nulle ; dès qu'aucun ne le
regarde, elle revient :

```
importance = priorité de sa zone × (1 − exp(−secondes depuis le dernier regard / warm_s))
```

soit 63 % après `warm_s` et 95 % après trois fois ce temps. Un robot **regarde** un
carré quand il est à moins de `look_m` (10 m) de lui et que rien de la carte ne cache
son sol : un rayon par degré autour du robot, arrêté au premier obstacle de la carte de
l'explorateur ; il faut qu'un tiers du sol du carré soit en vue. Ce qui est à moins de
2 m du robot est regardé de toute façon. Seul le sol se réchauffe : un carré de murs ou
de mobilier n'a rien à revoir, ni l'intérieur d'un bâtiment compté comme vu. Les temps
sont ceux de l'horloge monotone du programme : une mise à l'heure de l'ordinateur ne
réchauffe rien. `"warm_s": 0` : ce qui a été vu l'est pour de bon (le comportement
d'avant le 3 déc. 2026). Avec `"patrol": true`, les robots retournent d'eux-mêmes vers
ce qui s'est réchauffé (« Rondes », plus haut).

**Sans `"sectors"` dans la scène**, la carte de chaleur existe quand même : une seule
zone à identifier, de `radius_m` autour du départ (150 m au plus). Personne ne sait
jusqu'où va le vrai terrain, alors ce qui n'a jamais été vu ne compte qu'à moins de 3 m
de ce qui l'a été (`rim_m`) et dans les poches que le terrain vu entoure. Les zones de
frontière n'y reçoivent pas d'importance : l'exploration elle-même ne change pas.

Dans ce cas la page ne pose rien sur la carte : c'est le sol libre lui-même qui prend la
couleur, cellule par cellule, dans la vue « Exploration » — bleu là où un robot vient de
regarder, puis violet et rouge sombre à mesure qu'il se réchauffe (`HEAT_RGB` de
`viewer/web/cloud_renderer.js`, `warmMesh` de `app.js`). Les obstacles, les pentes et les
frontières gardent leurs couleurs et restent au-dessus ; ce qui n'a jamais été vu reste
noir (la frontière le montre déjà). Le bouton « Chaleur » de la légende l'éteint. Une scène
avec `"sectors"` garde son image posée sur le terrain : ce qui reste à identifier y est
au-delà de la carte.

**La carte de ce qui est connu.** Une zone `known` sans carte, c'est seulement « rien
à explorer ici » : les robots n'y verraient pas leur chemin au-delà de la portée de
leur LiDAR. L'explorateur demande donc cette carte à la première source qui sait la
donner (`survey`) et la joint aux colonnes des robots, en premier : ce qu'un robot
voit maintenant l'emporte. Un monde de démo connaît son propre sol
(`World.survey`) ; pour de vrais robots il faudrait la carte d'une session
précédente, ce qui n'est pas fait.

**Mesuré sur la Démo 3** (3 déc. 2026, un essai de chaque, trois robots à 1,2 m/s) :
les deux portes identifiées à 42 et 44 s avec l'importance, 46 et 52 s sans
(`priority_m: 0`) ; le carrefour à 84 s contre 94 ; le dépôt à 124 s contre 140. Le
gain est modeste parce que ce monde mène de toute façon aux portes : ce sont les
seuls passages.

## 3. Trajet et conduite

- **Trajet** : Dijkstra sur la carte de coût depuis la cellule du robot (les autres
  robots sont des disques interdits), puis suppression des coins inutiles.
- **Conduite** (`drive`) : poursuite pure. Le robot vise le point du trajet situé à
  `lookahead_m` (1,2 m), pivote sur place si l'écart de cap dépasse 0,9 rad, sinon
  avance à `speed_mps` en corrigeant, jusqu'à `turn_rps` de lacet.

Le robot s'arrête de lui-même quand :

- sa position n'arrive plus (2 s) ou son LiDAR se tait (6 s réelles, ou 1,5 s de
  son horloge) ;
- des retours du scan en direct se trouvent juste devant lui ; si cela dure, l'endroit
  est marqué et contourné ;
- un objet mobile passe à moins de 2,5 m (les robots de la flotte ne comptent pas :
  ils sont contournés). `giveway_min_height_m` (0 ; 0,9 pour le Patrol) écarte les objets
  plus bas : en roulant, 24 seulement des 200 objets « mobiles » du Patrol avaient la
  taille d'une personne, les autres étaient des choses immobiles dont le contour bougeait.
  Ce qui est vraiment sur son chemin l'arrête toujours (retours du scan juste devant) ;
- il n'avance plus, ou ne pivote plus, malgré la commande : il recule et marque
  l'endroit.

## 4. Robots voiture (`"steering": "ackermann"`) : le Patrol

Le trajet et la conduite du § 3 supposent un robot qui pivote sur place. Le Patrol
(AgileX Hunter 2.0) ne le peut pas, et son pilote de châssis lit une vitesse de lacet
sans vitesse d'avance comme un angle de braquage à l'arrêt : les roues tourneraient et
le robot ne bougerait jamais. Pour un robot marqué `"steering": "ackermann"`, les zones
et la carte restent les mêmes ; le trajet et la conduite changent.

**Trajet** (`car_planner.py`, recherche dans `perception/native.cpp`, `car_route`). Une
recherche Hybrid A* sur la carte de coût : l'état est la pose de l'essieu arrière (x, y,
cap), et depuis une pose le robot peut parcourir un arc de 0,25 m, en avant ou en
arrière, tout droit, à mi-braquage ou braqué à fond d'un côté (`turn_radius_m`). Reculer
coûte 3,5 fois plus cher qu'avancer, chaque changement de sens vaut 3 m, et tourner le
volant de la ligne droite au braquage à fond vaut 1 m : le robot ne recule que quand
c'est la sortie, et un trajet ne zigzague pas pour rien. Le guide de la recherche est la
distance de chaque cellule à l'objectif, obstacles compris (le Dijkstra natif, lancé
depuis l'objectif) : elle suit donc le trajet de la grille là où une voiture passe, et ne
cherche que là où il faut manœuvrer. Ce guide compte 1,3 fois (`GUIDE_WEIGHT`) : 2,7
fois moins de poses essayées pour des trajets 0,7 % plus longs. Le corps du robot est
vérifié comme ailleurs : ses cercles (`body_circles_m`) sur des cellules libres.

Jusqu'au 3 déc. 2026 la recherche était en Python (environ 100 µs par pose, 1,8 s pour
un trajet difficile du hall sur un portable) avec des arcs de 0,5 m, droits ou braqués à
fond : les trajets alternaient les deux tous les 50 cm. En natif (2,6 µs par pose), 41
trajets d'essai (allées de 1 m, cul-de-sac, slalom, carte réelle du hall) prennent 0,45 s
au lieu de 7,5 s, le pire 85 ms au lieu de 1,8 s, et le volant bouge 2,5 fois moins le
long d'un trajet.

- Un trajet est gardé tant qu'il mène à l'objectif sur du terrain libre ; il n'est
  recalculé que si l'objectif bouge de plus d'un mètre, si un obstacle apparaît dessus
  ou si le robot s'en écarte. Sans cela le plan changerait à chaque seconde.
- Un robot arrêté trop près d'un obstacle peut repartir : les cellules à moins de
  1,5 m de lui, seulement « trop proches » d'un obstacle, lui sont ouvertes à coût fort.
- Aucune manœuvre trouvée (60 000 poses essayées au plus, 0,2 s sur un portable ; sur
  l'Orin .22, 3,5 µs par pose mesurés sur une recherche simple, donc du même ordre) : la
  zone est abandonnée, comme une zone qu'on n'arrive pas à approcher.

**Conduite** (`car.py`). Le trajet est une suite d'arcs, chacun avec son sens de
marche. Le robot suit l'arc sur lequel il se trouve : la courbure du trajet lue un peu
devant lui (10 cm plus 0,4 s de route, le temps que mettent la pose et la direction à
suivre), corrigée par l'écart latéral de l'essieu arrière et par l'écart de cap. En
roulant, la commande est (vitesse, vitesse × courbure). La vitesse regarde devant : elle
baisse avant le virage le plus serré de la seconde à venir, et avant l'arrêt d'une
branche. Au bout d'une branche le robot s'arrête une demi-seconde au moins, puis repart
dans l'autre sens. Viser un point devant (poursuite pure) ne suffit pas ici : dans un
demi-tour en trois temps les branches font un mètre, et c'est le cap au bout de chacune
qui compte.

Un robot dont le pilote braque à l'arrêt (`steer_at_rest`, le Patrol : son `hunter_base`
modifié lit la vitesse de lacet d'une commande sans vitesse comme un angle de braquage)
tourne ses roues pour la branche suivante pendant cet arrêt, et avant la première
branche d'un trajet pris à l'arrêt : la commande est alors (0, angle), le temps de
tourner à 0,5 rad/s (`REST_STEER_RATE`, la vitesse réelle de la direction du Hunter n'est
pas mesurée). Avec une direction lente (0,4 rad/s), partir roues encore de l'autre côté
écartait le robot simulé de 37 cm au pire sur 41 trajets ; roues mises à l'arrêt, 6 cm.

Mesuré le 3 déc. 2026 sur un Patrol simulé (direction limitée à 0,6 rad/s, vitesse en
retard de 0,25 s, pose vieille de 0,15 s et bruitée de 1 cm), 41 trajets, à 0,4 m/s :
l'écart au trajet passe de 8,8 cm en moyenne des pires (15,5 au pire) à 1,6 cm (6,1), et
la marge la plus faible entre le corps et un obstacle de −9,7 cm (le robot touchait) à
+3,5 cm ; à 0,8 m/s, 2,2 cm (7,8) et +3,4 cm. Avant, la courbure était moyennée sur un
mètre pour adoucir des trajets en dents de scie, et le robot coupait chaque virage. Rien
de cela n'est encore roulé sur le vrai robot.

Les arrêts du § 3 valent aussi, avec deux différences :

- ce qui gêne est cherché dans le sens de la marche, donc derrière le robot quand il
  recule, et le long du trajet : le corps (un rectangle de la largeur du couloir) est posé
  tous les 0,1 m sur la suite de la branche, à partir de la pose réelle du robot. Sur une
  ligne droite c'est le couloir du § 3. Dans un virage, ce couloir droit regardait à
  l'extérieur, où le robot ne va pas, et pas à l'intérieur, où passe son flanc ; près de
  la main courante d'une balustrade vitrée, son coin accrochait la rampe dès que le cap
  n'était pas parallèle (le Patrol, 3 déc. 2026 : retours à 0,35–0,42 m de l'axe, 1,1 à
  1,2 m devant, « Obstacle devant » dans une allée libre). Le couloir s'arrête à la fin
  de la branche, où le robot s'arrête ;
- ce qui reste 3 s sur le passage est marqué là où sont les retours (un disque de 0,15 m
  par carré de 0,1 m qui en contient) et non plus par un disque de 0,4 m autour de leur
  milieu : avec les 0,45 m gardés aux obstacles, ce disque interdisait 0,85 m et fermait
  une allée de 2 m pour une rampe frôlée. Une marque tombe dès que le robot qui l'a
  posée, resté à moins de 0,5 m de là, n'y voit plus rien pendant 2 s (une personne
  partie) ; sinon à son échéance (15 s, 2 min pour ce qui ne bouge pas) ;
- un robot coincé ne recule pas à l'aveugle : l'endroit est marqué, son trajet
  abandonné, et le suivant part d'où il est, en arrière si c'est la sortie.

Réglages, sur le robot dans `robots.json` :

| Clé | Défaut | Rôle |
|---|---|---|
| `steering` | (aucun) | `"ackermann"` : robot voiture |
| `turn_radius_m` | 1,6 | rayon de braquage des trajets, au centre de l'essieu arrière |
| `full_lock_radius_m` | `turn_radius_m` | le plus petit rayon que fait le châssis (1,31 m pour le Hunter 2.0) : la marge entre les deux sert aux corrections |
| `axle_to_centre_m` | 0,325 | distance de l'essieu arrière au milieu du robot. La pose que reçoit l'exploration est celle du milieu : sur le Patrol, dont le `base_link` est sous l'essieu arrière, `base_to_centre_m` fait le décalage à l'entrée |
| `reverse_speed_mps` | 0,25 | vitesse en marche arrière |
| `steer_at_rest` | non | le pilote du châssis lit (0, angle) comme un angle de braquage à l'arrêt : les roues sont mises avant chaque branche. Demande `wheelbase_m` |
| `wheelbase_m` | (aucun) | empattement (0,65 m pour le Hunter 2.0), pour passer d'une courbure à un angle de braquage |
| `body_circles_m` | un cercle, au milieu | centres des cercles qui couvrent le corps, en mètres devant l'essieu arrière (Patrol : −0,02, 0,21, 0,44 et 0,67). Chaque pose d'un trajet doit avoir tous ses cercles sur des cellules libres |

`body_radius_m` (gabarit du robot, 0,40 pour le Patrol) est le rayon de ces
cercles : la carte tient alors les obstacles à `body_radius_m` + `safety_m` (0,45 m pour
le Patrol : 0,40 + 0,05 depuis le 3 déc. 2026 ; 0,50 m avec les 0,10 m du gabarit
`hunter_2`, en retirant `safety_m` de son entrée dans `robots.patrol.json`) au
lieu de `robot_radius_m` + `safety_m` (0,90 m). Un seul cercle autour du milieu d'un robot
long de 0,98 m et large de 0,745 m demande 0,9 m de chaque côté : dans l'allée de 2 m où le
Patrol se trouvait le 2 décembre 2026, aucune zone à explorer n'était atteignable (4 m² de
terrain libre autour de lui) ; avec 0,70 m, 15 m² et les deux bouts de l'allée. Quatre
cercles de 0,40 m couvrent le châssis roues droites (vérifié par un test) ; à fond de
braquage le coin d'une roue avant dépasse de 5 cm (0,449 m de l'axe), pris sur `safety_m` :
avec 0,05 m il ne reste alors aucune marge à cet endroit. Les trois cercles de 0,45 m
d'avant couvraient les roues braquées et tenaient les obstacles à 0,55 m : l'allée la plus
étroite que le planificateur franchit (simulée, cases de 12,5 cm) passe de 1,25 m à 1,0 m
entre obstacles, et sur la carte réelle du hall le terrain atteignable de 65 à 81 m². `robot_radius_m` garde ses autres usages : terrain parcouru, longueur
du couloir surveillé devant le robot, distance entre robots ; la largeur de ce couloir est
`width_m` / 2 + `safety_m` quand `width_m` est donné.
Réglage de robots voiture seulement : un robot qui tourne sur place suit le plus court
chemin de la grille, pensé pour un seul cercle.

Limites connues : le corps est un cercle, pas un rectangle ; les trajets sont faits
d'arcs à braquage nul ou maximal, sans transition (à 0,4 m/s le braquage a le temps de
suivre) ; rien n'a encore roulé sur le vrai robot.

## 5. Sécurité

- Aucun mouvement sans `"explore": true` et un robot commandable, ni avant
  `start()` (bouton Explorer) ou `goto()` (un point donné à la main, pour ce robot
  seulement). `"autostart": true` — utilisé par la démo seulement — démarre dès que
  la première carte existe.
- Un robot à l'arrêt reçoit des zéros pendant une seconde et demie, puis plus rien :
  le programme ne parle qu'aux robots qu'il conduit, pour laisser la main à un autre
  contrôleur.
- **Le simulateur garde la dernière commande reçue** (mesuré : le robot continue de
  rouler quand on cesse d'émettre). `deadman.py` tourne dans un processus séparé,
  nourri par la boucle de conduite : si elle se tait plus de 1,5 s ou si le
  programme meurt pendant qu'il conduit, il envoie des vitesses nulles aux robots
  commandés par Zenoh.
- **Le Patrol** (ROS) : si le programme meurt en conduisant, `nav_vel` se tait,
  twist_mux lâche l'entrée après 0,5 s et le châssis s'arrête.
- `radius_m` borne l'exploration et les rondes autour du point de départ, ou de
  `origin` s'il est donné. Il ne borne pas un ordre donné à la main : c'est
  l'opérateur qui choisit le point, et le robot ne roule de toute façon que sur du
  terrain connu et libre.

## Réglages (`"exploration"` dans `robots.json`)

| Clé | Défaut | Rôle |
|---|---|---|
| `speed_mps`, `turn_rps` | 0,8 ; 0,8 | vitesse d'avance et de lacet maximales (`turn_rps` : robots qui pivotent seulement) |
| `radius_m` | 60 | rayon maximal autour du départ |
| `origin` | départ du premier robot | centre de ce rayon, `[x, y]` |
| `patrol` | non | rondes une fois l'exploration finie : les robots retournent voir ce qui s'est réchauffé |
| `revisit_heat` | 0,5 | rondes : un sol vaut le retour à partir de cette importance revenue (1 : jamais regardé) |
| `revisit_m` | 40 | rondes : mètres de trajet que vaut un endroit entouré de sol réchauffé |
| `revisit_retry_s` | 120 | rondes : un endroit qu'un robot n'a pas pu atteindre est laissé de côté ce temps-là, et ce qui est à moins de 3 m de lui |
| `robot_radius_m`, `safety_m` | 0,6 ; 0,15 | cercle du robot et marge autour des obstacles |
| `max_slope_deg` | 22 | pente maximale |
| `zone_m`, `separation_m` | 4 ; 6 | taille des zones, distance entre objectifs |
| `inspect_radius_m` | 3 | rayon tenu pour inspecté autour du trajet |
| `patience_s` | 25 | temps sans progrès avant abandon d'une zone, ou d'un point donné à la main |
| `absent_after_s` | 10 | un robot sans scan depuis ce temps ne compte plus pour les autres : son corps n'est plus retiré de leur carte (leur LiDAR dit ce qui s'y trouve), l'endroit où il était ne barre plus leurs trajets, il ne réserve plus de zone. Sa carte reste. Vu le 3 déc. 2026 : le Scout muet à côté du départ du Patrol, et le Patrol arrêté devant un disque de 1,3 m que la carte montrait libre |
| `goto_tolerance_m` | 0,4 | distance à laquelle un robot envoyé à la main s'arrête de son point |
| `local_scans`, `local_radius_m` | 15 ; 10 | vue de chaque robot : nombre de ses derniers scans qui la font, et rayon autour de lui ; rayon 0 : la carte commune seule |
| `standing_s` | 3 | carte commune : ce qu'un robot a vu tenir quelque part y figure ce temps-là après son dernier retour ; ensuite seul ce qui est resté 2 s est gardé |
| `recheck_s` | 20 | période de comparaison des cartes entre robots |
| `autostart` | non | part sans attendre le bouton (démo) |
| `sectors` | une zone à identifier autour du départ | zones connues, à identifier et points clés (« Secteurs ») : `{"front": ligne, "areas": [...], "pull_m": 40, "identified": 0.8, "warm_s": 120, "look_m": 10}`. Sans `areas`, seuls les réglages sont pris (`{"warm_s": 300}`) |
| `priority_m` | 25 | mètres de trajet que vaut un point d'importance d'une zone ; 0 : l'importance ne joue pas |

Les autres (`gain_weight`, `rival_weight`, `sticky_m`, `lookahead_m`…) sont
commentés dans `DEFAULTS`, en tête de `explore.py`.

## Ce qui a été observé

Avant les robots voiture :

- Démo (`campus`, trois robots) : environ 4 100 m² explorés en deux minutes et demie.
- Simulation Isaac (deux robots) : l'enclos exploré à environ 1 200 m², chacun de
  son côté, cartes cohérentes entre elles.

Robots voiture, tout en simulation, le 2 décembre 2026 :

- `robots.demo.car.json` (`campus`, trois robots voiture à 0,5 m/s) : les 4 200 m² explorés en
  4 min 20 s, sans robot coincé ni zone abandonnée faute de manœuvre. 181 recherches de
  trajet, 6 ms en général et 350 ms au pire sur un PC, 4 trajets avec une marche arrière.
- Un robot voiture seul dans la cour (`yard`) : 1 130 m² en 2 min 40 s.
- Un faux Patrol sur ROS (nuage 16 nappes d'un lidar monté à l'envers, `tf`, commandes
  reçues sur `nav_vel`, modèle du Hunter) : 45 m parcourus en 2 min 30 s, une marche
  arrière, jamais hors trajet.
- Avec les robots d'origine (qui pivotent, 1,2 m/s), la démo 1 explorait environ
  4 100 m² en deux minutes et demie.
