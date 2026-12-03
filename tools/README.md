# tools — outils en ligne de commande

À lancer depuis la racine du projet.

| Outil | Usage |
|---|---|
| `install_dependencies.py` | `python3 tools/install_dependencies.py` — télécharge SciPy et le client Zenoh (versions figées, empreintes vérifiées) dans `vendor/`. Le Python du système n'est pas modifié. |
| `beside_from_scene.py` | `python3 tools/beside_from_scene.py robots.duo.json http://192.168.14.55:8094` — écrit dans la scène où le robot placé par `beside` se trouve à l'instant par rapport à l'autre, lu dans la scène qui tourne (un GET). À lancer robots arrêtés avant chaque relance de la scène ; refuse tant qu'un robot roule ou que les cartes ne sont pas d'accord. |
| `capture_scans.py` | `python3 -m tools.capture_scans sim-husky 60 capture.pkl` — enregistre 60 s de scans d'un robot Zenoh avec leurs poses. |
| `evaluate_detection.py` | `python3 -m tools.evaluate_detection` — mesure sol, dynamique et suivi sur trois scènes simulées étiquetées ; `--all` ajoute les anciennes méthodes ; `--replay capture.pkl` rejoue un enregistrement réel (sans étiquettes). |
| `evaluate_watch.py` | `python3 -m tools.evaluate_watch 300` — joue la démo 2 sans navigateur pendant 300 s et compare la surveillance à la vérité du monde simulé : temps en vue, temps suivi et identité donnée à chaque personne, contacts qui n'étaient personne. |
| `evaluate_exploration.py` | `python3 -m tools.evaluate_exploration 300 [robots.demo.json] [--save dossier]` — joue une démo sans navigateur, laisse les robots explorer et compare la carte de traversabilité à la vérité du monde simulé : faux obstacles, fausses pentes, sol libre perdu et, dans l'autre sens, objets fixes troués (cellules d'un mur ou d'un tronc que la carte ne montre pas, dont celles qu'elle donne pour libres), sur la carte commune puis sur la vue des robots autour d'eux ; mémoire, retard du LiDAR, temps passé dans chaque état ; à la fin, où sont les cellules fausses (trajet des objets mobiles, trace d'un robot, ailleurs). |
| `record_video.py` | `python3 tools/record_video.py http://127.0.0.1:8091 sortie.mp4 [vitesse] [secondes] [--reset]` — vidéo accélérée de la page, par Firefox sans écran et GStreamer. |
| `check_browser.py` | `python3 tools/check_browser.py [capture.png] [http://127.0.0.1:8091] [attente en s]` — ouvre la page dans Firefox sans écran, actionne les commandes, échoue sur une erreur JavaScript. |
| `validate_stream.py` | `python3 tools/validate_stream.py 30 http://localhost:8091` — vérifie que chaque scan reçu est compté : traité, en attente, écarté pour retard ou en erreur. |
| `check_shaders.cpp` | Compile et lie une paire de shaders sur le GPU (EGL sans écran) : `g++ tools/check_shaders.cpp -o check_shaders -lEGL -lGLESv2`. |

`record_video.py` et `check_browser.py` pilotent un Firefox lancé à part :

```bash
firefox --headless --marionette --no-remote --profile "$PWD/browser-profile" &
```

Ce Firefox n'a pas WebGL : la page y utilise son rendu logiciel de secours.
`browser-profile/` n'est pas versionné.
