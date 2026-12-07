"""Full-scan receiver (ROS 2 and Zenoh robots, the demo) with a spatial dynamic cache and binary UI.

Read-only, except for the robots that robots.json opens to exploration
(exploration/explore.py).

With `"host": "0.0.0.0"` the site is open to the local network. The machine that
runs it may command (start, stop, reset, send a robot to a point), and so may the addresses listed in the
OPTIMUS_OPERATORS environment variable (the operator's laptop, when the site runs
on a robot computer without a screen). The others are spectators. Every machine
but the one that runs the site receives lighter clouds (viewer.stream_worker.LIGHT_*)
and no camera picture.

The semantic view (POST /api/semantic) runs a neural network on the processor of this
machine at each request: it is for those who may command, never for a spectator.

GET /api/shared/<robot id> hands a robot's map to another Optimus, which fuses it with
other robots' (a robot with `"source": "remote"` there, viewer/shared_map.py).

Four scenes, switched while running (POST /api/scene): "live", the robots of
robots.json; "irl", the physical robots of robots.irl.json, driven slowly and only
on request; "demo", the synthetic district of robots.demo.json; "camp", the
watch around a tent in a forest of robots.camp.json."""
import functools
import gzip
import json
import os
from pathlib import Path
import signal
import sys
import threading
import urllib.parse
import numpy as np
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import project
from bodies import load_scene, read_scene
from perception import semantic
from assistant.agent import Assistant
from assistant.openai_client import OpenAIError
from exploration.explore import Explorer
from surveillance.watch import Watch
from viewer.light import SEMANTIC_POINTS_MOST, STEP_M, pack_counts, packed_headers, thin_cloud
from viewer import shared_map
from viewer.stream_worker import RobotWorker, ground_pool, calculate_ground

ROOT = project.ROOT                    # configuration files
WEB = Path(__file__).parent / 'web'    # the page
SCENES = dict(live='robots.json', irl='robots.irl.json', demo='robots.demo.json', camp='robots.camp.json',
              front='robots.front.json')   # scene -> configuration file
LABELS = dict(live=('Direct', 'Les robots en direct'),
              irl=('IRL', 'Les robots physiques, en direct — ils ne bougent que sur ordre'),
              demo=('Démo 1', 'Démo 1 — un quartier simulé, trois robots l’explorent ; rien n’est envoyé aux vrais robots'),
              camp=('Démo 2', 'Démo 2 — un bivouac en forêt : trois robots font des rondes à 50 m autour de la tente '
                              'et repèrent qui s’en approche ; rien n’est envoyé aux vrais robots'),
              front=('Démo 3', 'Démo 3 — à gauche la zone alliée, déjà connue ; à droite la zone non identifiée : '
                               'trois robots l’explorent en commençant par ce qui compte le plus (portes, carrefour, '
                               'dépôt) ; rien n’est envoyé aux vrais robots'))
SCENE = None       # name of the scene being shown
WORKERS = {}       # its robots,
SOURCES = []       # their transports,
EXPLORER = None    # their exploration
WATCH = None       # and, if the scene has a post to guard, the watch around it
SCENE_LIST = []    # the scenes offered to the page
POOL = None
SWITCH = threading.Lock()
# Addresses of the network that may command, separated by spaces or commas. Empty: only
# the machine that runs the site.
OPERATORS = frozenset(os.environ.get('OPTIMUS_OPERATORS', '').replace(',', ' ').split())
PACKED_LAYERS = ('map', 'scan')   # clouds sent packed to the other machines (viewer/light.py)
SEMANTIC_GZIP_LEVEL = 1           # the fastest, as for the other answers
REMOTE_EXPLORE_EVERY = 2          # they get one exploration map in two (5 before gzip)


def connect(configs, pool):
    """One worker per robot; each robot names its transport with `source`.
    Returns ({robot id: worker}, [sources])."""
    WORKERS, SOURCES = {}, []
    ros = None
    for config in configs:
        if config.get('source') == 'remote':
            # Its map comes ready-made from the Optimus of its own computer (viewer/shared_map.py).
            WORKERS[config['id']] = shared_map.RemoteWorker(config, pool)
            continue
        worker = RobotWorker(config, pool)
        WORKERS[config['id']] = worker
        try:
            if config.get('source') == 'demo':
                from sources.demo_source import DemoSource
                source = DemoSource(config, worker)
                worker.lookup = source.lookup
                worker.source = source
                SOURCES.append(source)
            elif config.get('source', 'ros') == 'zenoh':
                from sources.zenoh_source import ZenohSource
                source = ZenohSource(config, worker)
                worker.lookup = source.lookup
                worker.source = source
                SOURCES.append(source)
            else:
                if ros is None:
                    from sources import ros_source
                    ros = ros_source.start()
                    SOURCES.append(ros)
                worker.lookup = ros.lookup
                worker.source = ros.attach(config, worker)
        except Exception as error:
            # A robot that cannot be reached stays listed with its reason; the
            # others keep running.
            if isinstance(error, ImportError) and error.name == 'rclpy':
                error = ('ROS 2 absent ici — lancer ./start.sh (Docker) pour ce robot, ou le '
                         'conteneur « optimus » du Patrol')
            worker.error = f'Source indisponible : {error}'[:250]
            print(f"{config['id']} : {worker.error}", flush=True)
    return WORKERS, SOURCES


def open_scene(name):
    """Start the robots and the exploration of a scene; they become the ones served."""
    global SCENE, WORKERS, SOURCES, EXPLORER, WATCH
    config = load_scene(ROOT/SCENES[name])     # each robot with the body of its model
    semantic.use_classes(config.get('semantic_classes', 'outdoor'))
    workers, sources = connect(config['robots'], POOL)
    explorer = Explorer(workers, config.get('exploration'))
    watch = Watch(workers, config['surveillance']) if config.get('surveillance') else None
    SCENE, WORKERS, SOURCES, EXPLORER, WATCH = name, workers, sources, explorer, watch
    return config


def scene_list():
    """What the page offers: [{id, label, title}]. A configuration file may name
    its own scene (`"label"`, `"title"`), as robots.json does for the simulator."""
    result = []
    for name, file in SCENES.items():
        label, title = LABELS[name]
        try:
            config = read_scene(ROOT/file)
            label, title = config.get('label', label), config.get('title', title)
        except (OSError, ValueError):
            pass
        result.append(dict(id=name, label=label, title=title))
    return result


def close_scene(workers, sources, explorer, watch):
    """Stop a scene for good: robots this program was driving are braked first."""
    explorer.close()
    if watch:
        watch.close()
    for worker in workers.values():
        worker.stop()
    for source in sources:
        try:
            source.close()
        except Exception as error:
            print(f'fermeture : {error!r}', flush=True)
    for world in {source.world for source in sources if hasattr(source, 'world')}:
        world.close()                     # a demo world stops with its robots


def switch_scene(name):
    """Leave the current scene for another one, without restarting the server."""
    with SWITCH:
        if name == SCENE:
            return True
        previous = (WORKERS, SOURCES, EXPLORER, WATCH)
        previous[2].stop()                # nothing of ours keeps moving during the change
        open_scene(name)
        close_scene(*previous)
        print(f'scène : {name}', flush=True)
        return True


# The assistant one talks to (assistant/agent.py): it gives orders to the robots of the
# scene being shown, through the exploration, as the buttons of the page do.
# OPTIMUS_ASSISTANT=0 turns it off: no button on the page, no /api/assistant (the Patrol,
# whose operator does not want it, 3 Dec 2026).
ASSISTANT_ON = os.environ.get('OPTIMUS_ASSISTANT', '1') != '0'
ASSISTANT = Assistant(ROOT/'.env.assistant', lambda: (WORKERS, EXPLORER, SCENE, SCENE_LIST), switch_scene,
                      env=(ROOT/'.env', ROOT.parent/'.env'))
AUDIO_MOST = 8 << 20       # bytes of one recording (a minute of speech is well under 1 MB)


class Handler(BaseHTTPRequestHandler):
    def local(self):
        """The request comes from the machine that runs the viewer: over the loopback,
        or to one of its own addresses from that same address (its browser opened
        on the network address of the site)."""
        peer = self.client_address[0]
        return peer in ('127.0.0.1', '::1', '::ffff:127.0.0.1') or peer == self.connection.getsockname()[0]

    def may_command(self):
        """The machine that runs the viewer, or an operator named in OPTIMUS_OPERATORS."""
        if self.local():
            return True
        return self.client_address[0] in OPERATORS

    def do_GET(self):
        path = self.path.split('?')[0]
        headers = {}
        # `spectator`: another machine, which gets the lighter data, operator or not.
        spectator = not self.local()
        accepts_gzip = 'gzip' in self.headers.get('Accept-Encoding', '')
        already_gzip = False
        WORKERS, EXPLORER, WATCH, scene = (globals()[name] for name in ('WORKERS', 'EXPLORER', 'WATCH', 'SCENE'))   # one scene per request
        if path == '/api/state':
            exploration = EXPLORER.status()
            if spectator:      # the exploration map is renewed less often for spectators
                exploration['map_version'] -= exploration['map_version'] % REMOTE_EXPLORE_EVERY
            data = json.dumps(dict(robots=[worker.status(light=spectator) for worker in WORKERS.values()],
                                   exploration=exploration, watch=WATCH.status() if WATCH else None,
                                   viewer=dict(local=self.may_command(), light=spectator,
                                               assistant=ASSISTANT_ON), scene=scene,
                                   scenes=SCENE_LIST),
                              allow_nan=False).encode()
            content_type = 'application/json; charset=utf-8'
        elif path.startswith('/api/shared/'):
            # A robot's map for another Optimus, which fuses it with other robots'
            # (viewer/shared_map.py): ?since=<newest column time it has>&epoch=<of which map>
            worker = WORKERS.get(urllib.parse.unquote(path[len('/api/shared/'):]))
            if worker is None:
                self.send_error(404)
                return
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            try:
                score = int(query.get('score', [shared_map.SCORE])[0])
                since = float(query['since'][0]) if 'since' in query else None
                epoch = int(query['epoch'][0]) if 'epoch' in query else None
            except ValueError:
                self.send_error(400)
                return
            task = EXPLORER.tasks.get(worker.config['id'])
            # busy: the robot may be moving, for the "Arrêter" button of the Optimus that asks
            doing = dict(task.public(), busy=EXPLORER.busy(task.id)) if task else None
            placed = EXPLORER.misplaced(worker) is None
            data, header_bytes = shared_map.export(worker, score, since, epoch, doing, placed)
            headers = {'X-Metadata-Bytes': str(header_bytes)}
            content_type = 'application/octet-stream'
        elif path == '/api/explore/map':
            # ?robot=<id>: the map as that robot's body can drive it (exploration/explore.py)
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            data, version = EXPLORER.binary(query.get('robot', [None])[0])
            headers = {'X-Version': str(version-version % REMOTE_EXPLORE_EVERY if spectator else version)}
            content_type = 'application/octet-stream'
        elif path == '/api/explore/importance':
            # How much each square metre still to identify matters (exploration/sectors.py)
            data, version = EXPLORER.importance()
            headers = {'X-Version': str(version)}
            content_type = 'application/octet-stream'
        elif path.startswith('/api/camera/') or (path.startswith('/api/cloud/') and path.endswith('/rgb')):
            # What a robot's camera sees (RGB bytes, shrunk), or its map painted with it
            # (x, y, z, packed colour). Asking keeps the images coming for a few seconds.
            # Only on the machine that runs the site: raw pictures are too heavy for a network.
            parts = path.split('/')
            camera = getattr(getattr(WORKERS.get(parts[3]), 'source', None), 'camera', None)
            if camera is None or spectator:
                self.send_error(404)
                return
            if parts[2] == 'camera':
                frame = camera.preview()
                if frame is None:
                    self.send_response(204)      # no picture (yet): the viewer asks again
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    return
                data = frame[3]
                headers = {'X-Width': str(frame[0]), 'X-Height': str(frame[1]), 'X-Stamp': f'{frame[2]:.3f}'}
            else:
                data, version = camera.cloud()
                headers = {'X-Version': str(version), 'X-Epoch': str(WORKERS[parts[3]].epoch)}
                if f'since={version}' in self.path.partition('?')[2].split('&'):
                    data = b''                    # nothing new since the viewer's copy
            content_type = 'application/octet-stream'
        elif path.startswith('/api/cloud/'):
            parts = path.split('/')
            if len(parts) != 5 or parts[3] not in WORKERS or parts[4] not in ('map','scan','elevation'):
                self.send_error(404)
                return
            worker = WORKERS[parts[3]]
            layer = parts[4]
            if spectator and accepts_gzip and layer in PACKED_LAYERS:
                data, origin, version, epoch = worker.packed(layer)
                headers = packed_headers(origin)
                already_gzip = True
            else:
                data, version, epoch = worker.binary(layer, light=spectator)
            headers['X-Version'] = str(version)
            headers['X-Epoch'] = str(epoch)
            content_type = 'application/octet-stream'
        elif path in ('/api/assistant', '/api/assistant/models'):
            # Settings of the assistant (the key itself never leaves this machine) and the
            # models its key may use. For those who may command only.
            if not ASSISTANT_ON:
                self.send_error(404)
                return
            if not self.may_command():
                self.send_error(403)
                return
            try:
                answer = ASSISTANT.public() if path == '/api/assistant' else ASSISTANT.models()
            except OpenAIError as error:
                answer = dict(error=str(error))
            data = json.dumps(answer).encode()
            content_type = 'application/json; charset=utf-8'
        elif path in ('/', '/app.js', '/assistant.js', '/style.css', '/cloud_renderer.js'):
            name = 'index.html' if path == '/' else path[1:]
            data = (WEB / name).read_bytes()
            content_type = {'html':'text/html','js':'text/javascript','css':'text/css'}[name.split('.')[-1]]
            content_type += '; charset=utf-8'
        else:
            self.send_error(404)
            return
        # Binary floats avoid JSON conversion and are already compact: on the machine that
        # runs the site, only text is compressed, off the reception and inference paths.
        # Another machine is behind a network: its binary data is compressed too.
        is_text = content_type != 'application/octet-stream'
        compressed = accepts_gzip and not already_gzip and (is_text or spectator)
        if compressed:
            data = gzip.compress(data,compresslevel=1)
        self.send_response(200)
        self.send_header('Content-Type',content_type)
        self.send_header('Cache-Control','no-store')
        self.send_header('Vary','Accept-Encoding')
        self.send_header('Content-Length',str(len(data)))
        if compressed or already_gzip:
            self.send_header('Content-Encoding','gzip')
        for key,value in headers.items():
            self.send_header(key,value)
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):
            pass

    def do_POST(self):
        """/api/explore {"action": "start" | "stop" | "reset"}, {"action": "goto", "robot": id, "x": m, "y": m},
        {"action": "release" | "explore" | "park", "robot": id}, {"action": "home"} with or without "robot",
        /api/scene {"scene": "live" | "irl" | "demo" | "camp" | "front"} and
        /api/semantic {"robot": id, "since": revision the page has}.
        Only from the machine that runs the viewer, or from an operator's address."""
        path = self.path.split('?')[0]
        if path.startswith('/api/assistant/') and ASSISTANT_ON:
            return self.assistant_request(path)
        if path not in ('/api/explore', '/api/scene', '/api/semantic'):
            self.send_error(404)
            return
        if not self.may_command():
            self.send_error(403, 'Only the machine running the viewer or an operator may command')
            return
        # A page from another site cannot send JSON here without a preflight we never grant.
        if self.headers.get('Content-Type', '').split(';')[0].strip() != 'application/json':
            self.send_error(415)
            return
        try:
            body = json.loads(self.rfile.read(min(int(self.headers.get('Content-Length', 0)), 4096)) or b'{}')
            if path == '/api/semantic':
                worker = WORKERS.get(body['robot'])
                camera = getattr(getattr(worker, 'source', None), 'camera', None)
                if camera is None:
                    self.send_error(404, 'Camera unavailable')
                    return
                self.semantic_response(worker, camera, body.get('since'))
                return
            if path == '/api/scene':
                name = body.get('scene')
                if name not in SCENES:
                    raise KeyError(name)
                action = functools.partial(switch_scene, name)
            elif body.get('action') in ('goto', 'release', 'explore', 'park', 'gate'):
                # One robot: sent to a point of the map by hand, handed back to the fleet,
                # set to explore, stopped where it stands, or driven through the door it faces
                # (gate: a motion order, exploration/gate.py).
                robot = body['robot']
                if not isinstance(robot, str):
                    raise ValueError(robot)
                if body['action'] == 'goto':
                    action = functools.partial(EXPLORER.goto, robot, float(body['x']), float(body['y']))
                else:
                    action = functools.partial(getattr(EXPLORER, body['action']), robot)
            elif body.get('action') == 'home':
                # Back to where it started from: one robot, or every robot when none is named.
                robot = body.get('robot')
                if robot is not None and not isinstance(robot, str):
                    raise ValueError(robot)
                action = functools.partial(EXPLORER.home, robot)
            else:
                explorer = EXPLORER
                action = {'start': explorer.start, 'stop': explorer.stop, 'reset': explorer.reset}[body.get('action')]
        except (ValueError, KeyError, TypeError):
            self.send_error(400)
            return
        done = bool(action())
        data = json.dumps(dict(ok=done, scene=SCENE, exploration=EXPLORER.status()), allow_nan=False).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def assistant_request(self, path):
        """POST /api/assistant/settings {key, chat_model, stt_model, tts_model, voice, speak, language},
        /api/assistant/message {text, history} -> {reply, actions},
        /api/assistant/transcribe (the recording as the body, Content-Type audio/...) -> {text},
        /api/assistant/speech {text} -> MP3. For those who may command; the API key can
        only be set from the machine that runs the viewer (it would cross the network in clear)."""
        if not self.may_command():
            self.send_error(403, 'Only the machine running the viewer or an operator may command')
            return
        kind = self.headers.get('Content-Type', '').split(';')[0].strip()
        audio = path == '/api/assistant/transcribe'
        # Neither JSON nor audio can be sent here by a page of another site without a
        # preflight we never grant.
        if (not kind.startswith('audio/')) if audio else kind != 'application/json':
            self.send_error(415)
            return
        length = int(self.headers.get('Content-Length', 0))
        if length > (AUDIO_MOST if audio else 65536):
            self.send_error(413)
            return
        content_type, status = 'application/json; charset=utf-8', 200
        try:
            payload = self.rfile.read(length)
            if audio:
                data = json.dumps(dict(text=ASSISTANT.transcribe(payload, kind))).encode()
            else:
                body = json.loads(payload or b'{}')
                if path == '/api/assistant/settings':
                    if 'key' in body and not self.local():
                        self.send_error(403, 'The API key can only be set on the machine running the viewer')
                        return
                    data = json.dumps(ASSISTANT.update(body)).encode()
                elif path == '/api/assistant/message':
                    data = json.dumps(ASSISTANT.message(str(body['text']), body.get('history') or ())).encode()
                elif path == '/api/assistant/speech':
                    data, content_type = ASSISTANT.speech(str(body['text'])), 'audio/mpeg'
                else:
                    self.send_error(404)
                    return
        except OpenAIError as error:
            data, status = json.dumps(dict(error=str(error))).encode(), 502
            content_type = 'application/json; charset=utf-8'
        except (ValueError, KeyError, TypeError, AttributeError):
            self.send_error(400)
            return
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def semantic_response(self, worker, camera, since):
        """Answer of /api/semantic: UTF-8 JSON (state, legend, the mask as an indexed
        PNG), then the semantic cloud; X-Metadata-Bytes is the length of the JSON."""
        epoch = worker.epoch
        try:
            meta, cloud = camera.semantic_result(since)
        except Exception as error:
            meta, cloud = dict(status=f'Segmentation indisponible · {error}'), b''
        if WORKERS.get(worker.config['id']) is not worker or worker.epoch != epoch:
            meta, cloud = dict(status='Carte réinitialisée…', reset=True), b''
        meta['epoch'] = epoch
        # On the machine of the site: float32 rows (x, y, z, class), as upstream. Elsewhere
        # the answer crosses a network: fewer points, 16-bit counts, and gzip on the whole.
        light = not self.local() and 'gzip' in self.headers.get('Accept-Encoding', '')
        if light and cloud:
            thinned = thin_cloud(cloud, SEMANTIC_POINTS_MOST)
            cloud, origin = pack_counts(thinned)
            meta['packed'] = dict(origin=origin, step=STEP_M)
        header = json.dumps(meta, ensure_ascii=False).encode()
        data = header + cloud
        if light:
            data = gzip.compress(data, compresslevel=SEMANTIC_GZIP_LEVEL)
        self.send_response(200)
        self.send_header('Content-Type', 'application/octet-stream')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Metadata-Bytes', str(len(header)))
        self.send_header('Content-Length', str(len(data)))
        if light:
            self.send_header('Content-Encoding', 'gzip')
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self,*_):
        pass


def interrupt(*_):
    """SIGTERM ends like Ctrl-C: the robots get their zero command before the exit."""
    raise KeyboardInterrupt


if __name__ == '__main__':
    # A configuration given on the command line replaces robots.json; the file of
    # a demo starts directly in that demo.
    first = 'live'
    if len(sys.argv) > 1:
        first = next((name for name, file in SCENES.items() if file == sys.argv[1]), 'live')
        SCENES[first] = sys.argv[1]
    config = load_scene(ROOT/SCENES[first])
    POOL = ground_pool(config.get('ground_workers',3))
    warmups = [POOL.submit(calculate_ground,np.empty((0,3)),np.zeros(3),{})
               for _ in range(config.get('ground_workers',3))]
    for future in warmups:
        future.result()
    open_scene(first)
    SCENE_LIST = scene_list()
    port = int(os.environ.get('PORT', config['port']))   # PORT=8091 python3 server.py
    # OPTIMUS_HOST=<an address of this machine>: listen there instead of the scene's `host`,
    # for another Optimus that takes a robot's map from this one (/api/shared).
    host = os.environ.get('OPTIMUS_HOST') or config.get('host','127.0.0.1')
    server = ThreadingHTTPServer((host,port),Handler)
    # A killed viewer must not leave a robot driving on its last command.
    signal.signal(signal.SIGTERM, interrupt)
    print(f"LiDAR complet : http://localhost:{port}",flush=True)
    if host not in ('127.0.0.1', 'localhost'):
        print(f"Ouvert au réseau local en lecture seule (port {port})",flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        close_scene(WORKERS, SOURCES, EXPLORER, WATCH)
        POOL.shutdown(wait=False,cancel_futures=True)
