"""The map of a robot, handed from one Optimus to another.

A robot's own computer builds its map next to its lidar: the cloud never leaves it (the
Patrol's VLP-16 gives 34 Mbit/s, more than its WiFi carries). To fuse the maps of several
robots, another Optimus (a laptop that reaches them all) shows that robot as one of its
own, without its scans: it asks the first one for what the map is made of.

- `export(worker, ...)`: the answer of GET /api/shared/<robot id> on the Optimus that
  builds the map: the elevation columns (the rows `Explorer.plan` reads from a robot of
  its own), the robot's pose, its trail and where its floor is missing. With `since`, only
  the columns looked at since then: a column changes only when its robot looks at it.
- `RemoteWorker`: a robot with `"source": "remote"` in the scene of the Optimus that
  fuses. It polls that address and stands in `WORKERS` like any robot: the explorer fuses
  its columns with the others' (`build_map`), the page draws its map.

By default nothing is ever sent to the robot: only GET requests. With `"command": true`
in its entry, the orders given on the page of the fusing Optimus for that robot (explore,
stop, go to a point) are passed on to the Optimus that builds its map, which drives it as
if its own page had been clicked: the planning, the driving and every check on the live
scan stay next to the robot's lidar. That Optimus must list the fusing machine among its
operators (OPTIMUS_OPERATORS).

Its map is in the frame of its own odometry and is not moved here: the robots of the
fusing Optimus are set on it (the explorer's `recheck` takes it as the reference, see
`integrated`). A point of the common map is therefore the same point for that robot.

The Patrol parked in its hall holds 12 384 columns (3 Dec 2026). In simulation, the 5 800
columns a parked robot looks at make 34 KB every 2 s once the server has gzipped them.
"""
import gzip
import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from perception.native_backend import (COLUMN_FIELDS, SCORE, SLICE_AGE_FIELD, column_time)
from viewer.light import unpack_cloud
from viewer.stream_worker import RobotWorker

GROUND_FIELD, WEIGHT_FIELD, TOP_FIELD, STAMP_FIELD, FOUND_AGO_FIELD = 2, 3, 5, 6, 8
HEIGHT_STEP_M = 0.01     # heights are sent rounded to this, and durations to AGE_STEP_S:
AGE_STEP_S = 0.1         # equal numbers pack several times better than the noise below them
POLL_PERIOD_S = 2.0      # the columns, the pose and the trail
MAP_PERIOD_S = 10.0      # the cloud of the map, for the page only (0.5 MB for the Patrol's hall)
TIMEOUT_S = 4.0
OFFSET = 1 << 20         # column indices are packed in one integer (within +-130 km)


def packed_keys(rows):
    """One integer for the column (x index, y index) of each row."""
    index = rows[:, :2].astype(np.int64)+OFFSET
    return index[:, 0]*(2*OFFSET)+index[:, 1]


def export(worker, score=SCORE, since=None, epoch=None, task=None, placed=True):
    """(bytes, length of the JSON at their start): a robot's map for another Optimus.
    task: what the robot is doing (exploration/explore.py, Task.public), if it is driven here.
    placed: false while the robot waits to be put in the common frame (`beside`), or has
    lost it: its map then lies somewhere else, and no column is sent. `moved` counts the
    times the whole map was moved here (placed, then refined): the asker's copy is void
    after each, as after another `epoch`.

    After the JSON, the columns as float32, field after field (`count` values of the x
    index, then of the y index...). `since` and `epoch` are what the asker already has:
    the newest column time it received, of which generation of the map. When that
    generation is still the one here, only the columns looked at since are sent
    (`full` false); otherwise all of them."""
    with worker.cache_lock:
        rows = worker.cache.columns(score)
        cell = worker.cache.elevation_cell
    watch = worker.floor_watch
    drops = [] if watch is None else np.round(watch.drops(), 3).tolist()
    now = time.monotonic()
    with worker.state_lock:
        latest_scan = worker.scan_stamp
        stamps = list(worker.trail_stamps)
        trail = list(worker.trail)
        meta = dict(id=worker.config['id'], name=worker.config['name'], epoch=worker.epoch,
                    version=worker.metrics['processed_scans'], cell_m=cell, pose=worker.pose,
                    error=worker.error, score=score, placed=bool(placed), moved=worker.map_moves,
                    scan_age_s=None if worker.completed_at is None else round(now-worker.completed_at, 3))
        current = worker.cache_epoch == worker.epoch
    if not current or not placed:
        rows = rows[:0]                      # the odometry started over: that map is being dropped
    ages = None
    if latest_scan is not None and len(stamps) == len(trail):
        ages = [round(max(0.0, latest_scan-stamp), 2) for stamp in stamps]
    full = since is None or epoch != meta['epoch']
    # The clock of the columns: the time of the newest look, which the next request gives back.
    latest = float(rows[:, STAMP_FIELD].max()) if len(rows) else None
    if not full:
        rows = rows[rows[:, STAMP_FIELD] > since]
    # Neighbours side by side: their heights and times are alike, and gzip (the server's,
    # for another machine) then packs the answer about twice smaller.
    rows = rows[np.argsort(packed_keys(rows))]
    rows[:, GROUND_FIELD] = np.round(rows[:, GROUND_FIELD]/HEIGHT_STEP_M)*HEIGHT_STEP_M
    rows[:, TOP_FIELD] = np.round(rows[:, TOP_FIELD]/HEIGHT_STEP_M)*HEIGHT_STEP_M
    for field in (FOUND_AGO_FIELD, SLICE_AGE_FIELD):
        rows[:, field] = np.round(rows[:, field]/AGE_STEP_S)*AGE_STEP_S
    meta.update(full=full, latest=latest, count=len(rows), fields=rows.shape[1], trail=trail,
                trail_ages=ages, drops=drops, task=task)
    header = json.dumps(meta).encode()
    return header+np.ascontiguousarray(rows.T).tobytes(), len(header)


def read(body, header_bytes):
    """(meta, rows N×fields float32) of an answer of `export`."""
    meta = json.loads(body[:header_bytes])
    values = np.frombuffer(body[header_bytes:], dtype=np.float32)
    rows = values.reshape(meta['fields'], meta['count']).T.copy()
    return meta, rows


def fetch(url):
    """(headers, body) of a GET; the body unzipped unless it is a packed cloud, which
    `unpack_cloud` unzips itself."""
    request = urllib.request.Request(url, headers={'Accept-Encoding': 'gzip'})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as answer:
        headers, body = answer.headers, answer.read()
    if headers.get('Content-Encoding') == 'gzip' and not headers.get('X-Packed'):
        body = gzip.decompress(body)
    return headers, body


def post(url, payload):
    """The JSON answer to a JSON POST."""
    request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as answer:
        return json.loads(answer.read())


# What the page shows of a robot driven elsewhere before its Optimus has said what it does.
NO_TASK = dict(status='waiting', kind='explore', text='En attente de son Optimus', goal=None, path=[],
               remaining=0.0, v=0.0, w=0.0, manual=None, busy=False)


class MapMirror:
    """The copy of a remote robot's map, with what a worker and the explorer ask of a
    robot's cache (perception/native_backend.py, SpatialCache). Its worker's cache_lock
    guards it."""

    def __init__(self, config):
        self.elevation_cell = float(config.get('elevation_cell_m', 0.25))
        # What a worker's status tells of its cache: the values of the scene, for the page.
        self.radius = config.get('cache_radius_m', 30.0)
        self.voxel = config.get('voxel_m', 0.05)
        self.prediction_voxel = config.get('prediction_voxel_m', 0.2)
        self.history_seconds = float(config.get('history_seconds', 10.0))
        self.window = int(config.get('history_max_scans', 120))
        self.latch = bool(config.get('latch_labels', True))
        self.keys = np.empty(0, dtype=np.int64)                      # packed (x, y), sorted
        self.rows = np.empty((0, COLUMN_FIELDS), dtype=np.float32)   # as the robot sent them
        self.as_of = np.empty(0, dtype=np.float64)    # the robot's column time when each row came
        self.latest = None       # the robot's newest column time
        self.shift_s = 0.0       # from the robot's column times to the ones of this program
        self.points = np.empty((0, 4), dtype=np.float32)             # the cloud of the map
        self.drop_cells = np.empty((0, 2))

    def merge(self, rows, latest, scan_age_s):
        """Take in columns that the robot looked at, as of its column time `latest`, its
        last scan being `scan_age_s` old."""
        if latest is None:
            return
        self.latest = latest
        # The robot's last look, placed on this program's clock by its age: the two
        # computers need not agree on the date (a Jetson without a clock battery).
        self.shift_s = column_time(time.time())-(scan_age_s or 0.0)-latest
        if len(rows) == 0:
            return
        keys = packed_keys(rows)
        order = np.argsort(keys)
        keys, rows = keys[order], rows[order]
        place = np.searchsorted(self.keys, keys)
        known = place < len(self.keys)
        known[known] = self.keys[place[known]] == keys[known]
        self.rows[place[known]] = rows[known]
        self.as_of[place[known]] = latest
        if known.all():
            return
        new = ~known
        self.keys = np.insert(self.keys, place[new], keys[new])
        self.rows = np.insert(self.rows, place[new], rows[new], axis=0)
        self.as_of = np.insert(self.as_of, place[new], latest)

    def columns(self, score=SCORE):
        """The rows of SpatialCache.columns, as the robot computed them (with its own
        `score`), on this program's clock."""
        rows = self.rows.copy()
        if len(rows) == 0:
            return rows
        # A column the robot has not looked at since it was sent: what it found there is
        # that much older now.
        waited = (self.latest-self.as_of).astype(np.float32)
        rows[:, FOUND_AGO_FIELD] += waited
        rows[:, SLICE_AGE_FIELD] += waited
        rows[:, STAMP_FIELD] = self.rows[:, STAMP_FIELD].astype(np.float64)+self.shift_s
        return rows

    def elevation(self):
        """As SpatialCache.elevation: x index, y index, ground height, top."""
        return np.ascontiguousarray(self.rows[:, [0, 1, GROUND_FIELD, TOP_FIELD]])

    def snapshot(self):
        """As SpatialCache.snapshot: (points x, y, z, class; how many of each class)."""
        counts = np.bincount(self.points[:, 3].astype(np.int64), minlength=4)[:4]
        return self.points, counts.tolist()

    def ground_at(self, xy, radius=1.0):
        """Height of the ground around each (x, y), NaN where the robot saw none."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        output = np.full(len(xy), np.nan, dtype=np.float32)
        seen = ~np.isnan(self.rows[:, GROUND_FIELD]) & (self.rows[:, WEIGHT_FIELD] > 0)
        centres = (self.rows[seen, :2]+0.5)*self.elevation_cell
        heights, weights = self.rows[seen, GROUND_FIELD], self.rows[seen, WEIGHT_FIELD]
        for index, point in enumerate(xy):
            near = np.hypot(centres[:, 0]-point[0], centres[:, 1]-point[1]) <= radius
            if near.any():
                output[index] = np.average(heights[near], weights=weights[near])
        return output

    def drops(self):
        """Where the robot found its floor missing (perception/floor_watch.py), N×2."""
        return self.drop_cells

    def clear_columns(self, cells, stamp):
        """Another robot saw these columns clear since: the fused map already says so
        (fuse_columns keeps the newest look); this copy stays what the robot sent."""

    def close(self):
        pass


class RemoteWorker(RobotWorker):
    """A robot whose map is built by another Optimus. Scene keys: `url` (that Optimus, for
    example "http://192.168.13.22:8090"), `remote_id` (the robot's id there, by default
    the same as here), `poll_s`, `map_poll_s` (0: the cloud of its map is never asked for)."""

    def __init__(self, config, pool):
        config.setdefault('frame', 'distant')
        self.address = config['url'].rstrip('/')
        self.remote_name = config.get('remote_id', config['id'])
        self.remote_id = urllib.parse.quote(self.remote_name)
        self.can_order = bool(config.get('command'))    # orders given here are passed on to its Optimus
        self.remote_task = None       # what its Optimus says the robot is doing
        self.remote_epoch = None
        self.remote_moved = None      # times its Optimus had moved its whole map, at the last answer
        self.cursor = None            # newest column time received
        self.map_version = 0
        self.map_asked_at = None
        self.cloud_version = None     # version of the cloud of the map held
        super().__init__(config, pool)
        self.floor_watch = self.cache

    def new_cache(self):
        return MapMirror(self.config)

    def reanchor(self, move, text):
        """Its map belongs to the Optimus that builds it: never moved here."""
        self.note('carte distante : pas de recalage ici')

    def reset_map(self):
        """« Effacer la carte » clicked here. This robot's map and trail belong to the
        Optimus that builds them: with `"command": true` that Optimus is asked to start its
        own again (its "reset": every map it holds, and what it remembered of them). Without
        it only the copy here is dropped, and the same map and trail come back with the
        next answer."""
        super().reset_map()
        if not self.can_order:
            return
        with self.state_lock:
            was_busy = bool((self.remote_task or {}).get('busy'))
        self.order('reset')
        if not was_busy:
            # A wiped map must not set a robot in motion. An Optimus older than 4 Dec 2026
            # takes a "park" back at its reset, and its robot leaves if its exploration was
            # left active: said again here, it stays where it stands.
            self.order('park')

    def order(self, action, **details):
        """Pass an order on to the Optimus that drives this robot: 'explore', 'park',
        'goto' (x, y: the common frame is this robot's own), 'release' or 'reset' (its
        maps start again); the answer of POST /api/explore there. False when this scene may
        not command the robot (`"command": true`), or when that Optimus refuses or does not
        answer."""
        if not self.can_order:
            return False
        payload = dict(action=action, robot=self.remote_name, **details)
        try:
            try:
                answer = post(f'{self.address}/api/explore', payload)
            except OSError:
                # Once more: a WiFi that drops one request, and the same order twice does no harm.
                answer = post(f'{self.address}/api/explore', payload)
        except (OSError, ValueError) as error:
            self.note(f'ordre « {action} » non transmis : {error}')
            return False
        done = bool(answer.get('ok'))
        exploration = answer.get('exploration') or {}
        task = exploration.get('robots', {}).get(self.remote_name)
        if task is not None and done:
            # Until its Optimus says so itself (the next `poll`): an order to go may move it.
            busy = action in ('explore', 'goto') or (action == 'release' and bool(exploration.get('active')))
            with self.state_lock:
                self.remote_task = dict(task, busy=busy)
        return done

    def task_status(self):
        """What the robot is doing, as its Optimus tells it (Task.public over there)."""
        with self.state_lock:
            return dict(self.remote_task or NO_TASK)

    def snapshots(self):
        """Nothing to copy for the page: `poll` fills what it shows."""

    def run(self):
        # The reference of the explorer's map comparison is the robot with most scans in
        # its map: always this one, whose map cannot be moved here.
        self.integrated = math.inf
        while self.running:
            started = time.monotonic()
            if self.cache_epoch != self.epoch:
                self.forget()
            try:
                self.poll()
                self.poll_cloud()
            except (OSError, ValueError, KeyError) as error:
                with self.state_lock:
                    self.error = f'Carte distante injoignable : {error}'[:250]
            wake = started+self.config.get('poll_s', POLL_PERIOD_S)
            while self.running and time.monotonic() < wake:
                time.sleep(0.05)

    def forget(self):
        """Start again from an empty copy (the robot's map restarted, or a reset here)."""
        with self.cache_lock:
            self.cache = self.floor_watch = MapMirror(self.config)
            self.cache_epoch = self.epoch
            self.remote_epoch = self.remote_moved = self.cursor = self.cloud_version = self.map_asked_at = None
            with self.state_lock:
                self.remote_task = None
                self.map_bytes = self.elevation_bytes = b''
                self.map_epoch = self.epoch
                self.map_version = 0
                self.pose = None
                self.trail, self.trail_stamps = [], []
                self.error = 'En attente de la carte distante'

    def poll(self):
        """Ask for the columns looked at since the last answer, the pose and the trail."""
        url = f'{self.address}/api/shared/{self.remote_id}?score={self.config.get("obstacle_score", SCORE)}'
        if self.cursor is not None:
            url += f'&since={self.cursor!r}&epoch={self.remote_epoch}'
        headers, body = fetch(url)
        meta, rows = read(body, int(headers['X-Metadata-Bytes']))
        if abs(meta['cell_m']-self.cache.elevation_cell) > 1e-6:
            raise ValueError(f"cases de {meta['cell_m']} m là-bas, de {self.cache.elevation_cell} m ici "
                             f"(elevation_cell_m)")
        if meta.get('placed') is False:
            # Its Optimus has not put it in the common frame (or it lost it): what it maps
            # lies somewhere else for now, and nothing of it is used here.
            if self.cursor is not None or self.pose is not None:
                self.restart()
                return
            with self.state_lock:
                self.error = 'Pas encore placé dans le repère commun par son Optimus'
            return
        moved = meta.get('moved', 0)
        started_over = self.remote_epoch is not None and meta['epoch'] != self.remote_epoch
        if started_over or (self.remote_moved is not None and moved != self.remote_moved):
            self.restart()              # its map started over, or was moved: so does this copy, at the next turn
            return
        self.remote_epoch, self.remote_moved = meta['epoch'], moved
        if meta['latest'] is not None:
            self.cursor = meta['latest']
        now = time.monotonic()
        with self.cache_lock:
            self.cache.merge(rows, meta['latest'], meta['scan_age_s'])
            self.cache.drop_cells = np.asarray(meta['drops'], dtype=np.float64).reshape(-1, 2)
            elevation = self.cache.elevation().tobytes()
        ages = meta['trail_ages']
        with self.state_lock:
            self.pose = meta['pose']
            self.trail = meta['trail']
            self.remote_task = meta.get('task')
            # trail_ages (exploration/explore.py) reads the ages back as scan_stamp-stamp.
            self.trail_stamps = None if ages is None else [-age for age in ages]
            self.scan_stamp = 0.0
            self.elevation_bytes = elevation
            self.metrics['received_scans'] = self.metrics['processed_scans'] = meta['version']
            self.metrics['elevation_cells'] = len(self.cache.keys)
            self.metrics['remote_kb'] = round(len(body)/1024, 1)
            self.metrics['remote_columns'] = meta['count']
            if meta['scan_age_s'] is not None:
                self.source_received_at = self.completed_at = now-meta['scan_age_s']
            self.error = meta['error']

    def poll_cloud(self):
        """The cloud of the robot's map, for the page: asked for now and then, and
        taken only when it has changed."""
        period = self.config.get('map_poll_s', MAP_PERIOD_S)
        now = time.monotonic()
        if not period or (self.map_asked_at is not None and now-self.map_asked_at < period):
            return
        self.map_asked_at = now
        headers, body = fetch(f'{self.address}/api/cloud/{self.remote_id}/map')
        version = headers.get('X-Version')
        if version == self.cloud_version or int(headers.get('X-Epoch', 0)) != self.remote_epoch:
            return
        if headers.get('X-Packed'):
            origin = [float(value) for value in headers['X-Origin'].split(',')]
            cloud = unpack_cloud(body, origin)
        else:
            cloud = np.frombuffer(body, dtype=np.float32).reshape(-1, 4)
        self.cloud_version = version
        with self.cache_lock:
            self.cache.points = cloud
            counts = self.cache.snapshot()[1]
        with self.state_lock:
            self.map_bytes = cloud.tobytes()
            self.map_version += 1
            self.map_epoch = self.epoch
            self.metrics['map_points'] = len(cloud)
            self.metrics['counts'] = counts
