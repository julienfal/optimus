"""Loss-accounted reception, parallel ground preparation and ordered cache updates.

The worker is independent from the transport: a source (ROS 2, Zenoh or the demo) hands it
`Scan` objects and a `lookup(target, source, stamp)` giving the pose at scan time.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import queue
import threading
import time
import numpy as np
import project
from perception.consistency import Monitor, describe
from perception.floor_watch import FloorWatch
from perception.native_backend import SpatialCache
from perception.objects import Tracker
from sources.base import TransformUnavailable
from viewer.light import pack_cloud
from viewer.heatmap import HEAT_TIME_S, LOOK_RANGE_M, Heatmap, field


# What a viewer elsewhere on the network receives, so that a few spectators on
# Wi-Fi do not saturate it: the map capped and renewed slowly, the scan thinned.
LIGHT_MAP_POINTS = 150000
LIGHT_MAP_PERIOD_S = 3.0      # 8 s before the clouds were packed (viewer/light.py)
LIGHT_SCAN_STRIDE = 3


def moved_columns(rows, move, cell):
    """The rows of `SpatialCache.columns` after the whole map went through `move` (4×4),
    x and y in metres as `import_columns` takes them. A move that tilts the map (its
    floor brought onto another robot's) raises each column by what the tilt gives where
    it stands; about the vertical alone, every column rises by the same shift."""
    turn, shift = move[:3, :3], move[:3, 3]
    rows = rows.copy()
    ground = np.nan_to_num(rows[:, 2].astype(np.float64))     # a column without ground: as at height 0
    before = np.column_stack(((rows[:, :2]+0.5)*cell, ground))
    after = before @ turn.T+shift
    rise = after[:, 2]-before[:, 2]
    rows[:, :2] = after[:, :2]
    rows[:, 2] += rise
    rows[:, 5] += rise
    return rows


def carry(move, points, rotation, origin, pose):
    """A scan and its pose taken through a rigid 4×4 `move` (rotation about the vertical)."""
    turn, shift = move[:3, :3], move[:3, 3]
    position = turn @ np.asarray(pose[:3])+shift
    yaw = pose[3]+math.atan2(move[1, 0], move[0, 0])
    return points @ turn.T+shift, turn @ rotation, turn @ origin+shift, [*position.tolist(), yaw]


# A cloud whose points span less than this is left as it is: no sweep to undo.
MIN_SWEEP_S = 0.01
# Points this little after the stamp are placed with the pose at the stamp: the Velodyne
# driver stamps its cloud at the end of the sweep, but its last points come 1.3 ms later,
# and the pose of that instant would only be known with the next pose (0.1 s later).
LATE_POINTS_S = 0.005
SMALLEST_TURN_RAD = 1e-9


def rotation_vector(rotation):
    """Axis times angle (radians) of a 3 x 3 rotation."""
    cosine = (np.trace(rotation) - 1.0) / 2.0
    angle = math.acos(min(1.0, max(-1.0, cosine)))
    if angle < SMALLEST_TURN_RAD:
        return np.zeros(3)
    skew = np.array([rotation[2, 1] - rotation[1, 2],
                     rotation[0, 2] - rotation[2, 0],
                     rotation[1, 0] - rotation[0, 1]])
    axis = skew / (2.0 * math.sin(angle))
    return axis * angle


def turned(points, axis, angles):
    """Each point rotated about the unit `axis` by its own angle (Rodrigues' formula)."""
    cosine = np.cos(angles)[:, None]
    sine = np.sin(angles)[:, None]
    across = np.cross(axis, points)
    along = (points @ axis)[:, None] * axis
    return points * cosine + across * sine + along * (1.0 - cosine)


def sweep_ends(times):
    """(first, last) instant of a sweep, in seconds after the stamp of its cloud."""
    first_s = float(times.min())
    last_s = float(times.max())
    if 0.0 < last_s <= LATE_POINTS_S:
        last_s = 0.0
    return first_s, last_s


def deskewed(sensor, times, first, last, reference):
    """The points of one sweep in the sensor frame at the stamp of the scan, each placed
    with the pose the sensor had when it took that point.

    sensor: N x 3, in the sensor frame; times: N, seconds after the stamp (negative
    before it); first, last, reference: (rotation, origin) of the sensor in the map at
    the two ends of the sweep (`sweep_ends`) and at the stamp. A lidar turn lasts 0.1 s:
    within it the motion is taken as uniform, so a point taken a fraction f of the way
    through the sweep gets f of the sensor's motion from its first pose to its last."""
    first_s, last_s = sweep_ends(times)
    first_rotation, first_origin = first
    last_rotation, last_origin = last
    rotation, origin = reference
    # Motion of the sensor over the sweep, in its frame at the first point.
    sweep_rotation = first_rotation.T @ last_rotation
    sweep_shift = first_rotation.T @ (last_origin - first_origin)
    fraction = np.clip((times - first_s) / (last_s - first_s), 0.0, 1.0)
    motion = rotation_vector(sweep_rotation)
    angle = float(np.linalg.norm(motion))
    in_first = sensor
    if angle >= SMALLEST_TURN_RAD:
        in_first = turned(sensor, motion / angle, fraction * angle)
    in_first = in_first + fraction[:, None] * sweep_shift
    # From the sensor frame at the first point to the sensor frame at the stamp.
    to_reference = rotation.T @ first_rotation
    offset = rotation.T @ (first_origin - origin)
    return in_first @ to_reference.T + offset


def beyond_range(sensor, min_range_m):
    """The points of a scan (sensor frame) at least `min_range_m` from the sensor. The
    Patrol's lidar hangs over the robot and sees its own body: the same limit as its
    odometry (min_range of patrol_sensors/config/rko_lio.yaml)."""
    distance = np.linalg.norm(sensor, axis=1)
    return sensor[distance >= min_range_m]


def camera_status(camera, light):
    """What the page is told about a robot's colour camera. Its pictures and the map
    painted with them stay on the machine that runs the site ("supported"): raw images
    are too heavy for the robot's WiFi. The semantic view sends a small mask and a packed
    cloud, so a viewer on the network may have it."""
    if camera is None:
        return dict(supported=False, semantic=False)
    if light:
        return dict(supported=False, semantic=True)
    status = camera.status()
    status['semantic'] = True
    return status


def robot_middle(base_rotation, position, base_to_centre_m):
    """Position of the middle of the robot, `base_to_centre_m` ahead of its base frame.
    The Patrol's base_link is under its rear axle; the map and the exploration place a
    robot by the middle of its body."""
    forward = np.asarray(base_rotation)[:, 0]
    return np.asarray(position) + base_to_centre_m * forward


def ground_under_sensor(origin, config):
    """Height of the ground under the robot, from where the sensor is mounted
    (`sensor_height_m` above the ground), or None for a robot without that setting: the
    ground detection then guesses it from the scan."""
    sensor_height_m = config.get('sensor_height_m')
    if sensor_height_m is None:
        return None
    return float(origin[2]) - sensor_height_m


def calculate_ground(points, origin, config):
    """Ground mask of one scan, and the time it took in ms. `ground_method`: "terrain"
    (default, robust to slopes and sparse scans) or "stage" (PCA normals and angular
    votes of the report)."""
    start = time.monotonic()
    if config.get('ground_method', 'terrain') == 'stage':
        from perception.stage.ground import ground_mask
        mask = ground_mask(points, origin, passes=config.get('ground_passes', 5),
            repetitions=config.get('ground_repetitions', 5),
            angle_deg=config.get('ground_angle_deg', 5))
        return mask, (time.monotonic()-start)*1000
    from perception.terrain_ground import NO_RISE_LIMIT_DEG, terrain_ground
    seed = ground_under_sensor(origin, config)
    # Limits of a robot that drives on a man-made floor (the Patrol in a hall). Without
    # these keys none applies: the outdoor scenes keep following hills.
    max_rise_deg = config.get('ground_max_rise_deg', NO_RISE_LIMIT_DEG)
    rise_margin_m = config.get('ground_rise_margin_m', 0.0)
    floor_band_m = config.get('ground_floor_band_m', 0.0)
    mask = terrain_ground(points, origin, max_slope_deg=config.get('ground_max_slope_deg', 30),
        tolerance=config.get('ground_tolerance_m', 0.15),
        vegetation=config.get('ground_vegetation_m', 0.35), seed=seed,
        max_rise_deg=max_rise_deg, rise_margin_m=rise_margin_m, floor_band_m=floor_band_m)
    return mask, (time.monotonic()-start)*1000


def ground_pool(workers):
    return ProcessPoolExecutor(max_workers=workers,
                               mp_context=multiprocessing.get_context('spawn'))


SCAN_AGE_MAX_S = 0.5     # a scan that waited longer gives way to the next one, when there is one
IN_FLIGHT_MOST = 3       # scans of one robot having their ground computed at the same time


class RobotWorker:
    def __init__(self, config, pool, lookup=None):
        self.config = config
        self.lookup = lookup
        self.source = None   # set by the server when the transport can also command the robot
        self.pool = pool
        # Every scan is processed while the machine keeps up. When it does not, a scan
        # that has waited more than `scan_age_max_s` gives way to the newer one behind
        # it: a robot must drive on what its LiDAR sees now, not seconds ago.
        self.queue = queue.Queue()
        age = config.get('scan_age_max_s', SCAN_AGE_MAX_S)
        self.scan_age_max = float(age) if age else None      # null or 0: every scan, however late
        self.state_lock = threading.Lock()
        self.cache_lock = threading.Lock()
        self.cache = self.new_cache()
        self.tracker = Tracker(config)
        # Where the floor is missing (stairs going down): only for a robot that asks, floor_watch.py.
        self.floor_watch = FloorWatch.for_robot(config)
        self.objects = []
        # Coherence of the map: every scan is checked before it joins it (perception/consistency.py).
        # `frame` is the correction found so far, applied after the configured alignment;
        # `moves` lists its successive steps, for the scans already on their way.
        self.monitor = Monitor(config) if config.get('consistency', True) else None
        self.frame, self.moves = np.eye(4), []
        self.home = np.eye(4)    # the frame a reset of the map returns to (`place`)
        self.frame_lock = threading.Lock()
        self.integrated = 0      # scans in the map since it was last rebuilt
        self.notice = None       # (text, wall time) of the last correction, for the viewer
        self.light = None        # (map bytes, elevation bytes, version, epoch, wall time) for remote viewers
        self.packed_lock = threading.Lock()
        self.packed_clouds = {}  # layer -> (gzip bytes, origin, version, epoch), viewer/light.py
        restore = config.get('restore_geometry')
        if restore:
            path = project.ROOT / restore
            geometry = np.fromfile(path,dtype=np.float32).reshape(-1,4)
            if not np.isfinite(geometry).all():
                raise ValueError('Invalid geometry snapshot')
            self.cache.restore(geometry)
        self.epoch = 0
        self.reset_counter = None
        self.odometry_restarts = 0   # its frame is another one after each (exploration: misplaced)
        self.map_moves = 0           # times its whole map was moved (reanchor): a copy of it elsewhere is void
        self.first_received = None
        self.last_received = None
        self.rate_window = deque()
        self.cache_epoch = 0
        self.running = True
        self.scan_bytes = b''
        self.map_bytes = b''
        self.map_version = 0
        self.map_epoch = 0
        self.elevation_bytes = b''
        self.metrics = dict(received_scans=0, processed_scans=0, tf_errors=0, held_scans=0,
            processing_errors=0, reset_scans=0, late_scans=0, received_points=0, processed_points=0,
            scan_points=0, map_points=0, invalid_points=0, processing_ms=0,
            ground_ms=0, cache_ms=0, latency_ms=0, input_hz=0, processed_hz=0,
            evaluated_points=0, active_tiles=0, total_tiles=0, window_scans=0, window_s=0,
            counts=[0,0,0,0])
        self.pose = None
        self.trail = []
        self.trail_stamps = []   # sensor time at each point of the trail (exploration: trail_ages)
        self.heatmap = self.new_heatmap()
        self.sensor = None       # where the sensor was at the last scan (map frame)
        self.error = 'En attente du LiDAR'
        self.completed_at = None
        self.scan_stamp = None   # sensor time of the last scan processed
        self.source_received_at = None
        self.ground_count = 0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.snapshot_thread = threading.Thread(target=self.snapshots, daemon=True)
        self.thread.start()
        self.snapshot_thread.start()

    def new_cache(self):
        """The map of this robot, empty."""
        return SpatialCache(self.config)

    def receive(self, scan):
        now = time.monotonic()
        with self.state_lock:
            self.metrics['received_scans'] += 1
            self.metrics['received_points'] += scan.raw_count
            if self.first_received is None:
                self.first_received = now
            self.last_received = now
            epoch = self.epoch
            self.rate_window.append((now, 1, 0))
        self.queue.put((epoch, scan, now))

    def reset(self, counter):
        with self.state_lock:
            if self.reset_counter is not None and counter != self.reset_counter:
                self.epoch += 1
                self.odometry_restarts += 1
            self.reset_counter = counter

    def restart(self):
        """The source started over (new odometry or simulation): drop the map."""
        with self.state_lock:
            self.epoch += 1

    def stop(self):
        """End this robot's threads and free its map (the viewer is changing scene)."""
        self.running = False
        for thread in (self.thread, self.snapshot_thread):
            thread.join(timeout=5)
        with self.cache_lock:
            self.cache.close()

    def reset_map(self):
        """Forget everything this robot has mapped, and the frame corrections found
        so far: the map starts again from the next scan."""
        with self.frame_lock:
            self.frame = self.home.copy()
        self.notice = None
        self.restart()

    def transform(self, scan):
        rotation, origin = self.lookup(self.config['frame'], scan.frame, scan.stamp)
        base_rotation, position = self.lookup(self.config['frame'], self.config['base_frame'], scan.stamp)
        base_to_centre_m = self.config.get('base_to_centre_m', 0.0)
        position = robot_middle(base_rotation, position, base_to_centre_m)
        sensor, times = scan.load_timed()
        if times is not None and len(times) and scan.stamp_after is not None:
            sensor = self.deskew(scan, sensor, times, (rotation, origin))
        min_range_m = self.config.get('min_range_m', 0.0)
        if min_range_m > 0.0:
            sensor = beyond_range(sensor, min_range_m)
        x,y,degrees = self.config.get('alignment',[0,0,0])
        angle = math.radians(degrees)
        c,s = math.cos(angle),math.sin(angle)
        alignment = np.array([[c,-s,0],[s,c,0],[0,0,1]])
        rotation = alignment @ rotation
        origin = alignment @ origin + np.array([x,y,0])
        points = sensor @ rotation.T + origin
        position = alignment @ position + np.array([x,y,0])
        yaw = math.atan2(base_rotation[1,0],base_rotation[0,0])+angle
        with self.frame_lock:
            frame, version = self.frame, len(self.moves)
        points, rotation, origin, pose = carry(frame, points, rotation, origin, [*position.tolist(),yaw])
        return points, sensor, rotation, origin, pose, scan.time, version, scan.frame

    def deskew(self, scan, sensor, times, reference):
        """The scan's points as if all were taken at its stamp (`deskewed`).
        `reference`: (rotation, origin) of the sensor in the map at the stamp. A cloud
        stamped at the start of its sweep (an Ouster's) needs the pose at its end: until
        that pose arrives, `lookup` raises TransformUnavailable and the scan waits."""
        first_s, last_s = sweep_ends(times)
        if last_s - first_s < MIN_SWEEP_S:
            return sensor
        first = self.pose_after(scan, first_s, reference)
        last = self.pose_after(scan, last_s, reference)
        return deskewed(sensor, times, first, last, reference)

    def pose_after(self, scan, offset_s, reference):
        """(rotation, origin) of the sensor `offset_s` seconds after the scan's stamp."""
        if offset_s == 0.0:
            return reference
        stamp = scan.stamp_after(offset_s)
        return self.lookup(self.config['frame'], scan.frame, stamp)

    def aligned_pose(self, base_rotation, position):
        """[x, y, z, yaw] of the robot base in the common frame."""
        x, y, degrees = self.config.get('alignment', [0, 0, 0])
        angle = math.radians(degrees)
        c, s = math.cos(angle), math.sin(angle)
        alignment = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        base_to_centre_m = self.config.get('base_to_centre_m', 0.0)
        position = robot_middle(base_rotation, position, base_to_centre_m)
        position = alignment @ np.asarray(position)+np.array([x, y, 0])
        yaw = math.atan2(base_rotation[1, 0], base_rotation[0, 0])+angle
        frame = self.frame
        position = frame[:3, :3] @ position+frame[:3, 3]
        return [*position.tolist(), yaw+math.atan2(frame[1, 0], frame[0, 0])]

    def note(self, text):
        self.notice = (text, time.monotonic())
        print(f"{self.config['id']} : {text}", flush=True)

    def reanchor(self, move, text):
        """Move the whole map of this robot (and its frame from now on) by `move`:
        another robot's map showed that it was misplaced."""
        turn, shift = move[:3, :3], move[:3, 3]
        with self.cache_lock:
            geometry = self.cache.snapshot()[0].copy()
            geometry[:, :3] = geometry[:, :3] @ turn.T+shift
            cell = self.cache.elevation_cell
            rows = moved_columns(self.cache.columns(), move, cell)
            previous, self.cache = self.cache, self.new_cache()
            self.cache.restore(geometry)
            self.cache.import_columns(rows)
            previous.close()
            if self.floor_watch is not None:
                self.floor_watch.moved(move)
            self.map_moves += 1
            with self.frame_lock:
                self.frame = move @ self.frame
                self.moves.append(move)
            self.tracker.reset()
            if self.monitor:
                self.monitor.reset()
            if getattr(self.source, 'camera', None):
                self.source.camera.clear()       # colours are repainted in the moved frame
            with self.state_lock:
                self.objects = []
                self.trail = [[round(float(v), 2) for v in turn @ np.asarray(point)+shift] for point in self.trail]
                self.heatmap = self.new_heatmap()    # the cells were seen in the old frame
                self.sensor = None
                if self.pose:
                    self.pose = carry(move, np.zeros((0, 3)), np.eye(3), np.zeros(3), self.pose)[3]
        self.note(text)

    def place(self, move, text):
        """Put this robot's map and frame where somebody measured the robot to be
        (exploration/explore.py, place_beside): `reanchor`, and a reset of the map comes
        back to this frame, not to the one of its odometry."""
        self.reanchor(move, text)
        with self.frame_lock:
            self.home = self.frame.copy()

    def reset_cache_if_needed(self):
        if self.cache_epoch == self.epoch:
            return
        with self.cache_lock:
            self.cache.close()
            self.cache = self.new_cache()
            self.floor_watch = FloorWatch.for_robot(self.config)
            self.tracker.reset()
            if self.monitor:
                self.monitor.reset()
            if getattr(self.source, 'camera', None):
                self.source.camera.clear()
            self.integrated = 0
            self.cache_epoch = self.epoch
            with self.state_lock:
                self.scan_bytes = b''
                self.map_bytes = b''
                self.elevation_bytes = b''
                self.objects = []
                self.map_epoch = self.epoch
                self.map_version = 0
                self.metrics['map_points'] = 0
                self.metrics['counts'] = [0,0,0,0]
                self.pose = None
                self.trail = []
                self.trail_stamps = []
                self.heatmap = self.new_heatmap()
                self.sensor = None
                self.error = 'Réinitialisation de l’odométrie'

    def fail(self, counter, error):
        with self.state_lock:
            self.metrics[counter] += 1
            self.error = str(error)[:250]

    def late(self, received):
        return self.scan_age_max is not None and time.monotonic()-received > self.scan_age_max

    def skip(self):
        with self.state_lock:
            self.metrics['late_scans'] += 1

    def run(self):
        pending = None
        futures = deque()
        while self.running:
            self.reset_cache_if_needed()
            if pending is None and len(futures) < IN_FLIGHT_MOST:
                try:
                    pending = self.queue.get_nowait()
                    while self.late(pending[2]) and not self.queue.empty():
                        self.skip()
                        pending = self.queue.get_nowait()
                except queue.Empty:
                    pass
            if pending is not None:
                epoch, scan, received = pending
                if epoch != self.epoch:
                    self.fail('reset_scans', 'Scan antérieur au reset d’odométrie')
                    pending = None
                else:
                    try:
                        data = self.transform(scan)
                        future = self.pool.submit(calculate_ground, data[0], data[3], self.config)
                        futures.append((future, epoch, data, received, scan.raw_count))
                        pending = None
                    except TransformUnavailable as error:
                        if time.monotonic()-received > 4:
                            self.fail('tf_errors', error)
                            pending = None
                    except Exception as error:
                        self.fail('processing_errors', error)
                        pending = None
            if futures and futures[0][0].done():
                future, epoch, data, received, raw_count = futures.popleft()
                if epoch != self.epoch:
                    self.fail('reset_scans', 'Résultat antérieur au reset d’odométrie')
                    continue
                if self.late(received) and futures and futures[0][0].done():
                    self.skip()         # the next scan is ready too: this one is history
                    continue
                try:
                    ground, ground_ms = future.result()
                    self.finish(data, ground, ground_ms, received, raw_count, epoch)
                except Exception as error:
                    self.fail('processing_errors', error)
            time.sleep(0.001)

    def finish(self, data, ground, ground_ms, received, raw_count, epoch):
        points, sensor, rotation, origin, pose, stamp, version, lidar = data
        with self.cache_lock:
            for move in self.moves[version:]:       # corrections found while this scan was on its way
                points, rotation, origin, pose = carry(move, points, rotation, origin, pose)
            if self.monitor:
                verdict, move, text = self.monitor.review(self.cache, points, ground, pose, stamp)
                if verdict == 'correct':
                    points, rotation, origin, pose = carry(move, points, rotation, origin, pose)
                    with self.frame_lock:
                        self.frame = move @ self.frame
                        self.moves.append(move)
                    self.note(text)
                elif verdict == 'hold':
                    # Never inserted: a scan that contradicts the map would stack a second world on it.
                    with self.state_lock:
                        self.metrics['held_scans'] += 1
                        self.error = text
                    return
                elif verdict == 'reset':
                    self.note(text)
                    self.restart()
                    with self.state_lock:
                        self.metrics['held_scans'] += 1
                    return
            labels, cache_metrics = self.cache.update(points, sensor, ground, rotation, origin, stamp)
            self.integrated += 1
            if self.floor_watch is not None:
                stands = (pose[0], pose[1], self.config.get('width_m', 0.6)/2)
                self.floor_watch.update(points, ground, origin, ground_under_sensor(origin, self.config), stamp, stands)
                cache_metrics['drop_cells'] = len(self.floor_watch.drops())
            # While its camera is being watched, the scan takes the colours of the picture.
            camera = getattr(self.source, 'camera', None)
            if camera is not None and camera.receiving:
                try:
                    camera.paint(sensor, points, lidar, stamp)
                except Exception as error:      # odd image: the map does not depend on it
                    camera.problem = str(error)[:120]
            objects = self.tracker.step(points, labels, stamp, self.cache.ground_at, origin[:2])
            heatmap = self.heatmap
        packed = np.empty((len(points),4),dtype=np.float32)
        packed[:,:3] = points
        packed[:,3] = labels
        scan_bytes = packed.tobytes()
        now = time.monotonic()
        with self.state_lock:
            if epoch != self.epoch:
                self.metrics['reset_scans'] += 1
                return
            self.scan_bytes = scan_bytes
            self.objects = objects
            self.pose = pose
            if heatmap is self.heatmap:        # no reanchor since this scan was placed
                floor_z = None
                if self.config.get('sensor_height_m') is not None:
                    floor_z = float(origin[2])-self.config['sensor_height_m']
                heatmap.measure(points, floor_z, origin, now)
                self.sensor = [float(value) for value in origin]
            if self.trail and math.dist(self.trail[-1], pose[:3]) > 3.0:
                self.trail = []      # the robot was moved: a new path starts here
                self.trail_stamps = []
            if not self.trail or math.dist(self.trail[-1], pose[:3]) > 0.25:
                self.trail.append([round(value,2) for value in pose[:3]])
                self.trail_stamps.append(stamp)
                if len(self.trail) > 2000:  # keep the whole path, at half the density
                    self.trail = self.trail[::2]
                    self.trail_stamps = self.trail_stamps[::2]
            self.metrics.update(cache_metrics)
            self.metrics['processed_scans'] += 1
            self.metrics['processed_points'] += len(points)
            self.metrics['invalid_points'] += raw_count-len(points)
            self.metrics['scan_points'] = len(points)
            self.metrics['ground_ms'] = round(ground_ms,2)
            self.metrics['processing_ms'] = round(ground_ms+cache_metrics['cache_ms'],2)
            self.metrics['latency_ms'] = round((now-received)*1000,2)
            self.rate_window.append((now,0,1))
            self.ground_count = int(ground.sum())
            self.completed_at = now
            self.scan_stamp = stamp
            self.source_received_at = received
            self.error = ''

    def snapshots(self):
        """Copy the map for the viewers, about once a second. The copy holds the
        lock that every scan needs: on a map of millions of points it would starve
        them, so it never takes more than a sixth of the time. `map_points_max`
        caps what is served (one point in n), for the browser's sake."""
        while self.running:
            start = time.monotonic()
            with self.cache_lock:
                epoch = self.cache_epoch
                with self.state_lock:
                    version = self.metrics['processed_scans']
                points, counts = self.cache.snapshot()
                elevation = self.cache.elevation()
            held = time.monotonic()-start
            limit = self.config.get('map_points_max')
            if limit and len(points) > limit:
                points = points[::-(-len(points)//limit)]
            data = points.tobytes()
            with self.state_lock:
                if epoch == self.epoch:
                    self.map_bytes = data
                    self.elevation_bytes = elevation.tobytes()
                    self.map_version = version
                    self.map_epoch = epoch
                    self.metrics['counts'] = counts
            wake = start+min(4.0, max(1.0, 6*held))
            while self.running and time.monotonic() < wake:
                time.sleep(min(0.1, max(0.01, wake-time.monotonic())))

    def light_snapshot(self):
        """The map as remote viewers get it: at most LIGHT_MAP_POINTS points, renewed
        every LIGHT_MAP_PERIOD_S seconds. Returns (map, elevation, version, epoch)."""
        now = time.monotonic()
        with self.state_lock:
            light = self.light
            fresh = light and light[3] == self.map_epoch and (light[2] == self.map_version
                                                             or now-light[4] < LIGHT_MAP_PERIOD_S)
            if not fresh:
                cloud = np.frombuffer(self.map_bytes, dtype=np.float32).reshape(-1, 4)
                step = max(1, -(-len(cloud)//LIGHT_MAP_POINTS))
                light = self.light = (cloud[::step].tobytes(), self.elevation_bytes, self.map_version,
                                      self.map_epoch, now)
        return light[:4]

    def new_heatmap(self):
        """An empty heat map with this robot's time constant and look range."""
        return Heatmap(self.config.get('heat_time_s', HEAT_TIME_S), self.config.get('heat_range_m', LOOK_RANGE_M))

    def heat_snapshot(self):
        """For the page's heat map: how warm each place is, cold when its lidar has just
        seen it and warmer as time passes, hottest where it never looked (None before
        any scan), and how far a look counts around the lidar (viewer/heatmap.py)."""
        with self.state_lock:
            current = self.epoch == self.cache_epoch
            epoch = self.epoch
            heatmap = self.heatmap.copy() if current else None
            sensor = self.sensor if current else None
        # the picture is made outside the lock: the scans do not wait for it
        heat = heatmap.snapshot() if heatmap else None
        return dict(epoch=epoch, heat=heat, field=field(self.config, sensor, heatmap.range_m if heatmap else None))

    def status(self, light=False):
        now = time.monotonic()
        light_version = self.light_snapshot()[2] if light else None
        with self.state_lock:
            while self.rate_window and self.rate_window[0][0] < now-10:
                self.rate_window.popleft()
            metrics = dict(self.metrics)
            duration = min(10, now-self.first_received) if self.first_received else 0
            if duration > 0:
                metrics['input_hz'] = round(sum(s[1] for s in self.rate_window)/duration,2)
                metrics['processed_hz'] = round(sum(s[2] for s in self.rate_window)/duration,2)
            metrics['pending_scans'] = (metrics['received_scans']-metrics['processed_scans']
                -metrics['tf_errors']-metrics['processing_errors']-metrics['reset_scans']
                -metrics['held_scans']-metrics['late_scans'])
            age = None if self.source_received_at is None else round(now-self.source_received_at,2)
            notice = self.notice[0] if self.notice and now-self.notice[1] < 20 else None
            shift, turn, lift = describe(self.frame)
            camera = camera_status(getattr(self.source, 'camera', None), light)
            return dict(id=self.config['id'], name=self.config['name'], color=self.config['color'],
                aligned=self.config.get('aligned',False), frame=self.config['frame'],
                epoch=self.epoch, reset_count=self.reset_counter, age=age, pose=self.pose, error=self.error,
                source=self.config.get('source','ros'), trail=list(self.trail),
                objects=list(self.objects), elevation_cell=self.cache.elevation_cell,
                notice=notice, camera=camera, correction=dict(shift_m=round(shift, 2), yaw_deg=round(turn, 1), lift_m=round(lift, 2)),
                version=metrics['processed_scans'],
                map_version=self.map_version if light_version is None else light_version,
                map_count=len(self.map_bytes)//16, scan_count=metrics['scan_points'],
                ground=dict(method=self.config.get('ground_method', 'terrain'), support=self.ground_count),
                detection=dict(metrics, method='spatial_cache', cache_radius_m=self.cache.radius,
                               voxel_m=self.cache.voxel, prediction_voxel_m=self.cache.prediction_voxel,
                               history_seconds=self.cache.history_seconds,
                               history_max_scans=self.cache.window, latch_labels=self.cache.latch))

    def packed(self, layer):
        """The map or the scan as a remote viewer gets it, packed (viewer/light.py):
        (gzip bytes, origin, version, epoch). Packed once per version, however many
        viewers ask for it."""
        data, version, epoch = self.binary(layer, light=True)
        with self.packed_lock:
            kept = self.packed_clouds.get(layer)
        if kept is not None and kept[2] == version and kept[3] == epoch:
            return kept
        body, origin = pack_cloud(data)
        fresh = (body, origin, version, epoch)
        with self.packed_lock:
            self.packed_clouds[layer] = fresh
        return fresh

    def binary(self, layer, light=False):
        if light and layer in ('map', 'elevation'):
            cloud, elevation, version, epoch = self.light_snapshot()
            return (cloud if layer == 'map' else elevation), version, epoch
        if light:
            with self.state_lock:
                scan = np.frombuffer(self.scan_bytes, dtype=np.float32).reshape(-1, 4)[::LIGHT_SCAN_STRIDE]
                return scan.tobytes(), self.metrics['processed_scans'], self.epoch
        with self.state_lock:
            if layer == 'map':
                return self.map_bytes, self.map_version, self.map_epoch
            if layer == 'elevation':
                return self.elevation_bytes, self.map_version, self.map_epoch
            return self.scan_bytes, self.metrics['processed_scans'], self.epoch
