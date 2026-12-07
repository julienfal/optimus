"""Driving a car-like robot through a door, centred (7 Dec 2026).

Why this is not left to the planner: the Patrol is 0.745 m wide and the door it met was
0.85 m (5 cm each side). On a map of 0.125 m cells the opening is one or two cells wide, or
closed, according to how the door falls on the grid, and a route goes where the cells allow,
not through the middle: in simulation, on a perfect map, routes touched a jamb in 4 to 11
cases of 17 when the robot did not start on the door's axis.

What is done instead, for the door the robot faces:
1. The door is found on the live scan itself (`gate_from_scan`): its axis is the middle line
   of the widest empty strip through the opening, measured between the 3rd return of each
   side. On a real scan of the Patrol: free width 0.847 m, the middle repeatable to about
   1 cm from one height to another.
2. The robot follows a straight route laid on that axis (the follower of car.py), slowly.
   The axis is measured again at every scan while the lidar can see the jambs, so the drift
   of the odometry does not count; closer than FREEZE_M it is kept as it is (the lidar gives
   nothing closer than 0.7 m: inside the doorway the robot drives on what it remembers).
3. COMMIT_M before the jambs it decides: if the body, as it stands, leaves SPARE_M each side
   and the wheels are straight, it goes through; otherwise it backs up along the axis and
   comes again (TRIES at most), then gives up. It never enters a door it is not lined up on.
4. All along, nothing may stand in the strip the body is about to sweep along the axis.

Simulation only so far (a simulated Patrol with slow steering, a late pose, an odometry
that drifts, a VLP-16 with 1.5 cm of noise): 280 crossings of a 0.865 m door, no contact and
none with less than 2 cm; what fails is a stop ("renonce", "pas de porte"). Not driven on
the robot yet: the operator starts it, e-stop in hand.
"""
import math
from collections import deque

import numpy as np

from exploration import car
from exploration.car_planner import FORWARD, REVERSE

# --- Finding the door on one scan ----------------------------------------------------
LOOK_M = 3.5                 # the door is searched this far along the seed line
LOOK_FROM_M = 0.3            # ... from this far ahead of the seed point
HALF_LOOK_M = 1.2            # ... and this far to each side of it
SLICE_M = 0.05               # the narrowest section is searched in slices of this length
BEFORE_M = 0.6               # the strip is measured from this far before the narrowest section
AFTER_M = 1.2                # ... to this far beyond it: the length of the body and more
TURN_MOST_DEG = 25.0         # the axis is searched this far to each side of the seed's heading
TURN_STEP_DEG = 0.5
SUPPORT = 3                  # the edge of the strip is its 3rd return, as the live check asks for 3
WIDEST_DOOR_M = 1.6          # wider than this, it is an aisle: the planner does it
FIRST_SPAN_M = 0.6           # the door is the narrowest place within this distance of the first narrow one


def seed_frame(points, seed):
    """`points` (N x 2) as (metres along the seed line, metres to its left)."""
    x, y, yaw = seed
    dx = points[:, 0] - x
    dy = points[:, 1] - y
    along = dx * math.cos(yaw) + dy * math.sin(yaw)
    aside = -dx * math.sin(yaw) + dy * math.cos(yaw)
    return along, aside


def narrowest_section(along, aside):
    """(metres along the seed line of the first place where the returns leave less room
    than WIDEST_DOOR_M, taken where it is narrowest within FIRST_SPAN_M, that room), or
    None. The first, not the narrowest of all: a person standing 3 m beyond the door
    leaves less room than the door (seen on the real scan of 7 Dec 2026)."""
    rooms = []
    for start in np.arange(LOOK_FROM_M, LOOK_M, SLICE_M):
        in_slice = (along >= start) & (along < start + 2 * SLICE_M)
        left = aside[in_slice & (aside > 0)]
        right = aside[in_slice & (aside < 0)]
        if len(left) < SUPPORT or len(right) < SUPPORT:
            continue
        room = np.sort(left)[SUPPORT - 1] - np.sort(right)[-SUPPORT]
        if room < WIDEST_DOOR_M:
            rooms.append((start + SLICE_M, room))
    if not rooms:
        return None
    first = rooms[0][0]
    best = rooms[0]
    for place, room in rooms:
        if place <= first + FIRST_SPAN_M and room < best[1]:
            best = (place, room)
    return best


def strip_edges(along, aside, left, right, turns):
    """For each direction of `turns` (radians from the seed's): the 3rd return from the
    seed line on its left, and on its right, measured across that direction."""
    sines = np.sin(turns)[:, None]
    cosines = np.cos(turns)[:, None]
    across_left = -along[left][None, :] * sines + aside[left][None, :] * cosines
    across_right = -along[right][None, :] * sines + aside[right][None, :] * cosines
    left_edge = np.partition(across_left, SUPPORT - 1, axis=1)[:, SUPPORT - 1]
    right_count = across_right.shape[1]
    right_edge = np.partition(across_right, right_count - SUPPORT, axis=1)[:, right_count - SUPPORT]
    return left_edge, right_edge


def widest_strip(along, aside):
    """The widest empty strip between the returns to the left and to the right of the seed
    line: (turn of its direction from the seed's, offset of its middle line at along = 0,
    width); None without returns on a side. Searched every TURN_STEP_DEG, then every
    tenth of that around the best."""
    left = aside > 0
    right = aside < 0
    if left.sum() < SUPPORT or right.sum() < SUPPORT:
        return None
    most = math.radians(TURN_MOST_DEG)
    step = math.radians(TURN_STEP_DEG)
    best_turn = 0.0
    best = None
    for span, pace in ((most, step), (step, step / 10)):
        turns = np.arange(best_turn - span, best_turn + span + 1e-9, pace)
        left_edge, right_edge = strip_edges(along, aside, left, right, turns)
        widths = left_edge - right_edge
        index = int(np.argmax(widths))
        best_turn = float(turns[index])
        best = (best_turn, float((left_edge[index] + right_edge[index]) / 2), float(widths[index]))
    return best


def gate_from_scan(points, seed):
    """The door ahead of `seed` (x, y, yaw) in `points` (N x 2: the returns of one scan that
    stand at the height of the body, in the frame of the poses).

    Returns None when there is none, else a dict:
      centre  (x, y) of the middle of the opening, where it is narrowest;
      yaw     direction of the axis, the way the seed looks;
      width_m free width of the strip (between the 3rd returns of each side).
    """
    if len(points) < 2 * SUPPORT:
        return None
    along, aside = seed_frame(points, seed)
    near = (along > LOOK_FROM_M) & (along < LOOK_M) & (np.abs(aside) < HALF_LOOK_M)
    along, aside = along[near], aside[near]
    section = narrowest_section(along, aside)
    if section is None or section[1] <= 0:
        return None
    around = (along > section[0] - BEFORE_M) & (along < section[0] + AFTER_M)
    strip = widest_strip(along[around], aside[around])
    if strip is None:
        return None
    turn, offset, width = strip
    x, y, yaw = seed
    axis_yaw = yaw + turn
    # the middle line passes `offset` to the left of the seed point, across the strip's
    # direction; the centre is the point of it abreast of the narrowest section
    base_x = x - offset * math.sin(axis_yaw)
    base_y = y + offset * math.cos(axis_yaw)
    reach = section[0] * math.cos(turn)
    centre = (base_x + reach * math.cos(axis_yaw), base_y + reach * math.sin(axis_yaw))
    return dict(centre=centre, yaw=axis_yaw, width_m=float(width))


AHEAD_TURNS_DEG = (0.0, -6.0, 6.0, -12.0, 12.0, -18.0, 18.0)


def gate_ahead(points, pose):
    """The door a robot at `pose` (x, y, yaw of its middle) faces: looked for along its
    heading and along lines turned a little to each side (a robot that stands 12 degrees
    off the door's axis looks at the wall beside the door, and a line that crosses a jamb
    finds nothing). Of the openings found, the one whose middle lies closest to the line
    the robot looks along."""
    best = None
    for turn_deg in AHEAD_TURNS_DEG:
        found = gate_from_scan(points, (pose[0], pose[1], pose[2] + math.radians(turn_deg)))
        if found is None or not 0.5 < found['width_m'] <= WIDEST_DOOR_M:
            continue
        dx = found['centre'][0] - pose[0]
        dy = found['centre'][1] - pose[1]
        ahead = dx * math.cos(pose[2]) + dy * math.sin(pose[2])
        aside = abs(-dx * math.sin(pose[2]) + dy * math.cos(pose[2]))
        if ahead < LOOK_FROM_M:
            continue
        if best is None or aside < best[0]:
            best = (aside, found)
    if best is None:
        return None
    return best[1]


def along_axis(gate, x, y):
    """Metres along the gate's axis from its middle (negative: before the door)."""
    return (x - gate['centre'][0]) * math.cos(gate['yaw']) + (y - gate['centre'][1]) * math.sin(gate['yaw'])


def line_error(gate, x, y, yaw):
    """(metres to the left of the gate's axis, heading from the axis) of a pose."""
    dx = x - gate['centre'][0]
    dy = y - gate['centre'][1]
    aside = -dx * math.sin(gate['yaw']) + dy * math.cos(gate['yaw'])
    turn = (yaw - gate['yaw'] + math.pi) % (2 * math.pi) - math.pi
    return aside, turn


def middle_of(measures):
    """The gate kept from the last measures: the median of each of its numbers."""
    centre_x = float(np.median([m['centre'][0] for m in measures]))
    centre_y = float(np.median([m['centre'][1] for m in measures]))
    yaw = float(np.median([m['yaw'] for m in measures]))
    width = float(np.median([m['width_m'] for m in measures]))
    return dict(centre=(centre_x, centre_y), yaw=yaw, width_m=width)


def straight_route(from_m, to_m, gear, step_m=0.25):
    """Rear axle poses along the gate's axis, IN THE GATE'S OWN FRAME (x along the axis from
    the middle of the door, y to its left), from `from_m` to `to_m`, driven in `gear`. The
    follower is given the robot's pose in that frame at every command: when the axis is
    measured again the route does not change, the pose does (a follower rebuilt at every
    measure started its wait for the steering again each time, and never set off)."""
    count = max(1, int(math.ceil(abs(to_m - from_m) / step_m)))
    route = []
    for index in range(count + 1):
        at = from_m + (to_m - from_m) * index / count
        pose_gear = gear if index > 0 else 0
        route.append((at, 0.0, 0.0, pose_gear))
    return route


# --- The crossing --------------------------------------------------------------------
SPEED_MPS = 0.25             # forwards, all the way: slow enough to stop within a few centimetres
REVERSE_MPS = 0.2
SIDE_GAIN = 4.0              # gains of the follower while crossing (its own are 1 and 2): with
HEADING_GAIN = 4.0           # those, 25 crossings of 40 needed to back up first, 9 with these
FREEZE_M = 0.8               # lidar closer than this to the door's middle: the axis is kept as it is
COMMIT_M = 0.30              # front bumper this far before the narrowest section: go, or back up
SPARE_M = 0.02               # room wanted each side of the body in the opening
STRAIGHT_FROM_M = 4.5        # the straight route starts this far before the door's middle...
BEYOND_M = 0.9               # ... and ends with the rear axle this far beyond it (the rear bumper 0.7 m past)
BACK_TO_M = 2.0              # backing up: until the front bumper is this far before the door
MEMORY = 5                   # the axis is the median of this many measures
TRIES = 3
NO_GATE_SCANS = 30           # scans without a door before giving up (3 s)
GUARD_REACH_M = 0.5          # nothing may stand this far beyond the bumper, in the strip of the body
GUARD_SPARE_M = 0.01
JAMB_NOISE_M = 0.07          # abreast of the door, returns this close to the edges of the strip are the
JAMB_FROM_M = -0.3           # jambs themselves (range noise, odometry jitter of 1-2 cm, mixed returns of
JAMB_TO_M = 0.5              # an edge), from here to there along the axis: they are not "in the way"
GUARD_SCANS = 2              # something is in the way once this many scans in a row show it
STRAIGHT_WHEELS = 0.08       # 1/m: the wheels count as straight below this curvature
REPORT_S = 6.0               # the outcome stays on the page this long


class Crossing:
    """One crossing of the door ahead. `update` is called at every driving cycle with the
    robot's pose and the last scan, and gives the command; `text` says what it is doing."""

    def __init__(self, width_m, length_m, axle_to_centre_m, full_lock_radius_m, wheelbase_m=None,
                 steer_at_rest=False, lidar_behind_centre_m=0.275):
        self.width = width_m
        self.front = axle_to_centre_m + length_m / 2      # front bumper ahead of the rear axle
        self.rear = length_m / 2 - axle_to_centre_m       # rear bumper behind it
        self.axle_to_centre = axle_to_centre_m
        self.full_lock_radius = full_lock_radius_m
        self.wheelbase = wheelbase_m
        self.steer_at_rest = steer_at_rest
        self.lidar_behind = lidar_behind_centre_m
        self.measures = deque(maxlen=MEMORY)
        self.kept = None             # the gate driven on: median of the last measures
        self.seed = None             # the line the door is looked for along
        self.follower = None
        self.phase = 'measure'       # then 'approach', 'back'
        self.committed = False
        self.tries = 1
        self.scans = 0               # scans looked at without a door kept yet
        self.last_stamp = None
        self.frame = None
        self.result = None           # 'done' or 'failed', once over
        self.in_way_scans = 0        # scans in a row with something in the strip of the body
        self.guard_stamp = None
        self.report_left = REPORT_S
        self.text = 'Cherche la porte devant le robot'

    def finish(self, text, done=False):
        self.result = 'done' if done else 'failed'
        self.text = text
        return 0.0, 0.0, 'waiting'

    def new_follower(self, route):
        return car.Follower(route, self.full_lock_radius, self.axle_to_centre,
                            wheelbase_m=self.wheelbase, steer_at_rest=self.steer_at_rest)

    def follow(self, seen, dt):
        """The follower's command for the pose `seen` (in the gate's frame), with the gains
        of a crossing: set for this call only, the routes of the map keep their own."""
        usual = car.SIDE_GAIN, car.HEADING_GAIN
        car.SIDE_GAIN, car.HEADING_GAIN = SIDE_GAIN, HEADING_GAIN
        try:
            return self.follower.follow(seen[0], seen[1], seen[2], SPEED_MPS, REVERSE_MPS, dt)
        finally:
            car.SIDE_GAIN, car.HEADING_GAIN = usual

    def measure(self, points, pose):
        """One more look at the door on a new scan; the gate kept moves when the median of
        the last looks does."""
        self.scans += 1
        if self.seed is None:
            found = gate_ahead(points, pose)         # the first looks: the door the robot faces
        else:
            found = gate_from_scan(points, self.seed)
        if found is None or not 0.5 < found['width_m'] <= WIDEST_DOOR_M:
            return
        self.measures.append(found)
        if len(self.measures) < 3:
            return
        new = middle_of(self.measures)
        if self.kept is not None:
            shift = math.hypot(new['centre'][0] - self.kept['centre'][0], new['centre'][1] - self.kept['centre'][1])
            if shift <= 0.005 and abs(new['yaw'] - self.kept['yaw']) <= math.radians(0.3):
                return
        self.kept = new
        # looked for again from 1.5 m before it, along its own axis
        self.seed = (new['centre'][0] - 1.5 * math.cos(new['yaw']), new['centre'][1] - 1.5 * math.sin(new['yaw']),
                     new['yaw'])

    def in_the_way(self, points, axle_along, direction, scan_stamp):
        """True when something stands in the strip the body is about to sweep along the
        axis (ahead of the front bumper going forwards, behind the rear one backing up):
        three returns at least, on GUARD_SCANS scans in a row. Abreast of the door the
        strip stops JAMB_NOISE_M short of the edges measured: on the real Patrol returns of
        the jambs lay within 5 cm of the body's strip, and 1-2 cm of jitter put three of
        them inside, a stop for nothing (7 Dec 2026). What stands in the opening itself
        narrows the strip measured, and the door is then refused as too narrow."""
        if scan_stamp == self.guard_stamp:
            return self.in_way_scans >= GUARD_SCANS       # the same scan: the same answer
        self.guard_stamp = scan_stamp
        if points is None or len(points) == 0:
            self.in_way_scans = 0
            return False
        along = ((points[:, 0] - self.kept['centre'][0]) * math.cos(self.kept['yaw'])
                 + (points[:, 1] - self.kept['centre'][1]) * math.sin(self.kept['yaw']))
        aside = (-(points[:, 0] - self.kept['centre'][0]) * math.sin(self.kept['yaw'])
                 + (points[:, 1] - self.kept['centre'][1]) * math.cos(self.kept['yaw']))
        if direction == FORWARD:
            ahead = (along > axle_along + self.front) & (along < axle_along + self.front + GUARD_REACH_M)
        else:
            ahead = (along < axle_along - self.rear) & (along > axle_along - self.rear - GUARD_REACH_M)
        half = np.full(len(along), self.width / 2 + GUARD_SPARE_M)
        at_door = (along > JAMB_FROM_M) & (along < JAMB_TO_M)
        half[at_door] = min(self.width / 2 + GUARD_SPARE_M, self.kept['width_m'] / 2 - JAMB_NOISE_M)
        inside = np.abs(aside) < half
        if int((ahead & inside).sum()) >= SUPPORT:
            self.in_way_scans += 1
        else:
            self.in_way_scans = 0
        return self.in_way_scans >= GUARD_SCANS

    def update(self, pose, points, scan_stamp, frame, dt):
        """Command for this cycle.

        pose: (x, y, yaw) of the middle of the robot; points: (N x 2) returns of the last
        scan standing at the height of the body, in the frame of the pose; scan_stamp: tells
        one scan from the next; frame: anything that changes when the frame of the poses is
        corrected (the scan against map check moves it).
        Returns (linear m/s, angular, state): 'waiting' (stand still), 'steering' (angular
        is the steering angle to hold at rest), 'driving' (angular in rad/s), 'end' (over:
        drop the order)."""
        if self.result is not None:
            self.report_left -= dt
            return 0.0, 0.0, ('end' if self.report_left <= 0 else 'waiting')
        x, y, yaw = pose
        axle = car.rear_axle(x, y, yaw, self.axle_to_centre)
        lidar = (x - self.lidar_behind * math.cos(yaw), y - self.lidar_behind * math.sin(yaw))
        frozen = self.kept is not None and -along_axis(self.kept, *lidar) < FREEZE_M
        if self.frame is not None and frame != self.frame:
            # the poses are now counted in another frame: what was measured is no longer where it was
            if frozen:
                return self.finish('Repère recalé pendant le franchissement — arrêt')
            self.measures.clear()
            self.kept, self.seed, self.follower = None, None, None
            self.phase, self.committed, self.scans = 'measure', False, 0
            frozen = False
        self.frame = frame
        if scan_stamp != self.last_stamp and not frozen and points is not None:
            self.last_stamp = scan_stamp
            self.measure(points, pose)
        if self.kept is None:
            if self.scans > NO_GATE_SCANS:
                return self.finish('Pas de porte trouvée devant le robot')
            return 0.0, 0.0, 'waiting'
        needed = self.width + 2 * SPARE_M + 0.02
        if self.kept['width_m'] < needed:
            return self.finish('Porte trop étroite : %.0f cm libres, il en faut %.0f'
                               % (self.kept['width_m'] * 100, needed * 100))
        if self.phase == 'measure':
            self.phase = 'approach'
            self.follower = self.new_follower(straight_route(-STRAIGHT_FROM_M, BEYOND_M, FORWARD))
        axle_along = along_axis(self.kept, *axle)
        aside, turn = line_error(self.kept, x, y, yaw)
        linear, angular, state = self.follow((along_axis(self.kept, x, y), aside, turn), dt)
        if self.phase == 'approach' and not self.committed and -axle_along - self.front <= COMMIT_M:
            axle_aside, _ = line_error(self.kept, axle[0], axle[1], yaw)
            front = axle_aside + self.front * math.sin(turn)
            rear = axle_aside - self.rear * math.sin(turn)
            margin = self.kept['width_m'] / 2 - max(abs(front), abs(rear)) - self.width / 2 * math.cos(turn)
            curvature = self.follower.curvature or 0.0
            if margin >= SPARE_M and abs(curvature) < STRAIGHT_WHEELS:
                self.committed = True
            elif self.tries >= TRIES:
                return self.finish('Renonce : pas dans l’axe de la porte après %d essais' % TRIES)
            else:
                self.tries += 1
                self.phase = 'back'
                self.follower = self.new_follower(straight_route(axle_along, -BACK_TO_M - self.front, REVERSE))
                self.text = 'Recule pour se remettre dans l’axe (essai %d sur %d)' % (self.tries, TRIES)
                return 0.0, 0.0, 'waiting'
        if state == 'arrived':
            if self.phase == 'back':
                self.phase = 'approach'
                self.committed = False
                self.follower = self.new_follower(straight_route(-STRAIGHT_FROM_M, BEYOND_M, FORWARD))
                return 0.0, 0.0, 'waiting'
            return self.finish('Porte franchie', done=True)
        if state == 'off_route':
            return self.finish('Trop loin de l’axe de la porte — arrêt')
        direction = REVERSE if self.phase == 'back' else FORWARD
        if self.in_the_way(points, axle_along, direction, scan_stamp):
            self.text = 'Quelque chose dans l’axe de la porte — attend'
            return 0.0, 0.0, 'waiting'
        if self.phase == 'approach':
            self.text = ('Franchit la porte (%.0f cm libres)' % (self.kept['width_m'] * 100) if self.committed
                         else 'S’aligne sur la porte (%.0f cm libres)' % (self.kept['width_m'] * 100))
        if state == 'turnaround':
            return 0.0, angular, 'steering'
        return linear, angular, 'driving'
