"""Exploration: shared traversability map, each robot's own view, frontiers, driving.

Two maps, for two questions.

*Where to go* is answered by the map all the robots share and keep (`build_map`). It
only keeps what stays: the ground, and what has been found in the same place for a
couple of seconds (native.cpp). What a robot finds standing somewhere is also on it
while that robot sees it, and `standing_s` longer: a wall from the first look, a car
for the time it is in view. A car, a pedestrian or another robot passing by leaves
nothing behind.

*Where a robot can drive now* is answered by that robot's own view (`local_view`):
within `local_radius_m` of it, what its last `local_scans` scans alone say. Whatever
stands there counts at once, whatever it is, and is forgotten as soon as those scans no
longer see it: nothing piles up. Farther away, and where those scans see nothing (under
the robot, behind a wall), the view is the shared map.

Before 3 Dec 2026 there was one map for both. Every return of everything that had ever
passed was written on it and was only erased when a robot happened to look at the same
place again; after a few minutes of demo the roads were lined with obstacles and slopes
that did not exist, and the robots had nowhere left to go.

Every `period_s` the explorer rebuilds the shared map from the elevation columns of
all the aligned robots (native.cpp), in the common frame:

- a cell is *explored* once its ground has been observed (or a robot drove over
  it); small gaps between LiDAR rings are filled; the blind disc under a robot
  is assumed free;
- it is an *obstacle* when scans keep finding returns in the height band of a
  robot body, *steep* when the smoothed terrain exceeds `max_slope_deg`;
- obstacles are inflated by the robot radius; the rest is *free*, with a cost
  that grows near obstacles and on slopes;
- a *frontier* is a free cell next to a large unknown area. Frontiers are cut
  into zones of a few metres: the tasks.

Each robot gets the zone that is cheapest to reach for what it reveals; a zone
taken by one robot repels the others, so that they spread out. The path comes
from a Dijkstra search over the cost map (native), and a pure-pursuit loop turns
it into velocity commands. A robot stops when its position or its LiDAR goes
silent, when something stands just ahead, or when a moving object comes close.

With `"patrol": true` the robots do not stop once everything is explored: they go
back to the ground that has warmed up most since a robot last looked at it
(sectors.py, the same numbers as the heat map of the page), and the others keep
away from the place one of them is heading for.

A robot with `"steering": "ackermann"` (the Patrol) cannot turn on the spot: its path
comes from a search that knows its turning radius and may back up (car_planner.py), and
it is followed in the gear the path asks for (car.py).

A robot can also be sent to a point by hand (`goto`): it leaves the shared tasks,
drives to the reachable cell closest to that point and stays there until it is
told otherwise (another point, `release`, `start` or `stop`).

Nothing moves unless a robot has `"explore": true` in robots.json, its source can
be commanded, and either exploration has been started or the robot has been sent
somewhere by hand (POST /api/explore).
"""
import json
import math
import threading
import time
from types import SimpleNamespace
import numpy as np
import project  # noqa: F401 — vendor/ on the path, for SciPy
from scipy import ndimage
from exploration.deadman import Deadman
from exploration import car
from exploration import gate as gate_crossing
from exploration.car_planner import FORWARD, REVERSE, CarMap, body_cost, plan_route
from exploration.sectors import Sectors
from perception import consistency
from perception.native_backend import (COLUMN_FIELDS, LOCAL_FIELDS, LOCAL_HIT_FIELD,
                                       LOCAL_STANDING_FIELD, SLICE_AGE_FIELD, SLICE_EDGES_M,
                                       SLICE_LIVE_FIELD, SLICE_STAY_FIELD, dijkstra, edt)

UNKNOWN, FREE, MARGIN, OBSTACLE, STEEP, FRONTIER = 0, 1, 2, 3, 4, 5
# Free cells shown apart for a robot with `max_step_m` or `height_m`: something stands
# there, but above its height (it passes under) or below what it rolls over.
UNDER, LOW = 6, 7

DEFAULTS = dict(
    period_s=1.0,            # map and task refresh (wall clock)
    robot_radius_m=0.6,      # circle around the robot body
    safety_m=0.15,           # obstacles are inflated by the radius plus this
    margin_m=1.0,            # farther than that, being close to an obstacle still costs
    max_slope_deg=22.0,
    obstacle_score=3,        # evidence (0..8) from which a column is an obstacle
    min_weight=2,            # ground observations for a cell to count as explored
    gap_fill_m=0.6,          # unknown gaps up to twice this wide are bridged
    blind_radius_m=2.6,      # the LiDAR does not see the ground this close to the robot
    drop_keep_m=0.15,        # where the floor was found missing (floor_watch.py), it is taken as missing this far around
    pocket_min_m2=3.0,       # smaller unknown pockets are not worth a visit
    inspect_radius_m=3.0,    # what is still unknown this close to where a robot has been cannot be seen
    standing_s=3.0,          # what a robot found standing this long ago at most is on the shared map; then only what stayed
    local_scans=15,          # a robot's own surroundings are judged on its last scans only: this many…
    local_radius_m=10.0,     # …and this far around it; 0: the shared map alone, as before
    recheck_s=20.0,          # the robots' maps are compared with each other this often
    zone_m=4.0,              # frontiers are cut into zones of about this size
    zone_min_m=1.0,          # shorter pieces of frontier are not zones (4 cells of 0.25 m)
    gain_radius_m=3.0,       # unknown area counted around a zone
    gain_weight=0.35,        # metres of travel one m² of unknown area is worth
    separation_m=6.0,        # two robots' zones repel each other within this distance
    rival_weight=1.0,        # a zone another robot is closer to costs that many times the difference
    sticky_m=6.0,            # a robot keeps its zone unless another is this much better
    goal_tolerance_m=1.0,
    goto_tolerance_m=0.4,    # a robot sent to a point by hand stops this close to it
    patience_s=25.0,         # robot time without getting closer before a zone is given up
    absent_after_s=10.0,     # a robot without a scan for this long no longer counts for the others
    radius_m=60.0,           # nothing is explored farther than this from the origin
    origin=None,             # centre of the area [x, y]; by default where the first robot started
    patrol=False,            # once everything is explored, go back to the ground that has warmed up (sectors.py)
    revisit_heat=0.5,        # ground is worth going back to from this importance (of 1: never looked at)
    revisit_m=40.0,          # metres of travel that warm ground all around a place is worth
    revisit_retry_s=120.0,   # a place that could not be reached is left alone this long
    speed_mps=0.8,
    turn_rps=0.8,
    lookahead_m=1.2,
    giveway_min_height_m=0.0,  # moving objects lower than this do not make a robot wait
    sectors=None,            # what is known, what is to identify and what matters most (sectors.py)
    priority_m=25.0,         # metres of travel that one point of importance of a zone is worth
)


# --- Car-like robots ("steering": "ackermann" on the robot) -------------------------
CAR_TURN_RADIUS_M = 1.6          # default turning radius of the routes (rear axle centre)
CAR_AXLE_TO_CENTRE_M = 0.325     # default distance from the rear axle to the robot's middle
CAR_REVERSE_SPEED_MPS = 0.25     # default speed backwards
CAR_ESCAPE_M = 1.5               # a robot standing too close to an obstacle may still leave:
CAR_ESCAPE_COST = 9.0            # cells this near to it are open to its route, at this cost
CAR_ROUTE_GOAL_SHIFT_M = 1.0     # a route is kept while its goal has not moved more than this
ARRIVAL_SLACK_M = 0.15           # a robot sent to a point by hand is there within the
                                 # tolerance plus this
GOTO_RESUME_M = 1.0              # a robot that stopped short of that point sets off again
                                 # once the map opens a cell this much closer to it
CAR_STUCK_S = 6.0                # told to move for that long without moving: stuck
CAR_STUCK_TRAVEL_M = 0.25        # "moving" means having covered this distance
CAR_ACCELERATION_MPS2 = 0.5      # 0 to 0.4 m/s in 0.8 s: 1.5 jolted the Patrol (150 kg)
CAR_DECELERATION_MPS2 = 0.8      # planned slowdowns (a turn, the end of a leg); a stop stays
                                 # immediate (halt)
BLOCKED_AFTER_S = 3.0            # something stays in the way that long: its place is marked
DROP_LOOK_M = 1.0                # the floor must be there this far along the route of a car-like robot
LOOK_PAST_BLIND_M = 0.4          # the live check of a car-like robot looks this far beyond what its lidar cannot see
BLOCKED_STATIC_S = 120.0         # how long a place found blocked is avoided...
BLOCKED_MOVING_S = 15.0          # ... when only moving objects stood there: people move on
BLOCKED_MARK_M = 0.15            # what is avoided around each return found in the way...
BLOCKED_MARK_STEP_M = 0.1        # ... one mark for each square of this side that holds returns
BLOCKED_GONE_S = 2.0             # a mark is dropped once its place has been empty that long...
BLOCKED_LOOK_M = 0.5             # ... for the robot that laid it, if it has moved less than this
CORRIDOR_STEP_M = 0.1            # the body is laid every 0.1 m of the route ahead (live check)
GIVEWAY_REACH_M = 2.5            # a moving object closer than this, ahead, makes a robot wait
GIVEWAY_HALF_WIDTH_M = 1.5       # ... when it is less than this to the side of its way
GIVEWAY_CONFIRM_S = 0.3          # ... and has stayed in its way this long
GIVEWAY_HOLD_S = 1.0             # the robot sets off again once nothing was there this long
OWN_BODY_M = 1.5                 # a "moving object" this close to a robot is that robot itself
OTHER_BODY_S = 5.0               # what a robot finds where another one passed, up to this long
#                                  after it passed, is that other robot's body
DYNAMIC_CLASS = 3                # class of a moving point in a scan (viewer/README.md)
BODY_LOW_M = 0.2                 # returns between these heights above the ground are in
BODY_HIGH_M = 1.3                # the way of a robot body
GROUND_CLASS = 1                 # class of a ground point in a scan (viewer/README.md)
STEP_MOST_M = 5.0                # a short move by hand (Explorer.step) goes this far at most...
STEP_MOST_DEG = 360.0            # ... and turns this much at most
STEP_SPEED_MPS = 0.4             # its speed, when the fleet's own is higher
STEP_DONE_M = 0.03               # it is over this close to the distance asked for...
STEP_TURN_DONE_RAD = 0.04        # ... and its turn this close to the angle (about 2°)
STEP_TURN_LEAST_RPS = 0.25       # slower than this, a robot does not turn at all
STEP_PATIENCE_S = 45.0           # wall time after which a move that cannot end is dropped
GATE_PATIENCE_S = 150.0          # a door crossing (Explorer.gate) that cannot end is dropped after this long
CAR_LENGTH_M = 0.98              # default length of a car-like body (AgileX Hunter 2.0), for the door crossing


# --- Robot bodies --------------------------------------------------------------------
# The robots of one fleet differ: a quadruped passes under a table that stops the Patrol,
# the Patrol rolls over a cable that stops a small robot. Each robot reads the shared map
# with its own body: these keys of its entry in robots.json (bodies.json gives them by
# model), else those of "exploration".
BODY_KEYS = ('robot_radius_m', 'body_radius_m', 'safety_m', 'max_slope_deg', 'max_step_m',
             'height_m', 'width_m')


def robot_body(robot_config, config):
    """The body of one robot (None for a key given nowhere):
    robot_radius_m  circle around the robot;
    body_radius_m   circles covering a car-like robot (its body_circles_m);
    safety_m        kept from obstacles beyond those circles, and beside the live corridor;
    max_slope_deg   steepest slope it climbs;
    max_step_m      it rolls or steps over what stands lower (default: the 0.2 m of the map);
    height_m        it passes under what hangs higher (default: the 1.3 m of the map);
    width_m         its width, for the corridor of the live checks."""
    return {key: robot_config.get(key, config.get(key)) for key in BODY_KEYS}


def body_key(body):
    """The same key for two robots of the same body: they share one view of the map."""
    return tuple(body[key] for key in BODY_KEYS)


def sized(body):
    """True for a body that gives its own heights: it reads the slices of the columns."""
    return body['max_step_m'] is not None or body['height_m'] is not None


def body_band(body):
    """(low, high): heights above the ground between which something is in its way."""
    low = BODY_LOW_M if body['max_step_m'] is None else body['max_step_m']
    high = BODY_HIGH_M if body['height_m'] is None else body['height_m']
    return low, high


def keep_out_m(body):
    """How far from an obstacle the middle of the robot (or of each circle of a car-like
    robot) must stay."""
    radius = body['robot_radius_m'] if body['body_radius_m'] is None else body['body_radius_m']
    return radius+body['safety_m']


def corridor_half_width_m(body):
    """Half the width of the corridor the live scan must leave clear ahead of the robot:
    half its width plus its safety distance; without `width_m`, its radius less 0.1 m."""
    if body['width_m'] is None:
        return body['robot_radius_m']-0.1
    return body['width_m']/2+body['safety_m']


def slice_bits(body):
    """(in the way, above, below): masks of the height slices (bit k for slice k of
    SLICE_EDGES_M) in the way of `body`, above its height (it passes under) and below what
    it rolls over. A slice partly in its band counts whole: a 0.15 m step reads from 0.10 m."""
    low, high = body_band(body)
    band = above = below = 0
    for k in range(len(SLICE_EDGES_M)-1):
        if SLICE_EDGES_M[k] >= high:
            above |= 1 << k
        elif SLICE_EDGES_M[k+1] <= low:
            below |= 1 << k
        else:
            band |= 1 << k
    return band, above, below


def body_obstacle(score, slices, sliced, body, threshold):
    """Columns in the way of `body`: `slices` (the masks of fuse_columns) in its band. A
    body without `max_step_m` nor `height_m`, and the columns whose robot gave no slices,
    keep the single band of the map (0.2 to 1.3 m above the ground: `score`)."""
    single_band = score >= threshold
    if not sized(body):
        return single_band
    band, _, _ = slice_bits(body)
    return np.where(sliced, (slices & band) != 0, single_band)


def moving_in_the_way(objects, pose, direction, fleet, min_height_m=0.0):
    """True when one of the moving `objects` is close ahead of a robot at `pose` (x, y,
    yaw of its middle), in its direction of travel (FORWARD or REVERSE). One passing
    behind or beside it does not stop it: on 2 Dec 2026 people walking behind the Patrol
    stopped its exploration. `fleet`: (x, y) of every robot; an object close to one of
    them is that robot, seen moving by the LiDAR of the others. `min_height_m`: lower
    objects do not count (`giveway_min_height_m`: while the Patrol drove, 24 of the 200
    "moving" objects were the size of a person, the others still things whose outline
    shifted; what really stands in its way still stops it, by the live corridor)."""
    x, y, yaw = pose
    for item in objects:
        if min_height_m > 0 and item['size'][2] < min_height_m:
            continue
        dx = item['x'] - x
        dy = item['y'] - y
        if math.hypot(dx, dy) >= GIVEWAY_REACH_M:
            continue
        along = (dx * math.cos(yaw) + dy * math.sin(yaw)) * direction
        aside = -dx * math.sin(yaw) + dy * math.cos(yaw)
        if along <= 0.0 or abs(aside) >= GIVEWAY_HALF_WIDTH_M:
            continue
        gaps = [math.hypot(item['x'] - fx, item['y'] - fy) for fx, fy in fleet]
        if min(gaps) <= OWN_BODY_M:
            continue
        return True
    return False


def blocked_memory_s(hits):
    """How long a place found blocked is avoided, given the returns that stood there
    (rows x, y, z, class): people move on, a box does not."""
    static_hits = hits[hits[:, 3] != DYNAMIC_CLASS]
    if len(static_hits) == 0:
        return BLOCKED_MOVING_S
    return BLOCKED_STATIC_S


def returns_in_the_way(cloud, ground_z, pose, direction, start_m, reach_m, half_width_m,
                       band=(BODY_LOW_M, BODY_HIGH_M)):
    """Rows of `cloud` (x, y, z, class) standing where the robot is about to drive.

    pose: (x, y, yaw) of the middle of the robot; direction: FORWARD or REVERSE.
    The corridor goes from `start_m` to `reach_m` from the middle, `half_width_m` to each
    side. Ground points do not count, nor what is outside the `band` of heights above the
    ground that stand in the way of the robot's body (body_band)."""
    x, y, yaw = pose
    # The whole scan is up to 100 000 points, at every driving cycle: the box around the
    # corridor first, the exact test on what is in it.
    box = max(reach_m, half_width_m)
    near = (np.abs(cloud[:, 0]-x) < box) & (np.abs(cloud[:, 1]-y) < box)
    cloud = cloud[near]
    dx = cloud[:, 0] - x
    dy = cloud[:, 1] - y
    along = (dx * math.cos(yaw) + dy * math.sin(yaw)) * direction
    aside = -dx * math.sin(yaw) + dy * math.cos(yaw)
    height = cloud[:, 2] - ground_z
    in_corridor = (along > start_m) & (along < reach_m) & (np.abs(aside) < half_width_m)
    at_body_height = (height > band[0]) & (height < band[1])
    not_ground = cloud[:, 3] != GROUND_CLASS
    return cloud[in_corridor & at_body_height & not_ground]


def returns_on_the_route(cloud, ground_z, pose, direction, start_m, poses, half_width_m,
                         band=(BODY_LOW_M, BODY_HIGH_M)):
    """Rows of `cloud` (x, y, z, class) that the body would touch along its route.

    pose: (x, y, yaw) of the middle of the robot now; poses: [(x, y, yaw), ...] of its middle
    over the next metres of its route (car.Follower.poses_ahead). The body is taken as a
    rectangle `start_m` long to the front and to the rear of its middle and `half_width_m`
    wide to each side, laid at each of these poses. As in returns_in_the_way, only what
    stands beyond `start_m` now counts (ahead, or behind in reverse), ground points do not,
    nor what is outside the `band` of heights; on a straight route the two functions give
    the same returns. In a bend the straight corridor looks outside the bend, where the
    robot does not go, and not inside it, where its flank passes."""
    x, y, yaw = pose
    if len(poses) == 0:
        return cloud[:0]
    farthest = 0.0
    for pose_x, pose_y, _ in poses:
        farthest = max(farthest, math.hypot(pose_x-x, pose_y-y))
    box = farthest+start_m+half_width_m
    near = (np.abs(cloud[:, 0]-x) < box) & (np.abs(cloud[:, 1]-y) < box)
    cloud = cloud[near]
    dx = cloud[:, 0] - x
    dy = cloud[:, 1] - y
    along = (dx * math.cos(yaw) + dy * math.sin(yaw)) * direction
    height = cloud[:, 2] - ground_z
    at_body_height = (height > band[0]) & (height < band[1])
    not_ground = cloud[:, 3] != GROUND_CLASS
    cloud = cloud[(along > start_m) & at_body_height & not_ground]
    touched = np.zeros(len(cloud), dtype=bool)
    for pose_x, pose_y, pose_yaw in poses:
        dx = cloud[:, 0] - pose_x
        dy = cloud[:, 1] - pose_y
        ahead = dx * math.cos(pose_yaw) + dy * math.sin(pose_yaw)
        aside = -dx * math.sin(pose_yaw) + dy * math.cos(pose_yaw)
        touched |= (np.abs(ahead) < start_m) & (np.abs(aside) < half_width_m)
    return cloud[touched]


def seen_from_m(worker, pose, direction):
    """How far from the middle of a robot, the way it drives, its lidar starts to see: its
    `blind_range_m` (the lidar gives no return closer) from where the sensor sits along
    the robot. 0 without that setting, or before the first scan.

    The Patrol's lidar is 0.275 m behind its middle and gives nothing closer than 0.8 m:
    forwards it sees from 0.53 m (the bumper is at 0.49), backwards from 1.08 m only,
    0.59 m behind the bumper. The corridor of its live check ended at 1.10 m: in reverse
    it looked at 2 cm of what the lidar can see (3 Dec 2026)."""
    blind_range_m = worker.config.get('blind_range_m')
    sensor = getattr(worker, 'sensor', None)
    if blind_range_m is None or sensor is None:
        return 0.0
    x, y, yaw = pose
    ahead = (sensor[0]-x) * math.cos(yaw) + (sensor[1]-y) * math.sin(yaw)
    return ahead * direction + blind_range_m


def on_the_route(places, poses, half_length_m, half_width_m):
    """True when one of `places` (N×2: x, y) lies under the body laid at one of `poses`
    [(x, y, yaw), ...]: a rectangle `half_length_m` to the front and to the rear of its
    middle, `half_width_m` to each side."""
    for pose_x, pose_y, pose_yaw in poses:
        dx = places[:, 0] - pose_x
        dy = places[:, 1] - pose_y
        ahead = dx * math.cos(pose_yaw) + dy * math.sin(pose_yaw)
        aside = -dx * math.sin(pose_yaw) + dy * math.cos(pose_yaw)
        under = (np.abs(ahead) < half_length_m) & (np.abs(aside) < half_width_m)
        if under.any():
            return True
    return False


def blocked_marks(hits, expiry, robot_id, stood):
    """The places to avoid for returns found in the way (rows x, y, z, class): a small
    disc on each square of BLOCKED_MARK_STEP_M that holds one, as (x, y, radius, expiry,
    watch) for Explorer.blocked. One disc of 0.4 m around their middle, plus the distance
    kept from every obstacle, closed an aisle of 2 m for a handrail that the edge of the
    corridor brushed (the Patrol, 3 Dec 2026).

    watch: who laid the mark and from where (`robot_id`, `stood` = its x, y), and since
    when that robot sees the place empty (Explorer.seen_empty)."""
    squares = np.unique(np.round(hits[:, :2]/BLOCKED_MARK_STEP_M).astype(int), axis=0)
    marks = []
    for column, row in squares:
        watch = dict(robot=robot_id, stood=stood, quiet_since=None)
        marks.append((float(column*BLOCKED_MARK_STEP_M), float(row*BLOCKED_MARK_STEP_M),
                      BLOCKED_MARK_M, expiry, watch))
    return marks


def car_cost(grid, cost, x, y, closed=None):
    """Cost map for the route of a car-like robot standing at (x, y): the explorer's, with
    the cells around the robot opened when they are only too close to an obstacle. The
    robot could not leave such a place otherwise (its own cell has no cost).
    closed: the cells where another robot stands (a mask). They stay closed: before
    4 Dec 2026 those too close to an obstacle were opened again with the rest, and the
    route of a car parked within CAR_ESCAPE_M of another robot could cross its place."""
    near = np.zeros(grid.shape, dtype=bool)
    grid.stamp(near, x, y, CAR_ESCAPE_M)
    opened = cost.copy()
    opened[near & (grid.cls == MARGIN)] = CAR_ESCAPE_COST
    if closed is not None:
        opened[closed] = 0
    return opened


def disc(radius_cells):
    r = int(math.ceil(radius_cells))
    y, x = np.ogrid[-r:r+1, -r:r+1]
    return x*x+y*y <= radius_cells*radius_cells


class Grid:
    """Dense arrays over the bounding box of the known columns; row = y, column = x."""

    def __init__(self, cell, x0, y0, shape):
        self.cell, self.x0, self.y0, self.shape = cell, x0, y0, shape

    def index(self, x, y):
        return int(math.floor(y/self.cell))-self.y0, int(math.floor(x/self.cell))-self.x0

    def inside(self, i, j):
        return 0 <= i < self.shape[0] and 0 <= j < self.shape[1]

    def world(self, i, j):
        return (j+self.x0+.5)*self.cell, (i+self.y0+.5)*self.cell

    def stamp(self, mask, x, y, radius, value=True):
        """Set a disc of `radius` metres around (x, y)."""
        i, j = self.index(x, y)
        r = int(math.ceil(radius/self.cell))
        i0, i1, j0, j1 = max(i-r, 0), min(i+r+1, self.shape[0]), max(j-r, 0), min(j+r+1, self.shape[1])
        if i0 >= i1 or j0 >= j1:
            return
        yy, xx = np.ogrid[i0-i:i1-i, j0-j:j1-j]
        mask[i0:i1, j0:j1][xx*xx+yy*yy <= (radius/self.cell)**2] = value


OFFSET = 1 << 20


def pack(ix, iy):
    """Cells as sortable integers, for the masks that outlive one map."""
    return (np.asarray(ix, dtype=np.int64)+OFFSET)*(2*OFFSET)+np.asarray(iy, dtype=np.int64)+OFFSET


def remembered(keys, grid):
    """Boolean raster of remembered cells over `grid`."""
    mask = np.zeros(grid.shape, dtype=bool)
    if keys is not None and len(keys):
        j, i = keys//(2*OFFSET)-OFFSET-grid.x0, keys % (2*OFFSET)-OFFSET-grid.y0
        ok = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
        mask[i[ok], j[ok]] = True
    return mask


def remember(keys, mask, grid):
    ii, jj = np.nonzero(mask)
    new = pack(jj+grid.x0, ii+grid.y0)
    return new if keys is None else np.union1d(keys, new)


SLOPE_HALF_BASE_M = 0.5         # slopes are measured over 1 m (±0.5 m), on the terrain
                                 # smoothed over 1.25 m: 2 and 5 cells of 0.25 m


def slopes(ground, observed, cell, blind_radius_m):
    """Terrain and its slope from the ground heights known in `observed` cells.
    Returns (terrain: the heights, interpolated where they are missing and NaN far from
    any; slope in degrees over a robot length, 0 where too little ground is known around).
    The lengths are in metres: cells of 0.125 m see the same slopes as cells of 0.25 m."""
    half = max(1, int(round(SLOPE_HALF_BASE_M/cell)))
    smoothing = 2*half+1
    valid = observed.astype(np.float32)
    values = np.where(observed, ground, 0).astype(np.float32)
    terrain = np.where(observed, ground, np.nan).astype(np.float32)
    for size in (smoothing, 2*int(math.ceil(blind_radius_m/cell))+3):
        support = ndimage.uniform_filter(valid, size=size, mode='constant')
        mean = ndimage.uniform_filter(values, size=size, mode='constant')/np.maximum(support, 1e-6)
        fill = np.isnan(terrain) & (support > 1e-4)
        terrain[fill] = mean[fill]
        if size == smoothing:
            smooth = np.where(support > 1e-4, mean, np.nan)
            supported = support > 0.3                  # enough ground around
    smooth = np.where(np.isnan(smooth), terrain, smooth)
    smooth = np.where(np.isnan(smooth), 0, smooth)
    # Slope over a robot length, on the smoothed surface.
    gx = (np.roll(smooth, -half, axis=1)-np.roll(smooth, half, axis=1))/(2*half*cell)
    gy = (np.roll(smooth, -half, axis=0)-np.roll(smooth, half, axis=0))/(2*half*cell)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    slope[~supported] = 0
    return terrain, slope, supported


def traversal(known, lethal, slope, body, config, cell):
    """Where a robot of `body` can be, and at what cost: (passable, free, cost). `lethal`:
    cells a robot must not touch; it is kept away from them by its radius and its safety
    margin (keep_out_m: car-like robots covered by several circles, their `body_circles_m`,
    car_planner.py, by the radius of one of those circles)."""
    clearance = edt(~lethal)*cell if lethal.any() else np.full(lethal.shape, 1e3)
    passable = known & ~lethal
    keep_out = keep_out_m(body)
    free = passable & (clearance >= keep_out)
    near = np.clip(1-(clearance-keep_out)/config['margin_m'], 0, 1)
    cost = (1+8*near**2+2*np.clip(slope/body['max_slope_deg'], 0, 1)**2).astype(np.float32)
    cost[~free] = 0
    return passable, free, cost


def passage_ages(grid, points, ages, radius_m):
    """For each cell of `grid`, how many seconds ago a body last covered it (inf: never).
    points: [(x, y), ...] where the middle of the robot was; ages: how long ago, one per
    point; radius_m: how far around its middle the body covers the ground."""
    passed = np.full(grid.shape, np.inf, dtype=np.float32)
    if len(points) == 0:
        return passed
    points = np.asarray(points, dtype=np.float64)
    column = np.floor(points[:, 0]/grid.cell).astype(np.int64)-grid.x0
    row = np.floor(points[:, 1]/grid.cell).astype(np.int64)-grid.y0
    reach = int(math.ceil(radius_m/grid.cell))
    di, dj = np.mgrid[-reach:reach+1, -reach:reach+1]
    in_disc = di*di+dj*dj <= (radius_m/grid.cell)**2
    di, dj = di[in_disc], dj[in_disc]
    i = (row[:, None]+di[None, :]).ravel()
    j = (column[:, None]+dj[None, :]).ravel()
    age = np.repeat(np.asarray(ages, dtype=np.float32), len(di))
    inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
    flat, age = i[inside]*grid.shape[1]+j[inside], age[inside]
    # the most recent passage over each cell: sorted by cell then by age, the first of each
    order = np.lexsort((age, flat))
    flat, age = flat[order], age[order]
    first = np.ones(len(flat), dtype=bool)
    first[1:] = flat[1:] != flat[:-1]
    passed.ravel()[flat[first]] = age[first]
    return passed


def passages(grid, robots, owners, config):
    """What the robots' own bodies take off the map: (limits, others).

    What a lidar finds is on the map, wherever the robot has driven before: only its data
    tell whether something is still there. Until 3 Dec 2026 everything within the robot's
    radius of its whole trail, and within a metre of the robot, was erased whenever it was
    seen: on the Patrol an object 0.43 m high lying on an aisle it had driven read "free"
    from 6 m away, and whatever went under the lowest ring of its lidar (0.4 m high:
    closer than 0.5 m to the bumper) vanished when only the map could still tell it was
    there. Two things remain that are no obstacle:
    - what a robot's own columns hold under its body at this moment (`half_width_m`
      around its middle): it stands there;
    - what another robot's lidar finds where this one stands, or found where it passed up
      to OTHER_BODY_S after it passed (its radius around its trail): its body.

    limits: for each set of columns, a grid of seconds: what that robot found in a cell
    longer ago than that is erased (inf: nothing is). A set of columns that belongs to
    no robot given (`owners`: None) is treated as another robot's; with a trail that
    gives no ages, as before: nothing stands where any robot has driven.
    others: robot id -> where another robot stands or has just passed, for local_view."""
    shape = grid.shape
    own, body = {}, {}
    for k, robot in enumerate(robots):
        radius_m = robot.get('radius_m') or config['robot_radius_m']
        if k in owners:
            here = [robot['pose'][:2]] if robot['pose'] else []
            own[k] = passage_ages(grid, here, [0.0]*len(here), robot.get('half_width_m') or radius_m)
        if robot.get('absent'):
            continue                          # gone silent: whatever stands where it was is on the map
        if len(robots) == 1 and owners == [k]:
            continue                          # alone on the map: nobody sees its body
        points = [point[:2] for point in robot.get('trail') or ()]
        ages = robot.get('trail_ages')
        if ages is None or len(ages) != len(points):
            ages = [0.0]*len(points)          # an undated trail: as if the robot had just passed
        around = passage_ages(grid, points, list(ages), radius_m)
        if robot['pose']:
            here = np.zeros(shape, dtype=bool)
            grid.stamp(here, *robot['pose'][:2], radius_m+0.35)
            around[here] = 0.0
        body[k] = around-OTHER_BODY_S
    limits = []
    for owner in owners:
        limit = np.full(shape, np.inf, dtype=np.float32)
        for k in range(len(robots)):
            if k == owner:
                limit = np.minimum(limit, own[k])
            elif k in body:
                limit = np.minimum(limit, body[k])
        limits.append(limit)
    others = {}
    for k, robot in enumerate(robots):
        if robot.get('id') is None:
            continue
        mask = np.zeros(shape, dtype=bool)
        for other, passed in body.items():
            if other != k:
                mask |= passed <= 0
        others[robot['id']] = mask
    return limits, others


def looking(robots):
    """The poses the heat map takes a look from: those of the robots that still send scans."""
    return [robot['pose'] for robot in robots if robot['pose'] and not robot.get('absent')]


def absent_robots(workers, robots, now, after_s):
    """The robots that have gone silent: {robot id: seconds since its last scan}, for
    those whose last scan (`completed_at` of its worker, time.monotonic()) is older than
    `after_s`; their entry in `robots` (same order as `workers`) is marked `absent`.
    Such a robot may have been switched off, carried away, or still stand there: nobody
    knows. So it no longer counts for the others: its body is not kept off their map
    (their own lidar says what stands there), the place it was at does not bar their
    routes, and it claims no zone. Its map stays: walls do not leave with it. Seen on
    3 Dec 2026: the Scout's computer went silent next to the Patrol's start, and for
    eleven minutes the Patrol could not be sent past a disc of 1.3 m around that place."""
    absent = {}
    for worker, robot in zip(workers, robots):
        seen_at = getattr(worker, 'completed_at', None)
        if seen_at is not None and now-seen_at > after_s:
            absent[robot['id']] = now-seen_at
            robot['absent'] = True
    return absent


def void_mask(grid, drops, keep_m):
    """Cells of `grid` where the floor is missing. drops: arrays N×2 of the places (x, y)
    where the robots' lidars found it missing (FloorWatch.drops); keep_m: how far around
    each the floor is not trusted either (the cell that holds the edge is not marked)."""
    void = np.zeros(grid.shape, dtype=bool)
    for centres in drops or ():
        if len(centres) == 0:
            continue
        column = np.floor(centres[:, 0]/grid.cell).astype(np.int64)-grid.x0
        row = np.floor(centres[:, 1]/grid.cell).astype(np.int64)-grid.y0
        inside = (row >= 0) & (row < grid.shape[0]) & (column >= 0) & (column < grid.shape[1])
        void[row[inside], column[inside]] = True
    if void.any():
        void = dilate(void, keep_m/grid.cell+0.5)
    return void


def build_map(columns, cell, robots, config, origin=None, blocked=(), memory=None, given_up=(),
              bodies=None, drops=None, sectors=None):
    """Traversability map from the robots' elevation columns.

    columns: list of arrays from SpatialCache.columns (x index, y index, ground, weight,
    evidence that something stays there, top, time of the last look, evidence that
    something stands there now, and the same by height slice). Where several robots know
    a column, the obstacle evidence of the one that looked last and has an opinion is
    kept: what a robot saw a minute ago does not stand against what another sees now.
    This map only holds what stays: what stands somewhere for a moment is each robot's
    own business (local_view).
    robots: [{'pose': (x, y, z, yaw) or None, 'trail': [[x, y, z], ...], 'radius_m': its
    robot_radius_m (optional)}]. Also optional, for what its body takes off the map
    (passages): 'id', 'columns' (which of `columns` are its own, by index), 'trail_ages'
    (seconds since it was at each point of its trail) and 'half_width_m' (of its body).
    blocked: extra (x, y, radius) discs to avoid (bumps).
    memory: dict kept by the caller between two maps ('seen', 'inspected'): a cell
    once known never becomes a frontier again, whatever happens to its evidence.
    given_up: (x, y) of zones that did not open up; their surroundings count as inspected.
    drops: where the floor is missing (void_mask): no robot goes there, nor closer than
    it keeps from an obstacle, and there is nothing to explore; shown as a slope.
    sectors: the areas of the mission (sectors.py): nothing is to be explored in those
    that are known.
    bodies: the robot bodies to plan for (robot_body); by default the one of `config`.
    Each gets its own view in `grid.views` (body_key → cls, cost, free, frontier,
    obstacle, steep); grid.cls, cost, free, obstacle and steep are those of the first
    body, grid.frontier gathers the frontiers of all of them.
    Returns a Grid with cls, ground, cost, slope, zones… or None without data."""
    kept, owners = [], []
    for index, rows in enumerate(columns):
        if not len(rows):
            continue
        kept.append(rows)
        owner = None
        for k, robot in enumerate(robots):
            if robot.get('columns') == index:
                owner = k
        owners.append(owner)
    columns = kept
    if not columns:
        return None
    if not bodies:
        bodies = [robot_body({}, config)]
    pad = int(math.ceil((config['blind_radius_m']+2)/cell))
    # The grid covers the ground the robots have seen, `pad` around it, and each robot's
    # own view; not every column. A LiDAR in a hall catches a few walls 70 m away through
    # the glazing: with them the grid of the Patrol was 105 m by 92 m for 50 m by 33 m of
    # ground seen, and a planning cycle took 4 times longer (3 Dec 2026). What stands
    # farther than `pad` from any ground seen is in nobody's way.
    seen = [c[~np.isnan(c[:, 2]) & (c[:, 3] > 0), :2] for c in columns]
    seen = [cells for cells in seen if len(cells)]
    if not seen:
        seen = [c[:, :2] for c in columns]           # no ground yet: everything
    low = np.min([cells.min(axis=0) for cells in seen], axis=0)
    high = np.max([cells.max(axis=0) for cells in seen], axis=0)
    own = int(math.ceil(config['local_radius_m']/cell))
    for robot in robots:
        if robot['pose']:
            point = np.floor(np.array(robot['pose'][:2])/cell)
            low, high = np.minimum(low, point-own), np.maximum(high, point+own)
    x0, y0 = int(low[0])-pad, int(low[1])-pad
    shape = (int(high[1])-y0+pad+1, int(high[0])-x0+pad+1)
    grid = Grid(cell, x0, y0, shape)

    limits, grid.others = passages(grid, robots, owners, config)
    weight, total, score, latest, slices, sliced = fuse_columns(columns, grid, config, limits)
    grid.score, grid.latest = score, latest
    observed = weight > 0
    ground = np.full(shape, np.nan, dtype=np.float32)
    ground[observed] = total[observed]/weight[observed]
    obstacles = {}
    for body in bodies:
        obstacles[body_key(body)] = body_obstacle(score, slices, sliced, body, config['obstacle_score'])
    # What stands in the way of any of the robots: it is known, not to be explored.
    obstacle = np.zeros(shape, dtype=bool)
    for body_obstacles in obstacles.values():
        obstacle |= body_obstacles

    # Where a robot drove is explored ground. What stands there is what the lidars say:
    # the robots' own bodies are already out of the columns (passages).
    driven = np.zeros(shape, dtype=bool)
    assumed = np.zeros(shape, dtype=bool)
    for robot in robots:
        trail = np.zeros(shape, dtype=bool)
        for x, y, *_ in robot.get('trail') or ():
            i, j = grid.index(x, y)
            if grid.inside(i, j):
                trail[i, j] = True
        radius_m = robot.get('radius_m') or config['robot_radius_m']
        if trail.any():
            driven |= dilate(trail, radius_m/cell)
        if robot['pose'] and not robot.get('absent'):
            grid.stamp(driven, *robot['pose'][:2], radius_m+0.35)
            # Its own LiDAR's blind disc when its entry gives one (robots of two kinds).
            grid.stamp(assumed, *robot['pose'][:2], robot.get('blind_radius_m') or config['blind_radius_m'])
    # Where the floor is missing: a staircase going down gives the lidar no return, and
    # the blind disc under the robot was taken as free ground up to its edge.
    void = void_mask(grid, drops, config['drop_keep_m'])
    closed = obstacle | void
    explored = (weight >= config['min_weight']) | driven
    explored |= assumed & ~closed
    filled = close(explored | closed, config['gap_fill_m']/cell) & ~closed
    known = explored | filled

    # Terrain everywhere it is needed: observed, else interpolated from around.
    terrain, slope, _ = slopes(ground, observed, cell, config['blind_radius_m'])
    bumps = np.zeros(shape, dtype=bool)
    for x, y, radius in blocked:
        grid.stamp(bumps, x, y, radius)
    settled = known | closed
    if sectors is not None:
        settled |= sectors.mask(grid)       # the team has been there: nothing to find out
    worth, seen = unknown_worth(grid, robots, settled, memory, given_up, config)
    near_unknown = ndimage.binary_dilation(worth, structure=np.ones((3, 3), dtype=bool))
    if origin is not None:
        ii, jj = np.nonzero(near_unknown)
        xs, ys = (jj+x0+.5)*cell, (ii+y0+.5)*cell
        far = np.hypot(xs-origin[0], ys-origin[1]) > config['radius_m']
        near_unknown[ii[far], jj[far]] = False

    grid.views = {}
    frontier = np.zeros(shape, dtype=bool)
    for body in bodies:
        key = body_key(body)
        if key in grid.views:
            continue
        body_obstacles = obstacles[key]
        steep = known & ~body_obstacles & ~driven & (slope > body['max_slope_deg'])
        steep |= void & ~body_obstacles
        passable, free, cost = traversal(known, body_obstacles | steep | bumps, slope, body, config, cell)
        # Frontier: free cells touching an unknown area large enough to matter.
        body_frontier = free & near_unknown
        cls = classes(passable, free, steep, body_obstacles, body_frontier)
        if sized(body):
            passable_marks(cls, slices, sliced, body)
        grid.views[key] = SimpleNamespace(cls=cls, cost=cost, free=free, frontier=body_frontier,
                                          obstacle=body_obstacles, steep=steep)
        frontier |= body_frontier
    first = grid.views[body_key(bodies[0])]
    grid.known, grid.driven, grid.bumps, grid.void = known, driven, bumps, void
    grid.obstacle, grid.steep = first.obstacle, first.steep
    grid.slices, grid.sliced = slices, sliced
    grid.cls, grid.terrain, grid.cost, grid.slope, grid.free = first.cls, terrain, first.cost, slope, first.free
    grid.frontier, grid.unknown = frontier, worth
    grid.explored_m2 = float(seen.sum()*cell*cell)
    grid.zones = zones(grid, config)
    return grid


def dilate(mask, radius_cells):
    """`mask` grown by a disc of `radius_cells`. A distance transform costs the same
    whatever the radius; binary_dilation with a disc grows with its area, and with cells
    of 0.125 m every radius is twice as many cells."""
    return edt(~mask) <= radius_cells


def close(mask, radius_cells):
    """Morphological closing of `mask` by a disc of `radius_cells` (dilate, then erode),
    with distance transforms (dilate)."""
    grown = dilate(mask, radius_cells)
    if grown.all():
        return grown
    return edt(grown) > radius_cells


def fuse_columns(columns, grid, config, limits=None):
    """The robots' elevation columns on `grid`: (weight and weighted sum of the ground
    observations, obstacle evidence and time of the robot that looked last and has an
    opinion, its height slices (masks, see body_obstacle), and where that robot gave
    slices).
    limits: for each set of columns, what the robots' bodies take off it (passages): the
    obstacle evidence of a column found longer ago than the seconds of its cell."""
    shape = grid.shape
    weight = np.zeros(shape, dtype=np.float32)
    total = np.zeros(shape, dtype=np.float32)
    score = np.zeros(shape, dtype=np.float32)
    latest = np.full(shape, -np.inf, dtype=np.float32)
    slices = np.zeros(shape, dtype=np.int32)
    sliced = np.zeros(shape, dtype=bool)
    for index, rows in enumerate(columns):
        i, j = rows[:, 1].astype(np.int64)-grid.y0, rows[:, 0].astype(np.int64)-grid.x0
        inside = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
        if not inside.all():                 # columns far from any ground seen (build_map)
            rows, i, j = rows[inside], i[inside], j[inside]
        gone = np.zeros(len(rows), dtype=bool)
        if limits is not None:
            # found before a robot's body was there (never found: nothing to erase anyway)
            found_ago = rows[:, 8] if rows.shape[1] > 8 else np.full(len(rows), np.inf, dtype=np.float32)
            gone = found_ago > limits[index][i, j]
        seen = ~np.isnan(rows[:, 2]) & (rows[:, 3] > 0)
        weight[i[seen], j[seen]] += rows[seen, 3]
        total[i[seen], j[seen]] += rows[seen, 3]*rows[seen, 2]
        stamps = rows[:, 6] if rows.shape[1] > 6 else np.zeros(len(rows), dtype=np.float32)
        evidence = np.where(gone, 0, rows[:, 4])
        decided = np.ones(len(rows), dtype=bool)
        if rows.shape[1] > 8:
            # What a robot finds standing somewhere at this moment is on the map while
            # it sees it (column 7, found within `standing_s`: column 8), a wall from the
            # first look. Once out of sight, only what has stayed is kept (column 4).
            standing = (rows[:, 7] >= config['obstacle_score']) & (rows[:, 8] <= config['standing_s']) & ~gone
            evidence = np.where(standing, np.maximum(evidence, rows[:, 7]), evidence)
            # A robot has an opinion on a column when something is there for it, or when
            # it sees that nothing stands there. One that only keeps the memory of
            # something it glimpsed has none: its look, however recent, does not erase
            # what another robot has established.
            decided = (evidence >= config['obstacle_score']) | (rows[:, 7] <= 0)
        newer = decided & (stamps >= latest[i, j])
        score[i[newer], j[newer]] = evidence[newer]
        latest[i[newer], j[newer]] = stamps[newer]
        if rows.shape[1] >= COLUMN_FIELDS:
            # The slices by the same rule: what stays, and what stands there now while
            # the robot sees it.
            masks = rows[:, SLICE_STAY_FIELD].astype(np.int32)
            now = rows[:, SLICE_AGE_FIELD] <= config['standing_s']
            masks |= np.where(now, rows[:, SLICE_LIVE_FIELD], 0).astype(np.int32)
            masks[gone] = 0
            slices[i[newer], j[newer]] = masks[newer]
        sliced[i[newer], j[newer]] = rows.shape[1] >= COLUMN_FIELDS
    return weight, total, score, latest, slices, sliced


def unknown_worth(grid, robots, known, memory, given_up, config):
    """(unknown areas large enough to explore, cells seen so far). `known`: what this map
    knows, obstacles included."""
    shape, cell = grid.shape, grid.cell
    # What has been known once stays known: an obstacle whose evidence fades (foliage
    # is seen through one scan out of two) must not turn back into unexplored ground.
    memory = {} if memory is None else memory
    seen = remembered(memory.get('seen'), grid) | known
    memory['seen'] = remember(memory.get('seen'), known, grid)
    # Unknown cells close to where a robot has been were in full view of its LiDAR:
    # if they are still unknown (under a canopy, behind a trunk), going back will
    # not reveal them. Without this the robots circle around every tree.
    visited = np.zeros(shape, dtype=bool)
    for robot in robots:
        for x, y, *_ in list(robot.get('trail') or ())+([robot['pose']] if robot['pose'] else []):
            i, j = grid.index(x, y)
            if grid.inside(i, j):
                visited[i, j] = True
    inspected = (edt(~visited)*cell <= config['inspect_radius_m']
                 if visited.any() else visited)
    for x, y in given_up:
        grid.stamp(inspected, x, y, config['inspect_radius_m']+0.5)
    memory['inspected'] = remember(memory.get('inspected'), inspected, grid)
    inspected |= remembered(memory['inspected'], grid)

    unknown = ~seen & ~inspected
    labels, count = ndimage.label(unknown)
    sizes = np.bincount(labels.ravel(), minlength=count+1)
    large = sizes*cell*cell >= config['pocket_min_m2']
    large[0] = False
    return large[labels], seen


def classes(passable, free, steep, obstacle, frontier):
    """The class of each cell, for the page (viewer/README.md)."""
    cls = np.zeros(passable.shape, dtype=np.uint8)
    cls[passable] = MARGIN
    cls[free] = FREE
    cls[steep] = STEEP
    cls[obstacle] = OBSTACLE
    cls[frontier] = FRONTIER
    return cls


def passable_marks(cls, slices, sliced, body):
    """Free cells where something stands that `body` passes under (UNDER) or rolls over
    (LOW), marked as such in `cls`."""
    _, above, below = slice_bits(body)
    free = cls == FREE
    cls[free & sliced & ((slices & above) != 0)] = UNDER
    cls[free & sliced & ((slices & below) != 0)] = LOW


def map_rows(grid, cls):
    """The map for the site: one row (x index, y index, terrain, class) per known cell."""
    ii, jj = np.nonzero(cls)
    rows = np.empty((len(ii), 4), dtype=np.float32)
    rows[:, 0] = jj+grid.x0
    rows[:, 1] = ii+grid.y0
    rows[:, 2] = np.nan_to_num(grid.terrain[ii, jj])
    rows[:, 3] = cls[ii, jj]
    return rows


def local_view(grid, rows, pose, config, body=None, me=None):
    """The map as one robot drives on it: the shared one (the view of its `body`), with
    what the robot's own last scans say laid over it around the robot. Returns a copy of
    `grid` whose `cost` and `cls` are that robot's.

    rows: from SpatialCache.local_columns (x index, y index, ground, scans that saw it,
    evidence, scans that found something standing, then the same by height slice), in
    the cells of `grid`.
    pose: (x, y, ...) of the robot. Within `local_radius_m` of it:
    - what two of these scans found standing somewhere is an obstacle, whatever it is
      and whatever the shared map says, at once;
    - where two of them saw the ground and none found anything on it, there is nothing:
      an obstacle the shared map has kept there does not exist for this robot;
    - slopes come from the ground these scans saw, where they saw enough of it;
    - elsewhere (under the robot, behind something, a place barely seen) the cell is
      what the shared map remembers.
    A body with its own heights (sized) reads the slices of these scans in its band.
    The shared map still decides what is explored and where the frontiers are.
    me: the id of the robot (as given to build_map). What its scans find where another
    robot stands or has just passed is that robot's body, not an obstacle; what they find
    around itself, or where it drove before, is real (its lidar does not see its own
    body). Without `me`, as before 3 Dec 2026: nothing stands where any robot has driven."""
    body = body or robot_body({}, config)
    shared = grid.views.get(body_key(body)) if hasattr(grid, 'views') else None
    shared = shared or SimpleNamespace(cls=grid.cls, cost=grid.cost, obstacle=grid.obstacle,
                                       frontier=grid.frontier)
    view = Grid(grid.cell, grid.x0, grid.y0, grid.shape)
    view.__dict__.update(grid.__dict__)
    view.cls, view.cost = shared.cls, shared.cost
    radius = config['local_radius_m']
    if pose is None or radius <= 0 or rows is None or not len(rows):
        return view
    cell = grid.cell
    keep_out = keep_out_m(body)
    edge = int(math.ceil((keep_out+config['margin_m'])/cell))+3     # what stands just outside still pushes the robot away
    reach = int(math.ceil(radius/cell))
    ci, cj = grid.index(pose[0], pose[1])
    i0, i1 = max(ci-reach-2*edge, 0), min(ci+reach+2*edge+1, grid.shape[0])
    j0, j1 = max(cj-reach-2*edge, 0), min(cj+reach+2*edge+1, grid.shape[1])
    if i0 >= i1 or j0 >= j1:
        return view
    window = (slice(i0, i1), slice(j0, j1))
    shape = (i1-i0, j1-j0)
    yy, xx = np.ogrid[i0-ci:i1-ci, j0-cj:j1-cj]
    gap = xx*xx+yy*yy
    inside = gap <= reach*reach

    i, j = rows[:, 1].astype(np.int64)-grid.y0-i0, rows[:, 0].astype(np.int64)-grid.x0-j0
    ok = (i >= 0) & (i < shape[0]) & (j >= 0) & (j < shape[1])
    rows, i, j = rows[ok], i[ok], j[ok]
    ok = inside[i, j]
    rows, i, j = rows[ok], i[ok], j[ok]
    ground = np.full(shape, np.nan, dtype=np.float32)
    seen = np.zeros(shape, dtype=bool)
    standing = np.zeros(shape, dtype=bool)
    clear = np.zeros(shape, dtype=bool)
    with_ground = ~np.isnan(rows[:, 2])
    ground[i[with_ground], j[with_ground]] = rows[with_ground, 2]
    seen[i[with_ground], j[with_ground]] = True
    by_slices = sized(body) and rows.shape[1] >= LOCAL_FIELDS
    if by_slices:
        band, above, below = slice_bits(body)
        found = rows[:, LOCAL_STANDING_FIELD].astype(np.int32)
        hit = rows[:, LOCAL_HIT_FIELD].astype(np.int32)
        there = (found & band) != 0
        nothing = (hit & band) == 0
    else:
        # One odd scan does not make an obstacle: it takes two that find something there.
        there = (rows[:, 4] >= config['obstacle_score']) & (rows[:, 5] >= 2)
        nothing = rows[:, 5] == 0
    standing[i[there], j[there]] = True
    # Nor does one glimpse of the ground erase a wall: the place is clear when two of
    # these scans saw its ground and none found anything on it. A wall seen at a slant
    # shows its foot at every scan and its face one scan out of three.
    empty = with_ground & (rows[:, 3] >= 2) & nothing
    clear[i[empty], j[empty]] = True

    driven = grid.driven[window]
    bodies = driven
    others = getattr(grid, 'others', {})
    if me is not None and me in others:
        bodies = others[me][window]
    obstacle = (standing | (shared.obstacle[window] & ~clear)) & ~bodies
    _, slope, supported = slopes(ground, seen, cell, config['blind_radius_m'])
    slope = np.where(supported, slope, grid.slope[window])
    known = grid.known[window] | seen
    steep = known & ~obstacle & ~driven & (slope > body['max_slope_deg'])
    if hasattr(grid, 'void'):
        steep |= grid.void[window] & ~obstacle       # the floor is missing: its last scans do not put it back
    passable, free, cost = traversal(known, obstacle | steep | grid.bumps[window], slope, body, config, cell)

    # Applied a little beyond the radius: the clearances there take the corrected cells into account.
    patch = gap <= (reach+edge)**2
    cls = classes(passable, free, steep, obstacle, free & shared.frontier[window])
    if by_slices:
        marks = np.zeros(shape, dtype=np.int32)
        marks[i, j] = found
        passable_marks(cls, marks, marks != 0, body)
    view.cost, view.cls = shared.cost.copy(), shared.cls.copy()
    view.cost[window][patch] = cost[patch]
    view.cls[window][patch] = cls[patch]
    view.window = (window, patch)
    return view


def zones(grid, config):
    """Frontier cells grouped into connected pieces of about `zone_m`: the tasks."""
    cell = grid.cell
    labels, count = ndimage.label(grid.frontier, structure=np.ones((3, 3), dtype=int))
    if not count:
        return []
    ii, jj = np.nonzero(grid.frontier)
    block = max(1, int(round(config['zone_m']/cell)))
    keys = np.column_stack((labels[ii, jj], (ii+grid.y0)//block, (jj+grid.x0)//block))
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    window = 2*int(round(config['gain_radius_m']/cell))+1
    gain = ndimage.uniform_filter(grid.unknown.astype(np.float32), size=window, mode='constant')*window*window*cell*cell
    result = []
    # The cells of each zone, zone after zone: one sort, instead of a pass over every
    # frontier cell for each zone.
    order = np.argsort(inverse, kind='stable')
    groups = np.split(order, np.flatnonzero(np.diff(inverse[order]))+1)
    least = max(1, int(round(config['zone_min_m']/cell)))
    for members in groups:
        if len(members) < least:
            continue
        zi, zj = ii[members], jj[members]
        ci, cj = zi.mean(), zj.mean()
        middle = int(np.argmin((zi-ci)**2+(zj-cj)**2))
        result.append(dict(cells=(zi, zj), centre=(int(zi[middle]), int(zj[middle])),
                           gain=float(gain[zi[middle], zj[middle]])))
    return result


def line_free(cost, a, b):
    """True when the straight line between two cells only crosses passable cells."""
    steps = int(max(abs(b[0]-a[0]), abs(b[1]-a[1]))*2)+1
    ii = np.round(np.linspace(a[0], b[0], steps+1)).astype(int)
    jj = np.round(np.linspace(a[1], b[1], steps+1)).astype(int)
    return bool((cost[ii, jj] > 0).all())


def trace(parent, cost, goal):
    """Cells from the search start to `goal`, with the needless corners removed."""
    width = cost.shape[1]
    cells, index = [], goal[0]*width+goal[1]
    while index >= 0:
        cells.append((index//width, index % width))
        index = int(parent.flat[index])
        if len(cells) > cost.size:
            return []
    cells.reverse()
    path, anchor = [cells[0]], 0
    while anchor < len(cells)-1:
        reach = anchor+1
        # Farthest cell in sight, looking at most ~12 cells ahead to keep turns gentle.
        for candidate in range(min(len(cells)-1, anchor+12), anchor+1, -1):
            if line_free(cost, cells[anchor], cells[candidate]):
                reach = candidate
                break
        path.append(cells[reach])
        anchor = reach
    return path


def nearest_free(cost, start, reach):
    """Closest passable cell within `reach` cells of `start` (itself if passable)."""
    if cost[start] > 0:
        return start
    i0, i1 = max(start[0]-reach, 0), min(start[0]+reach+1, cost.shape[0])
    j0, j1 = max(start[1]-reach, 0), min(start[1]+reach+1, cost.shape[1])
    ii, jj = np.nonzero(cost[i0:i1, j0:j1] > 0)
    if not len(ii):
        return None
    best = int(np.argmin((ii+i0-start[0])**2+(jj+j0-start[1])**2))
    return int(ii[best]+i0), int(jj[best]+j0)


def reachable_near(dist, grid, x, y, keep=None):
    """The cell a robot can drive to (finite `dist`) that is closest to (x, y), or None.

    keep: (x, y) of the cell chosen on the previous map. It stays the answer unless
    another one is clearly closer: the map changes with every scan, and a goal that
    hopped from one side of a wall to the other would leave the robot hesitating."""
    ii, jj = np.nonzero(np.isfinite(dist))
    if not len(ii):
        return None
    gap = np.hypot((jj+grid.x0+.5)*grid.cell-x, (ii+grid.y0+.5)*grid.cell-y)
    best = int(np.argmin(gap))
    if keep is not None:
        i, j = grid.index(*keep)
        if grid.inside(i, j) and np.isfinite(dist[i, j]) and math.hypot(keep[0]-x, keep[1]-y) < gap[best]+0.5:
            return i, j
    return int(ii[best]), int(jj[best])


def path_length(path):
    """Length in metres of a path [[x, y, z], ...], measured on the map (x, y)."""
    length = 0.0
    for before, after in zip(path, path[1:]):
        length += math.dist(before[:2], after[:2])
    return length


def route(grid, search, goal, pose):
    """Way from the robot to the cell `goal`: ([[x, y, z], ...], length in metres)."""
    path = [[pose[0], pose[1], pose[2]]]
    for i, j in trace(search['parent'], search['cost'], goal):
        x, y = grid.world(i, j)
        z = float(grid.terrain[i, j]) if not np.isnan(grid.terrain[i, j]) else pose[2]
        path.append([round(x, 2), round(y, 2), round(z, 2)])
    return path, path_length(path)


CLAIM_M = 1.5        # a zone belongs to the robot whose goal lies this close to its cells
CONFIRM_S = 3.0      # an offset between two maps is looked at again this long after it was first seen
DOUBT_GAP_M = 0.10   # a map placed by another Optimus is left out when one cell of floor in ten is this far off


def claimed(zone, goals, grid):
    """One of `goals` [(x, y)] lies in this zone, or within CLAIM_M of it."""
    zi, zj = zone['cells']
    for x, y in goals:
        pi, pj = grid.index(x, y)
        if ((zi-pi)**2+(zj-pj)**2).min()*grid.cell**2 < CLAIM_M**2:
            return True
    return False


def assign(robots, zone_list, grid, config):
    """Greedy allocation: {robot index: (zone index, goal cell, travel cost in metres)}.

    robots: [{'dist': distance field or None, 'goal': previous goal (x, y) or None,
    'left': the goals [(x, y)] of robots driven by another Optimus, to which this one
    leaves their zones (option)}]."""
    cell = grid.cell
    reachable = {}
    for r, robot in enumerate(robots):
        if robot['dist'] is None:
            continue
        for z, zone in enumerate(zone_list):
            if claimed(zone, robot.get('left') or (), grid):
                continue
            zi, zj = zone['cells']
            reach = robot['dist'][zi, zj]
            ok = np.isfinite(reach)
            if not ok.any():
                continue
            # The reachable cell closest to the middle of the zone…
            ci, cj = zone['centre']
            pick = np.flatnonzero(ok)[int(np.argmin((zi[ok]-ci)**2+(zj[ok]-cj)**2))]
            # …unless the robot is already heading for this zone: it keeps aiming at
            # the same spot. Zones change shape with every scan; a goal that moved
            # each time would leave the robot turning on the spot.
            kept = False
            if robot.get('goal'):
                pi, pj = grid.index(*robot['goal'])
                gap = (zi[ok]-pi)**2+(zj[ok]-pj)**2
                if gap.min()*cell*cell < 1.5**2:
                    pick, kept = np.flatnonzero(ok)[int(np.argmin(gap))], True
            reachable[(r, z)] = ((int(zi[pick]), int(zj[pick])), float(reach[pick])*cell, kept)
    options = {}
    for (r, z), (goal, travel, kept) in reachable.items():
        zone = zone_list[z]
        value = travel-config['gain_weight']*min(zone['gain'], math.pi*config['gain_radius_m']**2)
        # What matters most first (sectors.py): a zone that would reveal important ground
        # is worth a longer way.
        value -= config.get('priority_m', 0.0)*zone.get('priority', 0.0)
        # Leave a zone to the robot that is closer to it: the robots share the ground
        # instead of following each other.
        rivals = [other[1] for (o, oz), other in reachable.items() if oz == z and o != r]
        if rivals:
            value += config['rival_weight']*max(0.0, travel-min(rivals))
        if kept:
            value -= config['sticky_m']
        gx, gy = grid.world(*goal)
        for x, y in robots[r].get('left') or ():      # as between two robots driven here
            value += 3*max(0.0, config['separation_m']-math.hypot(gx-x, gy-y))
        options[(r, z)] = [value, goal, travel]
    chosen = {}
    while options:
        (r, z), (value, goal, travel) = min(options.items(), key=lambda item: item[1][0])
        chosen[r] = (z, goal, travel)
        gx, gy = grid.world(*goal)
        for key in list(options):
            if key[0] == r or key[1] == z:
                del options[key]
                continue
            ox, oy = grid.world(*options[key][1])
            options[key][0] += 3*max(0.0, config['separation_m']-math.hypot(ox-gx, oy-gy))
    return chosen


PUT_OFF_M = 3.0          # a place that could not be reached: nothing this close to it is tried for a while
HOME_SAME_M = 0.3        # a point given by hand this close to a robot's starting point is its way back home
LOCATE_EVERY_S = 5.0     # a robot nobody measured the place of: its place is looked for on the maps this often

TEXT = dict(off='Lecture seule', paused='En pause', waiting='Attend la carte', moving='Explore',
            blocked='Obstacle devant — contourne', giveway='Laisse passer un objet mobile',
            drop='Vide devant — arrêt',
            stuck='Coincé — recule', done='Plus rien à explorer ici', nolidar='LiDAR muet — arrêt',
            resting='Tout vient d’être vu — repart quand une zone se réchauffe',
            nomaneuver='Aucune manœuvre possible — autre zone', turnaround='Change de sens',
            steering='Braque avant de partir',
            offroute='Hors trajet — recalcule',
            nopose='Position perdue — arrêt', arrived='Zone atteinte',
            enclosed='Aucun passage — attend que la voie se dégage',
            reached='Point atteint — attend un ordre', nearest='Au plus près du point demandé',
            unreachable='Point inaccessible — attend un ordre',
            parked='À l’arrêt — attend un ordre', step='Exécute un déplacement',
            unplaced='Pas encore placé à côté de l’autre robot — arrêt',
            lost='Odométrie relancée, repère perdu — reposer le robot et relancer')


def trail_ages(worker):
    """Seconds between each point of a robot's trail and its last scan, on the clock of
    its scans; None for a worker that does not date its trail. Its state_lock is held."""
    stamps = getattr(worker, 'trail_stamps', None)
    latest = getattr(worker, 'scan_stamp', None)
    if stamps is None or latest is None or len(stamps) != len(worker.trail):
        return None
    ages = []
    for stamp in stamps:
        ages.append(max(0.0, latest-stamp))
    return ages


class Task:
    """One robot's exploration state, shared between the planner and its driver."""

    def __init__(self, worker, config):
        self.worker, self.config = worker, config
        self.id = worker.config['id']
        self.body = robot_body(worker.config, config)   # what the map must know of it
        self.body_key = body_key(self.body)
        self.lock = threading.Lock()
        self.status = 'paused'
        self.goal = None          # (x, y, z)
        self.path = []            # [[x, y, z], ...] from the robot to the goal
        self.remaining = 0.0
        self.arrived = 0          # planning cycles spent at a zone that does not open up
        self.idle = 0             # planning cycles in a row without any zone to go to
        self.best = None          # (closest approach to the goal in metres, robot time it was reached)
        self.kind = 'explore'     # what the goal is: a zone to 'explore', ground to see again ('patrol'),
                                  # or the point it was told to 'goto'
        self.toward = None        # the key area its zone leads to, by name (sectors.py)
        self.manual = None        # the order given by hand, if any: one dict per order (Explorer.goto)
        self.step = None          # a short move asked for by hand: turn by an angle, then advance (Explorer.step)
        self.command = (0.0, 0.0)
        self.driver_status = None
        self.turning = False
        self.history = []         # (sim stamp, x, y) for stuck detection
        self.reverse_until = 0.0
        self.blocked_since = None  # sim stamp since which something stands just ahead
        self.silent = 0           # zero commands still to send after a stop
        # Car-like robot (no turn on the spot): its route comes from car_planner.py.
        self.car = worker.config.get('steering') == 'ackermann'
        self.follower = None      # car: the route being followed (car.Follower)
        self.route_goal = None    # car: (x, y) that route leads to
        self.anchor = None        # car: (robot time, x, y, direction) where it last made headway
        self.way_blocked_since = None   # wall time since a moving object stands in its way
        self.giveway_until = 0.0  # wall time until which it waits for a moving object

    def set_plan(self, status, goal=None, path=(), remaining=0.0):
        with self.lock:
            self.status, self.goal, self.path, self.remaining = status, goal, list(path), remaining

    def public(self):
        with self.lock:
            status = self.driver_status if self.status == 'moving' and self.driver_status else self.status
            text = TEXT[status]
            if status == 'moving' and self.remaining:
                text = (f'Va au point · {self.remaining:.0f} m' if self.kind == 'goto'
                        else f'Retourne voir · zone à {self.remaining:.0f} m' if self.kind == 'patrol'
                        else f'Explore · {self.toward} à {self.remaining:.0f} m' if self.toward
                        else f'Explore · zone à {self.remaining:.0f} m')
            order, step = self.manual, self.step
            if step:
                status = self.driver_status or 'step'
                text = TEXT[status] if status != 'step' else step['text']
            return dict(status=status, kind=self.kind, text=text, goal=self.goal, path=self.path,
                        remaining=round(self.remaining, 1), v=round(self.command[0], 2),
                        w=round(self.command[1], 2), manual=order['target'] if order else None,
                        toward=self.toward if status == 'moving' and self.kind == 'explore' and not order else None)


def home_text(public):
    """What a robot on its way back to its starting point is doing, in the words of the
    page; None when the usual words say it better (an obstacle ahead, a stop)."""
    status = public.get('status')
    if status == 'moving' and public.get('remaining'):
        return f"Retour au départ · {public['remaining']:.0f} m"
    return dict(reached='Revenu au départ — attend un ordre', nearest='Au plus près de son départ',
                unreachable='Départ inaccessible — attend un ordre').get(status)


class Explorer:
    # robot id -> (x, y) of the common frame it started from (remember_home, home); replaced
    # at each change, never changed in place
    homes = {}
    located_at = {}           # robot id -> when its place was last looked for on the maps (find_place); replaced
    locating = {}             # robot id -> what was last said of that search; replaced
    absent = {}               # robot id -> seconds without a scan (absent_robots); replaced at each plan

    def __init__(self, workers, config=None):
        self.config = {**DEFAULTS, **(config or {})}
        self.workers = workers
        self.tasks = {}
        for worker in workers.values():
            source = getattr(worker, 'source', None)
            if worker.config.get('explore') and worker.config.get('aligned') and getattr(source, 'can_command', False):
                self.tasks[worker.config['id']] = Task(worker, self.config)
        # Robots driven by their own Optimus, on their own computer (viewer/shared_map.py,
        # `"command": true`): the orders given here for them are passed on to it.
        self.proxies = {}
        for worker in workers.values():
            if getattr(worker, 'can_order', False) and worker.config.get('aligned'):
                self.proxies[worker.config['id']] = worker
        self.ordered = set()  # those of them that this program has set in motion
        self.active = False
        self.origin = None
        self.blocked = []     # (x, y, radius, expiry wall time or None)
        self.given_up = []    # (x, y) of zones that did not open up once reached
        self.memory = {}      # cells seen / inspected so far, kept from one map to the next
        # The areas of the mission, if the scene has any, and the map the team already
        # has of those it knows (asked from the robots' sources at the first plan).
        # A scene that names no area gets one around its origin, once that is known (plan).
        self.sectors = Sectors(self.config['sectors']) if (self.config.get('sectors') or {}).get('areas') else None
        self.prior = None
        self.put_off = []     # revisits: (x, y, wall time until which that place is left alone)
        self.epochs = None    # the robots' map generations: a rebuilt map voids the memory
        self.checked_at = 0.0
        self.offsets = {}     # robot id -> offset seen at the last comparison, awaiting confirmation
        self.doubted = {}     # robot id -> why its map, placed by another Optimus, is left out for now
        self.placed = {}      # robots put where their entry says they stand (`beside`) -> restarts of
        #                       their odometry at that moment (misplaced)
        self.report = []      # last comparison of the maps, for the viewer
        self.generation = 0   # bumped by a reset: a plan computed before it is not published
        self.autostart = bool(self.config.get('autostart'))   # the demo sets off by itself
        self.lock = threading.Lock()
        self.wake = threading.Event()   # an order by hand does not wait for the next planning cycle
        self.map_bytes, self.map_version = b'', 0
        self.body_maps = {}        # body_key -> map rows of that body (publish)
        self.plan_ms = None        # how long the last planning cycle took
        self.plan_cpu_ms = None    # of which computing in its own thread (the rest: waiting)
        self.plan_parts = {}       # wall ms of each step of that cycle (mark)
        self.marks = []
        self.summary = dict(available=bool(self.tasks or self.proxies), active=False, explored_m2=0, zones=[], robots={},
                            cell=0.25, map_version=0)
        self.grid = None           # the shared map of the last plan
        self.shown = None          # the same with each robot's own view around it, as published
        # Robots commanded over Zenoh keep their last command: a separate process
        # stops them if this one dies.
        targets = {}
        for task in self.tasks.values():
            key = getattr(task.worker.source, 'command_key', None)
            if key:
                endpoint = task.worker.config['endpoint']     # one router, or a list of them to try
                targets.setdefault(json.dumps(endpoint if isinstance(endpoint, list) else [endpoint]), []).append(key)
        self.deadman = Deadman(targets)
        self.running = True
        self.threads = [threading.Thread(target=self.plan_loop, daemon=True),
                        threading.Thread(target=self.drive_loop, daemon=True)]
        for thread in self.threads:
            thread.start()

    # --- Control ----------------------------------------------------------
    def start(self):
        """Exploration for the whole fleet: the robots that had been sent somewhere by
        hand come back to it."""
        if not self.tasks and not self.proxies:
            return False
        for robot in (*self.tasks, *self.proxies):
            self.remember_home(robot)
        for task in self.tasks.values():
            task.manual = task.step = None
        with self.lock:
            self.active = True
        self.wake.set()
        for robot in self.proxies:
            self.pass_on(robot, 'explore')
        return True

    def pass_on(self, robot, action, **details):
        """An order for a robot that its own Optimus drives: handed to that Optimus.
        True when it took it."""
        done = self.proxies[robot].order(action, **details)
        if action == 'park':
            self.ordered.discard(robot)
        elif done:
            self.ordered.add(robot)
        return done

    # --- Back to the starting point ---------------------------------------
    def worker_of(self, robot):
        """The worker of a robot of ours, driven here or by its own Optimus; None for
        any other."""
        if robot in self.tasks:
            return self.tasks[robot].worker
        return self.proxies.get(robot)

    def remember_home(self, robot):
        """Before each order that sets a robot in motion: where it stands at the first
        of them is its starting point."""
        worker = self.worker_of(robot)
        if worker is None or robot in self.homes or self.misplaced(worker):
            return                # not placed beside the other robot yet: its pose says nothing of the common frame
        pose = worker.pose
        if pose:
            self.homes = {**self.homes, robot: (round(float(pose[0]), 2), round(float(pose[1]), 2))}

    def home_of(self, robot):
        """Where a robot started from, as (x, y) of the common frame: where it stood when
        it was first set in motion from here, else the first point of its trail. None
        when neither is known."""
        if robot in self.homes:
            return self.homes[robot]
        worker = self.worker_of(robot)
        if worker is None or self.misplaced(worker):
            return None
        trail = getattr(worker, 'trail', None) or []
        if not trail:
            return None
        return (float(trail[0][0]), float(trail[0][1]))

    def home(self, robot=None):
        """Send one robot, or every robot of ours when none is named, back to where it
        started from; it stays there, as after any `goto`. At the end of an exploration
        the robots then see again, from the same place, what they saw first: the maps of
        the way out and of the way back can be compared. True when a robot took the order."""
        names = [robot] if robot is not None else [*self.tasks, *self.proxies]
        done = False
        for name in names:
            point = self.home_of(name)
            if point is None:
                continue
            self.homes = {name: point, **self.homes}     # the start of its trail, from now on
            if self.goto(name, *point):
                done = True
        return done

    def level_at(self, x, y, fallback=0.0):
        """The height of the ground at (x, y) on the last map; `fallback` off the map."""
        grid = self.grid
        if grid is not None:
            i, j = grid.index(x, y)
            if grid.inside(i, j) and not np.isnan(grid.terrain[i, j]):
                return float(grid.terrain[i, j])
        return fallback

    def with_homes(self, tasks):
        """For the page: each robot's starting point, and the words for a robot that is
        on its way back to it (a point given by hand that is its starting point)."""
        for robot, public in tasks.items():
            home = self.home_of(robot)
            if home is None:
                continue
            worker = self.worker_of(robot)
            pose = worker.pose if worker is not None else None
            level = self.level_at(home[0], home[1], pose[2] if pose else 0.0)
            public['home'] = [round(home[0], 2), round(home[1], 2), round(level, 2)]
            target = public.get('manual')
            public['homing'] = bool(target) and math.hypot(target[0]-home[0], target[1]-home[1]) < HOME_SAME_M
            text = home_text(public) if public['homing'] else None
            if text:
                public['text'] = text

    def stop(self):
        """Everything stops, the robots sent somewhere by hand too."""
        with self.lock:
            self.active = False
        for task in self.tasks.values():
            task.manual = task.step = None
            task.set_plan('paused')
            task.silent = 15
            task.follower = None      # a car sets off again on a route from where it stands
        for robot in self.proxies:    # whoever set them in motion: "stop" means every robot
            self.pass_on(robot, 'park')
        return True

    def goto(self, robot, x, y):
        """Send one robot to the point (x, y) of the common frame, by hand, whether the
        fleet is exploring or not. It goes to the cell it can reach that is closest to
        that point (the point itself may lie in a wall, or in what is not mapped yet),
        then stays there. False for a robot this program may not drive."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        self.remember_home(robot)
        if robot in self.proxies:
            return self.pass_on(robot, 'goto', x=x, y=y)
        task = self.tasks.get(robot)
        if task is None:
            return False
        pose = task.worker.pose
        z = self.level_at(x, y, pose[2] if pose else 0.0)
        # goal: the cell being driven to, as (x, y); best: (closest approach, robot time
        # it was reached); held: why the robot now stays put, once it does.
        task.step = None
        task.manual = dict(point=(x, y), target=[round(x, 2), round(y, 2), round(z, 2)],
                           goal=None, best=None, held=None)
        task.follower = None      # a car drives to the point on a route made for it
        self.wake.set()
        return True

    def park(self, robot):
        """Stop one robot where it stands, whatever the others do: it stays there until
        it is told otherwise (a point, a move, `explore`, `release`, `start`)."""
        if robot in self.proxies:
            return self.pass_on(robot, 'park')
        task = self.tasks.get(robot)
        if task is None:
            return False
        pose = task.worker.pose
        task.step = None
        task.manual = dict(point=tuple(pose[:2]) if pose else (0.0, 0.0), target=None,
                           goal=None, best=None, held='parked')
        task.follower = None
        task.set_plan('parked')   # now: the driver must not follow the old path until the next plan
        task.silent = 15
        self.wake.set()
        return True

    def explore(self, robot):
        """Exploration for one robot. The others carry on with what they were doing: if
        the fleet was not exploring, they stay where they are (`park`)."""
        self.remember_home(robot)
        if robot in self.proxies:
            return self.pass_on(robot, 'explore')      # the others are not touched
        task = self.tasks.get(robot)
        if task is None:
            return False
        if not self.active:
            for other in self.tasks.values():
                if other is not task and other.manual is None and other.step is None:
                    self.park(other.id)
        task.manual = task.step = None
        task.arrived, task.best = 0, None
        task.follower = None
        with self.lock:
            self.active = True
        self.wake.set()
        return True

    def step(self, robot, distance_m=0.0, turn_deg=0.0, then=False):
        """A short move by hand, from where the robot stands: turn by `turn_deg` (positive
        to the left), then drive `distance_m` straight (negative: backwards). Measured on
        the robot's own odometry, not planned on the map: the live scan alone stops it in
        front of something. Afterwards the robot stays put, as after `park`. With `then`,
        the move comes after the one under way instead of replacing it. False for a
        robot this program may not drive, for a move out of bounds, and for a turn asked of
        a car-like robot (it cannot turn at rest)."""
        task = self.tasks.get(robot)
        if task is None or not (math.isfinite(distance_m) and math.isfinite(turn_deg)):
            return False
        if abs(distance_m) > STEP_MOST_M or abs(turn_deg) > STEP_MOST_DEG or (task.car and turn_deg):
            return False
        if abs(distance_m) < 0.01 and abs(turn_deg) < 0.5:
            return False
        self.remember_home(robot)
        parts = []
        if abs(turn_deg) >= 0.5:
            parts.append(f"Tourne de {abs(turn_deg):.0f}° à {'gauche' if turn_deg > 0 else 'droite'}")
        if abs(distance_m) >= 0.01:
            parts.append(f"{'Avance' if distance_m > 0 else 'Recule'} de {abs(distance_m):.1f} m".replace('.', ','))
        move = dict(turn=math.radians(turn_deg), distance=float(distance_m), text=' · '.join(parts),
                    turned=0.0, yaw=None, start=None, deadline=None, next=[])
        current = task.step
        if then and current is not None:
            current['next'].append(move)
            return True
        self.park(robot)
        task.step = move
        return True

    def gate(self, robot):
        """Drive a car-like robot through the door it faces, centred (exploration/gate.py):
        the door is found on the live scan, the robot lines up on its axis, and goes
        through only if it fits, else backs up and comes again. A motion order like `goto`.
        The robot must stand roughly in front of the door (0.5 to 3 m before it, within
        25 degrees of its axis). Afterwards it stays put, as after `park`. False for a
        robot this program may not drive, or that is not car-like."""
        task = self.tasks.get(robot)
        if task is None or not task.car or task.body['width_m'] is None:
            return False
        self.remember_home(robot)
        self.park(robot)
        settings = task.worker.config
        turn_radius = settings.get('turn_radius_m', CAR_TURN_RADIUS_M)
        crossing = gate_crossing.Crossing(
            width_m=task.body['width_m'], length_m=settings.get('length_m', CAR_LENGTH_M),
            axle_to_centre_m=settings.get('axle_to_centre_m', CAR_AXLE_TO_CENTRE_M),
            full_lock_radius_m=settings.get('full_lock_radius_m', turn_radius),
            wheelbase_m=settings.get('wheelbase_m'), steer_at_rest=settings.get('steer_at_rest', False),
            lidar_behind_centre_m=settings.get('lidar_behind_centre_m', 0.275))
        task.step = dict(gate=crossing, text=crossing.text, turn=0.0, distance=0.0, turned=0.0, yaw=None,
                         start=None, deadline=None, next=[])
        return True

    def release(self, robot):
        """Take back an order given by hand: the robot explores again with the others,
        or stops if the fleet is not exploring."""
        if robot in self.proxies:
            return self.pass_on(robot, 'release')
        task = self.tasks.get(robot)
        if task is None:
            return False
        task.step = None
        if task.manual is not None:
            task.manual = None
            task.arrived, task.best = 0, None
            task.follower = None  # a car goes back to the zones on a route of its own
            self.wake.set()
        return True

    def reset(self):
        """Wipe the maps of every robot and all that was remembered about them. A wiped
        map never sets a robot in motion: an exploration under way carries on, from nothing
        (the robots stop until the first scans have drawn a new map), and a robot under an
        order given by hand stays where it stands, stopped."""
        print('cartes réinitialisées à la demande', flush=True)
        # Before the maps go: a robot stopped by hand must stay stopped (with the fleet
        # exploring, taking its order back would send it off), and a point picked on a map
        # that is gone is no longer a place to drive to.
        held = [task.id for task in self.tasks.values() if task.manual is not None or task.step is not None]
        for worker in self.workers.values():
            worker.reset_map()
        for task in self.tasks.values():
            if task.id in held:
                self.park(task.id)
            else:
                task.set_plan('waiting' if self.active else 'paused')
            task.arrived, task.best, task.history = 0, None, []
            task.follower = None
        with self.lock:
            self.generation += 1
            self.memory, self.given_up, self.blocked, self.offsets, self.report = {}, [], [], {}, []
            self.origin, self.grid, self.shown, self.epochs, self.put_off = None, None, None, None, []
            self.map_bytes = b''
            self.map_version += 1
            if self.sectors is not None and self.sectors.implicit:
                self.sectors = None       # made again around the next origin
            if self.sectors is not None:
                self.sectors.reset()
            self.summary = dict(self.summary, explored_m2=0, zones=[], given_up=[], check=[],
                                map_version=self.map_version,
                                sectors=self.sectors.public() if self.sectors else None)
        return True

    def close(self):
        """Stop the robots for good: several zero commands, then silence."""
        self.active = False
        self.running = False
        self.wake.set()
        # Only the robots this program was driving: one that somebody else commands
        # must not receive a single message from here.
        driven = [task for task in self.tasks.values() if task.silent > 0 or task.command != (0.0, 0.0)]
        for _ in range(5 if driven else 0):
            for task in driven:
                try:
                    task.worker.source.command(0.0, 0.0)
                except Exception:
                    pass
            time.sleep(0.05)
        for robot in list(self.ordered):       # those this program set in motion, no other
            self.pass_on(robot, 'park')
        self.deadman.close()
        for thread in self.threads:        # nothing of this explorer runs once it is closed
            thread.join(timeout=5)

    # --- Planning ---------------------------------------------------------
    def plan_loop(self):
        while self.running:
            started = time.monotonic()
            cpu_started = time.thread_time()
            self.wake.clear()
            try:
                self.plan()
                self.plan_ms = round((time.monotonic()-started)*1000)
                self.plan_cpu_ms = round((time.thread_time()-cpu_started)*1000)
                parts = {}
                for (_, before), (name, after) in zip(self.marks, self.marks[1:]):
                    parts[name] = round((after-before)*1000)
                self.plan_parts = parts
            except Exception as error:   # a planning error must never leave a robot driving
                print(f'exploration : {error!r}', flush=True)
                for task in self.tasks.values():
                    task.set_plan('waiting')
            self.wake.wait(max(0.05, self.config['period_s']-(time.monotonic()-started)))

    def mark(self, name):
        """End of the step `name` of the planning cycle, for plan_parts."""
        self.marks.append((name, time.perf_counter()))

    def plan(self):
        config, generation = self.config, self.generation
        self.marks = [('start', time.perf_counter())]
        aligned = [w for w in self.workers.values() if w.config.get('aligned')]
        columns, robots, drops, cell = [], [], [], 0.25
        for index, worker in enumerate(aligned):
            with worker.cache_lock:
                columns.append(worker.cache.columns(config['obstacle_score']))
                cell = worker.cache.elevation_cell
            watch = getattr(worker, 'floor_watch', None)
            if watch is not None:
                drops.append(watch.drops())
            body = robot_body(worker.config, config)
            half_width_m = None
            if body['width_m'] is not None:
                half_width_m = body['width_m']/2
            with worker.state_lock:
                robots.append(dict(id=worker.config['id'], pose=worker.pose, trail=list(worker.trail),
                                   trail_ages=trail_ages(worker), radius_m=body['robot_radius_m'],
                                   half_width_m=half_width_m, columns=index,
                                   blind_radius_m=worker.config.get('blind_radius_m')))
        now = time.monotonic()
        absent = absent_robots(aligned, robots, now, config['absent_after_s'])
        for robot in set(absent) ^ set(self.absent):
            self.workers[robot].note(f"muet depuis {absent[robot]:.0f} s : ne compte plus pour les autres robots "
                                     '(ni son corps, ni sa zone)' if robot in absent
                                     else 'de nouveau reçu : compte de nouveau pour les autres robots')
        self.absent = absent
        self.blocked = self.marks_left(now)
        if self.origin is None:
            first = next((r['pose'] for r in robots if r['id'] in self.tasks and r['pose']), None)
            self.origin = tuple(config['origin'][:2]) if config['origin'] else first[:2] if first else None
        epochs = tuple(worker.epoch for worker in aligned)
        if epochs != self.epochs:
            # A map was rebuilt from scratch: what was remembered about it is void.
            self.epochs, self.memory, self.given_up, self.offsets = epochs, {}, [], {}
        if self.place_beside(aligned, robots, columns, cell):
            return                # a map has just been placed: plan on the next cycle
        for k, worker in enumerate(aligned):
            if self.misplaced(worker) == 'unplaced':
                columns[k] = columns[k][:0]       # still in a frame of its own: nothing of its map on the common one
        # An offset seen once is looked at again a few scans later, not a whole period later.
        wait_s = min(CONFIRM_S, config['recheck_s']) if self.offsets else config['recheck_s']
        if now-self.checked_at > wait_s:
            self.checked_at = now
            if self.recheck(aligned, columns, robots, cell):
                return            # a map has just been moved: plan on the next cycle, with fresh columns
            doubted = self.doubt(aligned, columns, cell)
            for robot in set(doubted) ^ set(self.doubted):
                self.workers[robot].note(doubted.get(robot, 'son sol concorde de nouveau : carte reprise'))
            self.doubted = doubted
        for k, worker in enumerate(aligned):
            if worker.config['id'] in self.doubted:
                columns[k] = columns[k][:0]       # left out of the common map; the robot itself stays in the way
        bodies = {}
        for task in self.tasks.values():
            bodies[task.body_key] = task.body
        self.mark('columns')
        if self.sectors is None and self.origin is not None:
            self.sectors = Sectors.around(self.origin, config['radius_m'], config.get('sectors'))
        fused = columns
        if self.sectors is not None and not self.sectors.implicit:
            if self.prior is None:
                self.prior = self.survey(cell)
            if len(self.prior):
                # Last: each robot is tied to its columns by their place in the list
                # (build_map, owners). Its date is long ago: whatever a robot sees stands against it.
                fused = columns+[self.prior]
        grid = build_map(fused, cell, robots, config, self.origin, [b[:3] for b in self.blocked],
                         self.memory, self.given_up, list(bodies.values()), drops, self.sectors)
        if grid is None:
            return
        if self.sectors is not None:
            # A robot that has gone silent looks at nothing: the ground around its last place
            # warms up like any other (absent_robots).
            self.sectors.update(grid, now, looking(robots))
            if not self.sectors.implicit:
                self.sectors.rate(grid, grid.zones)
        # A robot that still holds obstacle evidence where another has since seen
        # clear ground drops it: its map then shows what stood there as a trace.
        for worker, rows in zip(aligned, columns):
            if len(rows) and rows.shape[1] > 6 and len(aligned) > 1:
                i, j = rows[:, 1].astype(np.int64)-grid.y0, rows[:, 0].astype(np.int64)-grid.x0
                inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
                rows, i, j = rows[inside], i[inside], j[inside]
                stale = (rows[:, 4] > 0) & (grid.score[i, j] == 0) & (grid.latest[i, j] > rows[:, 6]+1.0)
                if stale.any():
                    with worker.cache_lock:
                        worker.cache.clear_columns(rows[stale, :2].astype(np.int32), float(grid.latest[i, j][stale].max()))
        self.grid = grid
        self.mark('map')
        if self.autostart and grid.zones:
            self.autostart = False        # once: after that the buttons decide
            with self.lock:               # as `start`, but an order given by hand meanwhile stands
                self.active = bool(self.tasks)
        active = self.active
        tasks = [task for task in self.tasks.values()]
        poses = {r['id']: r['pose'] for r in robots}
        searches = []
        for task in tasks:
            pose = poses.get(task.id)
            entry = dict(task=task, dist=None, parent=None, start=None, goal=task.goal[:2] if task.goal else None,
                         order=task.manual)
            if pose:
                # The robot drives on its own view: the shared map, and around the robot
                # what its last scans alone say (local_view).
                local = None
                if config['local_radius_m'] > 0 and task.worker.config.get('aligned'):
                    with task.worker.cache_lock:
                        local = task.worker.cache.local_columns(config['local_scans'], config['obstacle_score'])
                view = entry['grid'] = local_view(grid, local, pose, config, task.body, task.id)
                cost = view.cost
                # Every other robot of the scene, those another Optimus drives too (their
                # body is kept off the map: without this a route could go through them).
                others = [other for other in robots
                          if other['id'] != task.id and other['pose'] and not other.get('absent')]
                if others:
                    cost = cost.copy()
                    keep = np.ones(cost.shape, dtype=bool)
                    for other in others:   # the other robots are in the way where they stand
                        other_pose = other['pose']
                        gap_m = task.body['robot_radius_m']+(other['radius_m'] or config['robot_radius_m'])
                        grid.stamp(keep, other_pose[0], other_pose[1], gap_m, False)
                    cost[~keep] = 0
                    entry['closed'] = ~keep
                index = grid.index(pose[0], pose[1])
                start = nearest_free(cost, index, int(1.5/cell)) if grid.inside(*index) else None
                if start is not None:
                    entry['dist'], entry['parent'] = dijkstra(cost, start)
                    entry['start'], entry['cost'] = start, cost
            searches.append(entry)

        self.mark('views')
        # Only the zones a robot can drive to are tasks; islands seen from afar are not.
        zones_seen = len(grid.zones)      # before that: a robot none of them is open to is hemmed in
        fields = [entry['dist'] for entry in searches if entry['dist'] is not None]
        if fields:
            grid.zones = [zone for zone in grid.zones
                          if any(np.isfinite(dist[zone['cells']]).any() for dist in fields)]
        # The robots sent somewhere by hand take no part in the sharing of zones and rounds.
        shared = [entry if entry['order'] is None else dict(entry, dist=None) for entry in searches]
        elsewhere = self.heading_elsewhere(aligned)
        for entry in shared:
            # Two Optimus that each drive a robot must not both give way, nor both insist:
            # the zone stays with the robot whose id comes first.
            entry['left'] = [goal for robot, goal in elsewhere if robot < entry['task'].id]
        chosen = assign(shared, grid.zones, grid, config) if active else {}
        rounds = self.rounds(shared, chosen, grid, poses, now) if active and config['patrol'] else {}
        zone_owner = {}
        for r, entry in enumerate(searches):
            task, pose, order = entry['task'], poses.get(entry['task'].id), entry['order']
            if task.manual is not order:
                continue          # told otherwise while this map was being built: the next plan is on its way
            if not active and order is None:
                task.set_plan('paused')
                continue
            if entry['dist'] is None:
                task.set_plan('waiting')
                continue
            view = entry.get('grid', grid)
            if order is not None:
                self.pursue(task, entry, order, view, pose, now)
                continue
            patrol = r not in chosen and r in rounds
            if r not in chosen and not patrol:
                # Zones remain but none can be reached: the robot is hemmed in for now.
                if zones_seen and int(np.isfinite(entry['dist']).sum())*cell*cell < 30:
                    task.set_plan('enclosed')
                    continue
                # A map that has only just started has no frontier yet: wait before concluding.
                task.idle += 1
                # With rounds, nothing is over: the robot leaves again once ground has warmed up.
                task.set_plan('waiting' if task.idle < 4 else 'resting' if config['patrol'] else 'done')
                task.arrived = 0
                continue
            task.idle = 0
            zone, goal, travel = rounds[r] if patrol else chosen[r]
            gx, gy = grid.world(*goal)
            # The robot's own clock: a simulator may run much slower than the wall clock.
            latest = task.worker.source.latest_pose()
            clock = latest[4] if latest else now
            same = task.goal and math.hypot(gx-task.goal[0], gy-task.goal[1]) < 2.0
            distance = math.hypot(gx-pose[0], gy-pose[1])
            if not same or task.best is None or clock < task.best[1]:   # new zone, or the clock restarted
                task.arrived, task.best = 0, (travel, clock)
            else:
                if travel < task.best[0]-0.5:
                    task.best = (travel, clock)
                if distance < config['goal_tolerance_m']+0.3:
                    task.arrived += 1
            # A zone that does not open up once reached, or cannot be approached:
            # give it up so that the robot does not come back to it for ever.
            if task.arrived >= 5 or clock-task.best[1] > config['patience_s']:
                if patrol:
                    # cannot get there: leave it for a later round
                    self.put_off.append((gx, gy, now+config['revisit_retry_s']))
                else:
                    self.given_up.append((gx, gy))
                task.arrived, task.best = 0, None
                task.set_plan('arrived')
                continue
            if task.car:
                path = self.car_path(task, view, entry['cost'], (gx, gy), goal, latest or pose,
                                     entry.get('closed'))
                if path is None:
                    # No manoeuvre leads there: give the place up, as a zone that cannot be approached.
                    if patrol:
                        self.put_off.append((gx, gy, now+config['revisit_retry_s']))
                    else:
                        self.given_up.append((gx, gy))
                    task.arrived, task.best = 0, None
                    task.set_plan('nomaneuver')
                    continue
                length = path_length(path)
            else:
                path, length = route(grid, entry, goal, pose)
            task.kind = 'patrol' if patrol else 'explore'
            task.toward = None if patrol else grid.zones[zone].get('toward')
            task.set_plan('moving', (round(gx, 2), round(gy, 2), path[-1][2]), path, length)
            if not patrol:
                zone_owner[zone] = task.id
        self.mark('decide')
        if generation == self.generation:
            # The page shows what the robots drive on: the map of each body, with around
            # each robot of that body its own view.
            shown = Grid(grid.cell, grid.x0, grid.y0, grid.shape)
            shown.__dict__.update(grid.__dict__)
            shown.body_cls = {}
            for key, body_view in grid.views.items():
                cls = body_view.cls.copy()
                for entry in searches:
                    window = getattr(entry.get('grid'), 'window', None)
                    if window and entry['task'].body_key == key:
                        cls[window[0]][window[1]] = entry['grid'].cls[window[0]][window[1]]
                shown.body_cls[key] = cls
            first_key = next(iter(grid.views))
            shown.cls = shown.body_cls[first_key]
            self.shown = shown
            self.publish(shown, zone_owner, active)
            self.mark('publish')

    # --- Car-like robots: route ---------------------------------------------
    def car_path(self, task, grid, cost, goal, goal_cell, pose, closed=None):
        """Path of a car-like robot to `goal` (x, y): the route it already follows while
        that one still holds, else a new one. None when no manoeuvre leads there.
        pose: (x, y, z, yaw, ...) of the middle of the robot.
        closed: the cells where the other robots stand (car_cost)."""
        x, y, z, yaw = pose[:4]
        opened = car_cost(grid, cost, x, y, closed)
        follower = task.follower
        if follower is None or not self.route_holds(task, follower, goal, opened, grid):
            follower = self.new_route(task, grid, opened, goal, goal_cell, (x, y, yaw))
        if follower is None:
            return None
        path = [[round(x, 2), round(y, 2), round(z, 2)]]
        for route_x, route_y, _, _ in follower.remaining_poses():
            row, column = grid.index(route_x, route_y)
            height = z
            if grid.inside(row, column) and not np.isnan(grid.terrain[row, column]):
                height = float(grid.terrain[row, column])
            path.append([round(route_x, 2), round(route_y, 2), round(height, 2)])
        return path

    def route_holds(self, task, follower, goal, cost, grid):
        """True while the route being followed still leads to the goal over free ground."""
        shift = math.hypot(goal[0] - task.route_goal[0], goal[1] - task.route_goal[1])
        if shift > CAR_ROUTE_GOAL_SHIFT_M:
            return False
        body_offsets = self.body_offsets(task)
        car_map = CarMap(cost, None, grid.cell, grid.x0, grid.y0)
        for route_x, route_y, route_yaw, _ in follower.remaining_poses():
            if body_cost(car_map, route_x, route_y, route_yaw, body_offsets) is None:
                return False
        return True

    def body_offsets(self, task):
        """Centres of the circles that cover a car-like robot, in metres ahead of its rear
        axle (`body_circles_m` of the robot). Without that setting: one circle at the
        middle, or, when the scene keeps obstacles at the smaller `body_radius_m`, three
        (rear axle, middle, front axle), since one such circle would not cover the body."""
        settings = task.worker.config
        circles = settings.get('body_circles_m')
        if circles:
            return tuple(circles)
        axle_to_centre = settings.get('axle_to_centre_m', CAR_AXLE_TO_CENTRE_M)
        if task.body['body_radius_m'] is not None:
            return (0.0, axle_to_centre, 2 * axle_to_centre)
        return (axle_to_centre,)

    def new_route(self, task, grid, cost, goal, goal_cell, pose):
        """Search a route from `pose` (x, y, yaw of the robot's middle) to `goal` and make
        it the one the robot follows. Returns its follower, or None without a route."""
        settings = task.worker.config
        turn_radius = settings.get('turn_radius_m', CAR_TURN_RADIUS_M)
        # the tightest arc of the chassis; the routes keep a margin to it for the corrections
        full_lock_radius = settings.get('full_lock_radius_m', turn_radius)
        axle_to_centre = settings.get('axle_to_centre_m', CAR_AXLE_TO_CENTRE_M)
        x, y, yaw = pose
        # distance of every cell to the goal, obstacles included: the guide of the search
        to_goal, _ = dijkstra(cost, goal_cell)
        car_map = CarMap(cost, to_goal, grid.cell, grid.x0, grid.y0)
        axle_x, axle_y = car.rear_axle(x, y, yaw, axle_to_centre)
        # what the robot is doing as it is given the route: it carries on from that steering
        moving = None
        linear, angular = task.command
        if linear != 0.0:
            moving = (linear, angular / linear)
        start_curvature = 0.0
        if moving is not None:
            start_curvature = moving[1]
        route = plan_route((axle_x, axle_y, yaw), goal, car_map, turn_radius, axle_to_centre,
                           body_offsets_m=self.body_offsets(task), start_curvature=start_curvature)
        task.follower = None
        task.route_goal = None
        if route is None or len(route) < 2:
            return None
        follower = car.Follower(route, full_lock_radius, axle_to_centre,
                                wheelbase_m=settings.get('wheelbase_m'),
                                steer_at_rest=settings.get('steer_at_rest', False), moving=moving)
        task.route_goal = goal
        task.follower = follower
        return follower

    def pursue(self, task, search, order, grid, pose, now):
        """Plan of a robot sent to a point by hand (`goto`): the way to the cell it can
        reach that is closest to that point. Once there, or when it has stopped
        getting closer, it stays where it is until it is told otherwise."""
        config, (x, y) = self.config, order['point']
        if order['held'] != 'reached' and self.closer_cell_open(search, grid, order):
            # The point lay beyond the map when the robot stopped: the map has grown since.
            order['held'] = None
            order['best'] = None
        if order['held']:
            task.set_plan(order['held'])
            return
        goal = reachable_near(search['dist'], grid, x, y, order['goal'])
        gx, gy = grid.world(*goal)
        travel = float(search['dist'][goal])*grid.cell
        latest = task.worker.source.latest_pose()
        clock = latest[4] if latest else now     # the robot's own clock, as for the zones
        if order['goal'] != (gx, gy) or order['best'] is None or clock < order['best'][1]:
            order['goal'], order['best'] = (gx, gy), (travel, clock)   # another cell to aim at: patience starts again
        elif travel < order['best'][0]-0.5:
            order['best'] = (travel, clock)
        if self.at_the_point(task, (gx, gy), pose):
            # As close as the map allows: on the point, or beside what stands on it.
            order['held'] = 'reached' if math.hypot(gx-x, gy-y) < config['goto_tolerance_m']+grid.cell else 'nearest'
        elif clock-order['best'][1] > config['patience_s']:
            order['held'] = 'unreachable'
        if order['held']:
            task.set_plan(order['held'])
            return
        task.kind = 'goto'
        if task.car:
            if task.follower is not None and task.route_goal != (gx, gy):
                # A route to a zone is kept while its goal moves a little. A point given by
                # hand is where the robot must stand: another cell, another route.
                task.follower = None
            path = self.car_path(task, grid, search['cost'], (gx, gy), goal, latest or pose,
                                 search.get('closed'))
            if path is None:
                # No manoeuvre leads there on this map: the next one may open a way, and
                # the patience above ends the wait.
                task.set_plan('nomaneuver')
                return
            length = path_length(path)
        else:
            path, length = route(grid, search, goal, pose)
        task.set_plan('moving', (round(gx, 2), round(gy, 2), path[-1][2]), path, length)

    def closer_cell_open(self, search, grid, order):
        """True when a robot sent to a point by hand stopped short of it (the cell it drove
        to, order['goal']), and the map now has a cell it can reach that is clearly closer
        to the point: the place beyond was not mapped yet when it stopped."""
        if order['held'] is None or order['goal'] is None:
            return False
        x, y = order['point']
        cell = reachable_near(search['dist'], grid, x, y)
        if cell is None:
            return False
        cell_x, cell_y = grid.world(*cell)
        held_x, held_y = order['goal']
        open_gap = math.hypot(cell_x - x, cell_y - y)
        held_gap = math.hypot(held_x - x, held_y - y)
        return open_gap < held_gap - GOTO_RESUME_M

    def at_the_point(self, task, goal, pose):
        """True when a robot sent to a point by hand is on the cell `goal` (x, y) it was
        driving to. A car-like robot is also there once it has driven the whole route that
        ends on that cell: it cannot shuffle sideways to gain the last centimetres."""
        gap = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
        if gap < self.config['goto_tolerance_m'] + ARRIVAL_SLACK_M:
            return True
        follower = task.follower
        if not task.car or follower is None:
            return False
        if not follower.arrived:
            return False
        return task.route_goal == goal

    def rounds(self, searches, chosen, grid, poses, now):
        """Rounds: a robot left without a zone goes back to the ground that has warmed up
        most since a robot last looked at it (sectors.py). The cost of a square is the
        travel to it, less `revisit_m` for warm ground all around it: a look from there
        covers it all. Returns {robot index: (square, goal cell, travel in metres)}."""
        config, cell, sectors = self.config, grid.cell, self.sectors
        if sectors is None:
            return {}
        again, pull = sectors.revisit()
        warm = again >= config['revisit_heat']
        if not warm.any():
            return {}
        self.put_off = [entry for entry in self.put_off if entry[2] > now]
        look_m = sectors.config['look_m']
        taken = [grid.world(*goal) for _, goal, _ in chosen.values()]
        result = {}
        for r, entry in enumerate(searches):
            if r in chosen or entry['dist'] is None:
                continue
            # Of each warm square, the cell this robot reaches first: its goal there.
            ii, jj = np.nonzero(np.isfinite(entry['dist']))
            x, y = (jj+grid.x0+0.5)*cell, (ii+grid.y0+0.5)*cell
            u = np.floor((x-sectors.x0)/sectors.cell).astype(np.int64)
            v = np.floor((y-sectors.y0)/sectors.cell).astype(np.int64)
            ok = (u >= 0) & (u < sectors.shape[1]) & (v >= 0) & (v < sectors.shape[0])
            ok[ok] = warm[v[ok], u[ok]]
            for px, py, _ in self.put_off:                  # could not be reached a moment ago
                ok &= np.hypot(x-px, y-py) > PUT_OFF_M
            if not ok.any():
                continue
            ii, jj, x, y, square = ii[ok], jj[ok], x[ok], y[ok], (v*sectors.shape[1]+u)[ok]
            travel = entry['dist'][ii, jj]*cell
            order = np.argsort(travel, kind='stable')
            squares, first = np.unique(square[order], return_index=True)
            best = order[first]
            x, y, travel = x[best], y[best], travel[best]
            value = travel-config['revisit_m']*pull.ravel()[squares]
            for gx, gy in taken:                            # not where another robot is going
                value += 3*np.maximum(0.0, look_m-np.hypot(x-gx, y-gy))
            task = entry['task']
            if task.kind == 'patrol' and task.goal:         # carry on to the place already aimed at
                value[np.hypot(x-task.goal[0], y-task.goal[1]) < 2.0] -= config['sticky_m']
            k = int(np.argmin(value))
            result[r] = (int(squares[k]), (int(ii[best[k]]), int(jj[best[k]])), float(travel[k]))
            taken.append((float(x[k]), float(y[k])))
        return result

    def find_place(self, worker, other, pose, anchor, own, reference, cell):
        """Where a robot stands next to `other` when its entry gives no "offset": the two
        maps are laid on each other at every heading, up to 15 m from `other`
        (consistency.locate), every LOCATE_EVERY_S until a place stands out. Returns
        (4×4 move of its map, without the height; what to say) or None: no place yet."""
        robot, now, name = worker.config['id'], time.monotonic(), other.config['name']
        if now-self.located_at.get(robot, -math.inf) < LOCATE_EVERY_S:
            return None
        self.located_at = {**self.located_at, robot: now}
        guess = consistency.about(anchor[3]-pose[3], pose[:2], (anchor[0]-pose[0], anchor[1]-pose[1]))
        found = consistency.locate(reference, own, guess, anchor[:2], cell)
        if found is None:
            said = f'cherche sa place sur la carte de {name} : pas encore assez de carte'
        elif found['move'] is None:
            best, second = round(found['match']*20)*5, round(found['second']*20)*5
            said = (f'cherche sa place sur la carte de {name} : rien de net (meilleur essai {best} % en commun, '
                    f'un autre endroit à {second} %) — rapprocher les robots, ou donner "offset" dans "beside"')
        else:
            move = found['move']
            x, y = move[:2, :2] @ np.asarray(pose[:2], dtype=np.float64)+move[:2, 3]
            c, s = math.cos(anchor[3]), math.sin(anchor[3])
            ahead, left = c*(x-anchor[0])+s*(y-anchor[1]), -s*(x-anchor[0])+c*(y-anchor[1])
            ahead, left = round(ahead, 2)+0.0, round(left, 2)+0.0      # never "-0.00"
            heading = pose[3]+math.atan2(move[1, 0], move[0, 0])-anchor[3]
            degrees = math.degrees((heading+math.pi) % (2*math.pi)-math.pi)
            self.locating = {key: value for key, value in self.locating.items() if key != robot}
            why = ' ; départagée : chaque robot voit l’autre à cet endroit' if found.get('seen') else ''
            return move, (f"place trouvée d'après les deux cartes, sans mesure : {ahead:.2f} m devant {name}, "
                          f"{left:+.2f} m à sa gauche, cap {degrees:+.0f}° ({found['match']*100:.0f} % en commun, "
                          f"{found['second']*100:.0f} % au mieux ailleurs{why}) — soit \"offset\": [{ahead:.2f}, {left:.2f}, {degrees:.1f}]")
        if self.locating.get(robot) != said:
            self.locating = {**self.locating, robot: said}
            worker.note(said)
        return None

    def place_beside(self, workers, robots, columns=None, cell=0.25):
        """Two robots each count from where their own odometry started: nothing says
        where one is in the frame of the other. A robot whose entry gives where it stands
        next to another one as this program starts,
        "beside": {"robot": id, "offset": [metres ahead of it, metres to its left,
        heading in degrees from its own]} (middle of one robot to middle of the other,
        with a tape measure), has its map put in the frame of that robot: once, as soon
        as both poses and the floor under both are known. The comparison of the maps
        (`recheck`) then takes up what the tape left: up to 3 m and 12 degrees.
        Without "offset" the place is looked for on the two maps themselves (`find_place`,
        with the `columns` of the workers): the robot stays unplaced, and does not drive,
        until one place stands out.
        True when a map was placed."""
        poses, by_id, placed = {}, {}, False
        for worker, robot in zip(workers, robots):
            poses[robot['id']] = robot['pose']
            by_id[robot['id']] = worker
        for worker in workers:
            beside, robot = worker.config.get('beside'), worker.config['id']
            if not beside or robot in self.placed:
                continue
            other, pose, anchor = by_id.get(beside['robot']), poses.get(robot), poses.get(beside['robot'])
            if other is None or not pose or not anchor:
                continue
            floors = []
            for owner, at in ((other, anchor), (worker, pose)):
                with owner.cache_lock:
                    floors.append(float(owner.cache.ground_at([[at[0], at[1]]], 3.0)[0]))
            if not np.isfinite(floors).all():
                continue
            if beside.get('offset') is None:
                if columns is None:
                    continue
                found = self.find_place(worker, other, pose, anchor, columns[workers.index(worker)],
                                        columns[workers.index(other)], cell)
                if found is None:
                    continue
                # The same floor under both robots, as with a tape.
                move = consistency.motion(z=floors[0]-floors[1]) @ found[0]
                worker.place(move, found[1])
            else:
                ahead, left, degrees = beside['offset']
                c, s = math.cos(anchor[3]), math.sin(anchor[3])
                x, y = anchor[0]+c*ahead-s*left, anchor[1]+s*ahead+c*left
                turn = anchor[3]+math.radians(degrees)-pose[3]
                # The same floor under both robots: the heights of the two maps are set on it.
                move = consistency.about(turn, pose[:2], (x-pose[0], y-pose[1]), floors[0]-floors[1])
                shift, yaw, lift = consistency.describe(move)
                worker.place(move, f"carte posée à côté de {other.config['name']} : {shift:.2f} m, "
                                   f"{yaw:+.1f}°, {lift:+.2f} m en hauteur")
            self.placed[robot] = getattr(worker, 'odometry_restarts', 0)
            self.memory, placed = {}, True
            self.checked_at = 0.0         # the maps are compared at once: the tape leaves a few degrees
        return placed

    def recheck(self, workers, columns, robots, cell):
        """Compare each robot's map with the oldest one; move a map whose offset is
        confirmed by two comparisons in a row. True when a map was moved."""
        ready = [k for k, rows in enumerate(columns) if len(rows) > 500 and robots[k]['pose']
                 and workers[k].config.get('recheck', True)]
        if len(ready) < 2:
            self.report = []
            return False
        base = max(ready, key=lambda k: workers[k].integrated)
        report, moved = [], False
        for k in ready:
            if k == base:
                continue
            worker = workers[k]
            result = consistency.compare(columns[base], columns[k], robots[k]['pose'][:2], cell)
            entry = dict(robot=worker.config['id'], reference=workers[base].config['id'], state=result['state'],
                         match=round(result['match'], 2), shift_m=round(result['shift_m'], 2),
                         yaw_deg=round(result['yaw_deg'], 1), lift_m=round(result['lift_m'], 2),
                         tilt_deg=round(result['tilt_deg'], 1))
            if result['state'] == 'offset':
                previous = self.offsets.get(worker.config['id'])
                self.offsets[worker.config['id']] = result['move']
                # The same move twice: 0.2 m, and a hundredth in the rotation (half a degree).
                same = previous is not None and np.abs(previous-result['move'])[:3, 3].max() < 0.2 \
                    and np.abs(previous-result['move'])[:3, :3].max() < 0.01
                if same:
                    worker.reanchor(result['move'], f"carte recalée sur {workers[base].config['name']} : "
                                    f"{result['shift_m']:.2f} m, {result['yaw_deg']:+.1f}°, {result['lift_m']:+.2f} m en hauteur, "
                                    f"sol redressé de {result['tilt_deg']:.1f}°")
                    self.offsets.pop(worker.config['id'])
                    self.memory = {}
                    entry['state'], moved = 'moved', True
            else:
                self.offsets.pop(worker.config['id'], None)
            report.append(entry)
        self.report = report
        return moved

    def doubt(self, workers, columns, cell):
        """The maps another Optimus has placed (`"recheck": false`) whose floor does not lie
        on the floor mapped here: {robot id: why}. They are left out of the common map
        until the floors agree again: a map tilted by 2.6 degrees filled the map of the
        robot driven here with slopes (the Scout's on the Patrol's, 3 Dec 2026)."""
        local = [k for k, worker in enumerate(workers)
                 if worker.config.get('recheck', True) and len(columns[k]) > 500]
        doubted = {}
        if not local:
            return doubted
        base = max(local, key=lambda k: workers[k].integrated)
        for k, worker in enumerate(workers):
            if worker.config.get('recheck', True) or len(columns[k]) <= 500:
                continue
            floor = consistency.floor_gap(columns[base], columns[k], cell)
            if floor['count'] and floor['worst_m'] > DOUBT_GAP_M:
                doubted[worker.config['id']] = (
                    f"carte écartée : son sol est à {floor['worst_m']*100:.0f} cm de celui de "
                    f"{workers[base].config['name']} (penché de {floor['tilt_deg']:.1f}°)")
        return doubted

    def publish(self, grid, zone_owner, active):
        given_up = list(self.given_up)
        zone_list = []
        for index, zone in enumerate(grid.zones):
            zi, zj = zone['cells']
            x, y = grid.world(*zone['centre'])
            step = max(1, len(zi)//24)
            points = [[round((j+grid.x0+.5)*grid.cell, 2), round((i+grid.y0+.5)*grid.cell, 2),
                       round(float(np.nan_to_num(grid.terrain[i, j])), 2)] for i, j in zip(zi[::step], zj[::step])]
            zone_list.append(dict(x=round(x, 2), y=round(y, 2), gain=round(zone['gain'], 1),
                                  robot=zone_owner.get(index), points=points))
            if 'priority' in zone:
                zone_list[-1].update(priority=round(zone['priority'], 2), toward=zone['toward'])
        # One map for each body: a robot is shown the ground as it can drive it.
        maps = {}
        for key, cls in getattr(grid, 'body_cls', {}).items():
            maps[key] = map_rows(grid, cls).tobytes()
        first_map = map_rows(grid, grid.cls).tobytes()
        with self.lock:
            self.map_bytes = first_map
            self.body_maps = maps
            self.map_version += 1
            self.summary = dict(available=bool(self.tasks or self.proxies), active=active,
                explored_m2=round(grid.explored_m2), zones=zone_list, cell=grid.cell,
                local_radius_m=self.config['local_radius_m'],
                map_version=self.map_version, given_up=[[round(x, 2), round(y, 2)] for x, y in given_up],
                check=list(self.report), sectors=self.sectors.public() if self.sectors else None)

    def status(self):
        with self.lock:
            summary = dict(self.summary)
        summary['robots'] = {task.id: task.public() for task in self.tasks.values()}
        remote = False
        for robot, worker in self.proxies.items():
            summary['robots'][robot] = worker.task_status()
            remote = remote or bool(summary['robots'][robot].get('busy'))
        self.with_homes(summary['robots'])
        summary['active'] = self.active
        summary['plan_ms'] = self.plan_ms
        summary['plan_cpu_ms'] = self.plan_cpu_ms
        summary['plan_parts'] = self.plan_parts
        summary['sectors'] = self.sectors.public() if self.sectors is not None else None
        # Something of ours may be moving: a robot explores, does a move asked for by hand or
        # is on its way to a point. Robots stopped one by one (`park`) do not count, even
        # while the fleet's exploration is on: the page's main button offers to start again.
        summary['driving'] = remote or any(self.busy(robot) for robot in self.tasks)
        return summary

    def busy(self, robot):
        """This robot may be moving, or set off by itself: it does a move asked for by
        hand, it is on its way to a point, or the fleet explores and nothing holds it."""
        task = self.tasks.get(robot)
        if task is None:
            return False
        if task.step:
            return True
        order = task.manual
        if order is not None:
            return not order['held']
        return bool(self.active)

    def survey(self, cell):
        """The map the team already has of the known areas: columns as a robot's
        (SpatialCache.columns, 9 values), from the first source that can tell
        (`survey`: a demo world knows its own ground). Empty without one: the known
        areas are then only left out of the exploration."""
        for worker in self.workers.values():
            survey = getattr(getattr(worker, 'source', None), 'survey', None)
            if survey is not None:
                return np.asarray(survey(self.sectors.shapes(), cell), dtype=np.float32).reshape(-1, 9)
        return np.zeros((0, 9), dtype=np.float32)

    def importance(self):
        """(importance of the ground still to identify as bytes, version): sectors.py."""
        return self.sectors.raster() if self.sectors is not None else (b'', 0)

    def binary(self, robot=None):
        """(map rows, version): those of the body of `robot`, or of the first body."""
        task = self.tasks.get(robot)
        with self.lock:
            if task is not None and task.body_key in self.body_maps:
                return self.body_maps[task.body_key], self.map_version
            return self.map_bytes, self.map_version

    # --- Driving ----------------------------------------------------------
    def drive_loop(self):
        period = 0.1
        while self.running:
            started = time.monotonic()
            self.deadman.beat(any(task.silent > 0 or task.command != (0.0, 0.0) for task in self.tasks.values()))
            for task in self.tasks.values():
                try:
                    self.drive(task, period)
                except Exception as error:
                    print(f'pilotage {task.id} : {error!r}', flush=True)
                    self.send(task, 0.0, 0.0)
            time.sleep(max(0.01, period-(time.monotonic()-started)))

    def send(self, task, linear, angular):
        task.command = (linear, angular)
        task.worker.source.command(linear, angular)
        if linear or angular:
            task.silent = 15      # zeros to send once it has to stop

    def halt(self, task, status=None):
        """Zero velocity, repeated for a second and a half after the last motion
        (the simulator keeps the last command it received), then silence: a robot
        that this program is not driving is left to whoever else commands it."""
        with task.lock:
            task.driver_status = status
        # A car told to wait has not failed to move. Without this, a wait longer than
        # CAR_STUCK_S (a person passing) read as "stuck" when it set off again: a false
        # obstacle ahead of it for three minutes, and its route dropped.
        task.anchor = None
        if task.silent > 0:
            self.send(task, 0.0, 0.0)
            task.silent -= 1
        else:
            task.command = (0.0, 0.0)

    def misplaced(self, worker):
        """Why a robot that stands in the common frame through `beside` must not be
        driven, nor its map given to another Optimus, or None: 'unplaced' until its map
        has been put beside the other robot's (that robot's Optimus may be unreachable),
        'lost' once its odometry has restarted since: it counts from somewhere else, and
        the frame it was given is void."""
        if not worker.config.get('beside'):
            return None
        restarts = self.placed.get(worker.config['id'])
        if restarts is None:
            return 'unplaced'
        if restarts != getattr(worker, 'odometry_restarts', 0):
            return 'lost'
        return None

    def heading_elsewhere(self, workers):
        """Where the robots another Optimus drives are heading: [(robot id, (x, y))],
        as that Optimus says with their map. One that no longer answers claims nothing,
        nor one whose robot has gone silent (absent_robots)."""
        goals = []
        for worker in workers:
            status = getattr(worker, 'task_status', None)
            if status is None or worker.error or worker.config['id'] in self.absent:
                continue
            task = status()
            if task.get('busy') and task.get('goal'):
                goals.append((worker.config['id'], tuple(task['goal'][:2])))
        return goals

    def drive(self, task, dt):
        config, worker, source = self.config, task.worker, task.worker.source
        misplaced = self.misplaced(task.worker)
        if misplaced:
            return self.halt(task, misplaced)
        with task.lock:
            status, path, kind = task.status, task.path, task.kind
        if task.step:
            return self.drive_step(task, task.step, dt)
        # Driven when the fleet explores, or when this robot has been sent somewhere by hand.
        if not (self.active or task.manual) or status != 'moving' or len(path) < 2:
            return self.halt(task)
        pose = source.latest_pose()            # (x, y, z, yaw, sim stamp, wall age)
        if pose is None or pose[5] > 2.0:
            return self.halt(task, 'nopose')
        x, y, z, yaw, stamp, _ = pose
        with worker.state_lock:
            scan_age = None if worker.completed_at is None else time.monotonic()-worker.completed_at
            scan, scan_stamp = worker.scan_bytes, worker.scan_stamp
        # No recent scan, in wall time or in the robot's own time: do not drive blind.
        if scan_age is None or scan_age > 6.0 or scan_stamp is None or stamp-scan_stamp > 1.5:
            return self.halt(task, 'nolidar')

        # Something moving close by: wait for it to pass. The robots themselves are
        # not "something" (each is seen moving by the others' LiDAR): they are
        # planned around, and waiting for one another would freeze them all.
        fleet = [(x, y)]
        for other in self.workers.values():
            if other.config.get('id') in self.absent:
                continue          # gone silent: what moves where it was is not that robot
            with other.state_lock:
                if other.pose:
                    fleet.append(other.pose[:2])
        direction = self.travel_direction(task)
        in_the_way = False
        for other in self.workers.values():
            with other.state_lock:
                moving = [o for o in other.objects if o['moving']]
            if moving_in_the_way(moving, (x, y, yaw), direction, fleet, config['giveway_min_height_m']):
                in_the_way = True
        if self.give_way(task, in_the_way, time.monotonic()):
            return self.halt(task, 'giveway')

        if task.car:
            return self.drive_car(task, pose, scan, dt)

        # Pure pursuit: aim at the point of the path one lookahead away.
        points = np.asarray(path)[:, :2]
        gaps = np.hypot(*(points-[x, y]).T)
        nearest = int(np.argmin(gaps[1:]))+1 if len(points) > 2 else 1
        target = points[-1]
        for k in range(nearest, len(points)):
            if math.hypot(points[k][0]-x, points[k][1]-y) >= config['lookahead_m']:
                target = points[k]
                break
        remaining = math.hypot(points[-1][0]-x, points[-1][1]-y)
        # A zone only has to be looked at; a point given by hand is where the robot must stand.
        if remaining < (config['goto_tolerance_m'] if kind == 'goto' else config['goal_tolerance_m']*0.6):
            return self.halt(task)
        heading = math.atan2(target[1]-y, target[0]-x)
        error = (heading-yaw+math.pi) % (2*math.pi)-math.pi
        task.turning = abs(error) > (0.5 if task.turning else 0.9)
        angular = float(np.clip(1.6*error, -config['turn_rps'], config['turn_rps']))
        speed = worker.config.get('speed_mps', config['speed_mps'])   # each robot its own, if given
        linear = 0.0 if task.turning else speed*math.cos(error)**2*min(1.0, 0.3+remaining/1.5)

        # Stuck: told to advance or to turn, yet nothing happens for several seconds
        # of the robot's own time.
        task.history.append((stamp, x, y, linear, yaw, angular))
        task.history = [h for h in task.history if h[0] >= stamp-8.0]
        if stamp < task.reverse_until:
            with task.lock:
                task.driver_status = 'stuck'
            return self.send(task, -0.25, 0.0)
        span = task.history[-1][0]-task.history[0][0]
        if span > 6.0 and min(h[3] for h in task.history) > 0.2 and \
                math.hypot(x-task.history[0][1], y-task.history[0][2]) < 0.25:
            self.blocked.append((x+0.7*math.cos(yaw), y+0.7*math.sin(yaw), 0.5, time.monotonic()+180))
            task.reverse_until = stamp+2.0
            task.history = []
            return self.send(task, -0.25, 0.0)
        if span > 6.0 and all(h[3] == 0 and abs(h[5]) >= 0.5 for h in task.history):
            turned = np.unwrap([h[4] for h in task.history])
            if abs(turned[-1]-turned[0]) < 0.3:
                # Pivoting against something: mark that side, back off, plan again.
                side = 1.0 if angular > 0 else -1.0
                self.blocked.append((x-0.7*side*math.sin(yaw), y+0.7*side*math.cos(yaw), 0.5,
                                     time.monotonic()+180))
                task.reverse_until = stamp+1.5
                task.history = []
                return self.send(task, -0.25, 0.0)

        # Last line of defence: returns of the live scan standing just ahead.
        status = None
        if linear > 0 and len(scan) >= 16:
            cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = cloud[:, 0]-x, cloud[:, 1]-y
            ahead, side = dx*c+dy*s, -dx*s+dy*c
            base = float(worker.cache.ground_at([[x, y]], 3.0)[0])
            base = z-0.3 if math.isnan(base) else base
            height = cloud[:, 2]-base
            radius = task.body['robot_radius_m']
            half_width = corridor_half_width_m(task.body)
            low, high = body_band(task.body)
            reach = radius+0.3+0.6*linear
            hit = (cloud[:, 3] != 1) & (ahead > radius-0.1) & (ahead < reach) \
                & (np.abs(side) < half_width) & (height > low) & (height < high)
            if int(hit.sum()) >= 3:
                linear, status = 0.0, 'blocked'
                task.blocked_since = task.blocked_since or stamp
                if stamp-task.blocked_since > 3.0:
                    # The map did not see it coming: mark the spot so that the next plan avoids it.
                    self.blocked.append((float(cloud[hit, 0].mean()), float(cloud[hit, 1].mean()), 0.4,
                                         time.monotonic()+120))
                    task.blocked_since = None
            else:
                task.blocked_since = None
        with task.lock:
            task.driver_status = status
        # Gentle acceleration, immediate braking.
        previous = task.command[0]
        linear = min(linear, previous+1.5*dt) if linear > previous else linear
        self.send(task, linear, angular)

    def drive_step(self, task, step, dt):
        """A short move asked for by hand (`step`): the turn first, then the straight
        line, both measured on the robot's odometry."""
        config, worker, source = self.config, task.worker, task.worker.source
        if step.get('gate') is not None:
            return self.drive_gate(task, step, dt)
        if step['deadline'] is None:
            step['deadline'] = time.monotonic()+STEP_PATIENCE_S
        if time.monotonic() > step['deadline']:
            task.step = None          # it could not be finished (something in the way, no pose): what came after is dropped
            return self.halt(task)
        pose = source.latest_pose()
        if pose is None or pose[5] > 2.0:
            return self.halt(task, 'nopose')
        x, y, z, yaw, stamp, _ = pose
        if step['yaw'] is not None:
            step['turned'] += (yaw-step['yaw']+math.pi) % (2*math.pi)-math.pi
        step['yaw'] = yaw
        left = step['turn']-step['turned']
        if abs(left) > STEP_TURN_DONE_RAD and step['start'] is None:
            rate = float(np.clip(1.6*left, -config['turn_rps'], config['turn_rps']))
            if abs(rate) < STEP_TURN_LEAST_RPS:
                rate = math.copysign(STEP_TURN_LEAST_RPS, left)
            with task.lock:
                task.driver_status = None
            return self.send(task, 0.0, rate)
        if step['start'] is None:
            step['start'] = (x, y, yaw)      # the straight line starts here, along this heading
        sx, sy, heading = step['start']
        direction = FORWARD if step['distance'] >= 0 else REVERSE
        covered = ((x-sx)*math.cos(heading)+(y-sy)*math.sin(heading))*direction
        left = abs(step['distance'])-covered
        if left < STEP_DONE_M:
            following = step['next']
            if following:             # the next move asked for, from where this one ends
                following[0]['next'] = following[1:]
                task.step = following[0]
                return self.send(task, 0.0, 0.0)
            task.step = None
            if task.manual:
                task.manual['point'] = (x, y)
            task.silent = 15
            return self.halt(task)
        with worker.state_lock:
            scan_age = None if worker.completed_at is None else time.monotonic()-worker.completed_at
            scan, scan_stamp = worker.scan_bytes, worker.scan_stamp
        if scan_age is None or scan_age > 6.0 or scan_stamp is None or stamp-scan_stamp > 1.5:
            return self.halt(task, 'nolidar')
        speed = min(worker.config.get('speed_mps', config['speed_mps']), STEP_SPEED_MPS, 0.1+0.8*left)
        if len(scan) >= 16:
            cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
            base = float(worker.cache.ground_at([[x, y]], 3.0)[0])
            base = z-0.3 if math.isnan(base) else base
            radius = task.body['robot_radius_m']
            hits = returns_in_the_way(cloud, base, (x, y, yaw), direction, radius-0.1,
                                      radius+0.3+0.6*speed, corridor_half_width_m(task.body),
                                      body_band(task.body))
            if len(hits) >= 3:
                return self.halt(task, 'blocked')
        with task.lock:
            task.driver_status = None
        previous = abs(task.command[0])
        speed = min(speed, previous+(CAR_ACCELERATION_MPS2 if task.car else 1.5)*dt)
        # Keep the heading of the line: a small correction, none for a car (it steers, and
        # a yaw rate at this speed would be a sharp turn of its wheels).
        drift = (heading-yaw+math.pi) % (2*math.pi)-math.pi
        self.send(task, speed*direction, 0.0 if task.car else float(np.clip(1.5*drift, -0.3, 0.3)))

    def drive_gate(self, task, step, dt):
        """A door crossing asked for by hand (Explorer.gate): the commands come from
        exploration/gate.py, which reads the robot's pose and the returns of the last scan
        that stand at the height of its body."""
        worker, source = task.worker, task.worker.source
        crossing = step['gate']
        if step['deadline'] is None:
            step['deadline'] = time.monotonic()+GATE_PATIENCE_S
        if time.monotonic() > step['deadline']:
            task.step = None
            return self.halt(task)
        pose = source.latest_pose()
        if pose is None or pose[5] > 2.0:
            return self.halt(task, 'nopose')
        x, y, z, yaw, stamp, _ = pose
        with worker.state_lock:
            scan_age = None if worker.completed_at is None else time.monotonic()-worker.completed_at
            scan, scan_stamp = worker.scan_bytes, worker.scan_stamp
        if scan_age is None or scan_age > 6.0 or scan_stamp is None or stamp-scan_stamp > 1.5 or len(scan) < 16:
            return self.halt(task, 'nolidar')
        cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
        base = float(worker.cache.ground_at([[x, y]], 3.0)[0])
        base = z-0.3 if math.isnan(base) else base
        low, high = body_band(task.body)
        height = cloud[:, 2]-base
        standing = cloud[(cloud[:, 3] != GROUND_CLASS) & (height > low) & (height < high)]
        points = standing[:, :2].astype(np.float64)
        frame = getattr(worker, 'frame', None)
        frame = None if frame is None else np.asarray(frame).tobytes()
        linear, angular, state = crossing.update((x, y, yaw), points, scan_stamp, frame, dt)
        step['text'] = crossing.text
        with task.lock:
            task.driver_status = None
        if state == 'end':
            task.step = None
            if task.manual:
                task.manual['point'] = (x, y)
            task.silent = 15
            return self.halt(task)
        if state == 'waiting':
            return self.halt(task)
        if state == 'steering':
            return self.send(task, 0.0, angular)      # the wheels turn at rest, before the leg
        sent = car.ramp(task.command[0], linear, CAR_ACCELERATION_MPS2*dt, CAR_DECELERATION_MPS2*dt)
        if linear == 0.0 or sent == 0.0:
            return self.send(task, 0.0, 0.0)
        self.send(task, sent, angular*sent/linear)

    # --- Car-like robots: driving -------------------------------------------
    def give_way(self, task, in_the_way, now):
        """True while the robot waits for a moving object in its way. The tracker flags a
        still object as moving now and then (people sitting, a stand: 2 Dec 2026), and the
        Patrol stopped and set off every 0.3 s: an object counts once it has stayed in the
        way GIVEWAY_CONFIRM_S, and the robot sets off GIVEWAY_HOLD_S after it has gone.
        The returns right ahead still stop it at once (car_blocked)."""
        if not in_the_way:
            task.way_blocked_since = None
            return now < task.giveway_until
        if task.way_blocked_since is None:
            task.way_blocked_since = now
        if now - task.way_blocked_since >= GIVEWAY_CONFIRM_S:
            task.giveway_until = now + GIVEWAY_HOLD_S
        return now < task.giveway_until

    def travel_direction(self, task):
        """FORWARD or REVERSE: the gear of the leg a car-like robot is on; the other robots
        always drive forwards."""
        follower = task.follower
        if not task.car or follower is None:
            return FORWARD
        return follower.gear_after(follower.reached)

    def car_halt(self, task, status=None):
        task.anchor = None
        return self.halt(task, status)

    def drive_car(self, task, pose, scan, dt):
        """Driving of a car-like robot: it follows its route (car.py) in the gear the
        route asks for, and never turns at rest. Called by `drive` once the robot is known
        to be fit to move: fresh pose, fresh scan, nothing moving close by."""
        x, y, _, yaw, stamp, _ = pose
        follower = task.follower
        if follower is None:
            return self.car_halt(task)             # the planner has not given a route yet
        settings = task.worker.config
        reverse_speed = settings.get('reverse_speed_mps', CAR_REVERSE_SPEED_MPS)
        speed = settings.get('speed_mps', self.config['speed_mps'])
        linear, angular, state = follower.follow(x, y, yaw, speed, reverse_speed, dt)
        if state == 'off_route':
            task.follower = None                   # the next plan starts from where the robot is
            return self.car_halt(task, 'offroute')
        if state == 'arrived':
            return self.car_halt(task)
        if state == 'turnaround':
            # Stopped before a leg. The follower counts the wait; for a driver that steers
            # at rest (`steer_at_rest`), `angular` is the steering angle of the leg to come:
            # the wheels turn now, not over the first half metre of the leg.
            status = 'turnaround'
            if follower.reached == 0:
                status = 'steering'              # before the first leg: no gear to change
            if angular == 0.0:
                return self.car_halt(task, status)
            with task.lock:
                task.driver_status = status
            task.anchor = None
            return self.send(task, 0.0, angular)
        direction = FORWARD
        if linear < 0:
            direction = REVERSE
        if self.drop_ahead(task, pose, linear):
            return self.car_halt(task, 'drop')
        if self.car_blocked(task, scan, pose, direction, linear):
            return self.car_halt(task, 'blocked')
        if self.car_stuck(task, stamp, x, y, yaw, direction):
            return self.car_halt(task, 'stuck')
        with task.lock:
            task.driver_status = None
        up_step = CAR_ACCELERATION_MPS2 * dt
        down_step = CAR_DECELERATION_MPS2 * dt
        sent = car.ramp(task.command[0], linear, up_step, down_step)
        # the same arc at the speed really sent: the yaw rate follows the speed
        self.send(task, sent, angular * sent / linear)

    def drop_ahead(self, task, pose, linear):
        """True when the floor is missing (floor_watch.py) where the body of a car-like
        robot is about to be, over the next DROP_LOOK_M of its route, forwards or
        backwards. The map already keeps the routes away from such places; this stops a
        robot whose route was made before the drop was found. The next plan finds that
        the route no longer holds."""
        watch = getattr(task.worker, 'floor_watch', None)
        if watch is None:
            return False
        drops = watch.drops()
        if len(drops) == 0:
            return False
        x, y, _, yaw = pose[:4]
        reach = DROP_LOOK_M + 0.6 * abs(linear)
        poses = task.follower.poses_ahead(x, y, yaw, reach, CORRIDOR_STEP_M)
        keep = self.config['drop_keep_m'] + watch.cell_m / 2
        half_length = task.body['robot_radius_m'] - 0.1 + keep
        half_width = corridor_half_width_m(task.body) + keep
        return on_the_route(drops, poses, half_length, half_width)

    def car_blocked(self, task, scan, pose, direction, linear):
        """True when returns of the live scan stand where the robot is about to drive,
        ahead or behind according to its gear. When that lasts, the place is marked: the
        route no longer holds and the next one goes around."""
        if len(scan) < 16:
            return False
        x, y, z, yaw, stamp, _ = pose
        cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
        ground_z = float(task.worker.cache.ground_at([[x, y]], 3.0)[0])
        if math.isnan(ground_z):
            ground_z = z - 0.3
        radius = task.body['robot_radius_m']
        start = radius - 0.1
        reach = radius + 0.3 + 0.6 * abs(linear)
        reach = max(reach, seen_from_m(task.worker, (x, y, yaw), direction) + LOOK_PAST_BLIND_M)
        half_width = corridor_half_width_m(task.body)
        # the body along the next metres of the route, not a box straight ahead: in a bend,
        # or beside a handrail the heading is not quite parallel to, the box caught what
        # the robot was not going to touch (the Patrol, 3 Dec 2026)
        poses = task.follower.poses_ahead(x, y, yaw, reach - start, CORRIDOR_STEP_M)
        hits = returns_on_the_route(cloud, ground_z, (x, y, yaw), direction, start, poses,
                                    half_width, body_band(task.body))
        if len(hits) < 3:
            task.blocked_since = None
            return False
        if task.blocked_since is None:
            task.blocked_since = stamp
        if stamp - task.blocked_since > BLOCKED_AFTER_S:
            expiry = time.monotonic() + blocked_memory_s(hits)
            self.blocked.extend(blocked_marks(hits, expiry, task.worker.config['id'], (x, y)))
            task.blocked_since = None
        return True

    def marks_left(self, now):
        """The places still to avoid: those whose time has not run out, less the marks of a
        live scan that the robot which laid them now sees empty."""
        looks = {}
        left = []
        for mark in self.blocked:
            if mark[3] is not None and mark[3] <= now:
                continue
            if len(mark) > 4 and self.seen_empty(mark, looks):
                continue
            left.append(mark)
        return left

    def look(self, robot_id):
        """What a robot sees around itself now, for seen_empty: (x, y, stamp of its scan,
        rows x, y of the returns at the height of its body); None without a scan or a pose."""
        task = self.tasks.get(robot_id)
        if task is None:
            return None
        worker = task.worker
        pose = worker.source.latest_pose()
        with worker.state_lock:
            scan, scan_stamp = worker.scan_bytes, worker.scan_stamp
        if pose is None or scan_stamp is None or len(scan) < 16:
            return None
        x, y, z = pose[:3]
        cloud = np.frombuffer(scan, dtype=np.float32).reshape(-1, 4)
        reach = BLOCKED_LOOK_M + 3.0         # marks are laid within 1.5 m of the robot
        cloud = cloud[(np.abs(cloud[:, 0]-x) < reach) & (np.abs(cloud[:, 1]-y) < reach)]
        ground_z = float(worker.cache.ground_at([[x, y]], 3.0)[0])
        if math.isnan(ground_z):
            ground_z = z - 0.3
        low, high = body_band(task.body)
        height = cloud[:, 2] - ground_z
        standing = cloud[(height > low) & (height < high) & (cloud[:, 3] != GROUND_CLASS)]
        return x, y, scan_stamp, standing[:, :2]

    def seen_empty(self, mark, looks):
        """True once the robot that laid `mark` has had no return there for BLOCKED_GONE_S
        of its scans. It must still stand where it was (BLOCKED_LOOK_M): the same rays reach
        the place, so no return means that what stood there has gone; from elsewhere the
        place could be hidden, or between two rings. `looks`: what each robot sees, read
        once per planning cycle."""
        x, y, radius, _, watch = mark
        robot_id = watch['robot']
        if robot_id not in looks:
            looks[robot_id] = self.look(robot_id)
        seen = looks[robot_id]
        if seen is None:
            return False
        robot_x, robot_y, stamp, standing = seen
        stood_x, stood_y = watch['stood']
        moved = math.hypot(robot_x-stood_x, robot_y-stood_y)
        there = np.hypot(standing[:, 0]-x, standing[:, 1]-y) < radius
        if moved > BLOCKED_LOOK_M or there.any():
            watch['quiet_since'] = None
            return False
        if watch['quiet_since'] is None or stamp < watch['quiet_since']:
            watch['quiet_since'] = stamp
        return stamp - watch['quiet_since'] >= BLOCKED_GONE_S

    def car_stuck(self, task, stamp, x, y, yaw, direction):
        """True when the robot has been told to move one way for CAR_STUCK_S seconds of its
        own clock and has not. The place it was heading for is marked and its route
        dropped: the next one starts from here, backwards if that is the way out."""
        anchor = task.anchor
        made_headway = True
        if anchor is not None and anchor[3] == direction and stamp >= anchor[0]:
            made_headway = math.hypot(x - anchor[1], y - anchor[2]) > CAR_STUCK_TRAVEL_M
        if made_headway:
            task.anchor = (stamp, x, y, direction)
            return False
        if stamp - anchor[0] < CAR_STUCK_S:
            return False
        ahead = 0.7 * direction
        expiry = time.monotonic() + 180
        self.blocked.append((x + ahead * math.cos(yaw), y + ahead * math.sin(yaw), 0.5, expiry))
        task.follower = None
        return True
