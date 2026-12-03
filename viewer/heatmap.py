"""Heat map of what needs a look, seen from above, in one robot's map frame.

A place the lidar has just seen is cold. From then on it warms up: its heat is
1 - exp(-age / time_s), where age is the time since the lidar last saw it, so a place
left alone is at 63 % after `time_s` and nearly at full heat after three times that. A
place never seen is at full heat. The page paints the heat from nearly black to red,
orange and white: what glows is what is unknown or was not inspected for a long time,
the places a patrol should go back to.

Until 3 Dec 2026 the heat was how many returns the lidar got from a cell since the map
began: the bright lanes were where the robot had been, the opposite of where to go.

What "seen" means, within `range_m` of the lidar: the cells it got a return from (the
floor, and whatever stands on it up to TOP_M), and the cells between the lidar and the
farthest of its returns in each direction: its rays crossed them. Farther than `range_m`
the rings of a lidar are too far apart to call a place inspected, even where a wall
answers. Behind what stops the rays (a
wall, a person, a pillar) nothing is seen: those places keep warming up.

What "never seen" covers, since the plane is endless: the cells within EDGE_M of a seen
one (the rim of the map: behind walls, through doors, beyond `range_m`) and the pockets
that seen cells enclose, whatever their size.

Times are those of time.monotonic(): a clock that is set while the program runs does
not make the whole map look fifty years old (it did happen, 3 Dec 2026).

One scan in SCAN_STEP is taken in: the picture is the same and a scan of the Patrol
covers a few thousand cells, ten times a second.
"""
import base64
import math
import time

import numpy as np
from scipy import ndimage

CELL_M = 0.25
SCAN_STEP = 5              # one scan in five is taken in (two a second from a 10 Hz lidar)
HEAT_TIME_S = 120.0        # time constant of the warming up (robot key `heat_time_s`)
LOOK_RANGE_M = 10.0        # how far a look counts (robot key `heat_range_m`)
EDGE_M = 1.0               # never-seen cells are shown up to this far from a seen one
BEARINGS = 360             # directions around the lidar: one degree is 0.17 m at 10 m, less than a cell
BEARING_GAP = 3            # a direction without a return takes its neighbours' reach, this many away at most
LEVELS = 255               # heat levels sent to the page; 0 is "nothing to show"
HEIGHT_STEP_M = 0.05       # heights are sent in steps of 5 cm above the lowest cell (255 steps)
TOP_M = 2.5                # returns higher than this above the floor are left out (ceilings, signs)
OFFSET = 1 << 20           # cell indices are packed in one integer (cells within +-250 km)


def packed_cells(xy):
    """One integer per point: its cell (i, j), packed."""
    index = np.floor(np.asarray(xy) / CELL_M).astype(np.int64) + OFFSET
    return index[:, 0] * (2 * OFFSET) + index[:, 1]


def bearings(dx, dy):
    """The direction of each (dx, dy) seen from the lidar, as one of BEARINGS slices."""
    turn = (np.arctan2(dy, dx) + math.pi) * (BEARINGS / (2 * math.pi))
    return np.floor(turn).astype(np.int64) % BEARINGS


class Heatmap:
    def __init__(self, time_s=HEAT_TIME_S, range_m=LOOK_RANGE_M):
        self.time_s = float(time_s)
        self.range_m = float(range_m)
        self.keys = np.empty(0, dtype=np.int64)         # packed (i, j) of the cells seen, sorted
        self.seen = np.empty(0, dtype=np.float64)       # when each was last seen (time.monotonic())
        self.heights = np.empty(0, dtype=np.float32)    # its lowest return, or the floor under the rays
        self.scans = 0

    def copy(self):
        """The same cells in arrays of their own: a picture can then be made while the
        next scan comes in."""
        other = Heatmap(self.time_s, self.range_m)
        other.keys, other.seen, other.heights = self.keys.copy(), self.seen.copy(), self.heights.copy()
        other.scans = self.scans
        return other

    def measure(self, points, floor_z=None, sensor=None, now=None):
        """Take in one scan (one scan in SCAN_STEP is).
        points: N×3 in the map frame; floor_z: height of the floor under the robot, to
        leave out what is more than TOP_M above it (None: everything counts); sensor:
        (x, y, z) of the lidar in the map frame (None: only the cells with a return are
        seen, not those the rays crossed); now: time.monotonic() of the scan."""
        self.scans += 1
        if (self.scans - 1) % SCAN_STEP:
            return
        now = time.monotonic() if now is None else float(now)
        points = np.asarray(points)
        points = points[np.isfinite(points).all(axis=1)]
        if floor_z is not None:
            points = points[points[:, 2] <= floor_z + TOP_M]
        if len(points) == 0:
            return
        answers = points
        if sensor is not None:      # a return from farther than a look reaches is not a look
            away = np.hypot(points[:, 0] - float(sensor[0]), points[:, 1] - float(sensor[1]))
            answers = points[away <= self.range_m]
        keys = packed_cells(answers[:, :2])
        order = np.argsort(keys, kind='stable')
        touched, first = np.unique(keys[order], return_index=True)
        if len(touched):
            lowest = np.minimum.reduceat(answers[order, 2], first).astype(np.float32)
            self.mark(touched, lowest, now, lower=True)
        if sensor is None:
            return
        crossed = np.setdiff1d(self.crossed(points, sensor), touched, assume_unique=True)
        floor = float(np.percentile(points[:, 2], 10)) if floor_z is None else float(floor_z)
        self.mark(crossed, np.full(len(crossed), floor, dtype=np.float32), now, lower=False)

    def crossed(self, points, sensor):
        """Packed cells (sorted) between the lidar and the farthest return of each
        direction, up to range_m: the ground its rays passed over."""
        sx, sy = float(sensor[0]), float(sensor[1])
        dx, dy = points[:, 0] - sx, points[:, 1] - sy
        answered = np.zeros(BEARINGS)
        np.maximum.at(answered, bearings(dx, dy), np.minimum(np.hypot(dx, dy), self.range_m))
        # A lidar with few rays leaves directions without a return between two that have
        # one: such a direction reaches as far as the nearer of its two neighbours.
        left, right = np.zeros(BEARINGS), np.zeros(BEARINGS)
        for gap in range(BEARING_GAP, 0, -1):          # the closest neighbour is written last
            before, after = np.roll(answered, gap), np.roll(answered, -gap)
            left[before > 0] = before[before > 0]
            right[after > 0] = after[after > 0]
        reach = np.where(answered > 0, answered, np.minimum(left, right))
        span = int(math.ceil(self.range_m / CELL_M)) + 1
        i = np.arange(-span, span + 1) + int(math.floor(sx / CELL_M))
        j = np.arange(-span, span + 1) + int(math.floor(sy / CELL_M))
        cx, cy = np.meshgrid((i + 0.5) * CELL_M - sx, (j + 0.5) * CELL_M - sy, indexing='ij')
        inside = np.hypot(cx, cy) <= reach[bearings(cx, cy)]
        ii, jj = np.nonzero(inside)
        return np.sort((i[ii] + OFFSET) * (2 * OFFSET) + j[jj] + OFFSET)

    def mark(self, cells, heights, now, lower):
        """`cells` (packed, sorted, unique) were seen at `now`. lower: `heights` are
        returns, a known cell keeps the lowest; otherwise they only serve for new cells."""
        if len(cells) == 0:
            return
        place = np.searchsorted(self.keys, cells)
        known = place < len(self.keys)
        known[known] = self.keys[place[known]] == cells[known]
        self.seen[place[known]] = now
        if lower:
            self.heights[place[known]] = np.minimum(self.heights[place[known]], heights[known])
        if known.all():
            return
        new = ~known                       # `place` is where each new cell goes in the sorted arrays
        self.keys = np.insert(self.keys, place[new], cells[new])
        self.seen = np.insert(self.seen, place[new], now)
        self.heights = np.insert(self.heights, place[new], heights[new])

    def cells(self):
        """(x index, y index) of the cells seen, as two arrays."""
        return self.keys // (2 * OFFSET) - OFFSET, self.keys % (2 * OFFSET) - OFFSET

    def heat(self, now=None):
        """Heat 0..1 of each cell seen: 0 when it has just been seen, 63 % after time_s."""
        now = time.monotonic() if now is None else float(now)
        age = np.maximum(0.0, now - self.seen)
        return 1.0 - np.exp(-age / self.time_s)

    def snapshot(self, now=None):
        """The heat map as a picture, or None before any scan: dict(i0, j0, width, height,
        z0, z_step_m, time_s, range_m, levels, heights). Cell (i0+a, j0+b) is byte
        b*width+a of `levels` (0 nothing to show, 1 just seen ... LEVELS at full heat or
        never seen) and of `heights` (in steps of z_step_m above z0; a never-seen cell is
        drawn at the height of the nearest seen one); both are base64. A picture, not a
        list of cells: a hall is tens of thousands of cells, and most of a picture is
        runs of the same byte that gzip removes."""
        if len(self.keys) == 0:
            return None
        edge = int(math.ceil(EDGE_M / CELL_M))
        i, j = self.cells()
        i0, j0 = int(i.min()) - edge, int(j.min()) - edge
        width, height = int(i.max()) - i0 + 1 + edge, int(j.max()) - j0 + 1 + edge
        z0 = float(self.heights.min())
        known = np.zeros((height, width), dtype=bool)
        known[j - j0, i - i0] = True
        levels = np.zeros((height, width), dtype=np.uint8)
        levels[j - j0, i - i0] = 1 + np.round(self.heat(now) * (LEVELS - 1))
        steps = np.zeros((height, width), dtype=np.uint8)
        steps[j - j0, i - i0] = np.clip(np.round((self.heights - z0) / HEIGHT_STEP_M), 0, 255)
        # never seen: the rim of the map and the pockets inside it, at full heat
        distance, (near_j, near_i) = ndimage.distance_transform_edt(~known, return_indices=True)
        unknown = ~known & ((distance * CELL_M <= EDGE_M) | ndimage.binary_fill_holes(known))
        levels[unknown] = LEVELS
        steps[unknown] = steps[near_j[unknown], near_i[unknown]]
        return dict(i0=i0, j0=j0, width=width, height=height, z0=round(z0, 2), z_step_m=HEIGHT_STEP_M,
                    time_s=self.time_s, range_m=self.range_m,
                    levels=base64.b64encode(levels.tobytes()).decode(),
                    heights=base64.b64encode(steps.tobytes()).decode())


def field(config, sensor, range_m=None):
    """Around the lidar of a robot, as dict(x, y, z, inner_m, outer_m), or None while
    the sensor's place is unknown. z is the height of the floor. inner_m: where its
    lowest ring reaches a flat floor (`sensor_height_m` and `lowest_ring_deg` of the
    robot; None without them): closer than that it sees what stands on the floor, not
    the floor itself. outer_m: how far a look counts for the heat map (`range_m`)."""
    if sensor is None:
        return None
    x, y, z = (float(value) for value in sensor)
    height_m = config.get('sensor_height_m')
    ring_deg = config.get('lowest_ring_deg')
    inner_m = None
    if height_m is not None and ring_deg is not None and ring_deg < 0:
        inner_m = round(height_m / math.tan(math.radians(-ring_deg)), 2)
    if height_m is not None:
        z -= height_m
    return dict(x=round(x, 2), y=round(y, 2), z=round(z, 2), inner_m=inner_m, outer_m=range_m)
