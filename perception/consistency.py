"""Keeps the maps coherent: every scan is checked against the map before it joins it.

Odometry gives each robot its pose; nothing guarantees that it stays in the
same frame. A simulator reset, an odometry restart or slow drift make the new
scans land beside the old ones: double walls, ground at two heights, obstacles
everywhere. Two guards:

1. `Monitor`, one per robot, before each insertion:
   - vertical test (native `cache_check`): scan ground against fused ground;
   - pose jump: the robot cannot have moved that far between two scans;
   - every `every` scans, a full check against an older snapshot of the map.
   On any doubt the scan is *registered* on the reference map (`register`): if it
   locks with the same offset on three scans in a row, the robot's frame is
   corrected and the map kept; if it does not lock although the place is known,
   the scan is held back, and the robot's map rebuilt when that lasts. Nothing
   is inserted while an offset awaits confirmation.
2. `compare`, between robots (called by the explorer every few seconds): the
   obstacle maps of two robots are registered on each other; a confirmed offset
   moves the younger map onto the older one.

`register` is a 2D correlation of obstacle cells over rotations (FFT), then a
point-to-point refinement: translation to a few centimetres, rotation to a
fraction of a degree, with the share of matching cells as confidence.
"""
import math
import numpy as np
import project  # noqa: F401 — vendor/ on the path, for SciPy
from scipy import ndimage
from scipy.spatial import cKDTree

OBSTACLE_SCORE = 3     # evidence from which a column is an obstacle (as in exploration/explore.py)
KNOWN_WEIGHT = 6       # ground observations from which a column is well known
FLOOR_MIN_CELLS = 200      # cells of bare floor two maps must share for their floors to be compared
FLOOR_MIN_SPREAD_M = 1.0   # ... spread this much in every direction for a tilt to be told from them
LIFT_GAP_M = 0.10          # floors this far apart everywhere: one map is lifted onto the other
TILT_GAP_M = 0.05          # floors that part by this much somewhere: one map is tilted onto the other


def motion(yaw=0.0, x=0.0, y=0.0, z=0.0):
    """4×4 rigid transform: rotation about the vertical, then translation."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1.0]])


def about(yaw, centre, shift=(0.0, 0.0), z=0.0):
    """Rotation about `centre` (x, y), then a shift."""
    turn = motion(yaw)
    offset = np.array([centre[0], centre[1], 0.0])
    turn[:3, 3] = offset-turn[:3, :3] @ offset+np.array([shift[0], shift[1], z])
    return turn


def describe(move):
    """(shift in metres, rotation in degrees, vertical shift) of a rigid transform at the origin."""
    return (float(np.hypot(move[0, 3], move[1, 3])), math.degrees(math.atan2(move[1, 0], move[0, 0])),
            float(move[2, 3]))


def tilt(a, b, c=0.0):
    """4×4 rigid transform that takes a floor lying a·x+b·y+c under another one onto it:
    a small rotation about a horizontal axis, then a lift."""
    slope = math.hypot(a, b)
    move = np.eye(4)
    if slope > 1e-9:
        axis = np.array([b, -a, 0.0])/slope
        angle = math.atan(slope)
        cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        move[:3, :3] = np.eye(3)+math.sin(angle)*cross+(1-math.cos(angle))*(cross @ cross)
    move[2, 3] = c
    return move


def floor_gap(reference, other, cell, move=None):
    """How far the floor of `other` lies under the floor of `reference`, on the cells both
    know well as bare floor (`other` taken through `move` first, 4×4 about the vertical).

    → dict(count, lift_m: the median gap, plane: (a, b, c) of the gap a·x+b·y+c in metres
    or None when the cells do not spread enough to tell a tilt, worst_m: the gap that one
    cell in ten exceeds, tilt_deg). A map whose odometry frame is not level (2 to 3
    degrees on a real robot, 3 Dec 2026) has its floor half a metre off 10 m away: the
    median alone says nothing of it."""
    result = dict(count=0, lift_m=0.0, plane=None, worst_m=0.0, tilt_deg=0.0)
    bare = (reference[:, 3] >= KNOWN_WEIGHT) & (reference[:, 4] == 0) & np.isfinite(reference[:, 2])
    ground = {(int(r[0]), int(r[1])): float(r[2]) for r in reference[bare]}
    seen = other[(other[:, 3] >= KNOWN_WEIGHT) & (other[:, 4] == 0) & np.isfinite(other[:, 2])]
    spots = (seen[:, :2]+0.5)*cell
    if move is not None:
        spots = spots @ move[:2, :2].T+move[:2, 3]
    keys = np.floor(spots/cell).astype(np.int64)
    shared = np.array([key in ground for key in map(tuple, keys.tolist())], dtype=bool)
    if shared.sum() < FLOOR_MIN_CELLS:
        return result
    spots = spots[shared]
    gaps = np.array([ground[key] for key in map(tuple, keys[shared].tolist())])-seen[shared, 2]
    result.update(count=int(len(gaps)), lift_m=float(np.median(gaps)),
                  worst_m=float(np.percentile(np.abs(gaps), 90)))
    spread = np.sqrt(np.linalg.eigvalsh(np.cov(spots.T)).min())
    if spread < FLOOR_MIN_SPREAD_M:
        return result
    # A plane through the gaps, without the cells that are far from it (a table top, a
    # reflection under a shiny floor): fitted, the outliers set aside, fitted again.
    design = np.column_stack((spots, np.ones(len(spots))))
    keep = np.ones(len(gaps), dtype=bool)
    plane = None
    for _ in range(4):
        plane = np.linalg.lstsq(design[keep], gaps[keep], rcond=None)[0]
        left = gaps-design @ plane
        scatter = 1.4826*np.median(np.abs(left[keep]-np.median(left[keep])))
        keep = np.abs(left) < max(3*scatter, 0.03)
        if keep.sum() < FLOOR_MIN_CELLS//2:
            return result
    fitted = np.abs(design @ plane)
    result.update(plane=tuple(float(v) for v in plane), worst_m=float(np.percentile(fitted, 90)),
                  tilt_deg=math.degrees(math.atan(math.hypot(plane[0], plane[1]))))
    return result


def level(floor):
    """4×4 that brings the floor measured by `floor_gap` onto the reference's, or None
    when the two floors already agree."""
    if floor['plane'] is not None and floor['worst_m'] > TILT_GAP_M:
        return tilt(*floor['plane'])
    if floor['plane'] is None and floor['count'] and abs(floor['lift_m']) > LIFT_GAP_M:
        return motion(z=floor['lift_m'])
    return None


def cells_of(columns):
    """Obstacle cells and known cells (integer x, y) of an elevation column table."""
    index = columns[:, :2].astype(np.int32)
    # What stands there, whether the map has decided that it stays (column 4) or not yet
    # (column 7): a scan is compared with everything the robot has seen around it.
    score = columns[:, 4] if columns.shape[1] < 8 else np.maximum(columns[:, 4], columns[:, 7])
    obstacle = score >= OBSTACLE_SCORE
    known = obstacle | (columns[:, 3] >= KNOWN_WEIGHT)
    return index[obstacle], index[known]


def register(obstacles, known, query, centre, cell=0.25, reach_m=40.0, max_shift_m=3.0,
             max_yaw_deg=12.0):
    """Best rigid motion bringing `query` points (N×2, metres) onto the obstacle cells.

    obstacles, known: integer cells of the reference map. The search rotates about
    `centre` (the robot) and stays within the given shift and rotation.
    Returns dict(yaw, dx, dy, centre, match, identity, known, count) or None without
    data; the motion is a rotation of `yaw` about `centre`, then the shift (dx, dy);
    match / identity are the shares of query cells that land on a reference
    obstacle (within one cell) after the motion / without it; known is the share
    of query cells lying where the reference has information at all."""
    half = int(math.ceil(reach_m/cell))
    size = 2*half
    cx, cy = int(math.floor(centre[0]/cell)), int(math.floor(centre[1]/cell))

    def raster(cells):
        grid = np.zeros((size, size), dtype=bool)
        i, j = cells[:, 1]-cy+half, cells[:, 0]-cx+half
        ok = (i >= 0) & (i < size) & (j >= 0) & (j < size)
        grid[i[ok], j[ok]] = True
        return grid

    reference = raster(obstacles)
    if reference.sum() < 40 or len(query) < 40:
        return None
    tolerant = ndimage.binary_dilation(reference, structure=np.ones((3, 3), dtype=bool))
    informed = ndimage.binary_dilation(raster(known), structure=np.ones((9, 9), dtype=bool))
    spectrum = np.fft.rfft2(tolerant.astype(np.float32))
    # The rasters are anchored on a cell corner next to the centre: rotate about it.
    anchor = np.array([cx*cell, cy*cell])
    local = np.asarray(query, dtype=np.float64)-anchor
    reach = int(round(max_shift_m/cell))
    window = np.r_[0:reach+1, size-reach:size]            # shifts 0..reach, then -reach..-1
    shifts = np.r_[0:reach+1, -reach:0]

    def attempt(yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        turned = local @ np.array([[c, s], [-s, c]])
        index = np.floor(turned/cell).astype(np.int64)+half
        ok = (index >= 0).all(axis=1) & (index < size).all(axis=1)
        grid = np.zeros((size, size), dtype=np.float32)
        grid[index[ok, 1], index[ok, 0]] = 1
        count = float(grid.sum())
        if count < 40:
            return None
        product = np.fft.irfft2(spectrum*np.conj(np.fft.rfft2(grid)), s=(size, size))
        block = product[np.ix_(window, window)]
        # Prefer the smallest motion among near-equal peaks.
        penalty = 0.002*count*(np.abs(shifts)[:, None]+np.abs(shifts)[None, :])/max(reach, 1)
        i, j = np.unravel_index(int(np.argmax(block-penalty)), block.shape)
        return float(block[i, j])/count, int(shifts[i]), int(shifts[j]), count, grid

    still = attempt(0.0)
    if still is None:
        return None
    count, grid = still[3], still[4] > 0
    identity = float((tolerant & grid).sum())/count
    informed_share = float((informed & grid).sum())/count
    best = (still[0]+1e-6, 0.0, still[1], still[2])
    for degrees in np.arange(-max_yaw_deg, max_yaw_deg+1e-9, 1.5):
        result = attempt(math.radians(degrees)) if abs(degrees) > 1e-9 else None
        if result and result[0]-0.0005*abs(degrees) > best[0]:
            best = (result[0]-0.0005*abs(degrees), math.radians(degrees), result[1], result[2])
    yaw, dy, dx = best[1], best[2]*cell, best[3]*cell

    # Refinement, cells against cells: the scan is rasterised like the map before
    # the two are compared, so that the grid does not pull the result to one side
    # (points lie on the faces of the obstacles, cell centres inside them).
    ii, jj = np.nonzero(reference)
    centres = np.column_stack(((jj-half+.5)*cell, (ii-half+.5)*cell))
    tree = cKDTree(centres)
    fine_yaw, fine = yaw, np.array([dx, dy])
    for step in range(6):
        c, s = math.cos(fine_yaw), math.sin(fine_yaw)
        turn = np.array([[c, -s], [s, c]])
        moved = local @ turn.T+fine
        source = (np.unique(np.floor(moved/cell).astype(np.int64), axis=0)+0.5)*cell
        gap, nearest = tree.query(source, k=1)
        keep = gap < 0.45
        if keep.sum() < 30:
            break
        a, b = source[keep].mean(axis=0), centres[nearest[keep]].mean(axis=0)
        u, _, vt = np.linalg.svd((source[keep]-a).T @ (centres[nearest[keep]]-b))
        extra = vt.T @ u.T
        if np.linalg.det(extra) < 0:
            vt[1] *= -1
            extra = vt.T @ u.T
        fine_yaw += math.atan2(extra[1, 0], extra[0, 0])
        fine = extra @ fine+(b-extra @ a)
    # The refinement may only polish the correlation peak, not leave it.
    if abs(fine_yaw-yaw) < math.radians(2.0) and np.abs(fine-[dx, dy]).max() < 1.5*cell:
        yaw, dx, dy = fine_yaw, float(fine[0]), float(fine[1])
    return dict(yaw=yaw, dx=dx, dy=dy, centre=(float(anchor[0]), float(anchor[1])), match=best[0],
                identity=identity, known=informed_share, count=int(count))


# --- A place found without being told (exploration/explore.py, place_beside) ----------
LOCATE_REACH_M = 48.0        # half the side of the raster the search works on
LOCATE_RADIUS_M = 30.0       # what the robot's map holds farther than this from it is left out
LOCATE_SHIFT_M = 15.0        # how far from the other robot the robot may stand
LOCATE_STEP_DEG = 2.0        # headings tried, all the way round
LOCATE_MIN_CELLS = 150       # obstacle cells (of 0.25 m) each map must hold before a place is looked for
LOCATE_MIN_MATCH = 0.5       # share of the robot's obstacle cells that must land on the other map's
LOCATE_MARGIN = 0.1          # ... and what that share must have over any other place
LOCATE_ELSEWHERE_M = 1.5     # another place: this far from the best one, or turned by more than
LOCATE_ELSEWHERE_DEG = 10.0
# Two places as good as each other (a balustrade whose posts come back every 1.5 m gave
# 95 % and 95 %, 4 Dec 2026): the place is the one where each robot sees the other.
# "Sees": something stands now where the other robot would be, which the other robot's own
# map does not hold there (its body is on no map of its own; the wall beside it is on both).
LOCATE_SIGHT_M = 0.6         # this close to where the other robot would stand
LOCATE_SIGHT_CELLS = 3       # in this many cells (of CHECK_CELL_M) at least, on each of the two maps
LOCATE_SIGHT_S = 5.0         # found this recently
LOCATE_BODY_M = 0.85         # what a map holds this close to the other robot's place is that robot, not a wall
LOCATE_TIES = 80             # places looked at: the best one and those within LOCATE_MARGIN of it,
LOCATE_SIGHT_APART_M = 0.75  # ... one every so far (a place one post further is 1.4 to 1.5 m away),
LOCATE_SIGHT_SAME_M = 1.0    # two of them closer than this where the robots see each other: one place
LOCATE_SIGHT_POLISH_M = 0.3  # how far the polish may move such a place (1 m would take it to the next post)


def standing_now(columns):
    """Integer cells (x, y) where a robot finds something standing at this moment (columns
    7 and 8 of a column table; none in a table that has no such columns)."""
    if columns.shape[1] < 9:
        return np.zeros((0, 2), dtype=np.int32)
    now = (columns[:, 7] >= OBSTACLE_SCORE) & (columns[:, 8] <= LOCATE_SIGHT_S)
    return columns[now, :2].astype(np.int32)


def sees_each_other(coarse, centre, mine, mine_now, theirs, theirs_now, step=0.25):
    """True when, the map of the other robot moved by `coarse`, each robot finds the other
    one standing. mine, theirs: obstacle cell centres (N×2, metres) of the reference map
    and of the other one (already moved by the first guess); *_now: those found at this
    moment. `centre`: where the reference robot stands, the other one too before `coarse`."""
    turn, shift = coarse[:2, :2], coarse[:2, 3]
    centre = np.asarray(centre[:2], dtype=np.float64)
    stands = turn @ centre+shift
    placed, placed_now = theirs @ turn.T+shift, theirs_now @ turn.T+shift

    def unexplained(now, at, others, their_own):
        near = now[np.hypot(now[:, 0]-at[0], now[:, 1]-at[1]) < LOCATE_SIGHT_M]
        # What the other map holds around: not what it sees of the first robot itself
        # (two robots that nearly touch: the body of one would explain the body of the other).
        around = others[np.hypot(others[:, 0]-their_own[0], others[:, 1]-their_own[1]) >= LOCATE_BODY_M]
        if not len(near) or not len(around):
            return len(near)
        gap, _ = cKDTree(around).query(near, k=1)
        return int((gap > 1.5*step).sum())          # as far as the search lets two walls lie apart

    return unexplained(mine_now, stands, placed, centre) >= LOCATE_SIGHT_CELLS \
        and unexplained(placed_now, centre, mine, stands) >= LOCATE_SIGHT_CELLS


def locate(reference, other, guess, centre, cell=0.25):
    """Where the map of `other` lies on the map of `reference` when nobody measured it:
    every heading, and every shift up to LOCATE_SHIFT_M, are tried (`register` only
    polishes a place that is nearly right).

    reference, other: elevation column tables in cells of `cell`. guess: the 4×4 move that
    puts the robot of `other` on the robot of `reference` (same place: the search starts
    from "they stand together"); centre: (x, y) of that place.
    → None while a map holds too little, else dict(move, match, second, yaw_deg, shift_m,
    seen): match is the share of the obstacle cells of `other` that land on an obstacle of
    `reference` at the best place, second the same at the best place elsewhere (farther
    than LOCATE_ELSEWHERE_M or turned by more than LOCATE_ELSEWHERE_DEG). `move` (4×4,
    `guess` included) is None unless the best place is a clear one: a hall that looks the
    same turned round, or two maps with little in common, give no place at all rather
    than a wrong one. Between places as good as each other, the only one where the two
    robots see each other is kept (`seen` True, sees_each_other); none or several: no place."""
    step = CHECK_CELL_M
    obstacles, known = cells_of(reference)
    obstacles, known = regrid(obstacles, cell), regrid(known, cell)
    theirs = (regrid(cells_of(other)[0], cell)+0.5)*step
    if len(theirs):
        theirs = theirs @ guess[:2, :2].T+guess[:2, 3]
        theirs = theirs[np.hypot(theirs[:, 0]-centre[0], theirs[:, 1]-centre[1]) < LOCATE_RADIUS_M]
    half = int(math.ceil(LOCATE_REACH_M/step))
    size = 2*half
    cx, cy = int(math.floor(centre[0]/step)), int(math.floor(centre[1]/step))
    i, j = obstacles[:, 1]-cy+half, obstacles[:, 0]-cx+half
    inside = (i >= 0) & (i < size) & (j >= 0) & (j < size)
    if inside.sum() < LOCATE_MIN_CELLS or len(theirs) < LOCATE_MIN_CELLS:
        return None
    reference_grid = np.zeros((size, size), dtype=bool)
    reference_grid[i[inside], j[inside]] = True
    tolerant = ndimage.binary_dilation(reference_grid, structure=np.ones((3, 3), dtype=bool))
    spectrum = np.fft.rfft2(tolerant.astype(np.float32))
    anchor = np.array([cx*step, cy*step])
    local = theirs-anchor
    reach = int(round(LOCATE_SHIFT_M/step))
    window = np.r_[0:reach+1, size-reach:size]            # shifts 0..reach, then -reach..-1
    shifts = np.r_[0:reach+1, -reach:0]
    yaws = np.radians(np.arange(0.0, 360.0, LOCATE_STEP_DEG))
    blocks = np.zeros((len(yaws), len(window), len(window)), dtype=np.float32)
    for k, yaw in enumerate(yaws):
        c, s = math.cos(yaw), math.sin(yaw)
        index = np.floor((local @ np.array([[c, s], [-s, c]]))/step).astype(np.int64)+half
        ok = (index >= 0).all(axis=1) & (index < size).all(axis=1)
        grid = np.zeros((size, size), dtype=np.float32)
        grid[index[ok, 1], index[ok, 0]] = 1
        count = float(grid.sum())
        if count < LOCATE_MIN_CELLS:
            continue
        product = np.fft.irfft2(spectrum*np.conj(np.fft.rfft2(grid)), s=(size, size))
        blocks[k] = product[np.ix_(window, window)]/count

    def elsewhere(best, a, b):
        """For each heading, the shifts that are another place than (best, a, b): at
        another heading all of them, at this one those somewhere else."""
        turned = np.abs((np.degrees(yaws-yaws[best])+180.0) % 360.0-180.0)
        away = np.hypot((shifts-shifts[a])[:, None], (shifts-shifts[b])[None, :])*step > LOCATE_ELSEWHERE_M
        return turned > LOCATE_ELSEWHERE_DEG, away

    def best_elsewhere(best, a, b):
        other_heading, away = elsewhere(best, a, b)
        second = 0.0
        for k in range(len(yaws)):
            block = blocks[k] if other_heading[k] else blocks[k][away]
            second = max(second, float(block.max()))
        return second

    best, a, b = np.unravel_index(int(np.argmax(blocks)), blocks.shape)
    match = float(blocks[best, a, b])
    second = best_elsewhere(best, a, b)
    result = dict(move=None, match=match, second=second, yaw_deg=0.0, shift_m=0.0, seen=False)
    if match < LOCATE_MIN_MATCH:
        return result
    if match-second < LOCATE_MARGIN:
        # Places as good as each other: the one where each robot sees the other, if it is the only one.
        mine = (obstacles+0.5)*step
        mine_now = (regrid(standing_now(reference), cell)+0.5)*step
        theirs_now = (regrid(standing_now(other), cell)+0.5)*step
        if not len(mine_now) or not len(theirs_now):
            return result
        theirs_now = theirs_now @ guess[:2, :2].T+guess[:2, 3]

        def apart(first, other):
            """(degrees, metres) between two places (heading index, shift indices)."""
            turned = abs((math.degrees(yaws[first[0]]-yaws[other[0]])+180.0) % 360.0-180.0)
            return turned, math.hypot(shifts[first[1]]-shifts[other[1]], shifts[first[2]]-shifts[other[2]])*step

        left, seen = blocks.copy(), []
        for _ in range(LOCATE_TIES):
            k, i, j = np.unravel_index(int(np.argmax(left)), left.shape)
            if left[k, i, j] < max(LOCATE_MIN_MATCH, match-LOCATE_MARGIN):
                break
            place = about(float(yaws[k]), anchor, (shifts[j]*step, shifts[i]*step))
            if sees_each_other(place, centre, mine, mine_now, theirs, theirs_now, step):
                # The same robot seen from the place next door counts once (the best score first).
                if not any(turned <= LOCATE_ELSEWHERE_DEG and gap < LOCATE_SIGHT_SAME_M
                           for turned, gap in (apart((k, i, j), other) for other in seen)):
                    seen.append((k, i, j))
            turned = np.abs((np.degrees(yaws-yaws[k])+180.0) % 360.0-180.0)
            near = np.hypot((shifts-shifts[i])[:, None], (shifts-shifts[j])[None, :])*step <= LOCATE_SIGHT_APART_M
            for n in np.flatnonzero(turned <= LOCATE_ELSEWHERE_DEG):      # not looked at twice
                left[n][near] = 0
        else:
            return result                                 # more such places than were looked at
        if len(seen) != 1:
            return result
        best, a, b = seen[0]
        match, second = float(blocks[best, a, b]), best_elsewhere(best, a, b)
        result.update(match=match, second=second, seen=True)
    coarse = about(float(yaws[best]), anchor, (shifts[b]*step, shifts[a]*step))
    placed = theirs @ coarse[:2, :2].T+coarse[:2, 3]
    stands = coarse[:2, :2] @ np.asarray(centre[:2], dtype=np.float64)+coarse[:2, 3]
    move = coarse
    # A place told apart by sight has neighbours that fit as well: the polish stays on it.
    polish_m = LOCATE_SIGHT_POLISH_M if result['seen'] else 1.0
    fine = register(obstacles, known, placed, stands, step, max_shift_m=polish_m, max_yaw_deg=3.0)
    if fine is not None and fine['match'] >= match-0.05:
        move = about(fine['yaw'], fine['centre'], (fine['dx'], fine['dy'])) @ coarse
    there = move[:2, :2] @ np.asarray(centre[:2], dtype=np.float64)+move[:2, 3]
    result.update(move=move @ guess, yaw_deg=math.degrees(math.atan2(move[1, 0], move[0, 0])),
                  shift_m=float(np.hypot(there[0]-centre[0], there[1]-centre[1])))
    return result


# The check registers each scan on a raster of 80 m with this cell, whatever the cell of
# the map: its tolerances are counted in cells (one cell to land on an obstacle, 1 m of
# known ground) and were tuned at 0.25 m. On the map of 0.125 m of the Patrol it took 4
# times longer (0.2 s on a laptop, every 20 scans), and the map, the planner with it,
# waited all that time (3 Dec 2026).
CHECK_CELL_M = 0.25


def regrid(cells, cell, target=CHECK_CELL_M):
    """Integer cells (x, y) of size `cell` as cells of size `target`, each one once."""
    if abs(cell-target) < 1e-9:
        return cells
    centres = (cells+0.5)*cell
    coarse = np.floor(centres/target).astype(np.int32)
    return np.unique(coarse, axis=0)


def body_points(points, ground, sensor_z):
    """Returns of a scan at the height of obstacles: not ground, not canopy."""
    keep = ~np.asarray(ground, dtype=bool) & (points[:, 2] > sensor_z-1.3) & (points[:, 2] < sensor_z+0.6)
    return points[keep, :2]


class Monitor:
    """One robot's scans against its own map. `review` is called before each insertion."""

    def __init__(self, config=None):
        config = config or {}
        self.every = int(config.get('check_every_scans', 20))
        self.warmup = int(config.get('check_warmup_scans', 15))
        self.patience = int(config.get('check_patience_scans', 20))
        self.confirm = int(config.get('check_confirm_scans', 3))
        self.reset()

    def reset(self):
        self.reference = None      # (obstacle cells, known cells) of a map the robot agreed with
        self.count = self.since = self.held = 0
        self.last = None           # (stamp, x, y) of the last accepted scan
        self.pending = None        # (offset found, scans in a row that found it), awaiting confirmation

    def snapshot(self, cache):
        obstacles, known = cells_of(cache.columns())
        cell = cache.elevation_cell
        self.reference = regrid(obstacles, cell), regrid(known, cell)
        self.since = 0

    def review(self, cache, points, ground, pose, stamp):
        """→ (verdict, move, text). verdict: 'accept', 'correct' (apply the 4×4 `move`
        to this scan and to the robot's frame), 'hold' (do not insert) or 'reset'."""
        self.count += 1
        jump = False
        if self.last is not None:
            elapsed = max(0.0, stamp-self.last[0])
            jump = math.hypot(pose[0]-self.last[1], pose[1]-self.last[2]) > 1.5+3.0*elapsed
        if self.reference is None:
            if self.count >= self.warmup:
                self.snapshot(cache)
            self.last = (stamp, pose[0], pose[1])
            return 'accept', None, ''
        known_ground, off_ground, _, _ = cache.check(points, ground)
        vertical = known_ground >= 300 and off_ground > 0.3*known_ground
        due = self.since >= self.every
        self.since += 1
        if not (jump or vertical or due or self.held or self.pending):
            self.last = (stamp, pose[0], pose[1])
            return 'accept', None, ''

        query = body_points(points, ground, pose[2]+0.5)
        found = register(*self.reference, query, pose[:2], CHECK_CELL_M)
        judged = found is not None and found['count'] >= 120 and found['known'] >= 0.4
        locked = judged and found['match'] >= 0.6
        small = locked and math.hypot(found['dx'], found['dy']) < 0.2 and abs(found['yaw']) < math.radians(1.0)
        move = text = None
        if locked and small:
            if vertical:
                # In place but at the wrong height: the vertical origin has moved.
                lift = self.lift(cache, points, ground)
                if lift is not None:
                    move, text = motion(z=lift), f'hauteur recalée de {lift:+.2f} m'
            if move is None:
                self.pending = None
                return self.accept(cache, pose, stamp, None, due, '')
        elif locked and found['match']-found['identity'] >= 0.15:
            move = about(found['yaw'], found['centre'], (found['dx'], found['dy']))
            lift = self.lift(cache, points @ move[:3, :3].T+move[:3, 3], ground) if vertical else None
            if lift is not None:
                move = motion(z=lift) @ move
            shift, turn, _ = describe(about(found['yaw'], (0, 0), (found['dx'], found['dy'])))
            text = f'repère recalé de {shift:.2f} m, {turn:+.1f}°'
        if move is not None:
            # One scan proves nothing: a jolt tilts the ground of a single sweep, and
            # among trees that all look alike a scan can lock a few metres away. A
            # real change of frame gives the same answer scan after scan; until it
            # has, nothing is inserted.
            same = self.pending is not None and np.abs(self.pending[0]-move)[:3, 3].max() < 0.3 \
                and abs(self.pending[0][1, 0]-move[1, 0]) < 0.02
            self.pending = (move, self.pending[1]+1 if same else 1)
            if self.pending[1] < self.confirm:
                self.held += 1
                return 'hold', None, 'écart avec la carte — confirmation en cours'
            self.pending = None
            return self.accept(cache, (move @ [pose[0], pose[1], pose[2], 1])[:3], stamp, move, False, text)
        self.pending = None
        if vertical or (jump and judged) or (self.held and judged):
            # The map knows this place and the scan does not fit it: keep it out.
            self.held += 1
            if self.held >= self.patience:
                self.reset()
                return 'reset', None, 'carte incohérente — reconstruite'
            return 'hold', None, 'scan incohérent avec la carte — vérification'
        # Nothing to compare with (new ground): take the scan as it is.
        return self.accept(cache, pose, stamp, None, due, '')

    def accept(self, cache, pose, stamp, move, refresh, text):
        self.held = 0
        self.last = (stamp, pose[0], pose[1])
        if move is not None:
            self.since = 0        # the next snapshot waits for scans in the corrected frame
        elif refresh:
            self.snapshot(cache)
        return ('accept' if move is None else 'correct'), move, text

    @staticmethod
    def lift(cache, points, ground):
        """Vertical shift bringing the scan's ground onto the map's, None if unclear."""
        floor = points[np.asarray(ground, dtype=bool)]
        if len(floor) > 4000:
            floor = floor[::len(floor)//4000+1]
        terrain = cache.ground_at(floor[:, :2], 0.2)
        gap = (terrain-floor[:, 2])[np.isfinite(terrain)]
        if len(gap) < 200:
            return None
        lift = float(np.median(gap))
        return lift if abs(lift) > 0.05 and np.percentile(np.abs(gap-lift), 75) < 0.15 else None


def compare(reference, other, centre, cell=0.25):
    """Map of `other` against the map of `reference` (elevation column tables).

    → dict(state, move, match, identity, shift_m, yaw_deg, lift_m, tilt_deg): state is
    'ok', 'offset' (move = 4×4 bringing `other` onto `reference`) or 'unknown' when the
    two maps share too little to tell. The floors are compared whatever the obstacles
    say: two maps with few obstacles in common can still be levelled."""
    obstacles, known = cells_of(reference)
    theirs, _ = cells_of(other)
    result = dict(state='unknown', move=None, match=0.0, identity=0.0, shift_m=0.0, yaw_deg=0.0, lift_m=0.0,
                  tilt_deg=0.0)

    def floors(placed):
        """`result` with the two floors brought together, `other` being where `placed` puts it."""
        floor = floor_gap(reference, other, cell, placed)
        flat = level(floor)
        if flat is None:
            return result
        move = flat if placed is None else flat @ placed
        result.update(state='offset', move=move, lift_m=float(flat[2, 3]), tilt_deg=floor['tilt_deg'])
        return result

    found = None
    if len(theirs) >= 120 and len(obstacles) >= 120:
        found = register(obstacles, known, (theirs+0.5)*cell, centre, cell)
    if found is None or found['count'] < 120 or found['known'] < 0.4 or found['match'] < 0.5:
        return floors(None)     # the obstacles say nothing: the floors may
    result.update(match=found['match'], identity=found['identity'])
    small = math.hypot(found['dx'], found['dy']) < 0.2 and abs(found['yaw']) < math.radians(1.0)
    if small:
        result['state'] = 'ok'
        return floors(None)
    if found['match']-found['identity'] < 0.12:
        return floors(None)     # an offset no better than staying put: not convincing
    move = about(found['yaw'], found['centre'], (found['dx'], found['dy']))
    shift, turn, _ = describe(about(found['yaw'], (0, 0), (found['dx'], found['dy'])))
    result.update(state='offset', move=move, shift_m=shift, yaw_deg=turn)
    return floors(move)
