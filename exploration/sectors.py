"""Sectors: what is already known, what is still to identify, and how much each part matters.

The ground of a mission is not all worth the same. One part is *known*: the team has
been there, its map exists, nothing there is to be explored. The rest is *unidentified*:
whoever may be there is not ours until a robot has looked. And in it a few places matter
more than the others because everything that moves has to go through them: a gate in a
wall, a crossroads, a yard. They are the *key* areas.

`"sectors"` in the `"exploration"` block of a scene file says so:

    "sectors": {
      "front": [[-8, -30], [-8, 30]],                       the line between the two, for the page
      "areas": [
        {"id": "base", "name": "Zone alliée", "kind": "known", "rect": [x0, y0, x1, y1]},
        {"id": "east", "name": "Zone non identifiée", "kind": "unknown", "rect": [...], "priority": 1},
        {"id": "gate", "name": "Porte nord", "kind": "key", "circle": [x, y, radius], "priority": 3,
         "why": "seul passage du mur au nord"}
      ]
    }

From it comes one number for every square metre of the ground, its *importance*:

- 0 in a known area, and wherever a robot has already looked: what is identified no
  longer matters;
- the `priority` of the unidentified area it lies in;
- near a key area that is not identified yet, the priority of that area, fading to
  nothing `pull_m` away from it: the ground on the way to a gate matters because it
  leads to the gate.

The explorer gives each frontier zone the importance of what it would reveal
(`rate`), and a zone is worth `priority_m` metres of travel for each point of it
(explore.py, `assign`): the robots go first where it matters most, and spread over the
rest afterwards. The page draws the same numbers (`raster`): what is shown is what the
robots decide on.

An area is *identified* once `identified` of its ground has been seen; it then stops
pulling the robots.

Ground that has been seen does not stay safe for ever (`warm_s`). A square the robots
look at is cold; from the moment none of them does, it warms up again:

    importance = priority of its area × (1 - exp(-seconds since the last look / warm_s))

so it is back at 63 % after `warm_s` and nearly whole after three times that. A robot
*looks at* a square when it stands within `look_m` of it and nothing of the map hides its
ground (`looked`: rays over the obstacles of the explorer's map). Only ground warms up: a
square of walls or of furniture has nothing to go back for, nor has the inside of a
building counted as seen. With `"patrol": true` the robots that have no zone left go back
to the ground that has warmed up most (explore.py, `rounds`): after a full exploration
they keep revisiting it by themselves. `"warm_s": 0`: seen once is seen for good.

Times are those of time.monotonic(): a clock that is set while the program runs does not
age the whole map (it did happen, 3 Dec 2026).

A scene that names no sectors still gets this map (`Sectors.around`): one area to
identify around the place the exploration started from. Nobody knows how far the real
ground goes there, so what was never seen only counts close to what was (`rim_m`), and
in the pockets that seen ground encloses.
"""
import math
import threading
import time
import numpy as np
from scipy import ndimage

DEFAULTS = dict(
    cell_m=1.0,          # the importance is kept on squares of this size
    pull_m=40.0,         # a key area draws the robots from this far
    identified=0.8,      # share of an area that has to be seen for it to be identified
    hole_m2=200.0,       # unseen ground enclosed by seen ground, up to this size, is seen: the inside of a building
    reach_m=3.0,         # a zone reveals what lies this close to it (the explorer's gain_radius_m)
    warm_s=120.0,        # seen ground is back at 63 % of its importance this long after the last look; 0: never
    look_m=10.0,         # a robot looks at the ground this far around it, where nothing of the map hides it
    rim_m=0.0,           # unseen ground counts only this close to seen ground; 0: all of it
)
KINDS = ('known', 'unknown', 'key')
SEEN_SHARE = 0.3         # a square is seen, or looked at, when this much of it is: the rings of a LiDAR leave gaps
RAYS = 360               # directions a robot looks in: one degree, 17 cm apart at 10 m
OWN_M = 0.8              # what the map holds this close to a robot hides nothing from it: its own body, a neighbour
NEAR_M = 2.0             # a square this close to a robot has been looked at, hidden or not
LEVEL_STEP = 4           # the height of the ground, for the page, comes from one cell in this many each way
PAINT_PERIOD_S = 2.0     # the page gets a new picture of the warming ground this often at most
AROUND_RIM_M = 3.0       # `rim_m` of the sectors of a scene that names none
AROUND_MAX_M = 150.0     # ...and the most they reach from the origin: the raster is redone at every plan


class Area:
    def __init__(self, config):
        self.id, self.kind = str(config['id']), config.get('kind', 'unknown')
        if self.kind not in KINDS:
            raise ValueError(f"secteur {self.id} : « kind » doit être l’un de {', '.join(KINDS)}")
        self.name = config.get('name', self.id)
        self.why = config.get('why')
        self.priority = 0.0 if self.kind == 'known' else float(config.get('priority', 1.0))
        if 'rect' in config:
            x0, y0, x1, y1 = (float(v) for v in config['rect'])
            self.rect, self.circle = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)), None
        elif 'circle' in config:
            self.rect, self.circle = None, tuple(float(v) for v in config['circle'])
        else:
            raise ValueError(f'secteur {self.id} : « rect » ou « circle » attendu')

    def bounds(self):
        if self.rect:
            return self.rect
        x, y, radius = self.circle
        return x-radius, y-radius, x+radius, y+radius

    def distance(self, x, y):
        """Metres from (x, y) to the area, 0 inside. x, y: arrays."""
        if self.rect:
            x0, y0, x1, y1 = self.rect
            return np.hypot(np.maximum(np.maximum(x0-x, x-x1), 0), np.maximum(np.maximum(y0-y, y-y1), 0))
        cx, cy, radius = self.circle
        return np.maximum(np.hypot(x-cx, y-cy)-radius, 0)

    def centre(self):
        x0, y0, x1, y1 = self.bounds()
        return (x0+x1)/2, (y0+y1)/2

    def public(self):
        shape = dict(rect=[round(v, 2) for v in self.rect]) if self.rect else dict(circle=[round(v, 2) for v in self.circle])
        return dict(id=self.id, name=self.name, kind=self.kind, priority=self.priority, why=self.why, **shape)


class Sectors:
    """The areas of a mission on one raster, and what has been seen of them so far."""

    def __init__(self, config):
        self.config = {**DEFAULTS, **{key: value for key, value in config.items() if key in DEFAULTS}}
        self.areas = [Area(entry) for entry in config.get('areas', [])]
        if not self.areas:
            raise ValueError('secteurs : aucune zone (« areas »)')
        if len({area.id for area in self.areas}) != len(self.areas):
            raise ValueError('secteurs : deux zones portent le même « id »')
        self.front = [[float(x), float(y)] for x, y in config.get('front', [])]
        self.implicit = bool(config.get('implicit'))      # made by `around`: no area of the scene's own
        cell = self.cell = float(self.config['cell_m'])
        boxes = np.array([area.bounds() for area in self.areas])
        self.x0, self.y0 = math.floor(boxes[:, 0].min()/cell)*cell, math.floor(boxes[:, 1].min()/cell)*cell
        self.shape = (int(math.ceil((boxes[:, 3].max()-self.y0)/cell)), int(math.ceil((boxes[:, 2].max()-self.x0)/cell)))
        xs = self.x0+(np.arange(self.shape[1])+0.5)*cell
        ys = self.y0+(np.arange(self.shape[0])+0.5)*cell
        x, y = np.meshgrid(xs, ys)
        self.inside = [area.distance(x, y) <= 0 for area in self.areas]
        self.known = np.zeros(self.shape, dtype=bool)
        for area, inside in zip(self.areas, self.inside):
            if area.kind == 'known':
                self.known |= inside
        # What each area is worth at every square, whatever has been seen: its priority
        # inside, and for a key area the same fading with the distance around it.
        self.levels = []
        asked = np.zeros(self.shape, dtype=bool)          # in an area that is to be identified
        for area, inside in zip(self.areas, self.inside):
            level = np.where(inside, area.priority, 0.0).astype(np.float32)
            if area.kind == 'key':
                fade = np.clip(1-area.distance(x, y)/self.config['pull_m'], 0, 1)
                level = np.maximum(level, area.priority*fade).astype(np.float32)
            if area.kind != 'known':
                asked |= inside
            self.levels.append(level)
        self.asked = asked & ~self.known
        self.most = max([area.priority for area in self.areas]+[1.0])
        self.lock = threading.Lock()
        self.reset()

    @classmethod
    def around(cls, origin, radius_m, config=None):
        """The sectors of a scene that names none: one area to identify, `radius_m`
        around where the exploration started. config: the scene's settings (DEFAULTS)."""
        reach = min(float(radius_m), AROUND_MAX_M)
        x, y = float(origin[0]), float(origin[1])
        area = dict(id='all', name='Zone à explorer', kind='unknown', rect=[x-reach, y-reach, x+reach, y+reach])
        return cls({'rim_m': AROUND_RIM_M, **(config or {}), 'areas': [area], 'implicit': True})

    def reset(self):
        """Nothing has been seen yet (the maps were wiped): what is known stays known."""
        with self.lock:
            self.seen = self.known.copy()
            self.ground = np.zeros(self.shape, dtype=bool)        # seen squares that are ground: they warm up
            self.was_ground = np.zeros(self.shape, dtype=bool)    # ...and those that have been at some time
            self.seen_at = np.zeros(self.shape)                   # when a robot last looked at each (time.monotonic())
            self.share = {area.id: (1.0 if area.kind == 'known' else 0.0) for area in self.areas}
            self.done = {area.id: area.kind == 'known' for area in self.areas}
            self.level = 0.0          # height of the ground, for the page
            self.version = getattr(self, 'version', 0)+1
            self.refresh(time.monotonic())
            self.painted, self.painted_at = self.paint(), -math.inf

    # --- For the map of the explorer ---------------------------------------
    def mask(self, grid):
        """The cells of a map of the explorer that lie in a known area."""
        xs = (np.arange(grid.shape[1])+grid.x0+0.5)*grid.cell
        ys = (np.arange(grid.shape[0])+grid.y0+0.5)*grid.cell
        result = np.zeros(grid.shape, dtype=bool)
        for area in self.areas:
            if area.kind == 'known':
                result |= area.distance(xs[None, :], ys[:, None]) <= 0
        return result

    def shapes(self):
        """The known areas, for whoever can tell what is there (a source's `survey`)."""
        return [area.public() for area in self.areas if area.kind == 'known']

    def squares(self, grid, cells):
        """How many of the `cells` (a mask over a map of the explorer) lie in each square.
        The square of a cell depends on its row for one index and on its column for the
        other, so the cells are summed by runs of rows, then of columns: a map of the
        Patrol is 230 000 cells, at every plan."""
        result = np.zeros(self.shape, dtype=np.int64)
        u = np.floor(((np.arange(grid.shape[1])+grid.x0+0.5)*grid.cell-self.x0)/self.cell).astype(np.int64)
        v = np.floor(((np.arange(grid.shape[0])+grid.y0+0.5)*grid.cell-self.y0)/self.cell).astype(np.int64)
        columns = np.nonzero((u >= 0) & (u < self.shape[1]))[0]
        rows = np.nonzero((v >= 0) & (v < self.shape[0]))[0]
        if len(rows) == 0 or len(columns) == 0:
            return result
        part = cells[rows[0]:rows[-1]+1, columns[0]:columns[-1]+1]
        u, v = u[columns], v[rows]
        first_u = np.nonzero(np.diff(u, prepend=u[0]-1))[0]          # where a new square starts
        first_v = np.nonzero(np.diff(v, prepend=v[0]-1))[0]
        by_row = np.add.reduceat(part, first_v, axis=0, dtype=np.int32)
        result[np.ix_(v[first_v], u[first_u])] = np.add.reduceat(by_row, first_u, axis=1)
        return result

    def looked(self, grid, poses):
        """The squares the robots look at from where they stand: those within `look_m` of
        one of them whose ground is not hidden by an obstacle of the map. One ray per
        direction, a sample per cell of the map; a square is looked at when a third of
        the samples that fall on its ground are in sight."""
        result = np.zeros(self.shape, dtype=bool)
        step, size = grid.cell, self.shape[0]*self.shape[1]
        reach = (np.arange(int(self.config['look_m']/step))+0.5)*step
        angles = np.arange(RAYS)*(2*math.pi/RAYS)
        ground = grid.known & ~grid.obstacle
        for pose in poses:
            if not pose:
                continue
            x, y = pose[0]+np.cos(angles)[:, None]*reach, pose[1]+np.sin(angles)[:, None]*reach
            i = np.floor(y/step).astype(np.int64)-grid.y0
            j = np.floor(x/step).astype(np.int64)-grid.x0
            inside = (i >= 0) & (i < grid.shape[0]) & (j >= 0) & (j < grid.shape[1])
            hit = np.zeros(x.shape, dtype=bool)
            floor = np.zeros(x.shape, dtype=bool)
            hit[inside] = grid.obstacle[i[inside], j[inside]]
            floor[inside] = ground[i[inside], j[inside]]
            hit[:, reach < OWN_M] = False
            in_sight = floor & (np.cumsum(hit, axis=1) == 0)       # nothing in the way up to there
            u = np.floor((x-self.x0)/self.cell).astype(np.int64)
            v = np.floor((y-self.y0)/self.cell).astype(np.int64)
            floor &= (u >= 0) & (u < self.shape[1]) & (v >= 0) & (v < self.shape[0])
            square = v*self.shape[1]+u
            total = np.bincount(square[floor], minlength=size)
            lit = np.bincount(square[in_sight & floor], minlength=size)
            result |= ((lit > 0) & (lit >= SEEN_SHARE*total)).reshape(self.shape)
            # Where the robot stands it has looked, whatever the map holds there: a goal
            # reached at the corner of a square mostly behind a shelf is a look at it.
            du = (np.arange(self.shape[1])+0.5)*self.cell+self.x0-pose[0]
            dv = (np.arange(self.shape[0])+0.5)*self.cell+self.y0-pose[1]
            result |= np.hypot(du[None, :], dv[:, None]) <= NEAR_M
        return result

    def update(self, grid, now=None, poses=()):
        """What the map of the explorer knows by now, and what the robots at `poses`
        ((x, y, ...) each, or None) are looking at, at `now` (time.monotonic()). Returns
        True when an area has just been identified."""
        poses = [pose for pose in poses if pose]
        now = time.monotonic() if now is None else float(now)
        known = grid.known | grid.obstacle
        # A square is seen when a third of it is: the rings of a LiDAR leave gaps.
        least = max(1.0, SEEN_SHARE*(self.cell/grid.cell)**2)
        seen = self.squares(grid, known) >= least
        ground = self.squares(grid, grid.known & ~grid.obstacle) >= least
        looked = self.looked(grid, poses) if self.config['warm_s'] > 0 else None
        with self.lock:
            seen |= self.seen
            holes = ndimage.binary_fill_holes(seen) & ~seen
            labels, count = ndimage.label(holes)
            if count:
                sizes = np.bincount(labels.ravel(), minlength=count+1)*self.cell*self.cell
                small = sizes <= self.config['hole_m2']
                small[0] = False
                seen |= small[labels]
            changed = bool((seen != self.seen).any())
            self.seen, self.ground = seen, ground & seen
            # Ground the map has just learnt has just been seen. Only the first time: a
            # square next to a wall is ground or not from one map to the next.
            self.seen_at[self.ground & ~self.was_ground] = now
            self.was_ground |= self.ground
            if looked is not None:
                self.seen_at[looked & seen] = now
            terrain = grid.terrain[::LEVEL_STEP, ::LEVEL_STEP][known[::LEVEL_STEP, ::LEVEL_STEP]]
            terrain = terrain[np.isfinite(terrain)]
            if len(terrain):
                self.level = float(np.median(terrain))
            identified = False
            for area, inside in zip(self.areas, self.inside):
                total = int(inside.sum())
                share = float((seen & inside).sum())/total if total else 1.0
                self.share[area.id] = share
                if not self.done[area.id] and share >= self.config['identified']:
                    self.done[area.id] = identified = True
            self.refresh(now)
            picture = self.paint()
            # The warming ground changes all the time: the page is told every now and then.
            due = now-self.painted_at >= PAINT_PERIOD_S and not np.array_equal(picture, self.painted)
            if changed or identified or due:
                self.version += 1
                self.painted, self.painted_at = picture, now
        return identified

    def warmth(self, now):
        """0..1 for every square: 1 where nobody has looked yet, 0 where a robot is
        looking, in between how far the ground has warmed up since the last look. What
        was seen and is not ground (walls, the inside of a building) stays at 0."""
        if self.config['warm_s'] <= 0:
            return (~self.seen).astype(np.float32)
        age = np.maximum(now-self.seen_at, 0.0)
        warm = np.where(self.ground, 1.0-np.exp(-age/self.config['warm_s']), 0.0)
        return np.where(self.seen, warm, 1.0).astype(np.float32)

    def refresh(self, now):
        """The importance of every square at `now`: whole where nobody has looked, coming
        back with time where a robot did. Under the lock."""
        heat = np.zeros(self.shape, dtype=np.float32)
        lead = np.full(self.shape, -1, dtype=np.int16)
        for index, (area, level) in enumerate(zip(self.areas, self.levels)):
            if area.kind == 'known':
                continue
            if area.kind == 'key' and self.done[area.id]:
                level = np.where(self.inside[index], level, 0.0)      # identified: it no longer draws anyone
            better = level > heat
            heat[better], lead[better] = level[better], index
        hidden = self.asked & ~self.seen
        still = self.still = np.where(hidden, heat, 0.0).astype(np.float32)   # what is still to identify
        self.lead = np.where(hidden, lead, -1).astype(np.int16)
        reach = max(1, int(round(self.config['reach_m']/self.cell)))
        span = np.arange(-reach, reach+1)
        self.footprint = (span[:, None]**2+span[None, :]**2) <= reach*reach
        self.near = ndimage.maximum_filter(still, footprint=self.footprint, mode='constant')
        # What was seen and has warmed up since: where to go back. A robot that goes
        # there looks at everything around it, so a square also counts for its
        # surroundings (`pull`: the same, averaged over what a look covers).
        again = self.asked & self.seen & self.ground
        self.again = np.where(again, heat*self.warmth(now), 0.0).astype(np.float32)
        width = 2*max(1, int(round(self.config['look_m']/2/self.cell)))+1
        self.pull = ndimage.uniform_filter(self.again, size=width, mode='constant')
        self.heat = still+self.again
        # What the page paints: the ground to identify, and the ground that warms up.
        if self.config['rim_m'] > 0:
            rim = max(1, int(round(self.config['rim_m']/self.cell)))
            close = ndimage.binary_dilation(self.seen, iterations=rim) | ndimage.binary_fill_holes(self.seen)
            hidden = hidden & close
        self.shown = hidden | again

    def revisit(self):
        """For the rounds of the explorer: (importance that has come back to each square
        of seen ground, the same averaged over what a look covers around it)."""
        with self.lock:
            return self.again, self.pull

    def paint(self):
        """One byte a square: 0 nothing to show, 1 ground a robot is looking at, up to 255
        for the highest priority not looked at. Under the lock."""
        level = 1+np.round(self.heat/self.most*254)
        return np.where(self.shown, level, 0).astype(np.uint8)

    def rate(self, grid, zones):
        """Gives each frontier zone its `priority` (the importance of what it would
        reveal) and `toward` (the name of the key area that gives it, if one does)."""
        with self.lock:
            near, heat, lead = self.near, self.still, self.lead
        reach = int(self.footprint.shape[0]//2)
        for zone in zones:
            x, y = grid.world(*zone['centre'])
            u, v = int(math.floor((x-self.x0)/self.cell)), int(math.floor((y-self.y0)/self.cell))
            zone['priority'], zone['toward'] = 0.0, None
            if not (0 <= u < self.shape[1] and 0 <= v < self.shape[0]):
                continue
            zone['priority'] = float(near[v, u])
            if zone['priority'] <= 0:
                continue
            # Which area that importance comes from: the square that carries it, close by.
            v0, u0 = max(0, v-reach), max(0, u-reach)
            window = heat[v0:v+reach+1, u0:u+reach+1]
            dv, du = np.unravel_index(int(np.argmax(window)), window.shape)
            area = self.areas[int(lead[v0+dv, u0+du])]
            if area.kind == 'key':
                zone['toward'] = area.name

    # --- For the page ------------------------------------------------------
    def public(self):
        with self.lock:
            areas = [dict(area.public(), identified=round(self.share[area.id], 3), done=self.done[area.id])
                     for area in self.areas]
            asked = int(self.asked.sum())
            share = float((self.seen & self.asked).sum())/asked if asked else 1.0
            return dict(version=self.version, areas=areas, front=self.front, most=self.most,
                        implicit=self.implicit, warm_s=self.config['warm_s'], look_m=self.config['look_m'],
                        identified=round(share, 3), level=round(self.level, 2),
                        origin=[self.x0, self.y0], cell=self.cell, shape=list(self.shape))

    def raster(self):
        """(one byte a square, row after row from the south: 0 nothing to show, 1 ground a
        robot is looking at, up to 255 for the highest priority not looked at; version).
        The picture is the one of that version: the ground warms up between two of them."""
        with self.lock:
            return self.painted.tobytes(), self.version
