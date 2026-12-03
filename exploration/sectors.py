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
"""
import math
import threading
import numpy as np
from scipy import ndimage

DEFAULTS = dict(
    cell_m=1.0,          # the importance is kept on squares of this size
    pull_m=40.0,         # a key area draws the robots from this far
    identified=0.8,      # share of an area that has to be seen for it to be identified
    hole_m2=200.0,       # unseen ground enclosed by seen ground, up to this size, is seen: the inside of a building
    reach_m=3.0,         # a zone reveals what lies this close to it (the explorer's gain_radius_m)
)
KINDS = ('known', 'unknown', 'key')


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

    def reset(self):
        """Nothing has been seen yet (the maps were wiped): what is known stays known."""
        with self.lock:
            self.seen = self.known.copy()
            self.share = {area.id: (1.0 if area.kind == 'known' else 0.0) for area in self.areas}
            self.done = {area.id: area.kind == 'known' for area in self.areas}
            self.level = 0.0          # height of the ground, for the page
            self.version = getattr(self, 'version', 0)+1
            self.refresh()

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

    def update(self, grid):
        """What the map of the explorer knows by now. Returns True when an area has just
        been identified."""
        known = grid.known | grid.obstacle
        ii, jj = np.nonzero(known)
        u = np.floor(((jj+grid.x0+0.5)*grid.cell-self.x0)/self.cell).astype(np.int64)
        v = np.floor(((ii+grid.y0+0.5)*grid.cell-self.y0)/self.cell).astype(np.int64)
        ok = (u >= 0) & (u < self.shape[1]) & (v >= 0) & (v < self.shape[0])
        counts = np.bincount(v[ok]*self.shape[1]+u[ok], minlength=self.shape[0]*self.shape[1]).reshape(self.shape)
        # A square is seen when a third of it is: the rings of a LiDAR leave gaps.
        seen = counts >= max(1.0, 0.3*(self.cell/grid.cell)**2)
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
            self.seen = seen
            terrain = grid.terrain[known] if known.any() else np.array([0.0])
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
            if changed or identified:
                self.version += 1
                self.refresh()
        return identified

    def refresh(self):
        """The importance of every square that has not been seen. Under the lock."""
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
        self.heat = np.where(hidden, heat, 0.0).astype(np.float32)
        self.lead = np.where(hidden, lead, -1).astype(np.int16)
        reach = max(1, int(round(self.config['reach_m']/self.cell)))
        span = np.arange(-reach, reach+1)
        self.footprint = (span[:, None]**2+span[None, :]**2) <= reach*reach
        self.near = ndimage.maximum_filter(self.heat, footprint=self.footprint, mode='constant')

    def rate(self, grid, zones):
        """Gives each frontier zone its `priority` (the importance of what it would
        reveal) and `toward` (the name of the key area that gives it, if one does)."""
        with self.lock:
            near, heat, lead = self.near, self.heat, self.lead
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
                        identified=round(share, 3), level=round(self.level, 2),
                        origin=[self.x0, self.y0], cell=self.cell, shape=list(self.shape))

    def raster(self):
        """(importance of every square as bytes, 255 for the highest priority, row after
        row from the south; version)."""
        with self.lock:
            return np.round(self.heat/self.most*255).astype(np.uint8).tobytes(), self.version
