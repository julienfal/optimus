"""Synthetic robot, to try the viewer without a LiDAR: `"source": "demo"` in robots.json.

A 32-beam sensor in a synthetic world (synthetic_lidar.py). Nothing is published:
scans go straight to the robot's worker. Four worlds, chosen by `"scene"` on the
robots: "campus" (default), a 90 × 60 m district with six buildings, streets, a
roundabout, a ring road, four pedestrians and two cars; "camp", a tent in an
open forest of trees, rocks and fallen trunks, with two people of the camp and
three strangers walking around it; "front", a base the team knows on the west and,
east of it, ground nobody has identified: open land, a wall with two gates, a few
streets and a walled depot; "yard", the small closed yard of the first demo, kept
for the tests.

A demo world knows its own ground: `survey` gives the map of an area as if the team
had already been there (the known areas of exploration/sectors.py).

The demo robots of a scene share one `World`: the pedestrians and the cars go
round closed circuits without ever jumping, stop when a robot stands in their
way and set off again; each robot's LiDAR sees them, and the other robots.
The people of the camp carry a beacon (`World.badges`): that is how the watch
(surveillance/watch.py) tells them from strangers.

With `"drive": true` the robot obeys velocity commands (unicycle model, stopped
by walls and trunks), so that the exploration can be tried end to end:
`"start": [x, y, heading in degrees]` places it. Otherwise it follows a fixed
back-and-forth path.

With `"steering": "ackermann"` as well, the robot moves like the Patrol (`car_motion`):
it cannot turn on the spot, and the exploration has to drive it like a car.
"""
import math
import threading
import time
import numpy as np
from exploration.car_planner import arc_end
from sources.base import Scan
from sources import synthetic_lidar as L

PERIOD = 40.0     # of the fixed back-and-forth path of a robot that is not driven
BODY = 0.45       # collision radius of the simulated robot
ROBOT = ((0.45, 0.32), 0.5)   # half length, half width and height of a robot body, as others see it


def yard():
    """64 × 22 m closed yard: two inner walls, two pedestrians, one car."""
    terrain = lambda x, y: 0.7*np.sin(np.asarray(x)/9.0)*np.cos(np.asarray(y)/11.0) + 0.035*np.asarray(x)
    yard = L.Scene(terrain, seed=4, grass=0.12, grass_share=0.25)
    yard.box(0, 11, 64, 0.5, 4).box(0, -11, 64, 0.5, 3.5)       # long walls
    yard.box(-32, 0, 0.5, 22, 3).box(32, 0, 0.5, 22, 3)         # ends: the yard is closed
    yard.box(-12, 4.5, 0.4, 9, 2.5).box(14, -5, 0.4, 8, 2.5)    # inner walls to go around
    for x in (-24, -10, 6, 20):
        yard.box(x, 13.5, 6, 4, 6)
    for x in (-18, -4, 12, 26):
        yard.tree(x, 8)
    for x in (-15, 0, 15):
        yard.pole(x, -8.5)
    for x in (-22, 4, 22):
        yard.box(x, -6.8, 4.2, 1.8, 1.5)             # parked cars
    # Circuits that stay clear of every wall, trunk and parked car.
    yard.patrol([(-28, -3), (-16, -3), (-16, 2.5), (-28, 2.5)], 1.3, 0.5, 0.5, 1.75)   # pedestrian, west
    yard.patrol([(28, 5.5), (18, 5.5), (18, 0.5), (28, 0.5)], 1.1, 0.5, 0.5, 1.7)      # pedestrian, east
    yard.patrol([(-9, -4), (10, -4), (10, 5), (-9, 5)], 3.0, 4.2, 1.8, 1.5)            # car, round the middle
    yard.patrols[1].s, yard.patrols[2].s = 9.0, 20.0
    return yard


def campus():
    """90 × 60 m district: an avenue with a roundabout between two rows of three
    buildings, four cross streets, a ring road along the outer wall."""
    terrain = lambda x, y: 0.9*np.sin(np.asarray(x)/14.0)*np.cos(np.asarray(y)/12.0) + 0.02*np.asarray(x)
    town = L.Scene(terrain, seed=5, grass=0.12, grass_share=0.2, slope=0.12, cull=True)
    town.box(0, 30, 90.5, 0.5, 3.5).box(0, -30, 90.5, 0.5, 3.5)      # outer wall
    town.box(-45, 0, 0.5, 60, 3.5).box(45, 0, 0.5, 60, 3.5)
    # Buildings: north row, then south row. Streets of 10 m between them.
    town.box(-27, 15, 18, 12, 6).box(1, 15, 18, 10, 7).box(28, 15, 16, 14, 5)
    town.box(-31, -15, 14, 12, 5).box(-4, -15, 20, 10, 7).box(25, -15, 18, 14, 6)
    town.cylinders.append((0.0, 0.0, 2.0, 1.1))                       # roundabout
    for x, y in ((-28, 6.3), (14, 6.3), (30, 6.3), (-30, -6.3), (-10, -6.3), (20, -6.3)):
        town.box(x, y, 4.2, 1.8, 1.5)                                 # parked cars along the avenue
    for x, y in ((-38, 5.5), (-20, 5.5), (22, 5.5), (37.5, 5.5), (-38, -5.5), (-20, -5.5), (8, -5.5), (37.5, -5.5),
                 (-38, 23.5), (38, 24), (-38.5, -23.5), (37, -23.5), (-13, 28.3), (15, 28.3), (-19, -28.3), (11, -28.3)):
        town.tree(x, y)
    for x in (-34, -12, 12, 34):
        town.pole(x, 7.6).pole(x, -7.6)
    # Everything that moves keeps to its own circuit, clear of walls, trunks and parked cars.
    town.patrol([(-34, -3.6), (34, -3.6), (34, 3.6), (-34, 3.6)], 3.2, 4.2, 1.8, 1.5)    # car on the avenue
    town.patrol([(-41.5, -26), (40.8, -26), (40.8, 26), (-41.5, 26)], 4.0, 4.2, 1.8, 1.5)  # car on the ring road
    town.patrol([(-16, 10.5), (-10, 10.5), (-10, 20.5), (-16, 20.5)], 1.3, 0.5, 0.5, 1.75)  # pedestrians in
    town.patrol([(18, 20.5), (12, 20.5), (12, 9.5), (18, 9.5)], 1.1, 0.5, 0.5, 1.7)         # the cross streets
    town.patrol([(-22, -20.5), (-16, -20.5), (-16, -10), (-22, -10)], 1.2, 0.5, 0.5, 1.8)
    town.patrol([(14, -9.5), (8, -9.5), (8, -21), (14, -21)], 1.4, 0.5, 0.5, 1.65)
    for patrol, offset in zip(town.patrols, (30.0, 90.0, 5.0, 14.0, 22.0, 9.0)):
        patrol.s = offset
    return town


def camp():
    """Open forest around a tent, with no wall anywhere: trees, rocks and fallen
    trunks out to 95 m, a clearing in the middle. Two people of the camp and
    three strangers walk their own rounds between the trees."""
    terrain = lambda x, y: 0.8*np.sin(x/17.0)*np.cos(y/13.0)+0.5*np.sin((x+y)/29.0)+0.25*np.sin(x/5.3+1.0)*np.sin(y/6.1)
    forest = L.Scene(terrain, seed=6, grass=0.15, grass_share=0.3, slope=0.17, cull=True)
    # The tent: a ridge of 4 × 3 m, 2.1 m high, as four slabs one inside the other.
    for width, height in ((3.0, 0.55), (2.25, 1.1), (1.5, 1.6), (0.75, 2.1)):
        forest.box(0, 0, 4.0, width, height)
    forest.box(3.4, -2.6, 1.2, 0.8, 0.8).box(-3.2, 2.8, 0.8, 0.8, 0.6)       # crates beside it

    # Who walks here. The people of the camp stay close; the strangers roam farther out.
    person = (0.5, 0.5)
    ring = lambda radii, turn=0.0: [(r*math.cos(turn+2*math.pi*k/len(radii)), r*math.sin(turn+2*math.pi*k/len(radii)))
                                    for k, r in enumerate(radii)]
    forest.patrol(ring((11, 12.5, 10.5, 12, 11.5, 13, 10.5, 12)), 1.2, *person, 1.75, role='ami', name='Sentinelle')
    forest.patrol([(7, 6), (17, 9), (25, 19), (15, 27), (5, 17)], 1.3, *person, 1.8, role='ami', name='Éclaireur')
    forest.patrol(ring((34, 40, 31, 38, 42, 33, 37, 41), 0.3), 1.5, *person, 1.8, role='ennemi')
    forest.patrol([(-13, -11), (-30, -9), (-38, -25), (-23, -36), (-10, -25)], 1.1, *person, 1.7, role='ennemi')
    forest.patrol([(16, -8), (33, -6), (42, -21), (27, -31), (15, -20)], 1.3, *person, 1.75, role='ennemi')
    for patrol, offset in zip(forest.patrols, (0.0, 30.0, 60.0, 15.0, 45.0)):
        patrol.s = offset

    # Everything else is scattered at random, but never on a path, never in the
    # clearing, and always far enough apart for a robot to pass between.
    rng = np.random.default_rng(11)
    placed = []                                   # (x, y, radius) of what stands there already

    def room(x, y, radius, gap, clearing):
        return (math.hypot(x, y) > clearing+radius
                and all(math.hypot(x-px, y-py) > radius+pr+gap for px, py, pr in placed)
                and all(L.path_distance(patrol.path, x, y) > radius+1.6 for patrol in forest.patrols))

    def scatter(count, radius_of, gap, clearing, reach=95.0):
        while count:
            distance, angle = reach*math.sqrt(rng.random()), 2*math.pi*rng.random()
            x, y, radius = distance*math.cos(angle), distance*math.sin(angle), radius_of()
            if room(x, y, radius, gap, clearing):
                placed.append((x, y, radius))
                count -= 1
                yield round(x, 2), round(y, 2), radius

    for x, y, radius in scatter(70, lambda: rng.uniform(0.4, 1.3), 2.2, 7.0):          # rocks
        forest.cylinders.append((x, y, round(radius, 2), round(float(rng.uniform(0.5, 1.2))*radius+0.3, 2)))
    for x, y, radius in scatter(14, lambda: 2.6, 2.0, 10.0, 70.0):                     # fallen trunks
        long, across = (5.0, 0.5) if rng.random() < 0.5 else (0.5, 5.0)
        forest.box(x, y, long, across, 0.55)
    for x, y, radius in scatter(520, lambda: rng.uniform(0.15, 0.35), 3.6, 9.0):       # trees
        forest.tree(x, y, trunk=round(radius, 2), height=round(float(rng.uniform(3.5, 6.5)), 1),
                    crown=round(float(rng.uniform(1.5, 2.6)), 1), density=0.45)
    return forest


def front():
    """112 × 60 m, closed by a wall. West of x = -8 the base of the team: two buildings,
    a store, parked vehicles, a sentry. East of it nobody has been: 26 m of open
    ground with rocks, wrecks and low walls, then a wall from north to south that
    only two gates of 6 m let through (y = 16 and y = -17), and behind it two streets
    that cross at (40, 0), three blocks, and a walled depot whose yard opens to the
    south (49 to 54, 8). Two strangers on foot and a vehicle move behind the wall."""
    terrain = lambda x, y: 0.5*np.sin(np.asarray(x)/16.0)*np.cos(np.asarray(y)/13.0)+0.3*np.sin((np.asarray(x)+np.asarray(y))/23.0)
    land = L.Scene(terrain, seed=7, grass=0.12, grass_share=0.2, slope=0.1, cull=True)
    land.box(6, 30, 112.5, 0.5, 3.5).box(6, -30, 112.5, 0.5, 3.5)        # outer wall
    land.box(-50, 0, 0.5, 60, 3.5).box(62, 0, 0.5, 60, 3.5)
    # The base.
    land.box(-36, 16, 14, 10, 5).box(-34, -16, 16, 10, 6).box(-16, 22, 8, 6, 4)
    land.box(-22, 10, 4.2, 1.8, 1.5).box(-24, -8.5, 4.2, 1.8, 1.5).box(-40, -3, 1.8, 4.2, 1.5)
    for x, y in ((-44, 1), (-12, -22), (-42, 26.5), (-45, -26), (-11, 12)):
        land.tree(x, y)
    land.pole(-20, 14).pole(-20, -13)
    # Open ground between the base and the wall.
    for x, y, radius, height in ((-2, 12, 1.0, 1.1), (4, -9, 0.8, 0.9), (9, 3, 1.2, 1.3), (1, -20, 0.9, 1.0),
                                 (12, 23, 1.0, 1.2), (13, -7, 0.7, 0.8), (-3, -3, 0.6, 0.7)):
        land.cylinders.append((x, y, radius, height))                   # rocks
    land.box(5, 17, 4.2, 1.9, 1.5).box(10, -15, 1.9, 4.2, 1.5)           # wrecks
    land.box(2, 4, 0.5, 7, 1.4).box(8, -23, 7, 0.5, 1.4).box(-1, 25, 6, 0.5, 1.4)   # low walls
    for x, y in ((6, 9), (-4, -12), (14, 11), (3, -27), (15, -25), (-5, 20)):
        land.tree(x, y)
    # The wall and its two gates.
    land.box(19, -25, 1.0, 10, 3).box(19, -0.5, 1.0, 27, 3).box(19, 24.5, 1.0, 11, 3)
    # Behind it: three blocks along two streets, and the depot.
    land.box(31.5, 11, 9, 12, 6).box(31.5, -12, 9, 14, 5).box(50, -13, 12, 14, 7)
    land.box(51, 24, 14, 0.5, 2.5).box(44, 16, 0.5, 16, 2.5).box(58, 16, 0.5, 16, 2.5)     # depot: north, west, east
    land.box(46.5, 8, 5, 0.5, 2.5).box(56, 8, 4, 0.5, 2.5)                                 # south, with its gate
    land.box(52.5, 20, 7, 5, 4).box(46, 21.5, 1.5, 1.5, 1.2)                               # shed and crates in the yard
    for x, y in ((24, 27), (24, -27), (59.5, 2), (40, 26), (40, -26), (59.5, -25)):
        land.tree(x, y)
    land.pole(36.3, 4.6).pole(43.7, 5).pole(26, 2.5)
    # Who moves: a sentry of the base, and behind the wall two people on foot and a vehicle.
    land.patrol([(-45.5, 8), (-27, 8), (-27, 24), (-45.5, 24)], 1.2, 0.5, 0.5, 1.75, role='ami', name='Sentinelle')
    land.patrol([(42.3, -4.7), (57.8, -4.7), (57.8, -21.7), (42.3, -21.7)], 1.2, 0.5, 0.5, 1.8, role='ennemi')
    land.patrol([(46, 10.5), (56.5, 10.5), (56.5, 15), (46, 15)], 1.0, 0.5, 0.5, 1.75, role='ennemi')
    land.patrol([(23.3, -1.6), (39.6, -1.6), (39.6, -23), (23.3, -23)], 3.0, 4.2, 1.8, 1.5, role='ennemi')
    for patrol, offset in zip(land.patrols, (0.0, 12.0, 6.0, 30.0)):
        patrol.s = offset
    return land


SCENES = dict(campus=campus, camp=camp, yard=yard, front=front)


def scene(name='campus'):
    return SCENES[name]()


class World:
    """The one place all the demo robots of a scene live in: who is where, right now."""

    def __init__(self, name='campus'):
        self.name = name
        self.scene = scene(name)
        self.robots = {}          # robot id -> (x, y, heading)
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self.run, daemon=True).start()

    def place(self, robot, x, y, heading):
        with self.lock:
            self.robots[robot] = (x, y, heading)

    def bodies(self, viewer):
        """What a robot's LiDAR can hit besides the fixed scene."""
        with self.lock:
            seen = [(*patrol.pose(), patrol.half, patrol.height, L.MOVING) for patrol in self.scene.patrols]
            seen += [(x, y, heading, *ROBOT, L.STATIC) for robot, (x, y, heading) in self.robots.items()
                     if robot != viewer]
        return seen

    def people(self):
        """Who really walks here: [(name, role, x, y)]. The truth, for the tests."""
        with self.lock:
            return [(patrol.name, patrol.role, *patrol.pose()[:2]) for patrol in self.scene.patrols if patrol.role]

    def badges(self):
        """Beacons carried by the people of the camp: [(name, x, y)]."""
        return [(name, x, y) for name, role, x, y in self.people() if role == 'ami']

    def survey(self, areas, cell):
        """The map of these areas as the team that has been there holds it: one row per
        cell of `cell` metres, as a robot's elevation columns (x index, y index, ground,
        weight, evidence that something stays there, its top, when it was looked at —
        long ago: whatever a robot sees now stands against it —, and nothing standing
        there at this moment). areas: [{'rect': [x0, y0, x1, y1]} or {'circle': [x, y, r]}].
        Only what does not move is on it: walls, trunks, parked vehicles."""
        rows = []
        for area in areas:
            if 'rect' in area:
                x0, y0, x1, y1 = area['rect']
            else:
                cx, cy, radius = area['circle']
                x0, y0, x1, y1 = cx-radius, cy-radius, cx+radius, cy+radius
            ix = np.arange(int(math.floor(x0/cell)), int(math.ceil(x1/cell)))
            iy = np.arange(int(math.floor(y0/cell)), int(math.ceil(y1/cell)))
            gx, gy = np.meshgrid(ix, iy)
            x, y = (gx+0.5)*cell, (gy+0.5)*cell
            keep = np.ones(x.shape, dtype=bool) if 'rect' in area else np.hypot(x-cx, y-cy) <= radius
            ground = np.asarray(self.scene.ground_z(x, y), dtype=np.float32)
            top = np.zeros(x.shape, dtype=np.float32)
            for bx, by, hx, hy, height in self.scene.boxes:
                top = np.where((np.abs(x-bx) <= hx+cell/2) & (np.abs(y-by) <= hy+cell/2), np.maximum(top, height), top)
            for cx_, cy_, radius_, height in self.scene.cylinders:
                top = np.where(np.hypot(x-cx_, y-cy_) <= radius_+cell/2, np.maximum(top, height), top)
            standing = top > 0.2
            table = np.zeros((int(keep.sum()), 9), dtype=np.float32)
            table[:, 0], table[:, 1], table[:, 2] = gx[keep], gy[keep], ground[keep]
            table[:, 3] = 8.0
            table[:, 4] = np.where(standing[keep], 8.0, 0.0)
            table[:, 5] = ground[keep]+top[keep]
            table[:, 6] = -1e6
            table[:, 8] = np.inf
            rows.append(table)
        return np.concatenate(rows) if rows else np.zeros((0, 9), dtype=np.float32)

    def close(self):
        self.running = False
        if WORLDS.get(self.name) is self:
            del WORLDS[self.name]

    def blocked(self, patrol):
        """A robot stands in the way: just ahead, within the width of the path."""
        x, y, heading = patrol.pose()
        reach, width = 2.0+patrol.half[0]+0.6*patrol.speed, patrol.half[1]+0.9
        for rx, ry, _ in self.robots.values():
            ahead = (rx-x)*math.cos(heading)+(ry-y)*math.sin(heading)
            aside = -(rx-x)*math.sin(heading)+(ry-y)*math.cos(heading)
            if 0 < ahead < reach and abs(aside) < width:
                return True
        return False

    def run(self, dt=0.05):
        while self.running:
            with self.lock:
                for patrol in self.scene.patrols:
                    # Brake hard, set off gently: nobody teleports, nobody drives through a robot.
                    target = 0.0 if self.blocked(patrol) else patrol.speed
                    change = target-patrol.velocity
                    patrol.velocity += max(-4.0*dt, min(1.5*dt, change))
                    patrol.s += patrol.velocity*dt
            time.sleep(dt)


WORLDS = {}       # scene name -> the world its robots share


def world(name='campus'):
    """The world shared by the demo robots of a scene; made by the first of them."""
    if name not in WORLDS or not WORLDS[name].running:
        WORLDS[name] = World(name)
    return WORLDS[name]


CAR_TURN_RADIUS_M = 1.6        # default full lock of a simulated car-like robot
CAR_AXLE_TO_CENTRE_M = 0.325   # default distance from its rear axle to its middle


def car_motion(state, linear, angular, dt, turn_radius_m, axle_to_centre_m):
    """New (x, y, heading) of the middle of a car-like robot after `dt` seconds of a
    velocity command, as the Patrol's chassis driver applies it: the yaw rate asked for
    becomes a steering angle, limited to the full lock, and without speed nothing turns."""
    x, y, heading = state
    if linear == 0.0:
        return x, y, heading
    full_lock = 1.0 / turn_radius_m
    curvature = angular / linear
    curvature = max(-full_lock, min(full_lock, curvature))
    axle_x = x - axle_to_centre_m * math.cos(heading)
    axle_y = y - axle_to_centre_m * math.sin(heading)
    axle_x, axle_y, heading = arc_end(axle_x, axle_y, heading, curvature, linear * dt)
    new_x = axle_x + axle_to_centre_m * math.cos(heading)
    new_y = axle_y + axle_to_centre_m * math.sin(heading)
    return new_x, new_y, heading


class DemoSource:
    def __init__(self, config, worker):
        self.config, self.worker, self.rate = config, worker, float(config.get('rate_hz', 5.0))
        self.world = world(config.get('scene', 'campus'))
        self.scene = self.world.scene
        self.poses = {}
        self.lock = threading.Lock()
        self.running = True
        self.can_command = bool(config.get('drive'))
        self.car = config.get('steering') == 'ackermann'
        x, y, heading = config.get('start', [0.0, 0.0, 0.0])
        self.state = [float(x), float(y), math.radians(heading)]
        self.twist, self.twist_at = (0.0, 0.0), 0.0
        self.started = time.monotonic()
        self.threads = [threading.Thread(target=self.run, daemon=True)]
        if self.can_command:
            self.threads.append(threading.Thread(target=self.integrate, daemon=True))
        for thread in self.threads:
            thread.start()

    # --- Pose -------------------------------------------------------------
    def scripted(self, t):
        x = 16+8*math.sin(2*math.pi*t/PERIOD)       # back and forth on the avenue
        return x, 0.0, 0.0 if math.cos(2*math.pi*t/PERIOD) >= 0 else math.pi

    def pose(self, t):
        if self.can_command:
            with self.lock:
                x, y, heading = self.state
        else:
            x, y, heading = self.scripted(t)
        self.world.place(self.config['id'], x, y, heading)
        origin = np.array([x, y, float(self.scene.ground_z(x, y))+0.9])
        return L.yaw_matrix(heading), origin

    def collides(self, x, y):
        boxes, cylinders = self.scene.boxes, self.scene.cylinders
        if self.scene.cull:                       # hundreds of trunks: only those at hand
            boxes, cylinders, _ = self.scene.near((x, y), BODY)
        for bx, by, hx, hy, _ in boxes:
            if abs(x-bx) < hx+BODY and abs(y-by) < hy+BODY:
                return True
        if any(math.hypot(x-cx, y-cy) < radius+BODY for cx, cy, radius, _ in cylinders):
            return True
        # Pedestrians, the car and the other robots are solid too.
        for bx, by, heading, half, _, _ in self.world.bodies(self.config['id']):
            dx, dy = x-bx, y-by
            ahead, aside = dx*math.cos(heading)+dy*math.sin(heading), -dx*math.sin(heading)+dy*math.cos(heading)
            if abs(ahead) < half[0]+BODY and abs(aside) < half[1]+BODY:
                return True
        return False

    def integrate(self, dt=0.05):
        """Unicycle model, or a car's (`car_motion`); a command older than half a second
        is dropped (watchdog)."""
        turn_radius = self.config.get('turn_radius_m', CAR_TURN_RADIUS_M)
        turn_radius = self.config.get('full_lock_radius_m', turn_radius)
        axle_to_centre = self.config.get('axle_to_centre_m', CAR_AXLE_TO_CENTRE_M)
        while self.running:
            with self.lock:
                linear, angular = self.twist if time.monotonic()-self.twist_at < 0.5 else (0.0, 0.0)
                x, y, heading = self.state
                if self.car:
                    nx, ny, heading = car_motion((x, y, heading), linear, angular, dt,
                                                 turn_radius, axle_to_centre)
                else:
                    heading += angular*dt
                    nx, ny = x+linear*math.cos(heading)*dt, y+linear*math.sin(heading)*dt
                # Blocked by what it would run into; free to leave if something came onto it.
                if self.collides(nx, ny) and not self.collides(x, y):
                    nx, ny = x, y
                self.state = [nx, ny, heading]
            time.sleep(dt)

    def command(self, linear, angular):
        if not self.can_command:
            raise RuntimeError('Ce robot de démonstration suit un trajet fixe')
        with self.lock:
            self.twist, self.twist_at = (float(linear), float(angular)), time.monotonic()

    def badges(self):
        """Friendly beacons this robot hears, in its own frame: [(name, x, y)]."""
        return self.world.badges()

    def survey(self, areas, cell):
        """The map the team already has of these areas (World.survey)."""
        return self.world.survey(areas, cell)

    def latest_pose(self):
        t = time.monotonic()-self.started
        rotation, origin = self.pose(t)
        return (*self.worker.aligned_pose(rotation, origin), t, 0.0)

    def lookup(self, target, source, stamp):
        with self.lock:
            return self.poses[stamp]

    # --- Scans ------------------------------------------------------------
    def run(self):
        while self.running:
            t = time.monotonic()-self.started
            rotation, origin = self.pose(t)
            sensor, _ = L.cast(self.scene, origin, rotation, t, columns=512,
                               bodies=self.world.bodies(self.config['id']))
            with self.lock:
                self.poses[t] = (rotation, origin)
                for old in [key for key in self.poses if key < t-30]:
                    del self.poses[old]
            self.worker.receive(Scan(t, t, 'demo', sensor, len(sensor)))
            time.sleep(max(0.0, 1/self.rate-(time.monotonic()-self.started-t)))

    def close(self):
        self.running = False
