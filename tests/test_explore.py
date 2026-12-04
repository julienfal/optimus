"""Traversability map, frontiers, task allocation, path search, orders by hand and obstacle fading."""
from types import SimpleNamespace
import math
import struct
import threading
import unittest
import numpy as np
from exploration import explore
from exploration.explore import FREE, MARGIN, OBSTACLE, STEEP, FRONTIER
from perception.native_backend import SLICE_STAY_FIELD, SpatialCache, dijkstra

CELL = 0.25


def columns(size=10.0, height=lambda x, y: 0*x, walls=()):
    """A square of observed ground, with obstacle columns where `walls` says so."""
    index = np.arange(int(-size/CELL), int(size/CELL))
    ix, iy = (a.ravel() for a in np.meshgrid(index, index))
    x, y = (ix+.5)*CELL, (iy+.5)*CELL
    rows = np.column_stack((ix, iy, height(x, y), np.full(len(ix), 5.0), np.zeros(len(ix)), np.full(len(ix), np.nan)))
    for wall in walls:
        rows[wall(x, y), 4] = 8
    return rows.astype(np.float32)


def robot(x, y):
    return dict(pose=(x, y, 0.0, 0.0), trail=[])


class SearchTests(unittest.TestCase):
    def test_path_goes_around_a_wall_without_cutting_its_corner(self):
        cost = np.ones((20, 20), dtype=np.float32)
        cost[10, :15] = 0
        dist, parent = dijkstra(cost, (5, 5))
        self.assertTrue(math.isinf(dist[10, 5]))
        self.assertGreater(dist[15, 5], 20)            # 10 cells straight, far more around
        cells = explore.trace(parent, cost, (15, 5))
        self.assertEqual((cells[0], cells[-1]), ((5, 5), (15, 5)))
        self.assertTrue(all(cost[c] > 0 for c in cells))
        for a, b in zip(cells, cells[1:]):
            self.assertTrue(explore.line_free(cost, a, b))
        block = np.ones((3, 3), dtype=np.float32)
        block[0, 1] = block[1, 0] = 0                   # the diagonal squeezes between two blocked cells
        self.assertTrue(math.isinf(dijkstra(block, (0, 0))[0][1, 1]))

    def test_expensive_cells_are_avoided(self):
        cost = np.ones((5, 30), dtype=np.float32)
        cost[2, 5:25] = 9
        cells = explore.trace(dijkstra(cost, (2, 0))[1], cost, (2, 29))
        self.assertTrue(any(c[0] != 2 for c in cells))


class MapTests(unittest.TestCase):
    config = dict(explore.DEFAULTS)

    def test_classes(self):
        wall = lambda x, y: (np.abs(x-4) < .2) & (np.abs(y) < 3)
        grid = explore.build_map([columns(walls=[wall])], CELL, [robot(0, 0)], self.config)
        at = lambda x, y: grid.cls[grid.index(x, y)]
        self.assertEqual(at(0, 0), FREE)
        self.assertEqual(at(4, 0), OBSTACLE)
        self.assertEqual(at(3.5, 0), MARGIN)             # inside the robot radius of the wall
        self.assertEqual(at(2.0, 0), FREE)
        self.assertEqual(at(12, 0), 0)                   # never observed
        self.assertEqual(grid.cost[grid.index(4, 0)], 0)
        self.assertGreater(grid.cost[grid.index(3.0, 0)], grid.cost[grid.index(0, 0)])   # near the wall costs more
        self.assertAlmostEqual(grid.explored_m2, 400, delta=20)

    def test_frontier_surrounds_the_known_area_and_is_cut_into_zones(self):
        grid = explore.build_map([columns()], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(9.8, 0)], FRONTIER)
        self.assertEqual(grid.cls[grid.index(0, -9.9)], FRONTIER)
        self.assertGreaterEqual(len(grid.zones), 12)     # 80 m of frontier, zones of about 4 m
        self.assertTrue(all(zone['gain'] > 3 for zone in grid.zones))

    def test_enclosed_area_has_no_frontier(self):
        box = lambda x, y: np.maximum(np.abs(x), np.abs(y)) > 9.2
        grid = explore.build_map([columns(walls=[box])], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.zones, [])

    def test_steep_ground_is_not_traversable(self):
        ramp = lambda x, y: np.where(x > 2, (x-2)*math.tan(math.radians(35)), 0)
        grid = explore.build_map([columns(height=ramp)], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(6, 0)], STEEP)
        self.assertEqual(grid.cls[grid.index(-3, 0)], FREE)
        gentle = lambda x, y: np.where(x > 2, (x-2)*math.tan(math.radians(12)), 0)
        grid = explore.build_map([columns(height=gentle)], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(6, 0)], FREE)

    def test_blind_disc_under_the_robot_is_assumed_free(self):
        rows = columns()
        hole = np.hypot((rows[:, 0]+.5)*CELL, (rows[:, 1]+.5)*CELL) < 2.2
        grid = explore.build_map([rows[~hole]], CELL, [robot(0, 0)], self.config)
        self.assertEqual(grid.cls[grid.index(0, 0)], FREE)
        self.assertFalse(np.isnan(grid.terrain[grid.index(0, 0)]))

    def test_two_robots_share_the_frontier(self):
        grid = explore.build_map([columns()], CELL, [robot(-6, 0), robot(6, 0)], self.config)
        searches = []
        for x in (-6, 6):
            dist, parent = dijkstra(grid.cost, grid.index(x, 0))
            searches.append(dict(dist=dist, parent=parent, goal=None))
        chosen = explore.assign(searches, grid.zones, grid, self.config)
        self.assertEqual(set(chosen), {0, 1})
        west, east = (grid.world(*chosen[r][1]) for r in (0, 1))
        self.assertLess(west[0], -6)
        self.assertGreater(east[0], 6)
        self.assertNotEqual(chosen[0][0], chosen[1][0])

    def test_a_zone_the_robot_of_another_optimus_heads_for_is_left_to_it(self):
        grid = explore.build_map([columns()], CELL, [robot(-6, 0)], self.config)
        dist, parent = dijkstra(grid.cost, grid.index(-6, 0))
        alone = explore.assign([dict(dist=dist, parent=parent, goal=None)], grid.zones, grid, self.config)
        zone, goal, _ = alone[0]
        there = grid.world(*goal)
        search = dict(dist=dist, parent=parent, goal=None, left=[there])
        chosen = explore.assign([search], grid.zones, grid, self.config)
        self.assertIn(0, chosen)                           # it goes somewhere else
        self.assertNotEqual(chosen[0][0], zone)
        other = grid.world(*chosen[0][1])
        self.assertGreater(math.hypot(other[0]-there[0], other[1]-there[1]), explore.CLAIM_M)


class AbsentTests(unittest.TestCase):
    """A robot that has gone silent no longer counts for the others."""

    def worker(self, robot, seen_at, goal=(5.0, 0.0)):
        return SimpleNamespace(config=dict(id=robot), completed_at=seen_at, error='',
                               task_status=lambda: dict(busy=True, goal=list(goal)))

    def test_a_robot_without_a_scan_for_long_is_absent(self):
        workers = [self.worker('patrol', 99.5), self.worker('scout', 60.0), self.worker('new', None)]
        robots = [dict(id='patrol'), dict(id='scout'), dict(id='new')]
        absent = explore.absent_robots(workers, robots, 100.0, 10.0)
        self.assertEqual(list(absent), ['scout'])
        self.assertAlmostEqual(absent['scout'], 40.0)
        self.assertEqual([robot.get('absent', False) for robot in robots], [False, True, False])

    def test_it_claims_no_zone(self):
        fleet = explore.Explorer.__new__(explore.Explorer)
        workers = [self.worker('scout', 60.0)]
        self.assertEqual(fleet.heading_elsewhere(workers), [('scout', (5.0, 0.0))])
        fleet.absent = {'scout': 40.0}
        self.assertEqual(fleet.heading_elsewhere(workers), [])

    def test_a_silent_robot_looks_at_nothing_for_the_heat_map(self):
        robots = [dict(id='patrol', pose=(1.0, 2.0, 0.0, 0.0)),
                  dict(id='scout', pose=(5.0, 0.0, 0.0, 0.0), absent=True),
                  dict(id='late', pose=None)]
        self.assertEqual(explore.looking(robots), [(1.0, 2.0, 0.0, 0.0)])


def seen(size=10.0, height=lambda x, y: 0*x, standing=(), hidden=()):
    """Rows of SpatialCache.local_columns: what a robot's last scans saw around it.
    standing: masks of the columns where they found something; hidden: masks of the
    columns they saw nothing of."""
    span = np.arange(-size, size, CELL)
    x, y = [a.ravel() for a in np.meshgrid(span+CELL/2, span+CELL/2)]
    rows = np.zeros((len(x), 6))
    rows[:, 0], rows[:, 1] = np.floor(x/CELL), np.floor(y/CELL)
    rows[:, 2], rows[:, 3] = height(x, y), 10
    keep = np.ones(len(x), dtype=bool)
    for mask in standing:
        rows[mask(x, y), 2:] = np.nan, 0, 8, 10
    for mask in hidden:
        keep &= ~mask(x, y)
    return rows[keep].astype(np.float32)


class SharedOpinionTests(unittest.TestCase):
    """Which robot is believed where several know a column (build_map)."""
    config = dict(explore.DEFAULTS)

    def rows(self, stays, now, stamp, ago=0.0):
        """A square of ground with one column at (4.1, 0.1): evidence that something
        stays there, evidence that something stands there now, time of the last look,
        seconds since the robot last found something there."""
        ground = columns()
        rows = np.column_stack((ground, np.zeros(len(ground)), np.zeros(len(ground)), np.full(len(ground), np.inf)))
        here = (rows[:, 0] == math.floor(4.1/CELL)) & (rows[:, 1] == 0)
        rows[:, 6] = stamp
        rows[here, 4], rows[here, 7], rows[here, 8] = stays, now, ago
        return rows.astype(np.float32)

    def at(self, *robots):
        grid = explore.build_map(list(robots), CELL, [robot(0, 0)], self.config)
        return grid.cls[grid.index(4.1, 0.1)]

    def test_what_a_robot_sees_standing_is_on_the_map_while_it_sees_it(self):
        self.assertEqual(self.at(self.rows(stays=0, now=8, stamp=10.0, ago=0.2)), OBSTACLE)
        # Out of sight for longer than `standing_s`, and it never stayed: it has gone.
        self.assertNotEqual(self.at(self.rows(stays=0, now=8, stamp=10.0, ago=5.0)), OBSTACLE)
        # What stayed is kept, seen or not.
        self.assertEqual(self.at(self.rows(stays=8, now=8, stamp=10.0, ago=500.0)), OBSTACLE)

    def test_memory_of_a_glimpse_does_not_erase_what_another_robot_established(self):
        established = self.rows(stays=8, now=8, stamp=10.0, ago=60.0)
        glimpse = self.rows(stays=0, now=6, stamp=20.0, ago=8.0)      # later, but no opinion any more
        self.assertEqual(self.at(established, glimpse), OBSTACLE)
        self.assertEqual(self.at(glimpse, established), OBSTACLE)

    def test_robot_that_sees_the_place_clear_later_is_believed(self):
        established = self.rows(stays=8, now=8, stamp=10.0, ago=60.0)
        clear = self.rows(stays=0, now=0, stamp=20.0, ago=np.inf)
        self.assertNotEqual(self.at(established, clear), OBSTACLE)
        self.assertEqual(self.at(self.rows(stays=8, now=8, stamp=30.0), clear), OBSTACLE)


class LocalViewTests(unittest.TestCase):
    """A robot's own view: its last scans over the shared map, around it."""
    config = dict(explore.DEFAULTS, local_radius_m=6.0)

    def view(self, shared, local, pose=(0.0, 0.0)):
        grid = explore.build_map([shared], CELL, [robot(*pose)], self.config)
        view = explore.local_view(grid, local, (*pose, 0.0, 0.0), self.config)
        return grid, view, lambda g, x, y: g.cls[g.index(x, y)]

    def test_trace_left_on_the_shared_map_does_not_stop_the_robot(self):
        # The shared map still holds a row of obstacles and a bump across the robot's way;
        # its last scans see flat, empty ground there.
        trace = lambda x, y: (np.abs(x-3) < .2) & (np.abs(y) < 8)
        bump = lambda x, y: 1.5*np.clip(1-np.abs(x+3), 0, 1)
        shared = columns(walls=[trace], height=bump)
        grid, view, at = self.view(shared, seen())
        self.assertEqual(at(grid, 3, 0), OBSTACLE)
        self.assertEqual(at(grid, -3.4, 0), STEEP)
        self.assertEqual(at(view, 3, 0), FREE)
        self.assertEqual(at(view, -3.4, 0), FREE)
        self.assertGreater(view.cost[view.index(3, 0)], 0)
        # Beyond the robot's own radius the shared map stands: 8 m away along the trace.
        self.assertEqual(at(view, 3, 7.5), OBSTACLE)
        # The shared map itself is untouched.
        self.assertEqual(at(grid, 3, 0), OBSTACLE)

    def test_what_stands_there_now_stops_the_robot_at_once(self):
        someone = lambda x, y: (np.abs(x-2) < .3) & (np.abs(y) < .3)
        grid, view, at = self.view(columns(), seen(standing=[someone]))
        self.assertEqual(at(grid, 2, 0), FREE)             # the shared map knows nothing of it
        self.assertEqual(at(view, 2, 0), OBSTACLE)
        self.assertEqual(view.cost[view.index(2, 0)], 0)
        self.assertEqual(at(view, 2.6, 0), MARGIN)         # and the robot keeps its distance
        self.assertEqual(at(view, 2, 3), FREE)

    def test_wall_whose_foot_is_seen_more_often_than_its_face_stays_a_wall(self):
        # The shared map has a wall; of the robot's last scans, all saw the ground at its
        # foot and a single one touched its face: not enough to call it an obstacle by
        # themselves, and no proof that it has gone.
        wall = lambda x, y: (np.abs(x-3) < .2) & (np.abs(y) < 3)
        local = seen()
        face = wall((local[:, 0]+.5)*CELL, (local[:, 1]+.5)*CELL)
        local[face, 4:] = 1, 1
        grid, view, at = self.view(columns(walls=[wall]), local)
        self.assertEqual(at(view, 3, 0), OBSTACLE)
        # A single look at bare ground does not erase it either.
        local[face, 3:] = 1, 0, 0
        grid, view, at = self.view(columns(walls=[wall]), local)
        self.assertEqual(at(view, 3, 0), OBSTACLE)

    def test_one_odd_scan_is_not_an_obstacle(self):
        local = seen()
        here = (local[:, 0] == math.floor(2/CELL)) & (local[:, 1] == 0)
        local[here, 4:] = 3, 1                              # a single scan found something
        _, view, at = self.view(columns(), local)
        self.assertEqual(at(view, 2.1, 0.1), FREE)

    def test_what_the_last_scans_do_not_see_is_what_the_shared_map_remembers(self):
        # A low wall the robot saw from afar, now too close and too low for its LiDAR.
        wall = lambda x, y: (np.abs(x-2) < .2) & (np.abs(y) < 2)
        grid, view, at = self.view(columns(walls=[wall]), seen(hidden=[lambda x, y: np.hypot(x, y) < 2.6]))
        self.assertEqual(at(view, 2, 0), OBSTACLE)
        self.assertEqual(at(view, 0, 0), FREE)

    def test_slope_seen_now_is_steep_whatever_the_shared_map_says(self):
        ramp = lambda x, y: np.clip(x-2, 0, 2)*0.8          # 39° from x = 2 to x = 4
        _, view, at = self.view(columns(), seen(height=ramp))
        self.assertEqual(at(view, 3, 0), STEEP)
        self.assertEqual(at(view, 0, 0), FREE)

    def test_without_scans_or_radius_the_view_is_the_shared_map(self):
        wall = lambda x, y: (np.abs(x-3) < .2) & (np.abs(y) < 3)
        grid, view, _ = self.view(columns(walls=[wall]), None)
        np.testing.assert_array_equal(view.cls, grid.cls)
        off = explore.local_view(grid, seen(), (0.0, 0.0, 0.0, 0.0), dict(self.config, local_radius_m=0))
        np.testing.assert_array_equal(off.cls, grid.cls)

    def test_frontier_stays_where_the_shared_map_put_it(self):
        grid, view, _ = self.view(columns(size=5.0), seen(size=5.0))
        inside = np.hypot(*np.meshgrid(np.arange(grid.shape[1])+grid.x0+.5, np.arange(grid.shape[0])+grid.y0+.5))*CELL < 6
        np.testing.assert_array_equal((view.cls == FRONTIER) & inside, (grid.cls == FRONTIER) & inside)
        self.assertTrue((grid.cls == FRONTIER).any())


class Stand:
    """Stands in for a robot's worker and its source: a pose and a clock."""

    def __init__(self, name, x, y):
        self.config, self.source, self.clock = dict(id=name), self, 0.0
        self.pose = (x, y, 0.0, 0.0)

    def latest_pose(self):
        return (*self.pose, self.clock, 0.0)


class OrderTests(unittest.TestCase):
    """A robot sent to a point by hand. The planner alone: no thread, no robot."""
    config = dict(explore.DEFAULTS)

    def setUp(self):
        wall = lambda x, y: (np.abs(x-4) < .2) & (np.abs(y) < 3)
        self.robot = Stand('a', 0.0, 0.0)
        self.grid = explore.build_map([columns(walls=[wall])], CELL, [robot(0, 0)], self.config)
        self.task = explore.Task(self.robot, self.config)
        fleet = self.fleet = explore.Explorer.__new__(explore.Explorer)
        fleet.proxies, fleet.ordered, fleet.placed = {}, set(), {}    # no robot driven elsewhere
        fleet.doubted = {}                                   # no map received from another Optimus
        fleet.config, fleet.tasks, fleet.grid, fleet.active = self.config, {'a': self.task}, self.grid, False
        fleet.lock, fleet.wake = threading.Lock(), threading.Event()

    def plan(self):
        """One planning cycle for the robot, from where it stands."""
        dist, parent = dijkstra(self.grid.cost, self.grid.index(*self.robot.pose[:2]))
        search = dict(dist=dist, parent=parent, cost=self.grid.cost)
        self.fleet.pursue(self.task, search, self.task.manual, self.grid, self.robot.pose, now=0.0)
        return self.task.public()

    def test_robot_goes_round_the_wall_to_the_point_and_stays_there(self):
        self.assertTrue(self.fleet.goto('a', 7.0, 0.0))                   # behind the wall
        self.assertTrue(self.fleet.wake.is_set())                         # planned at once, not a second later
        state = self.plan()
        self.assertEqual((state['status'], state['kind'], state['manual'][:2]), ('moving', 'goto', [7.0, 0.0]))
        self.assertLess(math.dist(state['path'][-1][:2], (7.0, 0.0)), 0.2)
        self.assertGreater(state['remaining'], 10.0)                      # 7 m straight through the wall, more around it
        cells = [self.grid.index(x, y) for x, y, _ in state['path']]
        for a, b in zip(cells, cells[1:]):
            self.assertTrue(explore.line_free(self.grid.cost, a, b))
        # Not there yet when a zone would count as looked at: a point is where the robot must stand.
        self.robot.pose = (6.3, 0.1, 0.0, 0.0)
        self.assertEqual(self.plan()['status'], 'moving')
        self.robot.pose = (6.7, 0.1, 0.0, 0.0)
        state = self.plan()
        self.assertEqual((state['status'], state['path'], state['manual'][:2]), ('reached', [], [7.0, 0.0]))
        self.robot.pose = (0.0, 0.0, 0.0, 0.0)                            # wherever it is afterwards, it has arrived
        self.assertEqual(self.plan()['status'], 'reached')

    def test_home_brings_the_robot_back_to_where_it_first_set_off(self):
        self.assertIsNone(self.fleet.home_of('a'))                        # no order yet, and no trail here
        self.assertFalse(self.fleet.home('a'))
        self.assertTrue(self.fleet.goto('a', 7.0, 0.0))                   # first order: it stood at (0, 0)
        self.robot.pose = (6.7, 0.1, 0.0, 0.0)
        self.assertEqual(self.plan()['status'], 'reached')
        self.assertTrue(self.fleet.goto('a', 6.0, 2.0))                   # a later order does not move its home
        self.assertEqual(self.fleet.home_of('a'), (0.0, 0.0))
        self.assertTrue(self.fleet.home())                                # every robot of ours
        self.assertEqual(self.task.manual['point'], (0.0, 0.0))
        doing = {'a': self.plan()}
        self.fleet.with_homes(doing)
        self.assertEqual((doing['a']['home'][:2], doing['a']['homing']), ([0.0, 0.0], True))
        self.assertRegex(doing['a']['text'], '^Retour au départ · ')
        self.robot.pose = (0.1, 0.0, 0.0, 0.0)
        doing = {'a': self.plan()}
        self.fleet.with_homes(doing)
        self.assertEqual(doing['a']['text'], 'Revenu au départ — attend un ordre')
        self.fleet.goto('a', 6.0, 2.0)                                    # any other point: the usual words
        doing = {'a': self.plan()}
        self.fleet.with_homes(doing)
        self.assertEqual((doing['a']['homing'], doing['a']['text'][:11]), (False, 'Va au point'))

    def test_without_an_order_home_is_the_start_of_the_trail(self):
        self.robot.trail = [[2.0, 1.0, 0.0], [2.5, 1.0, 0.0]]
        self.robot.pose = (3.0, 1.0, 0.0, 0.0)
        self.assertTrue(self.fleet.home('a'))
        self.assertEqual(self.task.manual['point'], (2.0, 1.0))
        self.robot.trail = [[2.5, 1.0, 0.0]]                              # whatever the trail becomes
        self.assertEqual(self.fleet.home_of('a'), (2.0, 1.0))

    def test_point_that_cannot_be_reached_is_approached(self):
        self.fleet.goto('a', 14.0, 0.0)                                   # 4 m beyond what is mapped
        state = self.plan()
        self.assertEqual(state['status'], 'moving')
        goal = state['goal'][:2]
        self.assertAlmostEqual(goal[0], 9.9, delta=0.3)                   # the edge of the known ground, straight ahead
        self.assertAlmostEqual(goal[1], 0.0, delta=0.3)
        # The goal does not hop to a cell that is barely closer on the next map…
        dist, _ = dijkstra(self.grid.cost, self.grid.index(0, 0))
        other = explore.reachable_near(dist, self.grid, 14.0, 1.0)
        self.assertNotEqual(self.grid.world(*other), tuple(self.task.manual['goal']))
        self.assertEqual(self.grid.world(*explore.reachable_near(dist, self.grid, 14.0, 1.0, self.task.manual['goal'])),
                         tuple(self.task.manual['goal']))
        # …and once there, the robot is as close as it can get.
        self.robot.pose = (goal[0]-0.2, goal[1], 0.0, 0.0)
        self.assertEqual(self.plan()['status'], 'nearest')

    def test_robot_that_makes_no_progress_gives_up(self):
        self.fleet.goto('a', 7.0, 0.0)
        self.assertEqual(self.plan()['status'], 'moving')
        self.robot.clock = self.config['patience_s']-1
        self.assertEqual(self.plan()['status'], 'moving')
        self.robot.clock = self.config['patience_s']+1
        state = self.plan()
        self.assertEqual((state['status'], state['path']), ('unreachable', []))

    def test_order_stands_until_taken_back(self):
        fleet, task = self.fleet, self.task
        self.assertFalse(fleet.goto('nobody', 1.0, 1.0))                  # not a robot this program drives
        self.assertFalse(fleet.goto('a', float('nan'), 1.0))
        self.assertIsNone(task.manual)
        fleet.goto('a', 7.0, 0.0)
        first = task.manual
        fleet.goto('a', -5.0, 2.0)                                        # another point replaces the first
        self.assertIsNot(task.manual, first)
        self.assertEqual(task.public()['manual'][:2], [-5.0, 2.0])
        self.assertTrue(fleet.release('a'))
        self.assertIsNone(task.manual)
        for take_back in (fleet.start, fleet.stop):                       # the whole fleet explores, or stops
            fleet.goto('a', 7.0, 0.0)
            take_back()
            self.assertIsNone(task.manual)
        self.assertEqual((fleet.active, task.status), (False, 'paused'))

    def test_a_wiped_map_never_sets_a_robot_in_motion(self):
        fleet, task = self.fleet, self.task
        fleet.workers, fleet.generation, fleet.map_version = {}, 0, 0     # what a reset wipes
        fleet.sectors, fleet.summary = None, {}
        fleet.start()                                                     # the fleet explores
        fleet.park('a')                                                   # this robot stopped by hand
        self.assertTrue(fleet.reset())
        self.assertEqual((fleet.active, task.manual['held'], task.status), (True, 'parked', 'parked'))
        fleet.goto('a', 7.0, 0.0)                                         # heading for a point of the old map
        self.assertTrue(fleet.reset())
        self.assertEqual((task.manual['held'], task.manual['target'], task.status), ('parked', None, 'parked'))
        fleet.explore('a')                                                # exploring: it carries on, from nothing
        self.assertTrue(fleet.reset())
        self.assertEqual((fleet.active, task.manual, task.status), (True, None, 'waiting'))
        fleet.stop()
        self.assertTrue(fleet.reset())
        self.assertEqual((fleet.active, task.manual, task.status), (False, None, 'paused'))


class ObstacleTests(unittest.TestCase):
    """Obstacle evidence of the elevation columns (native)."""

    def setUp(self):
        self.cache = SpatialCache(dict(history_max_scans=30, history_seconds=1e6))
        self.origin = np.array([0.0, 0.0, 0.9])
        ring = np.linspace(0, 2*np.pi, 720, endpoint=False)
        # Ground rings from 2.4 m outwards: nothing is seen closer (blind disc).
        self.floor = np.vstack([np.column_stack((r*np.cos(ring), r*np.sin(ring), np.zeros(len(ring))))
                                for r in np.arange(2.4, 9, 0.2)])

    def tearDown(self):
        self.cache.close()

    def feed(self, extra, stamp, landed=()):
        """One scan: the floor rings, `extra` (not ground) and `landed` (more floor returns)."""
        floor = np.vstack((self.floor, landed)) if len(landed) else self.floor
        points = np.vstack((floor, extra)) if len(extra) else floor
        ground = np.r_[np.ones(len(floor), dtype=bool), np.zeros(len(extra), dtype=bool)]
        self.cache.update(points, points-self.origin, ground, np.eye(3), self.origin, stamp)

    def column(self, rows, x, y, value):
        hit = (rows[:, 0] == math.floor(x/CELL)) & (rows[:, 1] == math.floor(y/CELL))
        return float(rows[hit, value].max()) if hit.any() else 0.0

    def score(self, x, y):
        """Evidence that something stays there: the map the robots share."""
        return self.column(self.cache.columns(), x, y, 4)

    def live(self, x, y):
        """Evidence that something stands there now."""
        return self.column(self.cache.columns(), x, y, 7)

    def local(self, x, y, scans=15):
        """Evidence in the last `scans` scans alone: the robot's own view."""
        return self.column(self.cache.local_columns(scans), x, y, 4)

    def body(self, x, y):
        return np.array([[x+dx, y, z] for dx in (-.05, .05) for z in np.arange(.3, 1.2, .1)])

    def test_post_stays_and_bystander_fades_even_inside_the_blind_disc(self):
        for index in range(15):                               # 3 s: both are there to stay
            self.feed(np.vstack((self.body(5.1, 0.1), self.body(1.1, 0.1))), index*.2)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        self.assertGreaterEqual(self.score(1.1, 0.1), 3)     # someone standing 1 m away
        for index in range(15, 23):
            self.feed(self.body(5.1, 0.1), index*.2)          # they left; the post is still there
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        self.assertEqual(self.score(1.1, 0.1), 0)
        self.assertEqual(self.live(1.1, 0.1), 0)

    def stays(self, x, y):
        """The height slices where something stays (bit k for slice k)."""
        return int(self.column(self.cache.columns(), x, y, SLICE_STAY_FIELD))

    def test_bystander_fades_from_the_slices_of_a_robot_that_has_not_moved(self):
        """No ground is known within the blind disc of a robot parked since its map began:
        what stood there is measured from the floor seen around the sensor. Before, six
        such columns behind the parked Patrol closed its way out for good (4 Dec 2026)."""
        for index in range(15):                               # 3 s: both are there to stay
            self.feed(np.vstack((self.body(5.1, 0.1), self.body(1.1, 0.1))), index*.2)
        self.assertNotEqual(self.stays(5.1, 0.1), 0)
        self.assertNotEqual(self.stays(1.1, 0.1), 0)         # someone standing 1 m away
        for index in range(15, 23):
            self.feed(self.body(5.1, 0.1), index*.2)          # they left; the post is still there
        self.assertNotEqual(self.stays(5.1, 0.1), 0)
        self.assertEqual(self.stays(1.1, 0.1), 0)

    def test_low_thing_in_the_blind_disc_is_not_cleared_by_rays_that_pass_over_it(self):
        """A box 0.3 m high, 1.5 m from a robot that has not moved, then no return from it
        and returns behind it on its line of sight (a ray that skims its top and lands on a
        shiny floor): it stays. What stood low is only cleared by rays that pass where it
        stood, under the mean height of what was found (the tests below)."""
        box = np.array([[1.5+dx, 0.1, z] for dx in (-.05, .05) for z in np.arange(.12, .30, .02)])
        aim = np.array([1.5, 0.1, box[:, 2].max()+0.03])-self.origin
        behind = np.array([self.origin+aim*stretch for stretch in (1.45, 1.5, 1.55)])
        for index in range(15):
            self.feed(box, index*.2)
        self.assertNotEqual(self.stays(1.5, 0.1), 0)
        for index in range(15, 30):
            self.feed(behind, index*.2)
        self.assertNotEqual(self.stays(1.5, 0.1), 0)

    # A low thing in one column, 1.6 m from a robot that has not moved (blind disc).
    LOW = (1.625, 0.125)

    def low_thing(self, bottom=0.12, top=0.30):
        x, y = self.LOW
        return np.array([[x+dx, y, z] for dx in (-.03, .03) for z in np.arange(bottom, top, .02)])

    def rays_entering(self, heights, stop=None):
        """Returns of rays that enter the middle of the LOW column at `heights`: where they
        land on the floor, or at the horizontal range `stop` on their way."""
        x, y = self.LOW
        reach, inner = math.hypot(x, y), 0.4*CELL
        points = []
        for height in heights:
            for turn in (-0.01, 0.0, 0.01):
                azimuth = math.atan2(y, x)+turn
                slope = (height-self.origin[2])/(reach-inner)
                distance = -self.origin[2]/slope if stop is None else stop
                points.append([distance*math.cos(azimuth), distance*math.sin(azimuth), self.origin[2]+slope*distance])
        return np.array(points)

    def leave_low_thing(self, thing, **rays):
        for index in range(15):                               # 3 s: it is there to stay
            self.feed(thing, index*.2)
        self.assertNotEqual(self.stays(*self.LOW), 0)
        for index in range(15, 30):
            self.feed(rays.get('extra', ()), index*.2, rays.get('landed', ()))
        return self.stays(*self.LOW)

    def test_low_thing_in_the_blind_disc_fades_once_rays_pass_where_it_stood(self):
        """A box 0.3 m high that has left: rays now enter its column under the mean height
        of what was found there and land on the floor behind. Before, nothing low was ever
        cleared within 3 m of the sensor, even looked at (4 Dec 2026)."""
        self.assertEqual(self.leave_low_thing(self.low_thing(), landed=self.rays_entering((0.17, 0.18, 0.19))), 0)

    def test_low_thing_stays_under_rays_that_pass_over_it_or_under_it(self):
        over = self.rays_entering((0.26, 0.30, 0.34))
        self.assertNotEqual(self.leave_low_thing(self.low_thing(), landed=over), 0)
        self.cache.close()
        self.cache = SpatialCache(dict(history_max_scans=30, history_seconds=1e6))
        # A rail from 0.20 to 0.30 m: the rays that pass under it prove nothing.
        under = self.rays_entering((0.16, 0.17, 0.18))
        self.assertNotEqual(self.leave_low_thing(self.low_thing(0.20, 0.30), landed=under), 0)

    def test_low_thing_stays_while_a_ray_still_stops_on_it(self):
        """Its returns fall in the column next door this time: one ray stops just in front."""
        reach = math.hypot(*self.LOW)
        stopped = self.rays_entering((0.18,), stop=reach-0.15)
        landed = self.rays_entering((0.17, 0.19))
        self.assertNotEqual(self.leave_low_thing(self.low_thing(), extra=stopped, landed=landed), 0)

    def test_passer_by_is_seen_at_once_but_never_written_on_the_shared_map(self):
        for index in range(12):
            self.feed([], index*.2)
        for index in range(12, 15):                           # 0.6 s in this column, then gone
            self.feed(self.body(5.1, 0.1), index*.2)
            self.assertEqual(self.score(5.1, 0.1), 0)
        self.assertGreaterEqual(self.live(5.1, 0.1), 3)       # the robot itself does see it
        self.assertGreaterEqual(self.local(5.1, 0.1), 3)
        for index in range(15, 35):
            self.feed([], index*.2)
            self.assertEqual(self.score(5.1, 0.1), 0)
        self.assertEqual(self.local(5.1, 0.1), 0)

    def test_durations_hold_on_a_clock_that_counts_from_1970(self):
        # A real sensor dates its scans in seconds since 1970: 1.8e9, where a 32-bit
        # float only tells two minutes apart.
        start = 1.8e9
        for index in range(12):
            self.feed(self.body(5.1, 0.1), start+index*.2)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)      # 2.2 s: it stays
        for index in range(12, 15):
            self.feed(np.vstack((self.body(5.1, 0.1), self.body(-4.1, 0.1))), start+index*.2)
        for index in range(15, 20):
            self.feed(self.body(5.1, 0.1), start+index*.2)
        self.assertEqual(self.score(-4.1, 0.1), 0)            # 0.6 s: it passed

    def test_wall_seen_one_scan_out_of_four_does_not_wear_away(self):
        for index in range(15):
            self.feed(self.body(5.1, 0.1), index*.2)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        # From afar the rays fall beside it most of the time, and the ground rings in its
        # column keep coming back.
        for index in range(15, 75):
            self.feed(self.body(5.1, 0.1) if index % 4 == 0 else [], index*.4)
            self.assertGreaterEqual(self.score(5.1, 0.1), 3)

    def backdrop(self):
        """A wall 8 m away, behind the post as the sensor sees it."""
        return np.array([[8.0, y, z] for y in np.arange(-.3, .5, .02) for z in np.arange(.3, 1.2, .05)])

    def hide_the_ground_around_the_post(self):
        self.floor = self.floor[np.hypot(self.floor[:, 0]-5.1, self.floor[:, 1]-0.1) > 0.6]

    def test_what_has_left_is_cleared_once_scan_after_scan_sees_through_its_place(self):
        for index in range(15):
            self.feed(np.vstack((self.body(5.1, 0.1), self.backdrop())), index*.2)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        self.hide_the_ground_around_the_post()                # no ground return says it has left
        for index in range(15, 27):
            self.feed(self.backdrop(), index*.2)
        self.assertEqual(self.score(5.1, 0.1), 0)
        self.assertEqual(self.live(5.1, 0.1), 0)

    def test_wall_seen_end_on_is_not_worn_away_by_the_ray_that_skims_it(self):
        # As a robot parked in line with a facade saw it (3 Dec 2026): no ray falls in
        # this column of the wall any more; the rays beside it hit the wall in front of
        # it, and one scan in five they are missing, while the one that skims the wall
        # lands far behind.
        for index in range(15):
            self.feed(np.vstack((self.body(5.1, 0.1), self.backdrop())), index*.2)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        self.hide_the_ground_around_the_post()
        in_front = self.body(4.3, 0.1)
        for index in range(15, 115):
            self.feed(self.backdrop() if index % 5 == 0 else np.vstack((in_front, self.backdrop())), index*.2)
            self.assertGreaterEqual(self.score(5.1, 0.1), 3)

    def test_local_view_forgets_what_its_last_scans_did_not_see(self):
        for index in range(15):
            self.feed(self.body(5.1, 0.1), index*.2)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)
        self.assertGreaterEqual(self.local(5.1, 0.1), 3)
        # The robot no longer gets anything from that column, neither ground nor body
        # (something hides it), and no ray crosses it.
        floor = self.floor
        self.floor = floor[np.hypot(floor[:, 0]-5.1, floor[:, 1]-0.1) > 0.6]
        for index in range(15, 35):
            self.feed([], index*.2)
        self.assertGreaterEqual(self.score(5.1, 0.1), 3)      # the shared map remembers
        self.assertEqual(self.local(5.1, 0.1, 15), 0)         # the last 15 scans say nothing of it
        rows = self.cache.local_columns(15)
        self.assertFalse(((rows[:, 0] == math.floor(5.1/CELL)) & (rows[:, 1] == math.floor(0.1/CELL))).any())

    def test_overhang_is_not_an_obstacle(self):
        canopy = np.array([[4.1+dx, 0.1, z] for dx in (-.05, .05) for z in np.arange(2.0, 3.0, .1)])
        for index in range(5):
            self.feed(canopy, index*.1)
        self.assertEqual(self.score(4.1, 0.1), 0)


class CommandTests(unittest.TestCase):
    def test_twist_is_cdr_little_endian(self):
        payload = b'\x00\x01\x00\x00'+struct.pack('<6d', 0.5, 0, 0, 0, 0, -0.3)
        self.assertEqual(len(payload), 52)
        self.assertEqual(struct.unpack_from('<d', payload, 4)[0], 0.5)       # linear.x
        self.assertEqual(struct.unpack_from('<d', payload, 44)[0], -0.3)     # angular.z


if __name__ == '__main__':
    unittest.main()
