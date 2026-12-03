"""Sectors (exploration/sectors.py): the ground the team knows, the ground still to
identify, and the key areas that matter most. What is known is not explored; the robots
go first to what matters most; an area that has been seen stops drawing them; and the
world of the Démo 3 (sources/demo_source.py, "front") is the one its scene file describes.
Ground that was seen warms up again while no robot looks at it (WarmTests)."""
import json
import math
import unittest

import numpy as np

import project
from exploration import explore
from exploration.sectors import Sectors
from sources import demo_source

CONFIG = dict(front=[[0, -20], [0, 20]], warm_s=0, areas=[
    dict(id='base', name='Zone alliée', kind='known', rect=[-20, -20, 0, 20]),
    dict(id='east', name='Zone non identifiée', kind='unknown', rect=[0, -20, 60, 20], priority=1),
    dict(id='gate', name='Porte', kind='key', circle=[30, 10, 5], priority=3, why='seul passage'),
])


def at(sectors, table, x, y):
    return float(table[int(math.floor((y-sectors.y0)/sectors.cell)), int(math.floor((x-sectors.x0)/sectors.cell))])


# One area to identify, and ground that is back at 63 % of its importance after 100 s.
PLAIN = dict(warm_s=100, areas=[dict(id='all', kind='unknown', rect=[-20, -20, 60, 20])])


class Seen:
    """Stands in for a map of the explorer that knows the ground west of `east`."""

    def __init__(self, east, cell=0.25, x0=-25.0, y0=-25.0, size=(50.0, 90.0)):
        self.cell, self.x0, self.y0 = cell, int(x0/cell), int(y0/cell)
        self.shape = (int(size[0]/cell), int(size[1]/cell))
        xs = (np.arange(self.shape[1])+self.x0+0.5)*cell
        self.known = np.broadcast_to(xs[None, :] < east, self.shape).copy()
        self.obstacle = np.zeros(self.shape, dtype=bool)
        self.terrain = np.full(self.shape, 0.4, dtype=np.float32)

    def world(self, i, j):
        return (j+self.x0+0.5)*self.cell, (i+self.y0+0.5)*self.cell

    def index(self, x, y):
        return int(math.floor(y/self.cell))-self.y0, int(math.floor(x/self.cell))-self.x0

    def block(self, x0, x1, y0=-math.inf, y1=math.inf):
        """Something stands on the ground from x0 to x1 and y0 to y1."""
        xs = (np.arange(self.shape[1])+self.x0+0.5)*self.cell
        ys = (np.arange(self.shape[0])+self.y0+0.5)*self.cell
        self.obstacle |= ((xs >= x0) & (xs < x1))[None, :] & ((ys >= y0) & (ys < y1))[:, None]
        return self


class Importance(unittest.TestCase):
    def test_nothing_matters_in_what_is_known(self):
        sectors = Sectors(CONFIG)
        self.assertEqual(at(sectors, sectors.heat, -10, 0), 0.0)
        self.assertEqual(at(sectors, sectors.heat, -0.5, 15), 0.0)

    def test_the_ground_to_identify_has_the_priority_of_its_area(self):
        sectors = Sectors(dict(CONFIG, pull_m=10))
        self.assertEqual(at(sectors, sectors.heat, 5, -15), 1.0)       # far from the gate
        self.assertEqual(at(sectors, sectors.heat, 30, 10), 3.0)       # in it

    def test_a_key_area_matters_from_afar_and_less_with_the_distance(self):
        sectors = Sectors(dict(CONFIG, pull_m=40))
        near, far = at(sectors, sectors.heat, 22.5, 10.5), at(sectors, sectors.heat, 8.5, 10.5)
        self.assertLess(far, near)
        self.assertLess(near, 3.0)
        self.assertGreater(far, 1.0)
        self.assertAlmostEqual(far, 3*(1-(30-8.5-5)/40), delta=0.05)

    def test_what_a_robot_has_seen_no_longer_matters(self):
        sectors = Sectors(CONFIG)
        sectors.update(Seen(east=12))
        self.assertEqual(at(sectors, sectors.heat, 6, 0), 0.0)
        self.assertGreater(at(sectors, sectors.heat, 20, 0), 1.0)

    def test_an_area_is_identified_once_most_of_it_is_seen_and_stops_drawing(self):
        sectors = Sectors(CONFIG)
        self.assertFalse(sectors.update(Seen(east=30)))                # half of the gate
        gate = next(area for area in sectors.public()['areas'] if area['id'] == 'gate')
        self.assertFalse(gate['done'])
        self.assertAlmostEqual(gate['identified'], 0.5, delta=0.08)
        before = at(sectors, sectors.heat, 45, 10)
        self.assertGreater(before, 1.0)                                # east of it: still drawn to the gate
        self.assertTrue(sectors.update(Seen(east=34.5)))               # nine tenths of it
        gate = next(area for area in sectors.public()['areas'] if area['id'] == 'gate')
        self.assertTrue(gate['done'])
        self.assertEqual(at(sectors, sectors.heat, 45, 10), 1.0)       # only the priority of its own ground

    def test_what_was_seen_stays_seen(self):
        sectors = Sectors(CONFIG)
        sectors.update(Seen(east=20))
        sectors.update(Seen(east=5))
        self.assertEqual(at(sectors, sectors.heat, 15, 0), 0.0)

    def test_the_inside_of_a_building_seen_from_all_sides_is_seen(self):
        sectors = Sectors(CONFIG)
        seen = Seen(east=60)
        i0, j0 = seen.index(40, -10)
        i1, j1 = seen.index(48, -4)
        seen.known[i0:i1, j0:j1] = False                               # 8 m by 6 m nobody can look into
        sectors.update(seen)
        self.assertEqual(at(sectors, sectors.heat, 44, -7), 0.0)
        self.assertAlmostEqual(sectors.public()['identified'], 1.0)

    def test_a_reset_starts_again_from_what_is_known(self):
        sectors = Sectors(CONFIG)
        sectors.update(Seen(east=60))
        version = sectors.public()['version']
        sectors.reset()
        state = sectors.public()
        self.assertGreater(state['version'], version)
        self.assertEqual(state['identified'], 0.0)
        self.assertTrue(next(area for area in state['areas'] if area['id'] == 'base')['done'])

    def test_the_page_gets_the_same_numbers(self):
        sectors = Sectors(CONFIG)
        data, version = sectors.raster()
        table = np.frombuffer(data, dtype=np.uint8).reshape(sectors.shape)
        self.assertEqual(version, sectors.public()['version'])
        self.assertEqual(sectors.public()['shape'], [40, 80])
        self.assertEqual(at(sectors, table, 30, 10), 255)              # the highest priority
        self.assertEqual(at(sectors, table, -10, 0), 0)

    def test_an_area_needs_a_shape_and_a_kind(self):
        with self.assertRaises(ValueError):
            Sectors(dict(areas=[dict(id='a', kind='known')]))
        with self.assertRaises(ValueError):
            Sectors(dict(areas=[dict(id='a', kind='ours', rect=[0, 0, 1, 1])]))
        with self.assertRaises(ValueError):
            Sectors(dict(areas=[dict(id='a', rect=[0, 0, 1, 1]), dict(id='a', rect=[1, 0, 2, 1])]))


class WarmTests(unittest.TestCase):
    def test_ground_warms_up_again_once_no_robot_looks_at_it(self):
        sectors, grid = Sectors(PLAIN), Seen(east=30)
        sectors.update(grid, 0.0, [(10.0, 0.0)])
        self.assertEqual(at(sectors, sectors.heat, 12.5, 0.5), 0.0)        # just seen
        self.assertEqual(at(sectors, sectors.heat, 40.5, 0.5), 1.0)        # never seen
        sectors.update(grid, 100.0, [(10.0, 0.0)])                         # the robot has not moved for 100 s
        self.assertEqual(at(sectors, sectors.heat, 12.5, 0.5), 0.0)        # it is looking at this
        self.assertAlmostEqual(at(sectors, sectors.heat, 25.5, 0.5), 1-math.exp(-1), places=3)   # 15 m away
        self.assertEqual(at(sectors, sectors.heat, 40.5, 0.5), 1.0)
        sectors.update(grid, 1000.0, [])                                   # it has left
        self.assertGreater(at(sectors, sectors.heat, 12.5, 0.5), 0.99)

    def test_a_look_stops_at_what_stands_in_the_way(self):
        sectors, grid = Sectors(PLAIN), Seen(east=30).block(15, 15.5)      # a wall across, 5 m from the robot
        sectors.update(grid, 0.0, [(10.0, 0.0)])
        sectors.update(grid, 100.0, [(10.0, 0.0)])
        self.assertEqual(at(sectors, sectors.heat, 13.5, 0.5), 0.0)        # on its side of the wall
        self.assertGreater(at(sectors, sectors.heat, 17.5, 0.5), 0.6)      # behind it, though 7.5 m away
        self.assertEqual(at(sectors, sectors.heat, 5.5, 3.5), 0.0)         # behind the robot: it looks all around

    def test_a_robot_sees_past_what_touches_it(self):
        sectors, grid = Sectors(PLAIN), Seen(east=30).block(10.25, 10.5, -0.5, 0.5)   # somebody next to it
        sectors.update(grid, 0.0, [(10.0, 0.0)])
        sectors.update(grid, 100.0, [(10.0, 0.0)])
        self.assertEqual(at(sectors, sectors.heat, 14.5, 0.5), 0.0)

    def test_only_ground_warms_up(self):
        sectors, grid = Sectors(PLAIN), Seen(east=30).block(20, 24, -2, 2)  # shelves, 4 m by 4 m
        sectors.update(grid, 0.0, [])
        sectors.update(grid, 1000.0, [])
        self.assertEqual(at(sectors, sectors.heat, 22.5, 0.5), 0.0)        # nothing there to go back for
        self.assertGreater(at(sectors, sectors.heat, 22.5, 6.5), 0.99)

    def test_seen_once_is_seen_for_good_without_a_time_constant(self):
        sectors, grid = Sectors(dict(PLAIN, warm_s=0)), Seen(east=30)
        sectors.update(grid, 0.0, [])
        sectors.update(grid, 1e6, [])
        self.assertEqual(at(sectors, sectors.heat, 12.5, 0.5), 0.0)
        self.assertFalse(sectors.revisit()[0].any())

    def test_where_to_go_back(self):
        sectors, grid = Sectors(PLAIN), Seen(east=30)
        sectors.update(grid, 0.0, [])
        sectors.update(grid, 1000.0, [(10.0, 0.0)])
        again, pull = sectors.revisit()
        self.assertEqual(at(sectors, again, 12.5, 0.5), 0.0)               # being looked at
        self.assertGreater(at(sectors, again, 25.5, 0.5), 0.99)            # warmed up
        self.assertEqual(at(sectors, again, 40.5, 0.5), 0.0)               # never seen: for the exploration
        # Warm ground all around is worth more than the edge of it.
        self.assertGreater(at(sectors, pull, 25.5, 12.5), at(sectors, pull, 21.5, 0.5))

    def test_the_page_is_told_now_and_then(self):
        sectors, grid = Sectors(PLAIN), Seen(east=30)
        sectors.update(grid, 0.0, [])
        version = sectors.public()['version']
        table = np.frombuffer(sectors.raster()[0], dtype=np.uint8).reshape(sectors.shape)
        self.assertEqual(at(sectors, table, 12.5, 0.5), 1)                 # seen at this moment
        self.assertEqual(at(sectors, table, 40.5, 0.5), 255)               # never seen
        sectors.update(grid, 1.0, [])
        self.assertEqual(sectors.public()['version'], version)             # not at every plan
        sectors.update(grid, 30.0, [])
        data, later = sectors.raster()
        self.assertEqual(later, version+1)
        table = np.frombuffer(data, dtype=np.uint8).reshape(sectors.shape)
        self.assertEqual(at(sectors, table, 12.5, 0.5), 1+round(254*(1-math.exp(-0.3))))

    def test_a_scene_without_sectors_gets_its_heat_map(self):
        sectors = Sectors.around((0.0, 0.0), 20.0, dict(warm_s=100))
        state = sectors.public()
        self.assertTrue(state['implicit'])
        self.assertEqual(state['shape'], [40, 40])
        self.assertFalse(np.frombuffer(sectors.raster()[0], dtype=np.uint8).any())      # nothing seen, nothing shown
        sectors.update(Seen(east=5), 0.0, [(0.0, 0.0)])
        table = np.frombuffer(sectors.raster()[0], dtype=np.uint8).reshape(sectors.shape)
        self.assertEqual(at(sectors, table, 2.5, 0.5), 1)                  # a robot is looking
        self.assertEqual(at(sectors, table, 6.5, 0.5), 255)                # unknown, next to what was seen
        self.assertEqual(at(sectors, table, 15.5, 0.5), 0)                 # far from anything seen: nobody knows
        self.assertFalse(Sectors(PLAIN).public()['implicit'])



class Zones(unittest.TestCase):
    def test_a_zone_gets_the_importance_of_what_it_would_reveal(self):
        sectors = Sectors(CONFIG)
        grid = Seen(east=12)
        sectors.update(grid)
        zones = [dict(centre=grid.index(11.9, 10)), dict(centre=grid.index(11.9, -15)), dict(centre=grid.index(-10, 0))]
        sectors.rate(grid, zones)
        self.assertGreater(zones[0]['priority'], zones[1]['priority'])
        self.assertEqual(zones[0]['toward'], 'Porte')
        self.assertEqual(zones[2]['priority'], 0.0)                    # nothing left to find around it
        self.assertIsNone(zones[2]['toward'])

    def assigned(self, priorities, priority_m=25.0):
        """One robot at the origin, a zone 10 m east of it and one 30 m west."""
        config = dict(explore.DEFAULTS, priority_m=priority_m)
        grid = explore.Grid(0.25, -200, -40, (80, 400))
        dist = np.hypot(*np.indices(grid.shape)-np.array(grid.index(0, 0))[:, None, None])
        zones = []
        for x, priority in zip((10.0, -30.0), priorities):
            i, j = grid.index(x, 0.0)
            zones.append(dict(cells=(np.array([i]), np.array([j])), centre=(i, j), gain=10.0, priority=priority))
        return explore.assign([dict(dist=dist, goal=None)], zones, grid, config)[0][0]

    def test_the_robot_takes_the_closest_zone_when_they_matter_the_same(self):
        self.assertEqual(self.assigned((1.0, 1.0)), 0)

    def test_and_the_one_that_matters_most_even_when_it_is_farther(self):
        self.assertEqual(self.assigned((1.0, 3.0)), 1)                 # 20 m more for two points: 50 m

    def test_but_not_at_any_distance(self):
        self.assertEqual(self.assigned((1.0, 1.5)), 0)                 # 20 m more for half a point: 12.5 m

    def test_without_priority_weight_the_closest_one_again(self):
        self.assertEqual(self.assigned((1.0, 3.0), priority_m=0.0), 0)


class KnownGround(unittest.TestCase):
    """build_map with sectors: nothing to explore where the team has been."""

    def columns(self, x0, x1, y0=-6.0, y1=6.0, cell=0.25):
        ix = np.arange(int(x0/cell), int(x1/cell))
        iy = np.arange(int(y0/cell), int(y1/cell))
        gx, gy = np.meshgrid(ix, iy)
        rows = np.zeros((gx.size, 9), dtype=np.float32)
        rows[:, 0], rows[:, 1], rows[:, 3] = gx.ravel(), gy.ravel(), 8.0
        rows[:, 8] = np.inf
        return rows

    def frontier_x(self, sectors):
        config = dict(explore.DEFAULTS, radius_m=200.0)
        robots = [dict(id='a', pose=(0.0, 0.0, 0.0, 0.0), trail=[])]
        grid = explore.build_map([self.columns(-10, 10)], 0.25, robots, config, origin=(0.0, 0.0), memory={}, sectors=sectors)
        ii, jj = np.nonzero(grid.frontier)
        return (jj+grid.x0+0.5)*grid.cell

    def test_without_sectors_the_ground_ends_in_frontiers_on_both_sides(self):
        xs = self.frontier_x(None)
        self.assertTrue((xs < -5).any() and (xs > 5).any())

    def test_with_a_known_area_only_the_other_side_is_to_explore(self):
        sectors = Sectors(dict(areas=[dict(id='base', kind='known', rect=[-40, -40, -5, 40]),
                                      dict(id='east', kind='unknown', rect=[-5, -40, 60, 40])]))
        xs = self.frontier_x(sectors)
        self.assertTrue((xs > 5).any())
        self.assertFalse((xs < -5.5).any())       # a frontier is the free cell next to the unknown: one cell over the line


class Front(unittest.TestCase):
    """The world of the Démo 3 and its scene file."""

    @classmethod
    def setUpClass(cls):
        cls.config = json.loads((project.ROOT/'robots.front.json').read_text())
        cls.sectors = Sectors(cls.config['exploration']['sectors'])
        cls.world = demo_source.World('front')

    @classmethod
    def tearDownClass(cls):
        cls.world.close()

    def blocked(self, cell=0.5, margin=0.75):
        """What a robot cannot stand on, on a grid over the whole ground."""
        scene = self.world.scene
        xs, ys = np.arange(-50, 62, cell)+cell/2, np.arange(-30, 30, cell)+cell/2
        x, y = np.meshgrid(xs, ys)
        full = np.zeros(x.shape, dtype=bool)
        for bx, by, hx, hy, _ in scene.boxes:
            full |= (np.abs(x-bx) < hx+margin) & (np.abs(y-by) < hy+margin)
        for cx, cy, radius, _ in scene.cylinders:
            full |= np.hypot(x-cx, y-cy) < radius+margin
        return full, xs, ys

    def reached(self, start):
        full, xs, ys = self.blocked()
        index = lambda x, y: (int(np.argmin(np.abs(ys-y))), int(np.argmin(np.abs(xs-x))))
        seen = np.zeros(full.shape, dtype=bool)
        todo = [index(*start)]
        seen[todo[0]] = True
        while todo:
            i, j = todo.pop()
            for a, b in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
                if 0 <= a < full.shape[0] and 0 <= b < full.shape[1] and not full[a, b] and not seen[a, b]:
                    seen[a, b] = True
                    todo.append((a, b))
        return lambda x, y: bool(seen[index(x, y)])

    def test_the_robots_start_in_the_known_area_on_free_ground(self):
        base = next(area for area in self.sectors.areas if area.kind == 'known')
        full, xs, ys = self.blocked()
        for robot in self.config['robots']:
            x, y, _ = robot['start']
            self.assertEqual(float(base.distance(np.array(x), np.array(y))), 0.0)
            self.assertFalse(full[int(np.argmin(np.abs(ys-y))), int(np.argmin(np.abs(xs-x)))], robot['id'])
            self.assertEqual(robot['scene'], 'front')

    def test_every_key_area_can_be_driven_to(self):
        reached = self.reached(self.config['robots'][0]['start'][:2])
        for x, y in ((19, 16), (19, -17), (40, 0), (51.5, 12)):          # the gates, the crossroads, the yard of the depot
            self.assertTrue(reached(x, y), (x, y))

    def test_the_wall_only_lets_through_at_its_two_gates(self):
        full, xs, ys = self.blocked(margin=0.0)
        column = full[:, int(np.argmin(np.abs(xs-19)))]
        open_y = ys[~column]
        self.assertTrue(((open_y > 13) & (open_y < 19) | (open_y > -20) & (open_y < -14)).all())
        self.assertTrue((open_y > 13).any() and (open_y < -14).any())

    def test_nobody_walks_through_a_wall(self):
        scene = self.world.scene
        for patrol in scene.patrols:
            for s in np.arange(0, patrol.total, 0.5):
                x, y, _ = patrol.pose(s)
                reach = max(patrol.half)
                for bx, by, hx, hy, _ in scene.boxes:
                    self.assertFalse(abs(x-bx) < hx+reach and abs(y-by) < hy+reach, (patrol.role, round(x, 1), round(y, 1)))
                for cx, cy, radius, _ in scene.cylinders:
                    self.assertGreater(math.hypot(x-cx, y-cy), radius+reach, (patrol.role, round(x, 1), round(y, 1)))

    def test_the_key_areas_lie_in_the_ground_to_identify(self):
        east = next(area for area in self.sectors.areas if area.kind == 'unknown')
        keys = [area for area in self.sectors.areas if area.kind == 'key']
        self.assertEqual(len(keys), 4)
        for area in keys:
            x, y = area.centre()
            self.assertEqual(float(east.distance(np.array(x), np.array(y))), 0.0, area.id)

    def test_the_team_holds_the_map_of_its_base(self):
        rows = self.world.survey(self.sectors.shapes(), 0.25)
        self.assertEqual(rows.shape[1], 9)
        self.assertEqual(len(rows), int(42/0.25)*int(60/0.25))            # every cell of the base
        x, y = (rows[:, 0]+0.5)*0.25, (rows[:, 1]+0.5)*0.25
        self.assertTrue((x < -8).all())
        inside = (np.abs(x+36) < 6) & (np.abs(y-16) < 4)                   # the building of the base
        self.assertTrue((rows[inside, 4] >= explore.DEFAULTS['obstacle_score']).all())
        clear = (np.abs(x+18) < 2) & (np.abs(y) < 7)                       # where the robots start
        self.assertTrue((rows[clear, 4] == 0).all())
        self.assertTrue((rows[:, 3] >= explore.DEFAULTS['min_weight']).all())

    def test_with_that_map_the_robots_have_a_way_to_the_line_from_the_start(self):
        config = {**explore.DEFAULTS, **{k: v for k, v in self.config['exploration'].items() if k != 'sectors'}}
        robots = [dict(id=robot['id'], pose=(*robot['start'][:2], 0.0, 0.0), trail=[]) for robot in self.config['robots']]
        prior = self.world.survey(self.sectors.shapes(), 0.25)
        grid = explore.build_map([prior], 0.25, robots, config, origin=(6.0, 0.0), memory={}, sectors=self.sectors)
        self.assertTrue(grid.zones)
        xs = [grid.world(*zone['centre'])[0] for zone in grid.zones]
        self.assertTrue(all(x > -10 for x in xs), min(xs))                  # all along the line, none in the base
        start = explore.nearest_free(grid.cost, grid.index(-18.0, 0.0), 6)
        dist, _ = explore.dijkstra(grid.cost, start)
        self.assertTrue(any(np.isfinite(dist[zone['cells']]).any() for zone in grid.zones))

    def test_the_server_offers_the_scene(self):
        from viewer import server
        self.assertEqual(server.SCENES['front'], 'robots.front.json')
        self.assertEqual(server.LABELS['front'][0], 'Démo 3')


if __name__ == '__main__':
    unittest.main()
