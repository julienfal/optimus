"""Robot bodies (bodies.json, robot_body in exploration/explore.py): one shared map, read by
each robot with its own size. A quadruped passes under a table that stops the Patrol; the
Patrol stops at a cable tray the quadruped steps over."""
import json
import math
import unittest

import numpy as np

from bodies import BODIES_FILE, load_scene, with_body
from exploration import explore
from exploration.explore import FREE, LOW, OBSTACLE, UNDER, body_key, robot_body
from perception.native_backend import (COLUMN_FIELDS, LOCAL_FIELDS, LOCAL_HIT_FIELD,
                                       LOCAL_STANDING_FIELD, SLICE_AGE_FIELD, SLICE_EDGES_M,
                                       SLICE_LIVE_FIELD, SLICE_STAY_FIELD, SpatialCache)
from tests.test_explore import robot as map_robot

CELL = 0.25
TABLE_SLICE = SLICE_EDGES_M.index(0.70)     # 0.70 to 1.00 m above the ground: a table top
CABLE_SLICE = SLICE_EDGES_M.index(0.10)     # 0.10 to 0.20 m: a cable tray
FULL_EVIDENCE = 8.0
SINGLE_BAND_M = (0.2, 1.3)                  # the one band of the map before the slices
GROUND_OBSERVATIONS = 5.0


def sliced_columns(size_m, evidence):
    """A square of observed flat ground. `evidence`: (mask(x, y), slice index) of what
    stays on it; the single band (column 4) holds it too when the slice lies in it."""
    index = np.arange(int(-size_m / CELL), int(size_m / CELL))
    grid_x, grid_y = np.meshgrid(index, index)
    ix = grid_x.ravel()
    iy = grid_y.ravel()
    rows = np.zeros((len(ix), COLUMN_FIELDS), dtype=np.float32)
    rows[:, 0] = ix
    rows[:, 1] = iy
    rows[:, 3] = GROUND_OBSERVATIONS
    rows[:, 5] = np.nan
    rows[:, 8] = np.inf
    rows[:, SLICE_AGE_FIELD] = np.inf
    x = (ix + 0.5) * CELL
    y = (iy + 0.5) * CELL
    for mask, slice_index in evidence:
        chosen = mask(x, y)
        stay = rows[chosen, SLICE_STAY_FIELD].astype(np.int32) | (1 << slice_index)
        rows[chosen, SLICE_STAY_FIELD] = stay
        slice_low = SLICE_EDGES_M[slice_index]
        slice_high = SLICE_EDGES_M[slice_index + 1]
        if slice_low >= SINGLE_BAND_M[0] and slice_high <= SINGLE_BAND_M[1]:
            rows[chosen, 4] = FULL_EVIDENCE
    return rows


def local_rows(size_m, standing):
    """Rows of SpatialCache.local_columns: flat ground seen by 10 scans around the robot,
    and `standing`: (mask(x, y), slice index) found there by all of them."""
    index = np.arange(int(-size_m / CELL), int(size_m / CELL))
    grid_x, grid_y = np.meshgrid(index, index)
    ix = grid_x.ravel()
    iy = grid_y.ravel()
    rows = np.zeros((len(ix), LOCAL_FIELDS), dtype=np.float32)
    rows[:, 0] = ix
    rows[:, 1] = iy
    rows[:, 3] = 10
    x = (ix + 0.5) * CELL
    y = (iy + 0.5) * CELL
    for mask, slice_index in standing:
        chosen = mask(x, y)
        bits = rows[chosen, LOCAL_STANDING_FIELD].astype(np.int32) | (1 << slice_index)
        rows[chosen, LOCAL_STANDING_FIELD] = bits
        rows[chosen, LOCAL_HIT_FIELD] = bits
    return rows


def model(name, **keys):
    """The entry of a robot of model `name`, with keys of its own."""
    bodies = json.loads(BODIES_FILE.read_text())
    return with_body(dict(id=name, body=name, **keys), bodies)


def the_table(x, y):
    return (np.abs(x - 3.0) < 1.0) & (np.abs(y) < 1.0)


def the_cable(x, y):
    return np.abs(x + 3.0) < 0.15


class SharedMapTests(unittest.TestCase):
    config = dict(explore.DEFAULTS)

    def setUp(self):
        self.patrol = robot_body(model('hunter_2', height_m=1.3), self.config)
        self.quadruped = robot_body(model('unitree_a2'), self.config)
        rows = sliced_columns(8.0, [(the_table, TABLE_SLICE), (the_cable, CABLE_SLICE)])
        self.grid = explore.build_map([rows], CELL, [map_robot(0, 0)], self.config,
                                      bodies=[self.patrol, self.quadruped])

    def cls_of(self, body, x, y):
        view = self.grid.views[body_key(body)]
        return int(view.cls[self.grid.index(x, y)])

    def test_a_table_stops_the_patrol_and_lets_the_quadruped_under(self):
        self.assertEqual(self.cls_of(self.patrol, 3.0, 0.0), OBSTACLE)
        self.assertEqual(self.cls_of(self.quadruped, 3.0, 0.0), UNDER)

    def test_a_cable_tray_stops_the_patrol_and_not_the_quadruped(self):
        self.assertEqual(self.cls_of(self.patrol, -3.0, 0.0), OBSTACLE)
        self.assertEqual(self.cls_of(self.quadruped, -3.0, 0.0), LOW)

    def test_each_robot_plans_on_its_own_costs(self):
        patrol_cost = self.grid.views[body_key(self.patrol)].cost
        quadruped_cost = self.grid.views[body_key(self.quadruped)].cost
        under_the_table = self.grid.index(3.0, 0.0)
        self.assertEqual(patrol_cost[under_the_table], 0)
        self.assertGreater(quadruped_cost[under_the_table], 0)

    def test_a_robot_without_a_body_keeps_the_single_band(self):
        """No `max_step_m` nor `height_m`: the map of before, the cable under 0.2 m free,
        the table an obstacle, and the same classes as a map built without bodies."""
        rows = sliced_columns(8.0, [(the_table, TABLE_SLICE), (the_cable, CABLE_SLICE)])
        plain = explore.build_map([rows], CELL, [map_robot(0, 0)], self.config)
        default_body = robot_body({}, self.config)
        with_default = explore.build_map([rows], CELL, [map_robot(0, 0)], self.config,
                                         bodies=[default_body])
        self.assertEqual(int(plain.cls[plain.index(3.0, 0.0)]), OBSTACLE)
        self.assertEqual(int(plain.cls[plain.index(-3.0, 0.0)]), FREE)
        np.testing.assert_array_equal(plain.cls, with_default.cls)

    def test_columns_without_slices_keep_the_single_band_for_every_body(self):
        """A robot whose cache gave 9 values a column (an older map): its table is an
        obstacle for the quadruped too, as it was before the slices."""
        rows = sliced_columns(8.0, [(the_table, TABLE_SLICE)])[:, :9]
        grid = explore.build_map([rows], CELL, [map_robot(0, 0)], self.config,
                                 bodies=[self.quadruped])
        view = grid.views[body_key(self.quadruped)]
        self.assertEqual(int(view.cls[grid.index(3.0, 0.0)]), OBSTACLE)


    def test_a_slice_seen_now_counts_until_standing_s(self):
        """Something one robot sees standing now (live slices, found within standing_s)
        is on the shared map while it sees it, as for the single band; then only what
        stayed."""
        rows = sliced_columns(8.0, [])
        cable = the_cable((rows[:, 0] + 0.5) * CELL, (rows[:, 1] + 0.5) * CELL)
        rows[cable, SLICE_LIVE_FIELD] = 1 << CABLE_SLICE
        rows[cable, SLICE_AGE_FIELD] = 0.5
        grid = explore.build_map([rows], CELL, [map_robot(0, 0)], self.config, bodies=[self.patrol])
        self.assertEqual(int(grid.views[body_key(self.patrol)].cls[grid.index(-3.0, 0.0)]), OBSTACLE)
        rows[cable, SLICE_AGE_FIELD] = self.config['standing_s'] + 1
        grid = explore.build_map([rows], CELL, [map_robot(0, 0)], self.config, bodies=[self.patrol])
        self.assertNotEqual(int(grid.views[body_key(self.patrol)].cls[grid.index(-3.0, 0.0)]), OBSTACLE)

    def test_the_local_view_reads_the_slices_of_the_body(self):
        """A cable the robot's last scans find, not yet on the shared map: in the way of
        the Patrol at once, rolled over by the quadruped."""
        config = dict(self.config, local_radius_m=8.0)
        rows = sliced_columns(8.0, [])
        grid = explore.build_map([rows], CELL, [map_robot(0, 0)], config,
                                 bodies=[self.patrol, self.quadruped])
        local = local_rows(8.0, [(the_cable, CABLE_SLICE)])
        pose = (0.0, 0.0, 0.0)
        patrol_view = explore.local_view(grid, local, pose, config, self.patrol)
        quadruped_view = explore.local_view(grid, local, pose, config, self.quadruped)
        cable = grid.index(-3.0, 0.0)
        self.assertEqual(int(patrol_view.cls[cable]), OBSTACLE)
        self.assertEqual(int(quadruped_view.cls[cable]), LOW)
        self.assertEqual(patrol_view.cost[cable], 0)
        self.assertGreater(quadruped_view.cost[cable], 0)


class MarginTests(unittest.TestCase):
    config = dict(explore.DEFAULTS)

    def test_the_hunter_keeps_its_circles_10_cm_from_obstacles_the_patrol_passes_a_door(self):
        """0.40 m circles (the chassis, wheels straight) plus 0.10 m of safety for the model.
        The Patrol's own entry keeps 0.37 m (operator, 7 Dec 2026: a door of 0.90 m, half of
        which reads 0.375 m on a grid of 0.125 m, was refused at 0.45 m). That is less than
        half the chassis (0.3725 m) plus anything: on the map the Patrol may now be sent
        into a gap it does not fit in, and only the live corridor (0.3925 m each side of its
        route, test below) stops it there."""
        hunter = robot_body(model('hunter_2'), self.config)
        self.assertAlmostEqual(explore.keep_out_m(hunter), 0.50)
        scene = load_scene(BODIES_FILE.parent / 'robots.patrol.json')
        patrol = robot_body(scene['robots'][0], self.config)
        self.assertAlmostEqual(explore.keep_out_m(patrol), 0.37)
        # a door of 0.90 m on the grid: three cells from its middle to the cell of a jamb
        self.assertLessEqual(explore.keep_out_m(patrol), 3 * 0.125)
        # the live corridor stays wider than the chassis, and narrower than half that door
        corridor = explore.corridor_half_width_m(patrol)
        self.assertGreater(corridor, 0.745 / 2)
        self.assertLess(corridor, 0.90 / 2)

    def test_the_circles_of_the_hunter_cover_its_chassis(self):
        """Every point of the outline of the chassis (0.98 m by 0.745 m, wheels straight)
        lies inside one of the circles."""
        hunter = model('hunter_2')
        rear = hunter['axle_to_centre_m'] - 0.98 / 2
        half_width = hunter['width_m'] / 2
        for along in np.arange(rear, rear + 0.98 + 1e-9, 0.01):
            nearest = min(abs(along - centre) for centre in hunter['body_circles_m'])
            self.assertLessEqual(math.hypot(nearest, half_width), hunter['body_radius_m'] + 1e-9)

    def test_a_gap_between_two_posts_the_old_margin_closed(self):
        """Two posts on either side of a cell, 0.56 m from its centre: free for circles
        kept 0.50 m away, not with the 0.25 m of safety of before (0.65 m)."""
        def posts(x, y):
            first = (np.abs(x - 0.375) < 0.1) & (np.abs(y - 0.625) < 0.1)
            second = (np.abs(x + 0.125) < 0.1) & (np.abs(y + 0.375) < 0.1)
            return first | second

        rows = sliced_columns(6.0, [(posts, TABLE_SLICE)])
        patrol = robot_body(model('hunter_2', height_m=1.3), self.config)
        before = dict(patrol, safety_m=0.25)
        grid = explore.build_map([rows], CELL, [map_robot(3.0, 3.0)], self.config,
                                 bodies=[patrol, before])
        gap = grid.index(0.125, 0.125)
        self.assertTrue(grid.views[body_key(patrol)].free[gap])
        self.assertFalse(grid.views[body_key(before)].free[gap])

    def test_the_live_corridor_is_the_width_of_the_robot_plus_its_margin(self):
        patrol = robot_body(model('hunter_2'), self.config)
        self.assertAlmostEqual(explore.corridor_half_width_m(patrol), 0.745 / 2 + 0.10)
        unknown_width = robot_body({}, self.config)
        self.assertAlmostEqual(explore.corridor_half_width_m(unknown_width), 0.6 - 0.1)

    def test_the_live_check_reads_the_band_of_the_body(self):
        """A 15 cm box 1 m ahead: in the way of the Patrol (0.105 m under its body), not of
        a robot that rolls over 0.2 m."""
        box = np.array([[1.0, 0.0, 0.15, 2.0]], dtype=np.float32)
        box = np.repeat(box, 3, axis=0)
        pose = (0.0, 0.0, 0.0)
        patrol = robot_body(model('hunter_2', height_m=1.3), self.config)
        in_the_way = explore.returns_in_the_way(box, 0.0, pose, explore.FORWARD, 0.5, 1.5,
                                                0.47, explore.body_band(patrol))
        rolled_over = explore.returns_in_the_way(box, 0.0, pose, explore.FORWARD, 0.5, 1.5,
                                                 0.47)
        self.assertEqual(len(in_the_way), 3)
        self.assertEqual(len(rolled_over), 0)


class SliceEvidenceTests(unittest.TestCase):
    """The height slices of the elevation columns (native.cpp)."""

    def setUp(self):
        self.cache = SpatialCache(dict(history_max_scans=30, history_seconds=1e6))
        self.origin = np.array([0.0, 0.0, 0.9])
        ring = np.linspace(0, 2 * np.pi, 720, endpoint=False)
        floor = []
        for radius in np.arange(2.4, 9, 0.2):
            floor.append(np.column_stack((radius * np.cos(ring), radius * np.sin(ring),
                                          np.zeros(len(ring)))))
        self.floor = np.vstack(floor)

    def tearDown(self):
        self.cache.close()

    def feed(self, extra, stamp):
        points = self.floor
        if len(extra):
            points = np.vstack((self.floor, extra))
        ground = np.zeros(len(points), dtype=bool)
        ground[:len(self.floor)] = True
        self.cache.update(points, points - self.origin, ground, np.eye(3), self.origin, stamp)

    def column(self, x, y):
        rows = self.cache.columns()
        hit = (rows[:, 0] == math.floor(x / CELL)) & (rows[:, 1] == math.floor(y / CELL))
        return rows[hit][0]

    def block(self, x, y, low_m, high_m):
        points = []
        for dx in (-0.05, 0.05):
            for z in np.arange(low_m, high_m, 0.02):
                points.append([x + dx, y, z])
        return np.array(points)

    def test_a_table_top_and_a_cable_land_in_their_slices(self):
        table = self.block(4.1, 0.1, 0.72, 0.80)
        cable = self.block(5.1, 0.1, 0.12, 0.18)
        for index in range(4):
            self.feed(np.vstack((table, cable)), index * 0.1)
        table_column = self.column(4.1, 0.1)
        cable_column = self.column(5.1, 0.1)
        self.assertEqual(int(table_column[SLICE_LIVE_FIELD]), 1 << TABLE_SLICE)
        self.assertEqual(int(cable_column[SLICE_LIVE_FIELD]), 1 << CABLE_SLICE)
        self.assertEqual(cable_column[SLICE_AGE_FIELD], 0)
        self.assertEqual(cable_column[7], 0)     # under the 0.2 m of the single band
        # Seen for 0.3 s only: nothing stays yet.
        self.assertEqual(int(table_column[SLICE_STAY_FIELD]), 0)

    def test_a_slice_stays_after_two_seconds_of_returns(self):
        cable = self.block(5.1, 0.1, 0.12, 0.18)
        for index in range(30):
            self.feed(cable, index * 0.1)
        cable_column = self.column(5.1, 0.1)
        self.assertEqual(int(cable_column[SLICE_STAY_FIELD]), 1 << CABLE_SLICE)
        local = self.cache.local_columns(10)
        hit = (local[:, 0] == math.floor(5.1 / CELL)) & (local[:, 1] == math.floor(0.1 / CELL))
        self.assertEqual(int(local[hit][0][LOCAL_STANDING_FIELD]), 1 << CABLE_SLICE)

    def test_a_low_object_stays_once_no_ring_reaches_it(self):
        """A cable tray seen for 3 s, then only the ground beside it in its column (the
        robot came too close for any ring to reach it): it stays on the map."""
        cable = self.block(5.1, 0.1, 0.12, 0.18)
        beside = np.array([[5.2, 0.2, 0.0], [5.05, 0.05, 0.0]])
        for index in range(30):
            self.feed(cable, index * 0.1)
        for index in range(30, 60):
            self.feed(beside, index * 0.1)
        cable_column = self.column(5.1, 0.1)
        self.assertEqual(int(cable_column[SLICE_STAY_FIELD]), 1 << CABLE_SLICE)
        self.assertEqual(int(cable_column[SLICE_LIVE_FIELD]), 0)

    def test_someone_who_stood_and_left_fades_once_the_floor_is_seen(self):
        """3 s in front of the robot, then gone: the floor seen again in the column (a ring
        of self.floor falls in it) clears what stayed."""
        person = self.block(5.1, 0.1, 0.12, 1.7)
        for index in range(30):
            self.feed(person, index * 0.1)
        self.assertNotEqual(int(self.column(5.1, 0.1)[SLICE_STAY_FIELD]), 0)
        for index in range(30, 50):
            self.feed(np.empty((0, 3)), index * 0.1)
        self.assertEqual(int(self.column(5.1, 0.1)[SLICE_STAY_FIELD]), 0)

    def test_slices_fade_once_only_ground_is_seen(self):
        table = self.block(4.1, 0.1, 0.72, 0.80)
        for index in range(4):
            self.feed(table, index * 0.1)
        for index in range(4, 14):
            self.feed(np.empty((0, 3)), index * 0.1)
        table_column = self.column(4.1, 0.1)
        self.assertEqual(int(table_column[SLICE_LIVE_FIELD]), 0)


class ModelFileTests(unittest.TestCase):
    def test_the_entry_of_a_robot_wins_over_its_model(self):
        robot = model('hunter_2', safety_m=0.3)
        self.assertEqual(robot['safety_m'], 0.3)
        self.assertEqual(robot['width_m'], 0.745)
        self.assertNotIn('_source', robot)

    def test_an_unknown_model_is_refused(self):
        with self.assertRaises(KeyError):
            with_body(dict(id='x', body='nothing'), {})

    def test_the_patrol_scene_reads_the_hunter_model(self):
        scene_file = BODIES_FILE.parent / 'robots.patrol.json'
        patrol = load_scene(scene_file)['robots'][0]
        self.assertEqual(patrol['steering'], 'ackermann')
        self.assertEqual(patrol['body_circles_m'], [-0.02, 0.21, 0.44, 0.67])
        self.assertEqual(patrol['body_radius_m'], 0.35)
        self.assertEqual(patrol['safety_m'], 0.02)
        self.assertEqual(patrol['height_m'], 1.3)


if __name__ == '__main__':
    unittest.main()
