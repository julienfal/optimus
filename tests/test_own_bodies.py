"""What the robots' own bodies take off the map (explore.passages): what a lidar finds stays
on the map wherever the robot has driven before; only what is under the robot now, and the
body of another robot seen by its neighbours, is no obstacle."""
import math
import unittest
import numpy as np
from exploration import explore
from exploration.explore import FREE, OBSTACLE

CELL = 0.25


def columns(found=(), size=10.0):
    """A square of observed ground with nine-field columns. found: [(x, y, seconds since
    the robot last found something there)]: obstacle evidence that stays, in that cell."""
    index = np.arange(int(-size/CELL), int(size/CELL))
    ix, iy = (a.ravel() for a in np.meshgrid(index, index))
    count = len(ix)
    rows = np.column_stack((ix, iy, np.zeros(count), np.full(count, 5.0), np.zeros(count), np.full(count, np.nan),
                            np.full(count, 100.0), np.zeros(count), np.full(count, np.inf)))
    for x, y, ago in found:
        here = (rows[:, 0] == math.floor(x/CELL)) & (rows[:, 1] == math.floor(y/CELL))
        rows[here, 4], rows[here, 7], rows[here, 8] = 8, 8, ago
    return rows.astype(np.float32)


def seen(standing=(), size=6.0, blind_m=0.0):
    """Local rows (SpatialCache.local_columns): flat ground, and something standing in the
    cells of `standing` [(x, y)]. Nothing of the ground closer than `blind_m` to the
    origin: the lowest ring of a lidar passes over it."""
    index = np.arange(int(-size/CELL), int(size/CELL))
    ix, iy = (a.ravel() for a in np.meshgrid(index, index))
    rows = np.column_stack((ix, iy, np.zeros(len(ix)), np.full(len(ix), 10.0), np.zeros(len(ix)), np.zeros(len(ix))))
    for x, y in standing:
        here = (rows[:, 0] == math.floor(x/CELL)) & (rows[:, 1] == math.floor(y/CELL))
        rows[here, 2:] = np.nan, 0, 8, 10
    far = np.hypot((ix+.5)*CELL, (iy+.5)*CELL) >= blind_m
    return rows[far | (rows[:, 4] > 0)].astype(np.float32)


def trail_along_x(x_from, x_to, now_s=0.0, speed=0.5):
    """(trail, ages) of a robot that drove along y = 0 and has just reached `x_to`."""
    xs = np.arange(x_from, x_to+1e-6, 0.25)
    trail = [[float(x), 0.0, 0.0] for x in xs]
    ages = [now_s+(x_to-float(x))/speed for x in xs]
    return trail, ages


class OwnLidarTests(unittest.TestCase):
    """A robot alone on the map, the Patrol's size: radius 0.65 m, 0.745 m wide."""
    config = dict(explore.DEFAULTS)

    def robot(self, x, trail, ages):
        return dict(id='patrol', columns=0, pose=(x, 0.0, 0.0, 0.0), trail=trail, trail_ages=ages,
                    radius_m=0.65, half_width_m=0.3725)

    def at(self, grid, x, y):
        return grid.cls[grid.index(x, y)]

    def test_what_is_found_on_a_path_driven_before_is_an_obstacle(self):
        # the robot drove from -6 to 6 m; something now lies on that path, 6 m behind it
        trail, ages = trail_along_x(-6.0, 6.0)
        grid = explore.build_map([columns(found=[(0.1, 0.1, 0.2)])], CELL, [self.robot(6.0, trail, ages)], self.config)
        self.assertEqual(self.at(grid, 0.1, 0.1), OBSTACLE)

    def test_it_stays_once_out_of_sight_whenever_it_was_found(self):
        # found before the robot drove past, or after: only the lidar's data tell it has gone
        trail, ages = trail_along_x(-6.0, 6.0)
        for ago in (5.0, 300.0):
            grid = explore.build_map([columns(found=[(0.1, 0.4, ago)])], CELL, [self.robot(6.0, trail, ages)], self.config)
            self.assertEqual(self.at(grid, 0.1, 0.4), OBSTACLE)

    def test_what_went_under_the_lidar_close_to_the_robot_stays(self):
        # 0.6 m ahead of the middle of the robot: 0.1 m from its bumper, under its lowest ring
        trail, ages = trail_along_x(-6.0, 0.0)
        grid = explore.build_map([columns(found=[(0.6, 0.1, 2.0)])], CELL, [self.robot(0.0, trail, ages)], self.config)
        self.assertEqual(self.at(grid, 0.6, 0.1), OBSTACLE)
        config = dict(self.config, local_radius_m=6.0)
        view = explore.local_view(grid, seen(blind_m=2.7), (0.0, 0.0, 0.0, 0.0), config, me='patrol')
        self.assertEqual(self.at(view, 0.6, 0.1), OBSTACLE)

    def test_what_its_last_scans_find_beside_it_is_in_its_own_view(self):
        trail, ages = trail_along_x(-6.0, 0.0)
        grid = explore.build_map([columns()], CELL, [self.robot(0.0, trail, ages)], self.config)
        config = dict(self.config, local_radius_m=6.0)
        view = explore.local_view(grid, seen(standing=[(0.1, 0.8), (-3.0, 0.1)]), (0.0, 0.0, 0.0, 0.0), config, me='patrol')
        self.assertEqual(self.at(view, 0.1, 0.8), OBSTACLE)      # beside it, within the old metre
        self.assertEqual(self.at(view, -3.0, 0.1), OBSTACLE)     # on the path it came by
        # without its name, as before: nothing stands where a robot has driven
        nameless = explore.local_view(grid, seen(standing=[(0.1, 0.8)]), (0.0, 0.0, 0.0, 0.0), config)
        self.assertNotEqual(self.at(nameless, 0.1, 0.8), OBSTACLE)

    def test_nothing_stands_under_the_robot_itself(self):
        trail, ages = trail_along_x(-6.0, 0.0)
        grid = explore.build_map([columns(found=[(0.1, 0.1, 30.0)])], CELL, [self.robot(0.0, trail, ages)], self.config)
        self.assertNotEqual(self.at(grid, 0.1, 0.1), OBSTACLE)

    def test_columns_of_nobody_are_read_as_before(self):
        # a caller that does not say whose columns these are: the trail still clears them
        trail, _ = trail_along_x(-6.0, 6.0)
        nobody = dict(pose=(6.0, 0.0, 0.0, 0.0), trail=trail, radius_m=0.65)
        grid = explore.build_map([columns(found=[(0.1, 0.1, 0.2)])], CELL, [nobody], self.config)
        self.assertEqual(self.at(grid, 0.1, 0.1), FREE)


class OtherBodyTests(unittest.TestCase):
    """Two robots: A drove along y = 0 to x = 4; B, parked at (0, -6), watches."""
    config = dict(explore.DEFAULTS)

    def grid(self, found_by_b, a_trail_age=0.0, a_absent=False):
        trail, ages = trail_along_x(-4.0, 4.0, now_s=a_trail_age)
        a = dict(id='a', columns=0, pose=(4.0, 0.0, 0.0, 0.0), trail=trail, trail_ages=ages, radius_m=0.6,
                 absent=a_absent)
        b = dict(id='b', columns=1, pose=(0.0, -6.0, 0.0, 0.0), trail=[], trail_ages=[], radius_m=0.6)
        return explore.build_map([columns(), columns(found=found_by_b)], CELL, [a, b], self.config)

    def test_the_body_of_another_robot_is_not_an_obstacle(self):
        grid = self.grid([(4.1, 0.1, 0.1), (4.4, 0.3, 0.1)])        # where A stands now
        self.assertNotEqual(grid.cls[grid.index(4.1, 0.1)], OBSTACLE)
        self.assertNotEqual(grid.cls[grid.index(4.4, 0.3)], OBSTACLE)

    def test_what_stands_where_a_silent_robot_was_is_an_obstacle(self):
        # A has sent nothing for a while: it may have left, and B sees something where it was
        grid = self.grid([(4.1, 0.1, 0.1), (4.4, 0.3, 0.1)], a_absent=True)
        self.assertEqual(grid.cls[grid.index(4.1, 0.1)], OBSTACLE)
        self.assertEqual(grid.cls[grid.index(4.4, 0.3)], OBSTACLE)

    def test_nor_what_was_found_as_it_passed(self):
        # A was at x = 0 eight seconds ago; B found something there nine seconds ago: A
        grid = self.grid([(0.1, 0.1, 9.0)])
        self.assertNotEqual(grid.cls[grid.index(0.1, 0.1)], OBSTACLE)

    def test_what_is_found_there_long_after_it_passed_is(self):
        # A passed x = 0 a minute ago; B finds something there now
        grid = self.grid([(0.1, 0.1, 0.2)], a_trail_age=60.0)
        self.assertEqual(grid.cls[grid.index(0.1, 0.1)], OBSTACLE)

    def test_own_view_ignores_the_other_body_only(self):
        grid = self.grid([])
        config = dict(self.config, local_radius_m=8.0)
        # B's last scans find A's body at (4, 0) and a crate at (0, -4)
        local = seen(standing=[(4.1, 0.1), (0.1, -4.0)], size=8.0)
        view = explore.local_view(grid, local, (0.0, -6.0, 0.0, 0.0), config, me='b')
        self.assertNotEqual(view.cls[view.index(4.1, 0.1)], OBSTACLE)
        self.assertEqual(view.cls[view.index(0.1, -4.0)], OBSTACLE)


class PassageAgeTests(unittest.TestCase):
    def test_the_most_recent_passage_counts(self):
        grid = explore.Grid(CELL, -20, -20, (40, 40))
        # the robot crossed (0, 0) a minute ago and again two seconds ago
        passed = explore.passage_ages(grid, [(0.1, 0.1), (2.1, 0.1), (0.1, 0.1)], [60.0, 30.0, 2.0], 0.3)
        self.assertAlmostEqual(float(passed[grid.index(0.1, 0.1)]), 2.0)
        self.assertAlmostEqual(float(passed[grid.index(2.1, 0.1)]), 30.0)
        self.assertTrue(math.isinf(float(passed[grid.index(1.1, 0.1)])))
        self.assertTrue(math.isinf(float(passed[grid.index(0.1, 0.7)])))

    def test_points_off_the_grid_are_left_out(self):
        grid = explore.Grid(CELL, 0, 0, (8, 8))
        passed = explore.passage_ages(grid, [(-5.0, -5.0), (0.1, 0.1)], [1.0, 4.0], 0.3)
        self.assertAlmostEqual(float(passed[0, 0]), 4.0)
        self.assertEqual(len(explore.passage_ages(grid, [], [], 0.3)), 8)


if __name__ == '__main__':
    unittest.main()
