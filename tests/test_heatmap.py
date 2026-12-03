"""Heat map of what needs a look (viewer/heatmap.py)."""
import base64
import math
import unittest

import numpy as np

from viewer.heatmap import CELL_M, EDGE_M, HEIGHT_STEP_M, LEVELS, SCAN_STEP, TOP_M, Heatmap, field
from viewer.stream_worker import RobotWorker


def scan(*xy, z=0.0):
    """Points of one scan: returns at the places `xy`, at height z."""
    return np.array([[x, y, z] for x, y in xy])


def room(half=3.0, step=0.05, z=0.5):
    """Returns from the four walls of a square room around the origin."""
    side = np.arange(-half, half+step/2, step)
    edge = np.full(len(side), half)
    walls = [(side, edge), (side, -edge), (edge, side), (-edge, side)]
    return np.vstack([np.column_stack((x, y, np.full(len(side), z))) for x, y in walls])


def taken(heat, *scans, floor_z=None, sensor=None, now=0.0):
    """Take `scans` in as if each were the one scan in SCAN_STEP that is."""
    for points in scans:
        heat.scans = 0
        heat.measure(points, floor_z, sensor, now)


def picture(heat, now=0.0):
    """(levels, heights in metres) of a snapshot as arrays [row j, column i], and the snapshot."""
    answer = heat.snapshot(now)
    shape = (answer['height'], answer['width'])
    levels = np.frombuffer(base64.b64decode(answer['levels']), dtype=np.uint8).reshape(shape)
    steps = np.frombuffer(base64.b64decode(answer['heights']), dtype=np.uint8).reshape(shape)
    return levels, answer['z0']+steps*answer['z_step_m'], answer


def level_at(heat, x, y, now=0.0):
    levels, _, answer = picture(heat, now)
    return int(levels[int(math.floor(y/CELL_M))-answer['j0'], int(math.floor(x/CELL_M))-answer['i0']])


class HeatmapTests(unittest.TestCase):
    def test_a_place_just_seen_is_cold_then_warms_up(self):
        heat = Heatmap(time_s=100.0)
        taken(heat, scan((0.1, 0.1)), now=50.0)
        self.assertEqual(level_at(heat, 0.1, 0.1, now=50.0), 1)
        after_one_time = level_at(heat, 0.1, 0.1, now=150.0)                # 63 % of the way
        self.assertAlmostEqual(after_one_time, 1+(1-math.exp(-1))*(LEVELS-1), delta=1)
        self.assertLess(after_one_time, level_at(heat, 0.1, 0.1, now=350.0))
        self.assertEqual(level_at(heat, 0.1, 0.1, now=5000.0), LEVELS)      # left alone: full heat

    def test_a_new_look_cools_the_place_again(self):
        heat = Heatmap(time_s=100.0)
        taken(heat, scan((0.1, 0.1), (2.1, 0.1)), now=0.0)
        taken(heat, scan((0.1, 0.1)), now=300.0)
        self.assertEqual(level_at(heat, 0.1, 0.1, now=300.0), 1)
        self.assertGreater(level_at(heat, 2.1, 0.1, now=300.0), 200)        # the other one kept warming up

    def test_a_clock_that_goes_back_does_not_heat_anything(self):
        heat = Heatmap()
        taken(heat, scan((0.1, 0.1)), now=100.0)
        self.assertEqual(level_at(heat, 0.1, 0.1, now=40.0), 1)

    def test_the_ground_the_rays_crossed_is_seen_up_to_what_stops_them(self):
        heat = Heatmap()
        taken(heat, room(half=3.0), sensor=(0.1, 0.1, 0.7), floor_z=0.0)
        self.assertEqual(level_at(heat, 1.6, -1.1), 1)                      # inside the room: seen
        self.assertEqual(level_at(heat, -2.6, 2.6), 1)
        self.assertEqual(level_at(heat, 3.6, 0.1), LEVELS)                  # behind the wall: never seen
        i, j = heat.cells()
        self.assertLessEqual(float(np.abs((i+0.5)*CELL_M).max()), 3.0+CELL_M)   # nothing seen through a wall

    def test_what_stands_in_the_way_hides_the_ground_behind_it(self):
        heat = Heatmap()
        person = np.array([[1.0, y, 1.0] for y in np.arange(-0.3, 0.31, 0.05)])
        taken(heat, np.vstack([room(half=4.0), person]), sensor=(0.1, 0.1, 0.7), floor_z=0.0)
        self.assertEqual(level_at(heat, 0.6, 0.1), 1)                       # between the lidar and the person
        # the farthest return of a direction bounds the look: rays pass above and beside a person
        self.assertEqual(level_at(heat, 2.6, 0.1), 1)
        taken(heat, person, sensor=(0.1, 0.1, 0.7), floor_z=0.0, now=500.0)  # later the person alone answers
        self.assertEqual(level_at(heat, 0.6, 0.1, now=500.0), 1)
        self.assertGreater(level_at(heat, 2.6, 0.1, now=500.0), 200)        # behind them: no longer seen

    def test_a_look_counts_up_to_its_range_only(self):
        heat = Heatmap(range_m=4.0)
        taken(heat, room(half=8.0), sensor=(0.1, 0.1, 0.7), floor_z=0.0)
        self.assertEqual(level_at(heat, 3.1, 0.1), 1)
        self.assertEqual(level_at(heat, 4.6, 0.1), LEVELS)                  # in the open but too far: unknown
        with self.assertRaises(IndexError):                                # far from anything seen: not shown,
            level_at(heat, 8.1, 0.1)                                       # even the wall that answered
        i, j = heat.cells()
        self.assertLessEqual(float(np.hypot((i+0.5)*CELL_M-0.1, (j+0.5)*CELL_M-0.1).max()), 4.0+CELL_M)

    def test_never_seen_is_at_full_heat_around_what_was_seen(self):
        heat = Heatmap()
        taken(heat, scan((0.1, 0.1)))
        levels, _, answer = picture(heat)
        edge = int(math.ceil(EDGE_M/CELL_M))
        self.assertEqual(levels.shape, (2*edge+1, 2*edge+1))
        self.assertEqual(int(levels[edge, edge]), 1)
        self.assertEqual(int(levels[edge, 0]), LEVELS)                      # EDGE_M away, straight
        self.assertEqual(int(levels[0, 0]), 0)                              # farther, in the corner
        self.assertEqual((answer['i0'], answer['j0']), (-edge, -edge))

    def test_a_pocket_enclosed_by_seen_ground_is_hot_whatever_its_size(self):
        heat = Heatmap()
        ring = [(x, y) for x in np.arange(-5.0, 5.01, 0.2) for y in np.arange(-5.0, 5.01, 0.2)
                if max(abs(x), abs(y)) > 4.0]
        taken(heat, scan(*ring))
        self.assertEqual(level_at(heat, 0.1, 0.1), LEVELS)                  # 4 m from anything seen

    def test_what_is_far_above_the_floor_is_left_out(self):
        heat = Heatmap()
        ceiling = np.array([[0.1, 0.1, 0.5+TOP_M+0.1], [2.1, 0.1, 6.0]])
        taken(heat, np.vstack([scan((0.1, 0.1), z=0.5), ceiling]), floor_z=0.5)
        self.assertEqual(len(heat.keys), 1)
        taken(heat, ceiling)                                               # floor unknown: everything counts
        self.assertEqual(len(heat.keys), 2)

    def test_a_cell_is_drawn_at_its_lowest_return_or_at_the_floor(self):
        heat = Heatmap()
        taken(heat, np.array([[0.1, 0.1, 1.2], [0.1, 0.1, 0.3]]), scan((0.1, 0.1), z=0.8), scan((0.1, 0.1), z=0.1))
        self.assertAlmostEqual(float(heat.heights[0]), 0.1, places=5)
        heat = Heatmap()
        taken(heat, room(half=2.0, z=1.5), sensor=(0.1, 0.1, 1.0), floor_z=0.2)
        _, heights, answer = picture(heat)
        self.assertAlmostEqual(heights[-answer['j0'], -answer['i0']], 0.2, delta=HEIGHT_STEP_M)   # under the rays
        self.assertAlmostEqual(heights[-answer['j0'], 8-answer['i0']], 1.5, delta=HEIGHT_STEP_M)  # the wall
        beyond = int(math.floor(2.6/CELL_M))
        self.assertAlmostEqual(heights[-answer['j0'], beyond-answer['i0']], 1.5, delta=HEIGHT_STEP_M)  # as its neighbour

    def test_the_cells_stay_sorted_scan_after_scan(self):
        heat = Heatmap()
        taken(heat, scan((0.1, 0.1), (2.1, 0.1)), scan((0.1, 0.1), (-0.1, 0.1)), scan((0.1, 0.1)))
        i, j = heat.cells()
        self.assertEqual(sorted(zip(i.tolist(), j.tolist())), [(-1, 0), (0, 0), (8, 0)])
        self.assertTrue((np.diff(heat.keys) > 0).all())                    # the next scan finds them

    def test_one_scan_in_a_few_is_taken_in(self):
        heat = Heatmap()
        for k in range(2*SCAN_STEP):
            heat.measure(scan((0.1, 0.1)), now=float(k))
        self.assertEqual(heat.seen.tolist(), [float(SCAN_STEP)])           # scans 0 and SCAN_STEP

    def test_invalid_points_and_an_empty_scan_are_left_out(self):
        heat = Heatmap()
        taken(heat, np.array([[math.nan, 0.0, 0.0], [0.1, 0.1, 0.0]]), np.zeros((0, 3)))
        self.assertEqual(len(heat.keys), 1)
        self.assertIsNone(Heatmap().snapshot())

    def test_a_copy_does_not_follow_the_next_scans(self):
        heat = Heatmap(time_s=30.0, range_m=6.0)
        taken(heat, scan((0.1, 0.1)))
        frozen = heat.copy()
        taken(heat, scan((0.1, 0.1), (3.1, 0.1)), now=9.0)
        self.assertEqual((len(frozen.keys), frozen.seen.tolist()), (1, [0.0]))
        self.assertEqual((frozen.time_s, frozen.range_m), (30.0, 6.0))


class FieldTests(unittest.TestCase):
    def test_ring_between_the_lowest_beam_and_the_range_of_a_look(self):
        patrol = dict(sensor_height_m=0.74, lowest_ring_deg=-15, cache_radius_m=30)
        self.assertEqual(field(patrol, [1.0, 2.0, 0.84], 10.0),
                         dict(x=1.0, y=2.0, z=0.1, inner_m=2.76, outer_m=10.0))

    def test_unknown_sensor_or_settings(self):
        self.assertIsNone(field(dict(sensor_height_m=0.74), None))
        self.assertEqual(field({}, [1.0, 2.0, 0.5]), dict(x=1.0, y=2.0, z=0.5, inner_m=None, outer_m=None))


class WorkerTests(unittest.TestCase):
    def test_robot_reset_and_reanchor_drop_its_obsolete_cells(self):
        config = dict(id='test', name='Test', color='#fff', frame='odom', base_frame='base', heat_time_s=45)
        worker = RobotWorker(config, None)
        try:
            self.assertEqual(worker.heat_snapshot(), dict(epoch=0, heat=None, field=None))
            worker.heatmap.measure(scan((0.3, 0.3)))
            worker.sensor = [0.0, 0.0, 0.7]
            answer = worker.heat_snapshot()
            edge = int(math.ceil(EDGE_M/CELL_M))
            self.assertEqual((answer['heat']['width'], answer['heat']['height']), (2*edge+1, 2*edge+1))
            self.assertEqual((answer['heat']['time_s'], answer['heat']['range_m']), (45.0, 10.0))
            self.assertEqual((answer['field']['z'], answer['field']['outer_m']), (0.7, 10.0))
            worker.reanchor(np.eye(4), 'test reanchor')
            self.assertEqual(worker.heat_snapshot(), dict(epoch=0, heat=None, field=None))
            worker.heatmap.measure(scan((0.3, 0.3)))
            worker.restart()
            self.assertEqual(worker.heat_snapshot(), dict(epoch=1, heat=None, field=None))
        finally:
            worker.stop()


if __name__ == '__main__':
    unittest.main()
