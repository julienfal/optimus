"""Coherence of the maps: registration, per-scan monitor, comparison between robots."""
import math
import unittest
import numpy as np
from perception import consistency as C
from perception.native_backend import SpatialCache
from sources import synthetic_lidar as L
from sources.demo_source import scene
from viewer.stream_worker import RobotWorker, calculate_ground, carry, moved_columns

SCENE = scene('yard')
SCENE.movers.clear()       # a still world: every disagreement comes from the frame


def scan(x, y, heading=0.0):
    origin = np.array([x, y, float(SCENE.ground_z(x, y))+0.9])
    rotation = L.yaw_matrix(heading)
    sensor, _ = L.cast(SCENE, origin, rotation, 0.0, columns=360)
    return sensor, rotation, origin


def drive(count, start=(-6.0, 0.0), step=0.15):
    return [scan(start[0]+step*k, start[1]) for k in range(count)]


class Replay:
    """What RobotWorker.finish does, without threads: review, correct, insert."""

    def __init__(self, cell=0.25):
        self.cache, self.monitor = SpatialCache(dict(elevation_cell_m=cell)), C.Monitor({})
        self.frame, self.held, self.notes, self.stamp = np.eye(4), 0, [], 0.0

    def feed(self, sensor, rotation, origin, jump=None, elapsed=0.1):
        self.stamp += elapsed
        points = sensor @ rotation.T+origin
        ground, _ = calculate_ground(points, origin, {})
        pose = [origin[0], origin[1], origin[2]-0.45, 0.0]
        move = self.frame if jump is None else self.frame @ jump
        points, rotation, origin, pose = carry(move, points, rotation, origin, pose)
        verdict, fix, text = self.monitor.review(self.cache, points, ground, pose, self.stamp)
        if verdict == 'correct':
            points, rotation, origin, pose = carry(fix, points, rotation, origin, pose)
            self.frame = fix @ self.frame
            self.notes.append(text)
        elif verdict in ('hold', 'reset'):
            self.held += 1
            self.notes.append(verdict)
            return verdict
        self.cache.update(points, sensor, ground, rotation, origin, self.stamp)
        return verdict

    def obstacles(self):
        return int((self.cache.columns()[:, 4] >= 3).sum())


FLOOR_CELL = 0.125


def bare_floor(a=0.0, b=0.0, c=0.0, half_width=32):
    """Elevation columns of a bare floor 16 m long, lying a·x+b·y+c under the level."""
    i, j = np.meshgrid(np.arange(-64, 64), np.arange(-half_width, half_width))
    rows = np.zeros((i.size, 12), dtype=np.float32)
    rows[:, 0], rows[:, 1] = i.ravel(), j.ravel()
    x, y = (rows[:, 0]+0.5)*FLOOR_CELL, (rows[:, 1]+0.5)*FLOOR_CELL
    rows[:, 2] = rows[:, 5] = -(a*x+b*y+c)
    rows[:, 3] = 10
    return rows


class FloorTests(unittest.TestCase):
    """Two maps of one floor, by two robots: the odometry frame of one is not level
    (2.6 degrees between the Scout and the Patrol, 3 Dec 2026)."""

    def test_a_tilted_floor_is_found_and_brought_back(self):
        level = bare_floor()
        tilted = bare_floor(a=math.tan(math.radians(1.6)), b=math.tan(math.radians(2.5)), c=0.06)
        tilted[::37, 2] += 0.4                              # a few things taken for the floor
        floor = C.floor_gap(level, tilted, FLOOR_CELL)
        self.assertAlmostEqual(floor['tilt_deg'], 2.97, delta=0.05)
        self.assertGreater(floor['worst_m'], 0.25)          # one cell in ten is more than 0.25 m off
        move = C.level(floor)
        back = moved_columns(tilted, move, FLOOR_CELL)
        back[:, :2] = np.floor(back[:, :2]/FLOOR_CELL)
        after = C.floor_gap(level, back, FLOOR_CELL)
        self.assertLess(after['worst_m'], 0.02)
        self.assertIsNone(C.level(after))

    def test_floors_that_agree_within_a_few_centimetres_are_left_alone(self):
        self.assertIsNone(C.level(C.floor_gap(bare_floor(), bare_floor(c=0.03), FLOOR_CELL)))
        self.assertIsNone(C.level(C.floor_gap(bare_floor(), bare_floor()[:100], FLOOR_CELL)))   # too little in common

    def test_a_narrow_strip_tells_a_lift_but_no_tilt(self):
        strip = C.floor_gap(bare_floor(half_width=4), bare_floor(a=0.04, c=0.2, half_width=4), FLOOR_CELL)
        self.assertIsNone(strip['plane'])
        self.assertAlmostEqual(C.level(strip)[2, 3], 0.2, delta=0.02)

    def test_two_maps_with_no_obstacle_in_common_are_still_levelled(self):
        found = C.compare(bare_floor(), bare_floor(a=0.03, b=-0.02), (0.0, 0.0), FLOOR_CELL)
        self.assertEqual(found['state'], 'offset')
        self.assertAlmostEqual(found['tilt_deg'], math.degrees(math.atan(math.hypot(0.03, 0.02))), delta=0.05)
        self.assertEqual(C.compare(bare_floor(), bare_floor(), (0.0, 0.0), FLOOR_CELL)['state'], 'unknown')


class RegisterTests(unittest.TestCase):
    def test_recovers_a_shift_and_a_rotation(self):
        replay = Replay()
        for frame in drive(25):
            replay.feed(*frame)
        reference = C.cells_of(replay.cache.columns())
        sensor, rotation, origin = scan(-2.0, 0.0)
        points = sensor @ rotation.T+origin
        ground, _ = calculate_ground(points, origin, {})
        for shift_x, shift_y, degrees in ((0, 0, 0), (0.8, -0.5, 6), (-2.0, 1.5, -9)):
            jump = C.about(math.radians(degrees), origin[:2], (shift_x, shift_y))
            moved = points @ jump[:3, :3].T+jump[:3, 3]
            centre = (jump @ [origin[0], origin[1], 0, 1])[:2]
            found = C.register(*reference, C.body_points(moved, ground, origin[2]), centre)
            self.assertGreater(found['match'], 0.8)
            left = C.describe(C.about(found['yaw'], found['centre'], (found['dx'], found['dy'])) @ jump)
            self.assertLess(left[0], 0.2, (shift_x, shift_y, degrees))
            self.assertLess(abs(left[1]), 1.0)
        replay.cache.close()

    def test_nothing_to_compare_gives_no_answer(self):
        empty = np.zeros((0, 2), dtype=np.int32)
        self.assertIsNone(C.register(empty, empty, np.zeros((500, 2)), (0, 0)))


def columns_of(points, cell=0.25):
    """An elevation column table whose obstacle cells are those of `points` (N×2, metres)."""
    cells = np.unique(np.floor(np.asarray(points)/cell).astype(np.int32), axis=0)
    table = np.zeros((len(cells), 9), dtype=np.float32)
    table[:, :2] = cells
    table[:, 3], table[:, 4] = 10, 5
    return table


def wall(a, b, step=0.1):
    count = int(math.dist(a, b)/step)+1
    return np.linspace(a, b, count)


class LocateTests(unittest.TestCase):
    """A robot's place on another robot's map, when nobody has measured it."""

    def hall(self):
        # A hall of 12 m by 7 m with a recess, a pillar and a crate: nothing looks the same turned round.
        parts = [wall((0, 0), (12, 0)), wall((12, 0), (12, 7)), wall((12, 7), (5, 7)), wall((5, 7), (5, 9)),
                 wall((5, 9), (0, 9)), wall((0, 9), (0, 0)), wall((3, 3), (3.6, 3)), wall((3.6, 3), (3.6, 3.6)),
                 wall((8, 4.5), (9.5, 4.5)), wall((9.5, 4.5), (9.5, 5.2))]
        return np.vstack(parts)

    def seen_from(self, points, yaw, x, y):
        """The same points in the frame of a robot whose odometry started at (x, y), turned by `yaw`."""
        c, s = math.cos(yaw), math.sin(yaw)
        return (points-[x, y]) @ np.array([[c, -s], [s, c]])

    def test_the_place_is_found_at_any_heading_without_a_first_guess(self):
        hall = self.hall()
        for degrees, start in ((140.0, (7.0, 2.0)), (-35.0, (2.5, 6.0)), (180.0, (9.0, 3.0))):
            yaw = math.radians(degrees)
            other = columns_of(self.seen_from(hall, yaw, *start))
            # The other robot is taken to stand on the reference robot, at (4, 2): 3 to 5 m from the truth.
            guess = C.about(0.0, (0.0, 0.0), (4.0, 2.0))
            found = C.locate(columns_of(hall), other, guess, (4.0, 2.0))
            self.assertIsNotNone(found['move'], (degrees, found))
            self.assertGreater(found['match'], 0.8)
            self.assertLess(found['second'], found['match']-C.LOCATE_MARGIN)
            move = found['move']
            self.assertAlmostEqual(math.remainder(math.atan2(move[1, 0], move[0, 0])-yaw, 2*math.pi), 0.0, delta=math.radians(1.5))
            np.testing.assert_allclose(move[:2, 3], start, atol=0.3)     # where its odometry started, on the map

    def test_a_hall_that_looks_the_same_turned_round_gives_no_place(self):
        square = np.vstack([wall((0, 0), (12, 0)), wall((12, 0), (12, 12)), wall((12, 12), (0, 12)), wall((0, 12), (0, 0))])
        other = columns_of(self.seen_from(square, math.radians(20.0), 6.0, 6.0))
        found = C.locate(columns_of(square), other, C.about(0.0, (0.0, 0.0), (6.0, 6.0)), (6.0, 6.0))
        self.assertIsNone(found['move'])
        self.assertGreater(found['second'], found['match']-C.LOCATE_MARGIN)

    def test_maps_with_little_in_common_or_too_small_give_no_place(self):
        hall = self.hall()
        elsewhere = np.vstack([wall((0, 0), (14, 3)), wall((2, 5), (5, 16)), wall((7, 6), (15, 7.5)), wall((1, 3), (-6, 9))])
        found = C.locate(columns_of(hall), columns_of(elsewhere), np.eye(4), (4.0, 2.0))
        self.assertIsNone(found['move'])
        self.assertIsNone(C.locate(columns_of(hall), columns_of(hall[:60]), np.eye(4), (4.0, 2.0)))

    # A gallery whose posts come back every 1.5 m: seen from inside, it is the same 1.5 m
    # further (the balustrade of the hall, 4 Dec 2026: 95 % at two places, no place kept).
    PATROL, SCOUT, SCOUT_YAW = (10.2, 2.4), (13.6, 1.0), math.radians(150.0)

    def gallery(self):
        parts = [wall((0, 0), (30, 0)), wall((0, 6), (30, 6)), wall((0, 0), (0, 6)), wall((30, 0), (30, 6))]
        for k in range(1, 20):
            parts.append(wall((1.5*k-0.1, 4.0), (1.5*k+0.1, 4.0)))
        return np.vstack(parts)

    def body(self, at, length=0.9, width=0.7):
        """The outline of a robot standing at `at`, as a LiDAR finds it."""
        x, y = at
        a, b = length/2, width/2
        return np.vstack([wall((x-a, y-b), (x+a, y-b)), wall((x+a, y-b), (x+a, y+b)),
                          wall((x+a, y+b), (x-a, y+b)), wall((x-a, y+b), (x-a, y-b))])

    def seen_now(self, points):
        """A column table where everything is found at this moment, walls included."""
        table = columns_of(points)
        table[:, 7] = 5
        return table

    def gallery_maps(self, patrol_sees=(), scout_sees=()):
        """(map of the Patrol, map of the Scout in its own frame, first guess): the Scout
        knows the gallery 8 m around; each map also holds the bodies listed, where they stand."""
        gallery = self.gallery()
        around = gallery[np.hypot(gallery[:, 0]-self.SCOUT[0], gallery[:, 1]-self.SCOUT[1]) < 8.0]
        mine = np.vstack([gallery]+[self.body(at) for at in patrol_sees])
        theirs = np.vstack([around]+[self.body(at) for at in scout_sees])
        other = self.seen_now(self.seen_from(theirs, self.SCOUT_YAW, *self.SCOUT))
        return self.seen_now(mine), other, C.about(0.0, (0.0, 0.0), self.PATROL)

    def test_a_gallery_that_repeats_gives_no_place_by_the_maps_alone(self):
        mine, other, guess = self.gallery_maps()
        found = C.locate(mine, other, guess, self.PATROL)
        self.assertIsNone(found['move'])
        self.assertGreater(found['match'], 0.9)
        self.assertGreater(found['second'], found['match']-C.LOCATE_MARGIN)     # walls seen by both are no sighting

    def test_places_as_good_as_each_other_are_told_apart_by_the_robots_seeing_each_other(self):
        mine, other, guess = self.gallery_maps(patrol_sees=[self.SCOUT], scout_sees=[self.PATROL])
        found = C.locate(mine, other, guess, self.PATROL)
        self.assertIsNotNone(found['move'], found)
        self.assertTrue(found['seen'])
        move = found['move']
        self.assertAlmostEqual(math.remainder(math.atan2(move[1, 0], move[0, 0])-self.SCOUT_YAW, 2*math.pi), 0.0,
                               delta=math.radians(2.5))
        np.testing.assert_allclose(move[:2, 3], self.SCOUT, atol=0.3)
        # Without what the robots find now (a table of 7 columns), nothing tells the places apart.
        self.assertIsNone(C.locate(mine[:, :7], other[:, :7], guess, self.PATROL)['move'])

    def test_one_robot_seeing_the_other_is_not_enough(self):
        for sees in (dict(patrol_sees=[self.SCOUT]), dict(scout_sees=[self.PATROL])):
            mine, other, guess = self.gallery_maps(**sees)
            self.assertIsNone(C.locate(mine, other, guess, self.PATROL)['move'], sees)

    def test_two_places_where_the_robots_would_see_each_other_give_no_place(self):
        # Someone stands 1.5 m further along the gallery, next to each robot.
        further = (self.SCOUT[0]+1.5, self.SCOUT[1])
        behind = (self.PATROL[0]-1.5, self.PATROL[1])
        mine, other, guess = self.gallery_maps(patrol_sees=[self.SCOUT, further], scout_sees=[self.PATROL, behind])
        found = C.locate(mine, other, guess, self.PATROL)
        self.assertIsNone(found['move'], found)

    def test_robots_that_nearly_touch_still_see_each_other(self):
        # 0.85 m between their centres, as on 4 Dec 2026: the body of one must not pass for
        # what the other map holds beside the other.
        scout = (self.PATROL[0]+0.75, self.PATROL[1]-0.45)
        gallery = self.gallery()
        around = gallery[np.hypot(gallery[:, 0]-scout[0], gallery[:, 1]-scout[1]) < 8.0]
        mine = self.seen_now(np.vstack([gallery, self.body(scout, 0.5, 0.4)]))
        theirs = np.vstack([around, self.body(self.PATROL, 0.5, 0.4)])
        other = self.seen_now(self.seen_from(theirs, self.SCOUT_YAW, *scout))
        found = C.locate(mine, other, C.about(0.0, (0.0, 0.0), self.PATROL), self.PATROL)
        self.assertIsNotNone(found['move'], found)
        np.testing.assert_allclose(found['move'][:2, 3], scout, atol=0.3)

    def test_what_was_found_long_ago_is_no_sighting(self):
        mine, other, guess = self.gallery_maps(patrol_sees=[self.SCOUT], scout_sees=[self.PATROL])
        mine[:, 8] = 60.0            # the Patrol's map is a minute old everywhere
        self.assertIsNone(C.locate(mine, other, guess, self.PATROL)['move'])


class MonitorTests(unittest.TestCase):
    def run_jump(self, jump, cell=0.25):
        replay, frames = Replay(cell), drive(60)
        for frame in frames[:35]:
            self.assertEqual(replay.feed(*frame), 'accept')
        before = replay.obstacles()
        for frame in frames[35:]:
            replay.feed(*frame, jump=jump)
        return replay, before

    def test_consistent_scans_are_never_corrected(self):
        replay, _ = self.run_jump(None)
        self.assertEqual((replay.notes, replay.held), ([], 0))
        np.testing.assert_array_equal(replay.frame, np.eye(4))
        replay.cache.close()

    def test_frame_jump_is_corrected_instead_of_stacking_a_second_world(self):
        jump = C.motion(math.radians(7), 0.9, -0.6, 0.4)       # odometry restarted elsewhere
        replay, before = self.run_jump(jump)
        left = C.describe(replay.frame @ jump)
        self.assertLess(left[0], 0.25)
        self.assertLess(abs(left[1]), 1.5)
        self.assertLess(abs(left[2]), 0.08)
        self.assertLessEqual(replay.held, 2)       # the two scans that confirmed it
        self.assertLess(replay.obstacles(), before*1.6)          # one world, grown a little by the drive
        replay.cache.close()

    def test_the_check_is_the_same_on_cells_of_an_eighth_of_a_metre(self):
        """The Patrol maps in cells of 0.125 m: the check runs on its own cells of 0.25 m."""
        replay, _ = self.run_jump(None, cell=0.125)
        self.assertEqual((replay.notes, replay.held), ([], 0))
        replay.cache.close()
        jump = C.motion(math.radians(7), 0.9, -0.6, 0.4)
        replay, _ = self.run_jump(jump, cell=0.125)
        left = C.describe(replay.frame @ jump)
        self.assertLess(left[0], 0.25)
        self.assertLess(abs(left[1]), 1.5)
        self.assertLessEqual(replay.held, 2)
        replay.cache.close()

    def test_one_odd_scan_changes_nothing(self):
        # A jolt: a single sweep 2 m and 6° off, then the robot is back where it was.
        replay, frames = Replay(), drive(60)
        for frame in frames[:35]:
            replay.feed(*frame)
        self.assertEqual(replay.feed(*frames[35], jump=C.motion(math.radians(6), 2.0, -1.0, 0.4)), 'hold')
        for frame in frames[36:]:
            self.assertEqual(replay.feed(*frame), 'accept')
        np.testing.assert_array_equal(replay.frame, np.eye(4))
        replay.cache.close()

    def test_height_jump_alone(self):
        replay, _ = self.run_jump(C.motion(z=-0.5))
        self.assertAlmostEqual(replay.frame[2, 3], 0.5, delta=0.06)
        self.assertLess(C.describe(replay.frame)[0], 0.05)
        replay.cache.close()

    def test_robot_moved_within_the_same_frame_keeps_its_map(self):
        replay, frames = Replay(), drive(60)
        for frame in frames[:30]:
            replay.feed(*frame)
        self.assertEqual(replay.feed(*frames[59], elapsed=0.1), 'accept')   # 4 m away, 0.1 s later
        self.assertEqual(replay.notes, [])
        replay.cache.close()

    def test_scan_that_fits_nowhere_is_held_then_the_map_is_rebuilt(self):
        replay = Replay()
        replay.monitor.patience = 4
        for frame in drive(30):
            replay.feed(*frame)
        # Same place according to the odometry, but upside down heights and another world.
        sensor, rotation, origin = scan(20.0, -2.0, 2.0)
        verdicts = [replay.feed(sensor, rotation, origin+[0, 0, 0.6], jump=C.motion(0, -22.0, 2.0, 0)) for _ in range(4)]
        self.assertEqual(verdicts, ['hold', 'hold', 'hold', 'reset'])
        replay.cache.close()


class FleetTests(unittest.TestCase):
    def build(self, start, alignment=None):
        cache, stamp = SpatialCache({}), 0.0
        for sensor, rotation, origin in drive(22, start):
            stamp += 0.1
            points = sensor @ rotation.T+origin
            ground, _ = calculate_ground(points, origin, {})
            if alignment is not None:
                points, rotation, origin, _ = carry(alignment, points, rotation, origin, [0, 0, 0, 0])
            cache.update(points, sensor, ground, rotation, origin, stamp)
        return cache

    def test_misplaced_map_is_found_and_moved_onto_the_other(self):
        first = self.build((-6.0, 0.5))
        wrong = C.motion(math.radians(5), 1.0, -0.7, 0.3)
        worker = RobotWorker(dict(id='b', name='B', color='#fff', frame='odom', base_frame='base'), None)
        with worker.cache_lock:           # its snapshot thread reads the cache
            worker.cache.close()
            worker.cache = self.build((-4.0, -2.5), wrong)
        self.assertEqual(C.compare(first.columns(), self.build((-4.0, -2.5)).columns(), (-2.0, -2.5))['state'], 'ok')
        found = C.compare(first.columns(), worker.cache.columns(), (wrong @ [-2.0, -2.5, 0, 1])[:2])
        self.assertEqual(found['state'], 'offset')
        left = C.describe(found['move'] @ wrong)
        self.assertLess(left[0], 0.25)
        self.assertLess(abs(left[1]), 1.5)
        self.assertLess(abs(left[2]), 0.1)
        points_before = len(worker.cache.snapshot()[0])
        worker.reanchor(found['move'], 'test')
        # The map was moved, not dropped (turned points may share a 5 cm voxel).
        self.assertGreater(len(worker.cache.snapshot()[0]), 0.85*points_before)
        self.assertEqual(C.compare(first.columns(), worker.cache.columns(), (-2.0, -2.5))['state'], 'ok')
        np.testing.assert_allclose(worker.frame, found['move'])
        # Reset on demand: the corrections go with the map.
        epoch = worker.epoch
        worker.reset_map()
        self.assertEqual(worker.epoch, epoch+1)
        np.testing.assert_array_equal(worker.frame, np.eye(4))
        worker.running = False
        first.close()


if __name__ == '__main__':
    unittest.main()
