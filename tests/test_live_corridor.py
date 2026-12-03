"""The live check of a car-like robot: the corridor that follows its route, and the marks
laid where returns stayed in its way."""
import math
import threading
from types import SimpleNamespace
import unittest

import numpy as np

from exploration import car, explore
from exploration.car_planner import FORWARD, arc_end

AXLE_TO_CENTRE_M = 0.325
TURN_RADIUS_M = 1.6
START_M = 0.55               # as car_blocked takes it for the Patrol: its radius less 0.1 m
HALF_WIDTH_M = 0.4225        # half the Patrol's width plus its 0.05 m of safety
REACH_M = 1.19               # how far the check looks at 0.4 m/s
BODY = dict(robot_radius_m=0.65, body_radius_m=0.40, safety_m=0.05, max_slope_deg=None,
            max_step_m=0.10, height_m=1.3, width_m=0.745)


def route(curvature, length_m, step_m=0.25):
    """Rear axle poses (x, y, yaw, gear) of one arc driven forwards from the origin."""
    poses = [(0.0, 0.0, 0.0, FORWARD)]
    x, y, yaw = 0.0, 0.0, 0.0
    for _ in range(int(round(length_m/step_m))):
        x, y, yaw = arc_end(x, y, yaw, curvature, step_m)
        poses.append((x, y, yaw, FORWARD))
    return poses


def follower_on(poses):
    """A follower of `poses` and the pose of the middle of the robot at their start."""
    follower = car.Follower(poses, 1.35, AXLE_TO_CENTRE_M)
    return follower, (AXLE_TO_CENTRE_M, 0.0, 0.0)


def post(x, y, height_m=0.8):
    """Returns of a thin post standing at (x, y): rows x, y, z, class (0: not ground)."""
    heights = np.arange(0.2, height_m, 0.1)
    rows = np.zeros((len(heights), 4), dtype=np.float32)
    rows[:, 0], rows[:, 1], rows[:, 2] = x, y, heights
    return rows


def hits(follower, pose, cloud):
    poses = follower.poses_ahead(*pose, REACH_M-START_M, explore.CORRIDOR_STEP_M)
    return explore.returns_on_the_route(cloud, 0.0, pose, FORWARD, START_M, poses, HALF_WIDTH_M,
                                        explore.body_band(BODY))


def straight_hits(pose, cloud):
    return explore.returns_in_the_way(cloud, 0.0, pose, FORWARD, START_M, REACH_M, HALF_WIDTH_M,
                                      explore.body_band(BODY))


class PosesAheadTests(unittest.TestCase):
    def test_a_straight_leg_gives_poses_straight_ahead(self):
        follower, pose = follower_on(route(0.0, 3.0))
        poses = follower.poses_ahead(*pose, 0.64, 0.1)
        xs = [pose[0]]+[x for x, _, _ in poses]
        self.assertLess(max(np.diff(xs)), 0.1+1e-9)     # never more than a step apart
        self.assertGreater(min(np.diff(xs)), 0.0)
        self.assertAlmostEqual(poses[-1][0], pose[0]+0.64, places=6)
        self.assertAlmostEqual(poses[-1][1], 0.0, places=6)

    def test_a_bend_turns_the_poses_with_it(self):
        follower, pose = follower_on(route(1/TURN_RADIUS_M, 3.0))
        poses = follower.poses_ahead(*pose, 0.64, 0.1)
        self.assertAlmostEqual(poses[-1][2], 0.64/TURN_RADIUS_M, places=6)
        self.assertGreater(poses[-1][1], 0.1)            # the middle has gone to the left

    def test_the_poses_end_with_the_leg(self):
        follower, pose = follower_on(route(0.0, 0.25))
        poses = follower.poses_ahead(*pose, 0.64, 0.1)
        self.assertAlmostEqual(poses[-1][0], pose[0]+0.25, places=6)

    def test_they_start_from_the_robot_not_from_the_route(self):
        follower, pose = follower_on(route(0.0, 3.0))
        beside = (pose[0], 0.06, 0.0)                    # 6 cm to the left of its route
        poses = follower.poses_ahead(*beside, 0.3, 0.1)
        self.assertAlmostEqual(poses[-1][1], 0.06, places=6)


class CorridorTests(unittest.TestCase):
    def test_on_a_straight_route_it_is_the_straight_corridor(self):
        follower, pose = follower_on(route(0.0, 3.0))
        random = np.random.default_rng(3)
        cloud = np.zeros((4000, 4), dtype=np.float32)
        cloud[:, 0] = random.uniform(-1.0, 2.5, len(cloud))
        cloud[:, 1] = random.uniform(-1.5, 1.5, len(cloud))
        cloud[:, 2] = random.uniform(0.0, 1.6, len(cloud))
        on_route = hits(follower, pose, cloud)
        straight = straight_hits(pose, cloud)
        # the last body is laid on a 0.1 m step: the two differ by a few mm at the far end
        ahead = on_route[:, 0]-pose[0]
        self.assertGreater(len(straight), 20)
        self.assertLessEqual(abs(len(on_route)-len(straight)), 0.02*len(straight))
        self.assertLess(ahead.max(), REACH_M+0.01)
        self.assertGreater(ahead.min(), START_M)

    def test_a_handrail_outside_the_bend_does_not_stop_the_robot(self):
        # turning left at full route curvature; a post 1.1 m ahead, 0.35 m to the right:
        # in the straight box, yet the body turns away from it
        follower, pose = follower_on(route(1/TURN_RADIUS_M, 3.0))
        cloud = post(pose[0]+1.1, -0.35)
        self.assertGreaterEqual(len(straight_hits(pose, cloud)), 3)
        self.assertEqual(len(hits(follower, pose, cloud)), 0)

    def test_what_stands_inside_the_bend_does(self):
        # 0.9 m ahead and 0.55 m to the left: outside the straight box, on the body's way
        follower, pose = follower_on(route(1/TURN_RADIUS_M, 3.0))
        cloud = post(pose[0]+0.9, 0.55)
        self.assertEqual(len(straight_hits(pose, cloud)), 0)
        self.assertGreaterEqual(len(hits(follower, pose, cloud)), 3)

    def test_beyond_the_end_of_the_leg_nothing_is_in_the_way(self):
        # the leg ends 0.25 m ahead: a wall 0.9 m ahead is not where the robot goes
        follower, pose = follower_on(route(0.0, 0.25))
        cloud = post(pose[0]+1.1, 0.0)
        self.assertGreaterEqual(len(straight_hits(pose, cloud)), 3)
        self.assertEqual(len(hits(follower, pose, cloud)), 0)
        closer = post(pose[0]+0.7, 0.0)
        self.assertGreaterEqual(len(hits(follower, pose, closer)), 3)

    def test_ground_and_what_is_too_low_or_too_high_do_not_count(self):
        follower, pose = follower_on(route(0.0, 3.0))
        cloud = post(pose[0]+0.9, 0.0)
        cloud[:, 3] = explore.GROUND_CLASS
        self.assertEqual(len(hits(follower, pose, cloud)), 0)
        low = post(pose[0]+0.9, 0.0)
        low[:, 2] = 0.05
        high = post(pose[0]+0.9, 0.0)
        high[:, 2] = 1.5
        self.assertEqual(len(hits(follower, pose, np.vstack([low, high]))), 0)


class Stand:
    """Stands in for a robot's worker and its source: a pose, a scan and a clock."""

    def __init__(self):
        self.config = dict(id='patrol')
        self.source = self
        self.state_lock = threading.Lock()
        self.cache = SimpleNamespace(ground_at=lambda points, reach: np.zeros(len(points)))
        self.pose = (0.0, 0.0, 0.3, 0.0)
        self.scan_bytes = b''
        self.scan_stamp = None

    def latest_pose(self):
        return (*self.pose, self.scan_stamp or 0.0, 0.0)

    def see(self, cloud, stamp):
        self.scan_bytes = np.ascontiguousarray(cloud, dtype=np.float32).tobytes()
        self.scan_stamp = stamp


class MarkTests(unittest.TestCase):
    def setUp(self):
        self.stand = Stand()
        fleet = explore.Explorer.__new__(explore.Explorer)
        fleet.proxies, fleet.ordered, fleet.placed = {}, set(), {}    # no robot driven elsewhere
        fleet.doubted = {}                                   # no map received from another Optimus
        fleet.tasks = {'patrol': SimpleNamespace(worker=self.stand, body=BODY)}
        fleet.blocked = []
        self.fleet = fleet
        self.floor = np.array([[3.0, 0.0, 0.0, explore.GROUND_CLASS]], dtype=np.float32)

    def test_the_marks_cover_the_returns_and_little_more(self):
        rail = np.zeros((30, 4), dtype=np.float32)
        rail[:, 0] = np.linspace(1.0, 1.3, 30)           # 0.3 m of handrail...
        rail[:, 1] = 0.40                                # ... at the edge of the corridor
        marks = explore.blocked_marks(rail, 99.0, 'patrol', (0.0, 0.0))
        self.assertLessEqual(len(marks), 5)
        reach = max(abs(mark[1]-0.40)+mark[2] for mark in marks)
        self.assertLess(reach, 0.2)                      # 0.4 m before, around their middle
        for x in rail[:, 0]:
            gaps = [math.hypot(mark[0]-x, mark[1]-0.40) for mark in marks]
            self.assertLess(min(gaps), explore.BLOCKED_MARK_M)

    def test_an_aisle_of_two_metres_stays_open_beside_the_marks(self):
        # walls at y = +1 and y = -1; marks on a handrail 0.4 m to the left of the axis:
        # the circles of the body must find room between the marks and the right wall
        rail = np.zeros((30, 4), dtype=np.float32)
        rail[:, 0], rail[:, 1] = np.linspace(1.0, 1.3, 30), 0.40
        marks = explore.blocked_marks(rail, 99.0, 'patrol', (0.0, 0.0))
        keep_out = explore.keep_out_m(BODY)
        leftmost_centre = min(mark[1]-mark[2] for mark in marks)-keep_out
        rightmost_centre = -1.0+keep_out
        self.assertGreater(leftmost_centre-rightmost_centre, 0.25)
        old_disc_edge = 0.40-0.4-keep_out                # one disc of 0.4 m on their middle
        self.assertLess(old_disc_edge-rightmost_centre, 0.15)

    def test_a_mark_goes_once_the_robot_that_laid_it_sees_the_place_empty(self):
        person = post(1.2, 0.0, 1.2)
        self.fleet.blocked = explore.blocked_marks(person, 1e12, 'patrol', (0.0, 0.0))
        self.stand.see(np.vstack([person, self.floor]), 10.0)
        self.assertEqual(len(self.fleet.marks_left(0.0)), 1)
        self.stand.see(self.floor, 11.0)                 # the person has left
        self.assertEqual(len(self.fleet.marks_left(0.0)), 1)
        self.stand.see(self.floor, 12.5)
        self.assertEqual(len(self.fleet.marks_left(0.0)), 1)   # 1.5 s: not yet
        self.stand.see(self.floor, 13.1)
        self.assertEqual(len(self.fleet.marks_left(0.0)), 0)

    def test_a_mark_stays_while_something_stands_there(self):
        box = post(1.2, 0.0, 0.5)
        self.fleet.blocked = explore.blocked_marks(box, 1e12, 'patrol', (0.0, 0.0))
        for stamp in (10.0, 13.0, 16.0):
            self.stand.see(np.vstack([box, self.floor]), stamp)
            self.assertEqual(len(self.fleet.marks_left(0.0)), 1)

    def test_a_robot_that_has_moved_away_cannot_clear_a_mark(self):
        box = post(1.2, 0.0, 0.5)
        self.fleet.blocked = explore.blocked_marks(box, 1e12, 'patrol', (0.0, 0.0))
        self.stand.pose = (-1.0, 0.0, 0.3, 0.0)          # it backed off: other rays
        for stamp in (10.0, 13.0, 16.0):
            self.stand.see(self.floor, stamp)
            self.assertEqual(len(self.fleet.marks_left(0.0)), 1)

    def test_marks_still_run_out_and_the_other_places_are_kept(self):
        box = post(1.2, 0.0, 0.5)
        self.fleet.blocked = explore.blocked_marks(box, 50.0, 'patrol', (0.0, 0.0))
        self.fleet.blocked.append((4.0, 4.0, 0.5, 80.0))         # laid by car_stuck
        self.fleet.blocked.append((6.0, 6.0, 0.5, None))         # for good
        self.stand.see(np.vstack([box, self.floor]), 10.0)
        self.assertEqual(len(self.fleet.marks_left(40.0)), 3)
        self.assertEqual(len(self.fleet.marks_left(60.0)), 2)
        self.assertEqual(len(self.fleet.marks_left(90.0)), 1)


if __name__ == '__main__':
    unittest.main()


class BlindRangeTests(unittest.TestCase):
    """How far the live check must look for a lidar that sees nothing close (seen_from_m)."""

    def worker(self, sensor, **config):
        return SimpleNamespace(config=config, sensor=sensor)

    def test_patrol_sees_later_behind_than_ahead(self):
        # the lidar 0.275 m behind the middle of a robot at (2, 1) heading along +y
        pose = (2.0, 1.0, math.pi/2)
        worker = self.worker([2.0, 0.725, 0.74], blind_range_m=0.8)
        self.assertAlmostEqual(explore.seen_from_m(worker, pose, explore.FORWARD), 0.525)
        self.assertAlmostEqual(explore.seen_from_m(worker, pose, explore.REVERSE), 1.075)

    def test_without_the_setting_or_a_scan_nothing_changes(self):
        pose = (0.0, 0.0, 0.0)
        self.assertEqual(explore.seen_from_m(self.worker([0.0, 0.0, 0.7]), pose, explore.REVERSE), 0.0)
        self.assertEqual(explore.seen_from_m(self.worker(None, blind_range_m=0.8), pose, explore.REVERSE), 0.0)
