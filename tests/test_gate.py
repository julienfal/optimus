"""The door crossing of exploration/gate.py, in simulation: a simulated Patrol (slow
steering, a pose read late, an odometry that drifts) and a simulated VLP-16 (16 rings,
nothing closer than 0.7 m, range noise) in front of a wall with a door of 0.865 m.

Frame of the truth: the door's axis is +x, the near face of the wall is x = 0, the wall is
WALL_M thick, the opening goes from -DOOR_M/2 to +DOOR_M/2."""
import math
import unittest
from collections import deque

import numpy as np

from exploration import car, gate
from tests.test_car import AXLE_TO_CENTRE_M, CONTROL_PERIOD_S
from tests.test_car_tracking import FULL_LOCK_RADIUS_M, POSE_LATENCY_S, WHEELBASE_M, SlowSteeringCar

DOOR_M = 0.865                   # the door of 7 Dec 2026: 0.84 to 0.89 m on the Patrol's scan
WALL_M = 0.15
LENGTH_M = 0.98
WIDTH_M = 0.745
FRONT_M = AXLE_TO_CENTRE_M + LENGTH_M / 2
REAR_M = LENGTH_M / 2 - AXLE_TO_CENTRE_M
LIDAR_AHEAD_OF_AXLE_M = AXLE_TO_CENTRE_M - 0.275
LIDAR_HEIGHT_M = 0.74
MIN_RANGE_M = 0.7
RINGS_DEG = np.arange(-15.0, 15.1, 2.0)
BAND_M = (0.10, 1.3)


def wall_segments(door_m=DOOR_M, wall_m=WALL_M):
    """The faces of the two pieces of wall, as segments (x1, y1, x2, y2)."""
    segments = []
    for side in (1, -1):
        edge = side * door_m / 2
        far = side * 6.0
        segments.append((0.0, edge, 0.0, far))            # near face
        segments.append((0.0, edge, wall_m, edge))        # the jamb, inside the opening
        segments.append((wall_m, edge, wall_m, far))      # far face
    return np.array(segments)


def scan(segments, lidar_x, lidar_y, yaw, random, noise_m=0.015):
    """Returns of a VLP-16 at the height of the body, in the lidar's frame (x ahead, y to
    the left), as rows (x, y): a ray every 0.2 degree, 16 rings."""
    azimuths = np.radians(np.arange(-110.0 + random.uniform(0.0, 0.2), 110.0, 0.2))
    dx = np.cos(azimuths + yaw)
    dy = np.sin(azimuths + yaw)
    reach = np.full(len(azimuths), np.inf)
    for x1, y1, x2, y2 in segments:
        ex, ey = x2 - x1, y2 - y1
        denominator = dx * ey - dy * ex
        with np.errstate(divide='ignore', invalid='ignore'):
            along_ray = ((x1 - lidar_x) * ey - (y1 - lidar_y) * ex) / denominator
            along_segment = ((x1 - lidar_x) * dy - (y1 - lidar_y) * dx) / denominator
        hit = (np.abs(denominator) > 1e-12) & (along_ray > 0) & (along_segment >= 0) & (along_segment <= 1)
        reach = np.where(hit & (along_ray < reach), along_ray, reach)
    rows = []
    for ring_deg in RINGS_DEG:
        ring = math.radians(ring_deg)
        distance = reach / math.cos(ring) + random.normal(0.0, noise_m, len(reach))
        flat = distance * math.cos(ring)
        height = LIDAR_HEIGHT_M + distance * math.sin(ring)
        keep = np.isfinite(reach) & (distance >= MIN_RANGE_M) & (height > BAND_M[0]) & (height < BAND_M[1])
        rows.append(np.column_stack([flat[keep] * np.cos(azimuths[keep]), flat[keep] * np.sin(azimuths[keep])]))
    return np.vstack(rows)


def clearance(x, y, yaw, door_m=DOOR_M, wall_m=WALL_M):
    """Smallest distance between the body, its rear axle at (x, y, yaw), and the wall;
    negative when the body is in the wall. The outline is sampled every 5 mm."""
    along = np.arange(-REAR_M, FRONT_M + 1e-9, 0.005)
    aside = np.arange(-WIDTH_M / 2, WIDTH_M / 2 + 1e-9, 0.005)
    outline = np.vstack([np.column_stack([along, np.full(len(along), WIDTH_M / 2)]),
                         np.column_stack([along, np.full(len(along), -WIDTH_M / 2)]),
                         np.column_stack([np.full(len(aside), FRONT_M), aside]),
                         np.column_stack([np.full(len(aside), -REAR_M), aside])])
    world_x = x + outline[:, 0] * math.cos(yaw) - outline[:, 1] * math.sin(yaw)
    world_y = y + outline[:, 0] * math.sin(yaw) + outline[:, 1] * math.cos(yaw)
    inside = (world_x >= 0) & (world_x <= wall_m) & (np.abs(world_y) >= door_m / 2)
    if inside.any():
        return -1.0
    gap_x = np.maximum(np.maximum(-world_x, world_x - wall_m), 0.0)
    gap_y = np.maximum(door_m / 2 - np.abs(world_y), 0.0)
    return float(np.hypot(gap_x, gap_y).min())


class Odometry:
    """What the robot believes its rear axle pose is: the true motion with a scale error
    and a heading drift per metre, read POSE_LATENCY_S late."""

    def __init__(self, robot, scale_error, yaw_drift_per_m):
        self.x, self.y, self.yaw = robot.x, robot.y, robot.yaw
        self.true = (robot.x, robot.y, robot.yaw)
        self.scale_error = scale_error
        self.yaw_drift_per_m = yaw_drift_per_m
        self.late = deque([self.middle()], maxlen=int(round(POSE_LATENCY_S / CONTROL_PERIOD_S)) + 1)

    def middle(self):
        return (self.x + AXLE_TO_CENTRE_M * math.cos(self.yaw), self.y + AXLE_TO_CENTRE_M * math.sin(self.yaw),
                self.yaw)

    def update(self, robot):
        dx, dy = robot.x - self.true[0], robot.y - self.true[1]
        travelled = dx * math.cos(self.true[2]) + dy * math.sin(self.true[2])
        turned = robot.yaw - self.true[2]
        self.true = (robot.x, robot.y, robot.yaw)
        self.yaw += turned + self.yaw_drift_per_m * abs(travelled)
        self.x += travelled * (1.0 + self.scale_error) * math.cos(self.yaw)
        self.y += travelled * (1.0 + self.scale_error) * math.sin(self.yaw)
        self.late.append(self.middle())


def one_crossing(seed, door_m=DOOR_M, offset_m=0.3, heading_deg=12.0):
    """One crossing started 2 to 2.5 m before the door, up to `offset_m` beside its axis and
    `heading_deg` off it. Returns (result text, least clearance met in the doorway)."""
    random = np.random.default_rng(seed)
    segments = wall_segments(door_m)
    robot = SlowSteeringCar(-random.uniform(2.0, 2.5) - FRONT_M, random.uniform(-offset_m, offset_m),
                            math.radians(random.uniform(-heading_deg, heading_deg)))
    odometry = Odometry(robot, random.choice((-1, 1)) * 0.01, random.choice((-1, 1)) * math.radians(0.5))
    crossing = gate.Crossing(WIDTH_M, LENGTH_M, AXLE_TO_CENTRE_M, FULL_LOCK_RADIUS_M, wheelbase_m=WHEELBASE_M,
                             steer_at_rest=True)
    sent = 0.0
    least = math.inf
    for step in range(4000):
        lidar_x = robot.x + LIDAR_AHEAD_OF_AXLE_M * math.cos(robot.yaw)
        lidar_y = robot.y + LIDAR_AHEAD_OF_AXLE_M * math.sin(robot.yaw)
        local = scan(segments, lidar_x, lidar_y, robot.yaw, random)
        believed_x = odometry.x + LIDAR_AHEAD_OF_AXLE_M * math.cos(odometry.yaw)
        believed_y = odometry.y + LIDAR_AHEAD_OF_AXLE_M * math.sin(odometry.yaw)
        cos_yaw, sin_yaw = math.cos(odometry.yaw), math.sin(odometry.yaw)
        points = np.column_stack([believed_x + local[:, 0] * cos_yaw - local[:, 1] * sin_yaw,
                                  believed_y + local[:, 0] * sin_yaw + local[:, 1] * cos_yaw])
        linear, angular, state = crossing.update(odometry.late[0], points, step, 'frame', CONTROL_PERIOD_S)
        if state == 'end':
            break
        if state == 'steering':
            sent = 0.0
            robot.step(0.0, angular)
        elif state == 'driving' and linear != 0.0:
            sent = car.ramp(sent, linear, 0.05, 0.08)
            robot.step(sent, angular * sent / linear)
        else:
            sent = 0.0
            robot.step(0.0, 0.0)
        odometry.update(robot)
        if robot.x + FRONT_M > -0.05 and robot.x - REAR_M < WALL_M + 0.05:
            least = min(least, clearance(robot.x, robot.y, robot.yaw, door_m))
    return crossing.text, crossing.result, least, robot.x - REAR_M > WALL_M


class GateTests(unittest.TestCase):
    def test_the_door_is_found_on_one_scan(self):
        """From 2 m before the door, 0.2 m beside its axis and 8 degrees off it (the robot
        then looks at the wall beside the door: one line alone finds nothing): the middle
        to 2 cm, the axis to 1.5 degree, the free width a little under the real one (the
        3rd return of a noisy edge lies inside it)."""
        random = np.random.default_rng(1)
        yaw = math.radians(8.0)
        lidar = (-2.6, 0.2)
        local = scan(wall_segments(), lidar[0], lidar[1], yaw, random)
        points = np.column_stack([lidar[0] + local[:, 0] * math.cos(yaw) - local[:, 1] * math.sin(yaw),
                                  lidar[1] + local[:, 0] * math.sin(yaw) + local[:, 1] * math.cos(yaw)])
        found = gate.gate_ahead(points, (lidar[0], lidar[1], yaw))
        self.assertIsNotNone(found)
        self.assertLess(abs(found['centre'][1]), 0.02)
        self.assertLess(abs(math.degrees(found['yaw'])), 1.5)
        self.assertGreater(found['width_m'], DOOR_M - 0.05)
        self.assertLess(found['width_m'], DOOR_M + 0.01)

    def test_a_wall_without_a_door_gives_nothing(self):
        random = np.random.default_rng(2)
        local = scan(np.array([(0.0, -6.0, 0.0, 6.0)]), -2.6, 0.0, 0.0, random)
        points = np.column_stack([local[:, 0] - 2.6, local[:, 1]])
        self.assertIsNone(gate.gate_ahead(points, (-2.6, 0.0, 0.0)))

    def test_crossings_never_touch_a_jamb(self):
        """Twelve crossings from 2 to 2.5 m, up to 0.3 m beside the axis and 12 degrees
        off it: the body never touches, most go through with 2 cm to spare at least, and
        the others end as a stop before the door."""
        passed = 0
        for seed in range(12):
            text, result, least, through = one_crossing(seed)
            self.assertGreaterEqual(least, 0.0, (seed, text))
            if result == 'done':
                self.assertTrue(through, (seed, text))
                self.assertGreaterEqual(least, 0.02, (seed, text))
                passed += 1
            else:
                self.assertFalse(through, (seed, text))
        self.assertGreaterEqual(passed, 11)

    def test_returns_of_the_jambs_do_not_stop_it_and_a_thing_on_the_axis_does(self):
        """The guard ahead of the bumper: returns 4 cm inside the edges of the strip, abreast
        of the door, are the jambs (seen on the real Patrol); a thing on the axis half a
        metre beyond the door stops the robot, at the second scan that shows it."""
        crossing = gate.Crossing(WIDTH_M, LENGTH_M, AXLE_TO_CENTRE_M, FULL_LOCK_RADIUS_M, wheelbase_m=WHEELBASE_M,
                                 steer_at_rest=True)
        crossing.kept = dict(centre=(0.0, 0.0), yaw=0.0, width_m=0.87)
        axle_along = -0.4 - FRONT_M                    # front bumper 0.4 m before the door
        jambs = np.array([[0.0, 0.395], [0.05, 0.395], [0.1, -0.395], [0.02, -0.39], [0.08, 0.39]])
        for stamp in range(4):
            self.assertFalse(crossing.in_the_way(jambs, axle_along, gate.FORWARD, stamp))
        thing = np.array([[0.05, 0.0], [0.06, 0.05], [0.05, -0.05], [0.07, 0.1]])
        self.assertFalse(crossing.in_the_way(thing, axle_along, gate.FORWARD, 10))     # one scan: not yet
        self.assertTrue(crossing.in_the_way(thing, axle_along, gate.FORWARD, 11))
        self.assertFalse(crossing.in_the_way(jambs, axle_along, gate.FORWARD, 12))     # gone: it goes on

    def test_a_door_too_narrow_is_refused(self):
        """0.78 m for a body of 0.745 m: less than 2 cm each side plus the noise of the edge."""
        text, result, least, through = one_crossing(3, door_m=0.78)
        self.assertEqual(result, 'failed')
        self.assertIn('trop étroite', text)
        self.assertFalse(through)
        self.assertEqual(least, math.inf)        # it never entered the doorway


if __name__ == '__main__':
    unittest.main()
