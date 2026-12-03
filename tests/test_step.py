"""Short moves by hand (Explorer.step), one robot parked or exploring alone."""
import math
import threading
import time
import unittest
import numpy as np
from exploration import explore

DT = 0.1


class Robot:
    """Stands in for a worker and its source: a unicycle that obeys its commands."""

    def __init__(self, name, steering=None):
        self.config = dict(id=name, steering=steering)
        self.source, self.cache = self, self
        self.x = self.y = self.yaw = self.clock = 0.0
        self.state_lock = threading.Lock()
        self.scan_bytes, self.sent = b'', []

    pose = property(lambda self: (self.x, self.y, 0.0, self.yaw))
    completed_at = property(lambda self: time.monotonic())
    scan_stamp = property(lambda self: self.clock)

    def latest_pose(self):
        return (self.x, self.y, 0.0, self.yaw, self.clock, 0.0)

    def ground_at(self, points, radius):
        return np.zeros(len(points))

    def command(self, linear, angular):
        self.sent.append((linear, angular))
        self.yaw += angular*DT
        self.x += linear*math.cos(self.yaw)*DT
        self.y += linear*math.sin(self.yaw)*DT
        self.clock += DT


def fleet(*robots):
    config = dict(explore.DEFAULTS)
    explorer = explore.Explorer.__new__(explore.Explorer)
    explorer.proxies, explorer.ordered, explorer.placed = {}, set(), {}    # no robot driven elsewhere
    explorer.doubted = {}                                   # no map received from another Optimus
    explorer.config, explorer.active, explorer.grid = config, False, None
    explorer.tasks = {robot.config['id']: explore.Task(robot, config) for robot in robots}
    explorer.lock, explorer.wake = threading.Lock(), threading.Event()
    return explorer


def run(explorer, name, cycles=600):
    task = explorer.tasks[name]
    for _ in range(cycles):
        if not task.step:
            break
        explorer.drive(task, DT)
    return task


class StepTests(unittest.TestCase):
    def test_advances_the_distance_asked_for_then_stays(self):
        robot = Robot('a')
        explorer = fleet(robot)
        self.assertTrue(explorer.step('a', distance_m=1.0))
        self.assertEqual(explorer.tasks['a'].public()['text'], 'Avance de 1,0 m')
        task = run(explorer, 'a')
        self.assertIsNone(task.step)
        self.assertAlmostEqual(robot.x, 1.0, delta=0.06)
        self.assertAlmostEqual(robot.y, 0.0, delta=0.02)
        self.assertEqual(task.manual['held'], 'parked')              # it does not go back to the zones by itself
        self.assertLessEqual(max(v for v, _ in robot.sent), explore.STEP_SPEED_MPS+1e-9)

    def test_backs_up(self):
        robot = Robot('a')
        explorer = fleet(robot)
        self.assertTrue(explorer.step('a', distance_m=-0.5))
        run(explorer, 'a')
        self.assertAlmostEqual(robot.x, -0.5, delta=0.06)
        self.assertTrue(all(v <= 0 for v, _ in robot.sent))

    def test_turns_then_advances(self):
        robot = Robot('a')
        explorer = fleet(robot)
        self.assertTrue(explorer.step('a', distance_m=1.0, turn_deg=90))
        run(explorer, 'a')
        self.assertAlmostEqual(robot.yaw, math.pi/2, delta=0.08)
        self.assertAlmostEqual(robot.y, 1.0, delta=0.08)
        self.assertAlmostEqual(robot.x, 0.0, delta=0.08)

    def test_a_full_turn_is_a_full_turn(self):
        robot = Robot('a')
        explorer = fleet(robot)
        self.assertTrue(explorer.step('a', turn_deg=-270))
        run(explorer, 'a')
        self.assertAlmostEqual(robot.yaw, -1.5*math.pi, delta=0.08)

    def test_stops_in_front_of_what_the_scan_shows(self):
        robot = Robot('a')
        box = [(0.9, y, 0.5, 2) for y in (-0.2, -0.1, 0.0, 0.1, 0.2)]     # x, y, z, class: static
        robot.scan_bytes = np.array(box, dtype=np.float32).tobytes()
        explorer = fleet(robot)
        explorer.step('a', distance_m=2.0)
        task = explorer.tasks['a']
        for _ in range(50):
            explorer.drive(task, DT)
        self.assertLess(robot.x, 0.4)
        self.assertEqual(task.public()['status'], 'blocked')

    def test_a_move_can_follow_another(self):
        robot = Robot('a')
        explorer = fleet(robot)
        self.assertTrue(explorer.step('a', turn_deg=180))
        self.assertTrue(explorer.step('a', distance_m=-0.5, then=True))
        self.assertTrue(explorer.step('a', turn_deg=-90, then=True))
        run(explorer, 'a')
        self.assertAlmostEqual(robot.x, 0.5, delta=0.08)                 # backwards, facing the other way
        self.assertAlmostEqual(robot.yaw, math.pi/2, delta=0.1)
        explorer.step('a', distance_m=1.0)                               # without `then`, the new move replaces
        explorer.step('a', distance_m=-1.0)
        self.assertEqual(explorer.tasks['a'].step['next'], [])

    def test_refused_moves(self):
        explorer = fleet(Robot('a'), Robot('car', steering='ackermann'))
        self.assertFalse(explorer.step('nobody', distance_m=1.0))
        self.assertFalse(explorer.step('a', distance_m=50.0))
        self.assertFalse(explorer.step('a'))
        self.assertFalse(explorer.step('a', distance_m=float('nan')))
        self.assertFalse(explorer.step('car', turn_deg=90))              # a car cannot turn at rest
        self.assertTrue(explorer.step('car', distance_m=1.0))

    def test_one_robot_explores_the_others_stay(self):
        explorer = fleet(Robot('a'), Robot('b'))
        self.assertTrue(explorer.explore('a'))
        self.assertTrue(explorer.active)
        self.assertIsNone(explorer.tasks['a'].manual)
        self.assertEqual(explorer.tasks['b'].manual['held'], 'parked')
        self.assertEqual(explorer.tasks['b'].public()['status'], 'parked')
        self.assertTrue(explorer.explore('b'))                           # and then the other one too
        self.assertIsNone(explorer.tasks['b'].manual)

    def test_stop_and_start_end_a_move(self):
        explorer = fleet(Robot('a'))
        explorer.step('a', distance_m=3.0)
        explorer.stop()
        self.assertIsNone(explorer.tasks['a'].step)
        explorer.step('a', distance_m=3.0)
        explorer.start()
        self.assertIsNone(explorer.tasks['a'].step)


if __name__ == '__main__':
    unittest.main()
