"""A car-like robot sent to a point of the map by hand (Explorer.goto)."""
import math
import threading
import unittest

from exploration import explore
from perception.native_backend import dijkstra
from sources.demo_source import car_motion
from tests.test_car import AXLE_TO_CENTRE_M, CELL, CONTROL_PERIOD_S, REVERSE_SPEED_MPS
from tests.test_car import SPEED_MPS, TURN_RADIUS_M, middle
from tests.test_explore import columns as map_columns
from tests.test_explore import robot as map_robot

ROUTE_TOLERANCE_M = 0.5      # a route of car_planner.plan_route ends this close to its goal
POINT = (7.0, 0.0)           # where the robot is sent: behind the wall of the map below


class CarStand:
    """Stands in for a car-like robot's worker and its source: a configuration, the pose
    of the middle of the robot and a clock."""

    def __init__(self, name, x, y, yaw):
        self.config = dict(id=name, steering='ackermann', turn_radius_m=TURN_RADIUS_M,
                           axle_to_centre_m=AXLE_TO_CENTRE_M)
        self.source = self
        self.sent = []               # commands received: (linear, angular)
        self.clock = 0.0
        self.pose = (x, y, 0.0, yaw)

    def latest_pose(self):
        return (*self.pose, self.clock, 0.0)

    def command(self, linear, angular):
        self.sent.append((linear, angular))


class OrderTests(unittest.TestCase):
    """The planner alone, then the simulated car along the route it was given."""
    config = dict(explore.DEFAULTS)

    def setUp(self):
        def wall(x, y):
            return (abs(x - 4) < 0.2) & (abs(y) < 3)

        self.robot = CarStand('patrol', 0.0, 0.0, 0.0)
        ground = map_columns(walls=[wall])
        self.grid = explore.build_map([ground], CELL, [map_robot(0, 0)], self.config)
        self.task = explore.Task(self.robot, self.config)
        fleet = explore.Explorer.__new__(explore.Explorer)
        fleet.proxies, fleet.ordered, fleet.placed = {}, set(), {}    # no robot driven elsewhere
        fleet.doubted = {}                                   # no map received from another Optimus
        fleet.config = self.config
        fleet.tasks = {'patrol': self.task}
        fleet.grid = self.grid
        fleet.active = False
        fleet.lock = threading.Lock()
        fleet.wake = threading.Event()
        self.fleet = fleet

    def plan(self):
        """One planning cycle for the robot, from where it stands."""
        start = self.grid.index(*self.robot.pose[:2])
        dist, parent = dijkstra(self.grid.cost, start)
        search = dict(dist=dist, parent=parent, cost=self.grid.cost)
        pose = self.robot.pose
        self.fleet.pursue(self.task, search, self.task.manual, self.grid, pose, now=0.0)
        return self.task.public()

    def drive_route(self):
        """Drive the task's route to its end with the simulated car; returns the commands."""
        follower = self.task.follower
        x, y, _, yaw = self.robot.pose
        state = (x, y, yaw)
        commands = []
        for _ in range(3000):
            linear, angular, status = follower.follow(*state, SPEED_MPS, REVERSE_SPEED_MPS)
            commands.append((linear, angular, status))
            if status == 'arrived' or status == 'off_route':
                break
            if status == 'turnaround':
                continue
            state = car_motion(state, linear, angular, CONTROL_PERIOD_S,
                               TURN_RADIUS_M, AXLE_TO_CENTRE_M)
        self.robot.pose = (state[0], state[1], 0.0, state[2])
        return commands

    def distance_to_point(self, x, y):
        return math.hypot(x - POINT[0], y - POINT[1])

    def test_the_car_drives_round_the_wall_to_the_point_and_stays_there(self):
        self.assertTrue(self.fleet.goto('patrol', *POINT))
        state = self.plan()
        self.assertEqual((state['status'], state['kind']), ('moving', 'goto'))
        self.assertEqual(state['manual'][:2], list(POINT))
        self.assertGreater(state['remaining'], 10.0)                # 7 m through the wall
        route = self.task.follower.route
        end_x, end_y = middle(route[-1])
        # the route ends on the cell of the point, whose middle is within a cell of it
        self.assertLess(self.distance_to_point(end_x, end_y), ROUTE_TOLERANCE_M + CELL)
        for pose in route:                                          # never through the wall
            centre_x, centre_y = middle(pose)
            row, column = self.grid.index(centre_x, centre_y)
            self.assertGreater(self.grid.cost[row, column], 0)
        commands = self.drive_route()
        self.assertEqual(commands[-1][2], 'arrived')
        for linear, angular, _ in commands:                         # what a car can do
            if linear == 0.0:
                self.assertEqual(angular, 0.0)
        x, y = self.robot.pose[:2]
        self.assertLess(self.distance_to_point(x, y), ROUTE_TOLERANCE_M + 2 * CELL)
        state = self.plan()
        self.assertEqual((state['status'], state['path']), ('reached', []))

    def first_command(self, **settings):
        """What the robot is sent first for a route that starts by a turn, from rest."""
        self.robot.config.update(settings)
        self.fleet.goto('patrol', 0.0, 6.0)                         # on its left: a turn at once
        self.plan()
        self.fleet.drive_car(self.task, self.robot.latest_pose(), b'', CONTROL_PERIOD_S)
        return self.robot.sent[-1] if self.robot.sent else None

    def test_a_robot_that_steers_at_rest_gets_its_wheels_set_before_it_moves(self):
        linear, angular = self.first_command(wheelbase_m=0.65, steer_at_rest=True)
        self.assertEqual(linear, 0.0)
        self.assertGreater(angular, 0.15)                           # a steering angle, to the left
        self.assertLessEqual(angular, math.atan(0.65 / TURN_RADIUS_M) + 1e-6)
        self.assertEqual(self.task.public()['status'], 'steering')

    def test_another_car_is_never_sent_a_turn_at_rest(self):
        linear, angular = self.first_command()
        self.assertGreater(linear, 0.0)
        self.assertGreater(angular, 0.0)

    def test_another_point_or_a_release_starts_on_a_new_route(self):
        self.fleet.goto('patrol', *POINT)
        self.plan()
        first = self.task.follower
        self.assertIsNotNone(first)
        self.fleet.goto('patrol', -5.0, 2.0)
        self.assertIsNone(self.task.follower)
        self.plan()
        self.assertIsNot(self.task.follower, first)
        self.assertTrue(self.fleet.release('patrol'))
        self.assertIsNone(self.task.follower)
        self.assertIsNone(self.task.manual)

    def test_a_route_to_another_cell_is_not_kept(self):
        """A route to a zone is kept while its goal moves by less than a metre; the one to
        a point given by hand is searched again as soon as the cell aimed at changes."""
        self.fleet.goto('patrol', *POINT)
        self.plan()
        first = self.task.follower
        goal_x, goal_y = self.task.route_goal
        self.task.route_goal = (goal_x + CELL, goal_y)              # as if the cell had moved
        self.plan()
        self.assertIsNot(self.task.follower, first)
        self.assertEqual(self.task.route_goal, (goal_x, goal_y))

    def test_a_point_no_manoeuvre_leads_to_is_given_up(self):
        """The car route search is replaced by one that finds nothing: the robot waits for
        the map to open, then the order ends as unreachable."""
        self.fleet.goto('patrol', *POINT)
        self.assertEqual(self.plan()['status'], 'moving')
        self.fleet.car_path = lambda *arguments: None               # no route on this map
        self.assertEqual(self.plan()['status'], 'nomaneuver')
        self.robot.clock = self.config['patience_s'] + 1
        state = self.plan()
        self.assertEqual((state['status'], state['path']), ('unreachable', []))

    def test_a_robot_held_short_sets_off_again_when_the_map_opens(self):
        """As on the real robot (2 Dec 2026): a point clicked beyond the map, the robot
        stopped at its edge. Here the map reaches the point: the order goes on."""
        self.fleet.goto('patrol', *POINT)
        self.task.manual['held'] = 'nearest'
        self.task.manual['goal'] = (2.0, 0.0)          # where the map ended when it stopped
        state = self.plan()
        self.assertEqual((state['status'], state['kind']), ('moving', 'goto'))

    def test_a_robot_held_as_close_as_the_map_allows_stays(self):
        self.fleet.goto('patrol', *POINT)
        self.plan()
        held_x, held_y = self.task.route_goal
        self.task.manual['held'] = 'nearest'
        self.task.manual['goal'] = (held_x, held_y)
        self.assertEqual(self.plan()['status'], 'nearest')


if __name__ == '__main__':
    unittest.main()
