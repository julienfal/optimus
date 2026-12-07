"""Car-like robots: routes that respect the turning radius, and the driving along them."""
import math
import unittest

import numpy as np

from exploration import car
from exploration import explore
from exploration.car_planner import (FORWARD, REVERSE, STEP_M, CarMap, arc_end, body_cost,
                                     plan_route)
from perception.native_backend import dijkstra
from sources.demo_source import car_motion

CELL = 0.25
TURN_RADIUS_M = 1.6
AXLE_TO_CENTRE_M = 0.325
SPEED_MPS = 0.4
REVERSE_SPEED_MPS = 0.25
CONTROL_PERIOD_S = 0.1


def open_ground(width_m, height_m):
    """A cost map of free ground, `width_m` along x and `height_m` along y, from (0, 0)."""
    rows = int(height_m / CELL)
    columns = int(width_m / CELL)
    return np.ones((rows, columns), dtype=np.float32)


def car_map_to(cost, goal):
    goal_cell = (int(goal[1] / CELL), int(goal[0] / CELL))
    to_goal, _ = dijkstra(cost, goal_cell)
    return CarMap(cost, to_goal, CELL, 0, 0)


def route_between(cost, start, goal):
    car_map = car_map_to(cost, goal)
    return plan_route(start, goal, car_map, TURN_RADIUS_M, AXLE_TO_CENTRE_M)


def middle(pose):
    """Middle of the robot for a rear axle pose (x, y, yaw, ...)."""
    x = pose[0] + AXLE_TO_CENTRE_M * math.cos(pose[2])
    y = pose[1] + AXLE_TO_CENTRE_M * math.sin(pose[2])
    return x, y


def drive_along(route, start, steps=3000):
    """Follow `route` with the simulated car; returns (final state, commands sent)."""
    follower = car.Follower(route, TURN_RADIUS_M, AXLE_TO_CENTRE_M)
    state = start
    commands = []
    for _ in range(steps):
        linear, angular, status = follower.follow(*state, SPEED_MPS, REVERSE_SPEED_MPS)
        commands.append((linear, angular, status))
        if status == 'arrived' or status == 'off_route':
            break
        state = car_motion(state, linear, angular, CONTROL_PERIOD_S,
                           TURN_RADIUS_M, AXLE_TO_CENTRE_M)
    return state, commands


class ArcTests(unittest.TestCase):
    def test_a_quarter_turn_at_full_lock(self):
        distance = TURN_RADIUS_M * math.pi / 2
        x, y, yaw = arc_end(0.0, 0.0, 0.0, 1.0 / TURN_RADIUS_M, distance)
        self.assertAlmostEqual(x, TURN_RADIUS_M, places=6)
        self.assertAlmostEqual(y, TURN_RADIUS_M, places=6)
        self.assertAlmostEqual(yaw, math.pi / 2, places=6)

    def test_backwards_on_the_same_arc_comes_back(self):
        x, y, yaw = arc_end(1.0, 2.0, 0.3, -0.5, 0.8)
        x, y, yaw = arc_end(x, y, yaw, -0.5, -0.8)
        self.assertAlmostEqual(x, 1.0, places=6)
        self.assertAlmostEqual(y, 2.0, places=6)
        self.assertAlmostEqual(yaw, 0.3, places=6)


class RouteTests(unittest.TestCase):
    def test_a_goal_ahead_is_reached_forwards(self):
        cost = open_ground(30, 20)
        route = route_between(cost, (5.0, 10.0, 0.0), (20.0, 10.0))
        self.assertIsNotNone(route)
        gears = {pose[3] for pose in route[1:]}
        self.assertEqual(gears, {FORWARD})
        end_x, end_y = middle(route[-1])
        self.assertLess(math.hypot(end_x - 20.0, end_y - 10.0), 0.5)

    def test_no_turn_is_tighter_than_the_turning_radius(self):
        cost = open_ground(30, 30)
        route = route_between(cost, (15.0, 15.0, 0.0), (8.0, 22.0))
        self.assertIsNotNone(route)
        most = STEP_M / TURN_RADIUS_M + 1e-6
        for before, after in zip(route, route[1:]):
            turn = abs(car.wrap(after[2] - before[2]))
            self.assertLessEqual(turn, most)
            self.assertAlmostEqual(math.hypot(after[0] - before[0], after[1] - before[1]),
                                   STEP_M, delta=0.02)

    def test_the_route_stays_on_free_cells(self):
        cost = open_ground(30, 20)
        cost[20:60, 60:64] = 0                # a wall across the way, open at the bottom
        route = route_between(cost, (5.0, 10.0, 0.0), (25.0, 10.0))
        self.assertIsNotNone(route)
        for pose in route:
            x, y = middle(pose)
            self.assertGreater(cost[int(y / CELL), int(x / CELL)], 0)

    def test_a_dead_end_is_left_backwards(self):
        cost = np.zeros((40, 120), dtype=np.float32)
        cost[18:22, 4:100] = 1                # a lane 1 m wide: no room to turn around
        cost[4:36, 4:24] = 1                  # an open square at its western end
        route = route_between(cost, (20.0, 5.0, 0.0), (3.0, 7.0))
        self.assertIsNotNone(route)
        self.assertIn(REVERSE, {pose[3] for pose in route[1:]})

    def test_the_escape_of_a_car_does_not_open_where_another_robot_stands(self):
        """A car parked too close to an obstacle may cross the cells around it that are
        only too close to one (car_cost), never those another robot stands on."""
        grid = explore.Grid(0.25, 0, 0, (40, 40))
        grid.cls = np.full(grid.shape, explore.MARGIN, dtype=np.uint8)
        cost = np.zeros(grid.shape, dtype=np.float32)
        closed = np.zeros(grid.shape, dtype=bool)
        grid.stamp(closed, 6.0, 5.0, 1.0)                 # another robot, 1 m ahead of the car
        opened = explore.car_cost(grid, cost, 5.0, 5.0, closed)
        self.assertEqual(float(opened[closed].max()), 0.0)
        self.assertEqual(float(opened[grid.index(4.5, 5.0)]), explore.CAR_ESCAPE_COST)
        # Without the mask, as before: the cells of the other robot within reach are opened.
        self.assertEqual(float(explore.car_cost(grid, cost, 5.0, 5.0)[closed].max()), explore.CAR_ESCAPE_COST)

    def test_no_route_through_a_wall(self):
        cost = open_ground(30, 20)
        cost[:, 60:64] = 0
        self.assertIsNone(route_between(cost, (5.0, 10.0, 0.0), (25.0, 10.0)))


class DrivingTests(unittest.TestCase):
    def assert_drivable(self, commands):
        """What a car can do: no turn at rest, no arc tighter than the full lock."""
        for linear, angular, _ in commands:
            if linear == 0.0:
                self.assertEqual(angular, 0.0)
            else:
                self.assertLessEqual(abs(angular / linear), 1.0 / TURN_RADIUS_M + 1e-6)

    def test_the_car_reaches_a_goal_on_its_side(self):
        cost = open_ground(30, 30)
        goal = (15.0, 22.0)
        route = route_between(cost, (15.0, 15.0, 0.0), goal)
        start = (15.0 + AXLE_TO_CENTRE_M, 15.0, 0.0)
        state, commands = drive_along(route, start)
        self.assertEqual(commands[-1][2], 'arrived')
        self.assertLess(math.hypot(state[0] - goal[0], state[1] - goal[1]), 1.0)
        self.assert_drivable(commands)

    def test_the_car_backs_out_of_a_dead_end(self):
        cost = np.zeros((40, 120), dtype=np.float32)
        cost[18:22, 4:100] = 1
        cost[4:36, 4:24] = 1
        goal = (3.0, 7.0)
        route = route_between(cost, (20.0, 5.0, 0.0), goal)
        start = (20.0 + AXLE_TO_CENTRE_M, 5.0, 0.0)
        state, commands = drive_along(route, start)
        self.assertEqual(commands[-1][2], 'arrived')
        self.assertLess(math.hypot(state[0] - goal[0], state[1] - goal[1]), 1.0)
        self.assertTrue(any(linear < 0 for linear, _, _ in commands))
        self.assertTrue(any(status == 'turnaround' for _, _, status in commands))
        self.assert_drivable(commands)

    def test_far_from_its_route_the_car_stops(self):
        cost = open_ground(30, 20)
        route = route_between(cost, (5.0, 10.0, 0.0), (20.0, 10.0))
        follower = car.Follower(route, TURN_RADIUS_M, AXLE_TO_CENTRE_M)
        command = follower.follow(5.0, 14.0, 0.0, SPEED_MPS, REVERSE_SPEED_MPS)
        self.assertEqual(command, (0.0, 0.0, 'off_route'))

    def test_the_speed_grows_gently_and_drops_at_once(self):
        self.assertAlmostEqual(car.ramp(0.0, 0.4, 0.15), 0.15)
        self.assertAlmostEqual(car.ramp(0.15, 0.4, 0.15), 0.30)
        self.assertAlmostEqual(car.ramp(0.30, 0.4, 0.15), 0.40)
        self.assertAlmostEqual(car.ramp(0.40, 0.2, 0.15), 0.2)
        self.assertAlmostEqual(car.ramp(0.0, -0.25, 0.15), -0.15)
        self.assertEqual(car.ramp(0.3, -0.25, 0.15), 0.0)


class SafetyTests(unittest.TestCase):
    def test_only_what_stands_in_the_gear_s_way_counts(self):
        ahead = [1.0, 0.0, 0.6, 2]             # x, y, z, class "static"
        behind = [-1.0, 0.0, 0.6, 2]
        ground = [1.0, 0.0, 0.6, explore.GROUND_CLASS]
        low = [1.0, 0.0, 0.1, 2]
        aside = [1.0, 0.9, 0.6, 2]
        cloud = np.array([ahead, behind, ground, low, aside], dtype=np.float32)
        pose = (0.0, 0.0, 0.0)
        forward = explore.returns_in_the_way(cloud, 0.0, pose, FORWARD, 0.5, 1.2, 0.5)
        reverse = explore.returns_in_the_way(cloud, 0.0, pose, REVERSE, 0.5, 1.2, 0.5)
        np.testing.assert_allclose(forward, [ahead], rtol=1e-6)
        np.testing.assert_allclose(reverse, [behind], rtol=1e-6)


BODY_LENGTH_M = 0.98           # the Patrol (AgileX Hunter 2.0), its middle 0.325 m ahead of
BODY_WIDTH_M = 0.745           # the rear axle
ONE_CIRCLE_KEEP_OUT_M = 0.9    # one circle of 0.65 m around the middle + 0.25 m of safety
BODY_CIRCLE_KEEP_OUT_M = 0.7   # circles of 0.45 m along the body + the same safety


def aisle(width_m, length_m, keep_out_m):
    """Cost map of an aisle along x between two walls: free where the nearest wall is at
    least `keep_out_m` away, as the explorer's map is."""
    wall_rows = 2
    aisle_rows = int(round(width_m / CELL))
    columns = int(length_m / CELL)
    wall = np.zeros((aisle_rows + 2 * wall_rows, columns), dtype=bool)
    wall[:wall_rows, :] = True
    wall[-wall_rows:, :] = True
    cost = np.zeros(wall.shape, dtype=np.float32)
    for row in range(wall_rows, wall_rows + aisle_rows):
        to_low_wall = (row - wall_rows + 0.5) * CELL
        to_high_wall = (wall_rows + aisle_rows - row - 0.5) * CELL
        if min(to_low_wall, to_high_wall) >= keep_out_m:
            cost[row, :] = 1.0
    middle_y = (wall_rows + aisle_rows / 2) * CELL
    return cost, middle_y


class BodyTests(unittest.TestCase):
    def patrol_settings(self):
        from pathlib import Path
        from bodies import load_scene
        scene = load_scene(Path(__file__).parents[1] / 'robots.patrol.json')
        return scene['robots'][0], scene['exploration']

    def test_the_patrol_plans_with_circles_smaller_than_its_body(self):
        """Since 7 Dec 2026 (operator: a door of 0.90 m must be passable) the Patrol's scene
        plans with circles of 0.35 m, which no longer cover its chassis: a corner lies up
        to 5 cm outside them, a side 2.25 cm. On a grid of 0.125 m the map cannot tell
        such a door from a gap that is too narrow; what keeps the chassis off the jambs is
        the live corridor, wider than the chassis."""
        robot, exploration = self.patrol_settings()
        radius = robot['body_radius_m']
        centres = robot['body_circles_m']
        rear = robot['axle_to_centre_m'] - BODY_LENGTH_M / 2
        outside = 0.0
        for along in np.linspace(rear, rear + BODY_LENGTH_M, 50):
            for aside in np.linspace(-BODY_WIDTH_M / 2, BODY_WIDTH_M / 2, 30):
                nearest = min(math.hypot(along - centre, aside) for centre in centres)
                outside = max(outside, nearest - radius)
        self.assertGreater(outside, 0.0)        # the circles do not cover the chassis
        self.assertLess(outside, 0.06)          # by 5 cm at most
        from exploration import explore
        body = explore.robot_body(robot, dict(explore.DEFAULTS, **exploration))
        self.assertGreater(explore.corridor_half_width_m(body), BODY_WIDTH_M / 2)

    def test_one_circle_cannot_enter_an_aisle_that_three_can(self):
        """The aisle the Patrol stood in on 2 Dec 2026, 2 m wide: nowhere to go with one
        circle around the middle, a way through with circles along the body."""
        robot, _ = self.patrol_settings()
        circles = tuple(robot['body_circles_m'])
        start_x, goal_x = 1.0, 9.0
        cost, middle_y = aisle(2.0, 10.0, ONE_CIRCLE_KEEP_OUT_M)
        route = route_between(cost, (start_x, middle_y, 0.0), (goal_x, middle_y))
        self.assertIsNone(route)
        cost, middle_y = aisle(2.0, 10.0, BODY_CIRCLE_KEEP_OUT_M)
        car_map = car_map_to(cost, (goal_x, middle_y))
        route = plan_route((start_x, middle_y, 0.0), (goal_x, middle_y), car_map, TURN_RADIUS_M,
                           AXLE_TO_CENTRE_M, body_offsets_m=circles)
        self.assertIsNotNone(route)
        for x, y, yaw, _ in route:
            self.assertIsNotNone(body_cost(car_map, x, y, yaw, circles))

    def test_the_front_of_the_body_counts(self):
        """Free under the middle of the robot, a wall under its front circle: not allowed."""
        cost = open_ground(6.0, 4.0)
        wall_column = int(3.0 / CELL)
        cost[:, wall_column:] = 0.0
        car_map = CarMap(cost, None, CELL, 0, 0)
        axle_x = 3.0 - 0.5                  # the front circle, 0.65 m ahead, is in the wall
        self.assertIsNotNone(body_cost(car_map, axle_x, 2.0, 0.0, (AXLE_TO_CENTRE_M,)))
        self.assertIsNone(body_cost(car_map, axle_x, 2.0, 0.0, (0.0, 0.325, 0.65)))
        # the same place, turned away from the wall: the body is clear of it
        self.assertIsNotNone(body_cost(car_map, axle_x, 2.0, math.pi, (0.0, 0.325, 0.65)))


if __name__ == '__main__':
    unittest.main()
