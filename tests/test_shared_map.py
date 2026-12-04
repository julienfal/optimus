"""A robot's map handed from one Optimus to another (viewer/shared_map.py), the clock of
the columns, and a robot placed next to another one."""
import json
import math
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import bodies
from exploration.explore import Explorer
from perception import consistency, native_backend
from perception.native_backend import SpatialCache, column_time
from viewer import shared_map
from viewer.shared_map import MapMirror, RemoteWorker, export, read
from viewer.stream_worker import RobotWorker, carry

ROBOT = dict(id='far', name='Far', color='#fff', frame='odom', base_frame='base', elevation_cell_m=0.25)


def floor(x_from, x_to, z=-0.9, step=0.1):
    """A strip of floor, 4 m wide, from x_from to x_to."""
    x, y = np.meshgrid(np.arange(x_from, x_to, step), np.arange(-2.0, 2.0, step))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))


def post(x, y, height=1.2):
    z = np.arange(-0.85, height-0.9, 0.05)
    return np.column_stack((np.full(len(z), x), np.full(len(z), y), z))


def feed(cache, points, ground_count, stamp):
    points = np.asarray(points, dtype=np.float64)
    ground = np.arange(len(points)) < ground_count
    cache.update(points, points.copy(), ground, np.eye(3), np.zeros(3), stamp)


def look(worker, x_from, x_to, stamp, times=6):
    """The robot of `worker` looks several times at a strip of floor with a post on it."""
    strip = floor(x_from, x_to)
    scene = np.vstack((strip, post(x_from+1.0, 0.5)))
    for index in range(times):
        feed(worker.cache, scene, len(strip), stamp+index*0.1)
    with worker.state_lock:
        worker.scan_stamp = stamp+(times-1)*0.1
        worker.completed_at = time.monotonic()


def by_cell(rows):
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    return rows[order]


class ColumnClockTests(unittest.TestCase):
    def test_a_simulated_time_is_kept_and_a_date_counted_from_the_start(self):
        self.assertEqual(column_time(12.5), 12.5)
        date = native_backend.CLOCK_ZERO_S+12.5
        self.assertEqual(column_time(date), 12.5)

    def test_two_looks_a_tenth_of_a_second_apart_differ_in_the_columns(self):
        cache = SpatialCache(dict(elevation_cell_m=0.25))
        try:
            date = native_backend.CLOCK_ZERO_S+3600.0
            feed(cache, floor(0.0, 2.0), 10**6, date)
            first = float(cache.columns()[:, 6].max())
            feed(cache, floor(0.0, 2.0), 10**6, date+0.1)
            second = float(cache.columns()[:, 6].max())
        finally:
            cache.close()
        self.assertAlmostEqual(first, 3600.0, places=2)
        self.assertAlmostEqual(second-first, 0.1, places=2)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.worker = RobotWorker(dict(ROBOT), None)

    def tearDown(self):
        self.worker.stop()

    def test_the_whole_map_then_only_what_was_looked_at_since(self):
        worker = self.worker
        look(worker, 0.0, 4.0, stamp=10.0)
        with worker.state_lock:
            worker.pose = [1.0, 2.0, 0.0, 0.5]
            worker.trail, worker.trail_stamps = [[0.0, 0.0, 0.0], [1.0, 2.0, 0.0]], [9.0, 10.5]
        meta, rows = read(*export(worker))
        with worker.cache_lock:
            held = worker.cache.columns()
        self.assertTrue(meta['full'])
        self.assertEqual(meta['count'], len(held))
        self.assertEqual(meta['pose'], [1.0, 2.0, 0.0, 0.5])
        self.assertEqual(meta['trail_ages'], [1.5, 0.0])
        np.testing.assert_allclose(by_cell(rows)[:, :2], by_cell(held)[:, :2])
        np.testing.assert_allclose(by_cell(rows)[:, 2], by_cell(held)[:, 2], atol=0.006)
        for field in (4, 7, 9, 10):                                # what stands there, by slice too
            np.testing.assert_array_equal(by_cell(rows)[:, field], by_cell(held)[:, field])
        self.assertGreater(float(rows[:, 7].max()), 0)             # the post is in it
        # Nothing looked at since: nothing to send.
        again, none = read(*export(worker, since=meta['latest'], epoch=meta['epoch']))
        self.assertFalse(again['full'])
        self.assertEqual(len(none), 0)
        # The robot looks farther: only that part comes.
        look(worker, 3.0, 6.0, stamp=20.0)
        later, fresh = read(*export(worker, since=meta['latest'], epoch=meta['epoch']))
        self.assertFalse(later['full'])
        self.assertGreater(len(fresh), 0)
        self.assertLess(len(fresh), later['count']+len(held))
        self.assertGreaterEqual(float(fresh[:, 0].min()), 3.0/0.25-1)
        self.assertGreater(later['latest'], meta['latest'])

    def test_another_generation_of_the_map_is_sent_whole(self):
        worker = self.worker
        look(worker, 0.0, 4.0, stamp=10.0)
        meta, rows = read(*export(worker))
        again, whole = read(*export(worker, since=meta['latest'], epoch=meta['epoch']+1))
        self.assertTrue(again['full'])
        self.assertEqual(len(whole), len(rows))


class MirrorTests(unittest.TestCase):
    def rows(self, cells, stamp, found_ago=np.inf, ground=0.0):
        rows = np.zeros((len(cells), native_backend.COLUMN_FIELDS), dtype=np.float32)
        rows[:, :2] = cells
        rows[:, 2], rows[:, 3], rows[:, 6] = ground, 8, stamp
        rows[:, 8] = rows[:, native_backend.SLICE_AGE_FIELD] = found_ago
        return rows

    def test_new_columns_replace_the_old_ones_and_the_rest_grows_older(self):
        mirror = MapMirror(dict(elevation_cell_m=0.25))
        mirror.merge(self.rows([(2, 0), (0, 0), (1, 0)], stamp=5.0, found_ago=1.0), 5.0, 0.0)
        mirror.merge(self.rows([(1, 0), (3, -1)], stamp=9.0, found_ago=0.0, ground=0.5), 9.0, 0.0)
        rows = mirror.columns()
        self.assertEqual(rows[:, :2].tolist(), [[0, 0], [1, 0], [2, 0], [3, -1]])
        self.assertEqual(rows[:, 2].tolist(), [0.0, 0.5, 0.0, 0.5])
        # Found 1 s before the first answer, which came 4 s of the robot's clock ago.
        self.assertEqual(rows[:, 8].tolist(), [5.0, 0.0, 5.0, 0.0])
        self.assertEqual(rows[:, native_backend.SLICE_AGE_FIELD].tolist(), [5.0, 0.0, 5.0, 0.0])
        np.testing.assert_allclose(rows[:, 6]-rows[0, 6], [0.0, 4.0, 0.0, 4.0], atol=1e-3)
        self.assertEqual(mirror.elevation().tolist(), [[0, 0, 0, 0], [1, 0, 0.5, 0], [2, 0, 0, 0], [3, -1, 0.5, 0]])

    def test_the_robots_last_look_is_placed_on_this_programs_clock(self):
        mirror = MapMirror(dict(elevation_cell_m=0.25))
        mirror.merge(self.rows([(0, 0)], stamp=7000.0), 7000.0, 2.0)
        now = column_time(time.time())
        self.assertAlmostEqual(float(mirror.columns()[0, 6]), now-2.0, delta=0.2)

    def test_never_found_stays_never_and_the_ground_is_read_around_a_point(self):
        mirror = MapMirror(dict(elevation_cell_m=0.25))
        mirror.merge(self.rows([(0, 0), (40, 0)], stamp=1.0, ground=-0.3), 1.0, 0.0)
        mirror.merge(self.rows([(1, 0)], stamp=6.0, ground=-0.3), 6.0, 0.0)
        self.assertTrue(np.isinf(mirror.columns()[:, 8]).all())
        heights = mirror.ground_at([[0.1, 0.1], [5.0, 5.0]], 1.0)
        self.assertAlmostEqual(float(heights[0]), -0.3, places=5)
        self.assertTrue(math.isnan(heights[1]))
        self.assertEqual(mirror.snapshot()[1], [0, 0, 0, 0])


class RemoteWorkerTests(unittest.TestCase):
    """A robot here, its map built by another worker: the network is replaced by a call."""

    def setUp(self):
        self.source = RobotWorker(dict(ROBOT), None)
        look(self.source, 0.0, 4.0, stamp=10.0)
        with self.source.state_lock:
            self.source.pose = [1.0, 2.0, 0.0, 0.5]
            self.source.trail, self.source.trail_stamps = [[1.0, 2.0, 0.0]], [10.5]
            self.source.map_bytes = np.array([[1, 2, 3, 2], [4, 5, 6, 1]], dtype=np.float32).tobytes()
            self.source.map_version = 7
            self.source.error = ''
        self.asked = []
        self.placed = True            # what the robot's Optimus says of its place in the common frame
        patch = mock.patch.object(shared_map, 'fetch', self.fetch)
        patch.start()
        self.addCleanup(patch.stop)
        config = dict(ROBOT, id='near', source='remote', url='http://robot:8090', remote_id='far',
                      poll_s=0.05, map_poll_s=0.05, aligned=True)
        self.remote = RemoteWorker(config, None)
        self.addCleanup(self.remote.stop)
        self.addCleanup(self.source.stop)

    def fetch(self, url):
        self.asked.append(url)
        path, _, query = url.partition('http://robot:8090')[2].partition('?')
        if path == '/api/shared/far':
            values = dict(item.split('=') for item in query.split('&'))
            since = float(values['since']) if 'since' in values else None
            epoch = int(values['epoch']) if 'epoch' in values else None
            body, header_bytes = export(self.source, int(values['score']), since, epoch, None, self.placed)
            return {'X-Metadata-Bytes': str(header_bytes)}, body
        data, version, epoch = self.source.binary('map')
        return {'X-Version': str(version), 'X-Epoch': str(epoch)}, data

    def wait(self, condition):
        limit = time.monotonic()+5.0
        while time.monotonic() < limit:
            if condition():
                return
            time.sleep(0.02)
        self.fail('the copy of the remote map did not get there')

    def columns(self, worker):
        with worker.cache_lock:
            return by_cell(worker.cache.columns())

    def test_it_holds_the_robots_map_pose_and_trail(self):
        remote = self.remote
        self.wait(lambda: remote.pose is not None and len(remote.map_bytes) > 0)
        there, here = self.columns(self.source), self.columns(remote)
        np.testing.assert_allclose(here[:, :2], there[:, :2])
        np.testing.assert_allclose(here[:, 4], there[:, 4])
        self.assertEqual(remote.pose, [1.0, 2.0, 0.0, 0.5])
        self.assertEqual(remote.trail, [[1.0, 2.0, 0.0]])
        self.assertEqual(remote.integrated, math.inf)
        self.assertEqual(np.frombuffer(remote.map_bytes, dtype=np.float32).tolist(), [1, 2, 3, 2, 4, 5, 6, 1])
        status = remote.status()
        self.assertEqual((status['source'], status['error'], status['map_count']), ('remote', '', 2))
        self.assertTrue(all('/api/explore' not in url for url in self.asked))
        # What the robot maps next arrives too.
        look(self.source, 3.0, 6.0, stamp=20.0)
        self.wait(lambda: len(self.columns(remote)) == len(self.columns(self.source)))
        self.assertTrue(any('since=' in url for url in self.asked))

    def test_its_copy_starts_again_with_the_robots_map_and_after_a_reset_here(self):
        remote = self.remote
        self.wait(lambda: remote.pose is not None)
        before = len(self.columns(remote))
        # The robot's odometry restarted: an empty map there, then a smaller one.
        with self.source.cache_lock:
            self.source.cache.close()
            self.source.cache = SpatialCache(self.source.config)
        with self.source.state_lock:
            self.source.epoch = self.source.cache_epoch = 1
        look(self.source, 0.0, 2.0, stamp=30.0)
        self.wait(lambda: remote.epoch == 1 and 0 < len(self.columns(remote)) < before)
        remote.reset_map()
        self.wait(lambda: remote.epoch == 2 and remote.cache_epoch == 2 and len(self.columns(remote)) > 0)

    def test_a_map_its_optimus_has_not_placed_yet_is_not_used(self):
        remote = self.remote
        self.wait(lambda: remote.pose is not None)
        self.placed = False
        self.wait(lambda: remote.pose is None and 'placé' in remote.error and len(self.columns(remote)) == 0)
        self.placed = True
        self.wait(lambda: remote.pose is not None and len(self.columns(remote)) > 0)

    def test_a_map_its_optimus_moved_is_taken_again_whole(self):
        remote = self.remote
        self.wait(lambda: remote.pose is not None)
        first, epoch = self.columns(remote)[:, 0].min(), remote.epoch
        move = np.eye(4)
        move[0, 3] = 2.0                                   # 8 cells of 0.25 m
        self.source.reanchor(move, 'placé')
        # The copy is dropped at the turn after the answer that told of the move.
        self.wait(lambda: remote.epoch == epoch+1 and remote.remote_moved == 1 and len(self.columns(remote)) > 0)
        self.assertEqual(self.columns(remote)[:, 0].min(), first+8)
        np.testing.assert_allclose(self.columns(remote)[:, :2], self.columns(self.source)[:, :2])

    def test_an_unreachable_robot_is_said_so(self):
        with mock.patch.object(shared_map, 'fetch', side_effect=OSError('pas de route')):
            self.wait(lambda: 'injoignable' in self.remote.error)


class PassedOnOrderTests(unittest.TestCase):
    """A robot driven by its own Optimus: what is ordered here goes to that Optimus."""

    def setUp(self):
        self.source = RobotWorker(dict(ROBOT), None)
        look(self.source, 0.0, 4.0, stamp=10.0)
        with self.source.state_lock:
            self.source.pose = [1.0, 2.0, 0.0, 0.5]
        self.posted, self.accepted = [], True
        doing = dict(status='moving', kind='goto', text='Va au point · 3 m', goal=[3.0, 4.0, 0.0], path=[],
                     remaining=3.0, v=0.2, w=0.0, manual=[3.0, 4.0, 0.0])
        self.doing = doing

        def fetch(url):
            body, header_bytes = export(self.source, task=dict(doing, busy=True))
            return {'X-Metadata-Bytes': str(header_bytes), 'X-Version': '0', 'X-Epoch': '0'}, body

        def post(url, payload):
            self.posted.append((url, payload))
            return dict(ok=self.accepted, exploration=dict(driving=True, robots=dict(far=doing)))

        for name, fake in (('fetch', fetch), ('post', post)):
            patch = mock.patch.object(shared_map, name, fake)
            patch.start()
            self.addCleanup(patch.stop)
        self.addCleanup(self.source.stop)

    def explorer(self, command):
        config = dict(ROBOT, id='near', source='remote', url='http://robot:8090', remote_id='far',
                      poll_s=0.05, map_poll_s=0, aligned=True, command=command)
        remote = RemoteWorker(config, None)
        explorer = Explorer(dict(near=remote))
        self.addCleanup(remote.stop)
        self.addCleanup(explorer.close)
        return explorer, remote

    def orders(self):
        return [(url, payload['action'], payload.get('robot')) for url, payload in self.posted]

    def test_explore_stop_and_a_point_go_to_the_robots_own_optimus(self):
        explorer, remote = self.explorer(command=True)
        there = 'http://robot:8090/api/explore'
        self.assertTrue(explorer.status()['available'])
        self.assertTrue(explorer.start())
        self.assertTrue(explorer.goto('near', 3.0, 4.0))
        self.assertEqual(self.posted[-1][1], dict(action='goto', robot='far', x=3.0, y=4.0))
        self.assertTrue(explorer.release('near'))
        self.assertTrue(explorer.park('near'))
        self.assertTrue(explorer.explore('near'))
        self.assertEqual(self.orders(), [(there, 'explore', 'far'), (there, 'goto', 'far'), (there, 'release', 'far'),
                                         (there, 'park', 'far'), (there, 'explore', 'far')])
        # What the robot does comes back from its Optimus, for the page.
        status = explorer.status()
        near = dict(status['robots']['near'])
        near.pop('home', None)                                        # its starting point, once its pose is known
        near.pop('homing', None)
        self.assertEqual(near, dict(self.doing, busy=True))
        self.assertTrue(status['driving'])
        self.assertTrue(explorer.stop())
        self.assertEqual(self.orders()[-1], (there, 'park', 'far'))
        self.assertFalse(remote.task_status()['busy'])                # stopped, until its Optimus says more
        self.assertFalse(explorer.step('near', distance_m=0.5))       # not offered from here

    def test_home_is_passed_on_as_the_point_the_robot_started_from(self):
        explorer, remote = self.explorer(command=True)
        deadline = time.monotonic()+5.0
        while remote.pose is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertTrue(explorer.explore('near'))                    # first order: it stands at (1, 2)
        self.assertTrue(explorer.home('near'))
        self.assertEqual(self.posted[-1][1], dict(action='goto', robot='far', x=1.0, y=2.0))
        near = explorer.status()['robots']['near']
        self.assertEqual((near['home'][:2], near['homing']), ([1.0, 2.0], False))   # it is said to head for (3, 4)
        self.doing.update(manual=[1.0, 2.0, 0.0])                    # its Optimus now says it heads for that point
        deadline = time.monotonic()+5.0
        while not explorer.status()['robots']['near'].get('homing') and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertEqual(explorer.status()['robots']['near']['text'], 'Retour au départ · 3 m')

    def test_a_refusal_is_reported_and_closing_stops_what_was_set_in_motion(self):
        explorer, remote = self.explorer(command=True)
        self.accepted = False
        self.assertFalse(explorer.goto('near', 3.0, 4.0))            # refused there: not an operator
        self.accepted = True
        self.assertTrue(explorer.explore('near'))
        self.posted.clear()
        explorer.close()
        self.assertEqual(self.orders(), [('http://robot:8090/api/explore', 'park', 'far')])

    def test_a_map_wiped_here_is_wiped_where_it_is_built(self):
        explorer, remote = self.explorer(command=True)
        deadline = time.monotonic()+5.0
        while not remote.trail and remote.pose is None and time.monotonic() < deadline:
            time.sleep(0.02)
        self.posted.clear()
        self.assertTrue(explorer.reset())                             # the robot is said busy: it carries on
        self.assertEqual(self.orders(), [('http://robot:8090/api/explore', 'reset', 'far')])
        with remote.state_lock:
            remote.remote_task = dict(remote.remote_task or {}, busy=False)
        self.posted.clear()
        self.assertTrue(explorer.reset())                             # stopped: it must stay so
        self.assertEqual(self.orders(), [('http://robot:8090/api/explore', 'reset', 'far'),
                                         ('http://robot:8090/api/explore', 'park', 'far')])

    def test_nothing_is_ever_posted_without_the_scenes_leave(self):
        explorer, remote = self.explorer(command=False)
        self.assertFalse(explorer.status()['available'])
        self.assertFalse(explorer.start())
        self.assertFalse(explorer.goto('near', 3.0, 4.0))
        self.assertFalse(remote.order('explore'))
        self.assertTrue(explorer.reset())                             # wipes the copy here, no more
        explorer.stop()
        explorer.close()
        self.assertEqual(self.posted, [])


class TwoOptimusTests(unittest.TestCase):
    """Each Optimus drives its robot and takes the other's map."""

    def test_only_a_busy_robot_that_answers_claims_where_it_goes(self):
        def worker(name, task, error=''):
            return SimpleNamespace(config=dict(id=name), error=error, task_status=lambda: task)
        going = dict(busy=True, goal=[4.0, 2.0, 0.1])
        workers = [worker('a', going), worker('b', dict(busy=False, goal=[1.0, 1.0, 0.0])),
                   worker('c', going, 'Carte distante injoignable'), worker('d', dict(busy=True, goal=None)),
                   SimpleNamespace(config=dict(id='driven here'), error='')]
        self.assertEqual(Explorer.heading_elsewhere(Explorer.__new__(Explorer), workers), [('a', (4.0, 2.0))])

    def test_a_map_its_optimus_already_placed_is_not_compared_here(self):
        rows = np.zeros((600, 12), dtype=np.float32)
        workers = [SimpleNamespace(config=dict(id='patrol'), integrated=10),
                   SimpleNamespace(config=dict(id='scout', recheck=False), integrated=math.inf)]
        robots = [dict(pose=[0, 0, 0, 0]), dict(pose=[1, 0, 0, 0])]
        fleet = SimpleNamespace(report=['old'], offsets={})
        self.assertFalse(Explorer.recheck(fleet, workers, [rows, rows], robots, 0.25))
        self.assertEqual(fleet.report, [])

    def test_a_received_map_whose_floor_is_tilted_is_left_out(self):
        def bare_floor(slope):
            i, j = np.meshgrid(np.arange(-64, 64), np.arange(-32, 32))
            rows = np.zeros((i.size, 12), dtype=np.float32)
            rows[:, 0], rows[:, 1], rows[:, 3] = i.ravel(), j.ravel(), 10
            rows[:, 2] = rows[:, 5] = -slope*(rows[:, 0]+0.5)*0.125
            return rows
        workers = [SimpleNamespace(config=dict(id='patrol', name='Patrol'), integrated=10),
                   SimpleNamespace(config=dict(id='scout', name='Scout', recheck=False), integrated=math.inf)]
        doubted = Explorer.doubt(None, workers, [bare_floor(0.0), bare_floor(0.045)], 0.125)
        self.assertEqual(list(doubted), ['scout'])
        self.assertIn('penché de 2.6', doubted['scout'])
        self.assertEqual(Explorer.doubt(None, workers, [bare_floor(0.0), bare_floor(0.002)], 0.125), {})
        # A map compared here (no "recheck": false) is moved, never left out.
        workers[1].config.pop('recheck')
        self.assertEqual(Explorer.doubt(None, workers, [bare_floor(0.0), bare_floor(0.045)], 0.125), {})

    def test_a_map_moved_with_a_tilt_has_its_floor_raised_where_it_stands(self):
        worker = RobotWorker(dict(ROBOT), None)
        self.addCleanup(worker.stop)
        look(worker, 0.0, 4.0, stamp=10.0)
        before = by_cell(worker.cache.columns())
        worker.reanchor(consistency.tilt(0.03, 0.0, 0.10), 'sol redressé')
        after = by_cell(worker.cache.columns())
        self.assertEqual(len(after), len(before))
        known = np.isfinite(before[:, 2])
        x = (before[:, 0]+0.5)*0.25
        np.testing.assert_allclose(after[known, 2], before[known, 2]+0.03*x[known]+0.10, atol=0.01)
        self.assertEqual(worker.map_moves, 1)

    def test_a_map_is_not_given_before_it_is_placed(self):
        source = RobotWorker(dict(ROBOT), None)
        self.addCleanup(source.stop)
        look(source, 0.0, 4.0, stamp=10.0)
        meta, rows = read(*export(source, placed=False))
        self.assertEqual((meta['placed'], meta['moved'], len(rows)), (False, 0, 0))
        meta, rows = read(*export(source))
        self.assertTrue(meta['placed'] and len(rows) > 0)

    def test_a_scene_extends_another(self):
        with tempfile.TemporaryDirectory() as folder:
            base = dict(port=1, exploration=dict(a=1, b=2), robots=[dict(id='patrol', x=1)])
            more = dict(extends='base.json', title='t', exploration=dict(b=3),
                        robots=[dict(id='scout'), dict(id='patrol', x=2)])
            Path(folder, 'base.json').write_text(json.dumps(base))
            Path(folder, 'more.json').write_text(json.dumps(more))
            scene = bodies.read_scene(Path(folder, 'more.json'))
        self.assertEqual(scene, dict(port=1, title='t', exploration=dict(a=1, b=3),
                                     robots=[dict(id='patrol', x=2), dict(id='scout')]))


class BusyTests(unittest.TestCase):
    def busy(self, active, manual=None, step=None):
        task = SimpleNamespace(manual=manual, step=step)
        return Explorer.busy(SimpleNamespace(tasks=dict(a=task), active=active), 'a')

    def test_a_robot_stopped_by_hand_is_not_busy_even_while_the_fleet_explores(self):
        self.assertTrue(self.busy(True))
        self.assertFalse(self.busy(False))
        self.assertFalse(self.busy(True, manual=dict(held='parked')))
        self.assertTrue(self.busy(False, manual=dict(held=None)))       # on its way to a point
        self.assertTrue(self.busy(False, step=object()))                # a move asked for by hand
        self.assertFalse(Explorer.busy(SimpleNamespace(tasks={}, active=True), 'nobody'))


class OutOfPlaceTests(unittest.TestCase):
    def reason(self, placed, beside=True, restarts=0):
        config = dict(id='scout', beside=dict(robot='patrol', offset=[0, 1, 0]) if beside else None)
        worker = SimpleNamespace(config=config, odometry_restarts=restarts)
        return Explorer.misplaced(SimpleNamespace(placed=placed), worker)

    def test_a_robot_is_driven_only_once_placed_and_until_its_odometry_restarts(self):
        self.assertIsNone(self.reason({}, beside=False))
        self.assertEqual(self.reason({}), 'unplaced')
        self.assertIsNone(self.reason(dict(scout=0)))
        self.assertEqual(self.reason(dict(scout=0), restarts=1), 'lost')

    def test_a_robot_gets_its_starting_point_only_once_placed(self):
        config = dict(id='scout', beside=dict(robot='patrol', offset=[0, 1, 0]))
        worker = SimpleNamespace(config=config, odometry_restarts=0, pose=[5.0, 6.0, 0.0, 0.0], trail=[[5.0, 6.0, 0.0]])
        fleet = Explorer.__new__(Explorer)
        fleet.tasks, fleet.proxies, fleet.placed = dict(scout=SimpleNamespace(worker=worker)), {}, {}
        fleet.remember_home('scout')                  # its pose is still in its own frame
        self.assertIsNone(fleet.home_of('scout'))
        fleet.placed = dict(scout=0)
        worker.pose = [1.0, 2.0, 0.0, 0.0]            # the same place, in the common frame now
        fleet.remember_home('scout')
        self.assertEqual(fleet.home_of('scout'), (1.0, 2.0))

    def test_a_worker_counts_the_restarts_of_its_odometry(self):
        worker = RobotWorker(dict(ROBOT), None)
        try:
            for counter in (4, 4, 5):
                worker.reset(counter)
            self.assertEqual((worker.odometry_restarts, worker.epoch), (1, 1))
        finally:
            worker.stop()


class BesideTests(unittest.TestCase):
    def worker(self, robot, pose, floor_z, beside=None):
        cache = SimpleNamespace(ground_at=lambda xy, radius: np.array([floor_z], dtype=np.float32))
        worker = SimpleNamespace(config=dict(id=robot, name=robot.title(), beside=beside), cache=cache,
                                 cache_lock=threading.Lock(), pose=pose, placed=[])
        worker.place = lambda move, text: worker.placed.append((move, text))
        return worker

    def place(self, workers):
        explorer = SimpleNamespace(placed={}, memory=dict(seen=1))
        robots = [dict(id=worker.config['id'], pose=worker.pose) for worker in workers]
        return explorer, Explorer.place_beside(explorer, workers, robots)

    def test_a_robot_is_put_where_the_tape_says_it_stands(self):
        # The reference looks along +y at (10, 5); the other one stands 1.5 m to its left
        # (towards -x), turned 90 degrees further, wherever its own odometry says it is.
        anchor = self.worker('patrol', [10.0, 5.0, 0.0, math.pi/2], floor_z=-0.74)
        other = self.worker('scout', [-3.0, 2.0, 0.1, 0.4], floor_z=-0.30,
                            beside=dict(robot='patrol', offset=[0.0, 1.5, 90.0]))
        explorer, placed = self.place([anchor, other])
        self.assertTrue(placed)
        self.assertEqual((explorer.placed, explorer.memory, anchor.placed), ({'scout': 0}, {}, []))
        move, text = other.placed[0]
        pose = carry(move, np.zeros((0, 3)), np.eye(3), np.zeros(3), other.pose)[3]
        np.testing.assert_allclose(pose[:2], [8.5, 5.0], atol=1e-9)
        self.assertAlmostEqual(math.remainder(pose[3]-math.pi, 2*math.pi), 0.0, places=9)
        # Its floor (-0.30 in its frame) comes to the height of the reference's (-0.74).
        self.assertAlmostEqual(float(move[2, 3]), -0.44, places=5)
        self.assertIn('Patrol', text)
        # Once only: the robots drive apart afterwards.
        self.assertFalse(Explorer.place_beside(explorer, [anchor, other],
                                               [dict(id='patrol', pose=anchor.pose), dict(id='scout', pose=other.pose)]))

    def test_without_an_offset_the_place_comes_from_the_two_maps(self):
        anchor = self.worker('patrol', [10.0, 5.0, 0.0, math.pi/2], floor_z=-0.74)
        other = self.worker('scout', [-3.0, 2.0, 0.1, 0.4], floor_z=-0.30, beside=dict(robot='patrol'))
        said = []
        other.note = said.append
        explorer = Explorer.__new__(Explorer)
        explorer.placed, explorer.memory = {}, dict(seen=1)
        robots = [dict(id='patrol', pose=anchor.pose), dict(id='scout', pose=other.pose)]
        columns = [np.zeros((0, 9), dtype=np.float32), np.ones((3, 9), dtype=np.float32)]
        asked = []

        def locate(reference, own, guess, centre, cell):
            asked.append((len(reference), len(own), tuple(centre), cell))
            # the guess puts the robot on the other one, heading as it does
            np.testing.assert_allclose(carry(guess, np.zeros((0, 3)), np.eye(3), np.zeros(3), other.pose)[3][:2], [10.0, 5.0])
            return answers.pop(0)

        # 1.5 m to the left of the reference (towards -x), turned 90 degrees further
        there = consistency.about(math.pi-0.4, other.pose[:2], (8.5+3.0, 5.0-2.0))
        answers = [None, dict(move=None, match=0.61, second=0.58), dict(move=there, match=0.82, second=0.4)]
        with mock.patch.object(consistency, 'locate', locate):
            self.assertFalse(explorer.place_beside([anchor, other], robots, columns, 0.125))    # too little map yet
            self.assertFalse(explorer.place_beside([anchor, other], robots, columns, 0.125))    # not asked again so soon
            self.assertEqual(asked, [(0, 3, (10.0, 5.0), 0.125)])
            explorer.located_at = {}
            self.assertFalse(explorer.place_beside([anchor, other], robots, columns, 0.125))    # two places as good
            self.assertEqual((explorer.placed, other.placed), ({}, []))
            self.assertIn('rien de net (meilleur essai 60 % en commun, un autre endroit à 60 %)', said[-1])
            explorer.located_at = {}
            self.assertTrue(explorer.place_beside([anchor, other], robots, columns, 0.125))
        self.assertEqual((explorer.placed, explorer.memory), ({'scout': 0}, {}))
        move, text = other.placed[0]
        pose = carry(move, np.zeros((0, 3)), np.eye(3), np.zeros(3), other.pose)[3]
        np.testing.assert_allclose(pose[:2], [8.5, 5.0], atol=1e-9)
        self.assertAlmostEqual(float(move[2, 3]), -0.44, places=5)      # the floors set on each other, as with a tape
        self.assertIn('0.00 m devant Patrol, +1.50 m à sa gauche, cap +90° (82 % en commun, 40 % au mieux ailleurs)', text)
        self.assertIn('"offset": [0.00, 1.50, 90.0]', text)
        # Without the maps (an older caller), such a robot simply stays unplaced.
        explorer.placed = {}
        self.assertFalse(explorer.place_beside([anchor, other], robots))

    def test_it_waits_for_both_poses_and_both_floors(self):
        beside = dict(robot='patrol', offset=[0.0, 1.5, 0.0])
        for anchor_pose, floor_z in ((None, -0.3), ([0.0, 0.0, 0.0, 0.0], math.nan)):
            anchor = self.worker('patrol', anchor_pose, floor_z=-0.74)
            other = self.worker('scout', [1.0, 1.0, 0.0, 0.0], floor_z=floor_z, beside=beside)
            explorer, placed = self.place([anchor, other])
            self.assertFalse(placed)
            self.assertEqual((explorer.placed, other.placed), ({}, []))


class PlacedFrameTests(unittest.TestCase):
    def test_a_reset_of_the_map_returns_to_the_placed_frame(self):
        worker = RobotWorker(dict(ROBOT), None)
        try:
            move = np.eye(4)
            move[:3, 3] = [2.0, -1.0, 0.3]
            worker.place(move, 'placed')
            worker.reset_map()
            np.testing.assert_allclose(worker.frame, move)
        finally:
            worker.stop()


if __name__ == '__main__':
    unittest.main()
