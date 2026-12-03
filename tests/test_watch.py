"""Watch over a post: fusion of the robots' sightings, identification, alert; the
forest scene it is shown in; the rounds of the robots."""
import math
import unittest
import numpy as np
from exploration import explore
from exploration.sectors import Sectors
from perception.terrain_ground import terrain_ground
from sources import demo_source, synthetic_lidar as L
from surveillance.watch import Contacts, bearing


def sighting(x, y, vx=1.0, vy=0.0, size=(0.5, 0.5, 1.7), moving=True):
    return dict(x=x, y=y, z=0.0, vx=vx, vy=vy, size=list(size), moving=moving)


def walk(watch, seconds, sightings, fleet=(), badges=lambda t: (), start=0.0, step=0.2):
    """Feed the watch every `step` seconds; `sightings(t)` gives what the robots see."""
    shown = []
    for k in range(int(round(seconds/step))+1):
        t = start+k*step
        shown = watch.update(sightings(t), list(fleet), list(badges(t)), t)
    return shown


class ContactTests(unittest.TestCase):
    def test_two_robots_seeing_one_person_make_one_contact(self):
        watch = Contacts()
        seen = lambda t: [('a', sighting(10+t, 0.1)), ('b', sighting(10.2+t, -0.1))]
        shown = walk(watch, 3.0, seen)
        self.assertEqual(len(shown), 1)
        self.assertEqual(shown[0]['seen_by'], ['a', 'b'])
        self.assertAlmostEqual(shown[0]['x'], 13.1, delta=0.2)

    def test_stranger_is_named_only_after_being_watched(self):
        watch = Contacts(dict(identify_s=1.5))
        seen = lambda t: [('a', sighting(30+t, 0))]
        self.assertEqual([c['kind'] for c in walk(watch, 1.0, seen)], ['inconnu'])
        self.assertEqual([c['kind'] for c in walk(watch, 1.5, seen, start=1.2)], ['ennemi'])

    def test_beacon_makes_a_friend_and_keeps_it_one(self):
        watch = Contacts()
        seen = lambda t: [('a', sighting(8+t, 0))]
        badges = lambda t: [('Sentinelle', 8.3+t, 0.2)]
        shown = walk(watch, 3.0, seen, badges=badges)
        self.assertEqual([(c['kind'], c['name']) for c in shown], [('ami', 'Sentinelle')])
        # The beacon is not heard for a moment: still one of ours.
        shown = walk(watch, 1.0, seen, start=3.2)
        self.assertEqual(shown[0]['kind'], 'ami')

    def test_friend_and_stranger_side_by_side_stay_apart(self):
        watch = Contacts()
        seen = lambda t: [('a', sighting(8+t, 0)), ('a', sighting(8+t, 6))]
        shown = walk(watch, 4.0, seen, badges=lambda t: [('Éclaireur', 8+t, 0)])
        self.assertEqual(sorted(c['kind'] for c in shown), ['ami', 'ennemi'])
        self.assertEqual(shown[0]['kind'], 'ennemi')              # strangers come first

    def test_robots_and_things_that_are_not_people_are_no_contacts(self):
        watch = Contacts()
        seen = lambda t: [('a', sighting(5+t, 0)),                              # robot b, seen by a
                          ('a', sighting(20+t, 0, size=(4.2, 1.8, 1.5))),       # a car
                          ('a', sighting(30+t, 5, size=(1.0, 0.2, 0.3))),       # a ring sliding on a trunk
                          ('a', sighting(40, 0, moving=False))]                 # a post
        shown = walk(watch, 4.0, seen, fleet=[(5.1+k*0.2, 0) for k in range(30)])
        self.assertEqual(shown, [])

    def test_contact_must_go_somewhere(self):
        watch = Contacts()
        jitter = lambda t: [('a', sighting(12+0.2*math.sin(9*t), 0))]           # foliage swinging
        self.assertEqual(walk(watch, 4.0, jitter), [])

    def test_lost_contact_is_remembered_then_forgotten(self):
        watch = Contacts(dict(memory_s=20))
        walk(watch, 3.0, lambda t: [('a', sighting(30+t, 0))])
        shown = walk(watch, 6.0, lambda t: [], start=3.2)
        self.assertEqual(len(shown), 1)
        self.assertAlmostEqual(shown[0]['lost_s'], 6.2, delta=0.3)
        self.assertAlmostEqual(shown[0]['x'], 33.0, delta=0.3)                  # where it was last seen
        # Seen again a little farther along its way: the same contact.
        again = walk(watch, 1.0, lambda t: [('b', sighting(30+t, 0))], start=9.4)
        self.assertEqual((again[0]['id'], again[0]['lost_s'], again[0]['seen_by']), (shown[0]['id'], 0, ['b']))
        self.assertEqual(walk(watch, 25.0, lambda t: [], start=10.6), [])

    def test_friend_found_again_elsewhere_is_not_counted_twice(self):
        watch = Contacts()
        badges = lambda t: [('Sentinelle', 8+t, 0)]
        walk(watch, 3.0, lambda t: [('a', sighting(8+t, 0))], badges=badges)
        # Out of sight for ten seconds, then seen by another robot far from where he was lost.
        walk(watch, 1.0, lambda t: [], badges=badges, start=3.2)
        shown = walk(watch, 3.0, lambda t: [('b', sighting(8+t, 0))], badges=badges, start=13.0)
        self.assertEqual([(c['kind'], c['name'], c['lost_s']) for c in shown], [('ami', 'Sentinelle', 0)])

    def test_alert_inside_the_inner_circle_only(self):
        watch = Contacts(dict(post=[0, 0], alert_m=25))
        far = walk(watch, 3.0, lambda t: [('a', sighting(40-t, 0, vx=-1))])
        self.assertFalse(far[0]['alert'])
        near = walk(watch, 3.0, lambda t: [('a', sighting(40-t, 0, vx=-1))], start=17.0)
        self.assertEqual((near[0]['kind'], near[0]['alert'], near[0]['bearing']), ('ennemi', True, 'E'))
        self.assertAlmostEqual(near[0]['range_m'], 20.0, delta=0.5)
        # A friend that close is no alert.
        friend = Contacts(dict(post=[0, 0], alert_m=25))
        shown = walk(friend, 3.0, lambda t: [('a', sighting(10+t, 0))], badges=lambda t: [('S', 10+t, 0)])
        self.assertFalse(shown[0]['alert'])

    def test_bearing_is_a_compass(self):
        self.assertEqual([bearing(*d)[0] for d in ((0, 1), (1, 1), (1, 0), (0, -1), (-1, 0), (-1, 1))],
                         ['N', 'NE', 'E', 'S', 'O', 'NO'])


class CampTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = demo_source.scene('camp')

    def test_paths_and_clearing_are_free(self):
        scene = self.scene
        self.assertGreater(len(scene.spheres), 400)                 # a forest
        for x, y, radius, _ in scene.cylinders:
            self.assertGreater(math.hypot(x, y), 7.0)               # nothing in the clearing but the tent
            for patrol in scene.patrols:
                self.assertGreater(L.path_distance(patrol.path, x, y), radius+1.2)
        self.assertEqual(sorted(p.role for p in scene.patrols), ['ami', 'ami', 'ennemi', 'ennemi', 'ennemi'])

    def test_fast_cast_matches_the_plain_one(self):
        """Angular windows and long strides are shortcuts: the scan must not change."""
        fast, plain = demo_source.scene('camp'), demo_source.scene('camp')
        plain.cull, plain.slope = False, None
        for scene in (fast, plain):
            scene.spheres, scene.grass = [], 0.0                    # the leaves are drawn at random
        origin, rotation = np.array([12.0, -7.0, float(fast.ground_z(12.0, -7.0))+0.9]), L.yaw_matrix(0.4)
        bodies = [(*p.pose(), p.half, p.height, L.MOVING) for p in fast.patrols]
        a, la = L.cast(fast, origin, rotation, 0.0, columns=256, noise=0, dropout=0, bodies=bodies)
        b, lb = L.cast(plain, origin, rotation, 0.0, columns=256, noise=0, dropout=0, bodies=bodies)
        self.assertEqual(len(a), len(b))
        self.assertLess((la != lb).mean(), 0.002)
        self.assertLess(np.abs(a-b)[la == lb].max(), 0.01)

    def test_crowns_seen_from_afar_are_not_ground(self):
        scene = demo_source.scene('camp')
        origin, rotation = np.array([20.0, 15.0, float(scene.ground_z(20.0, 15.0))+0.9]), L.yaw_matrix(0.4)
        sensor, labels = L.cast(scene, origin, rotation, 0.0, columns=512)
        ground = terrain_ground(sensor @ rotation.T+origin, origin)
        self.assertGreater((labels == L.FOLIAGE).sum(), 500)
        self.assertLess((ground & (labels == L.FOLIAGE)).sum(), 5)
        self.assertGreater((ground & (labels == L.GROUND)).sum()/(labels == L.GROUND).sum(), 0.98)

    def test_world_tells_who_carries_a_beacon(self):
        world = demo_source.World('camp')
        try:
            self.assertEqual(sorted(name for name, _, _ in world.badges()), ['Sentinelle', 'Éclaireur'])
            self.assertEqual(len(world.people()), 5)
        finally:
            world.close()


class RoundTests(unittest.TestCase):
    def test_idle_robots_go_back_to_what_has_warmed_up_and_spread_out(self):
        index = np.arange(-120, 120)
        ix, iy = (a.ravel() for a in np.meshgrid(index, index))
        rows = np.column_stack((ix, iy, 0*ix, np.full(len(ix), 5.0), 0*ix, np.full(len(ix), np.nan))).astype(np.float32)
        config = {**explore.DEFAULTS, 'patrol': True, 'radius_m': 25.0}
        poses = {'a': (-2.0, 0.0, 0.0, 0.0), 'b': (2.0, 0.0, 0.0, 0.0)}
        grid = explore.build_map([rows], 0.25, [dict(pose=p, trail=[]) for p in poses.values()], config)

        class Stub:
            kind, goal = 'explore', None
        explorer = explore.Explorer.__new__(explore.Explorer)       # the planner alone: no thread, no robot
        explorer.proxies, explorer.ordered, explorer.placed = {}, set(), {}    # no robot driven elsewhere
        explorer.doubted = {}                                   # no map received from another Optimus
        explorer.config, explorer.origin, explorer.put_off = config, (0.0, 0.0), []
        explorer.sectors = Sectors.around(explorer.origin, config['radius_m'])
        searches = []
        for pose in poses.values():
            dist, parent = explore.dijkstra(grid.cost, grid.index(*pose[:2]))
            searches.append(dict(task=Stub(), dist=dist, parent=parent))
        # The whole ground has just been seen: nowhere to go back to.
        explorer.sectors.update(grid, 1000.0, poses.values())
        self.assertEqual(explorer.rounds(searches, {}, grid, poses, now=1000.0), {})
        # Five minutes later the robots have not moved: what they do not look at has warmed up.
        explorer.sectors.update(grid, 1300.0, poses.values())
        rounds = explorer.rounds(searches, {}, grid, poses, now=1300.0)
        self.assertEqual(sorted(rounds), [0, 1])
        goals = [grid.world(*rounds[r][1]) for r in (0, 1)]
        look_m = explorer.sectors.config['look_m']
        for (x, y), pose in zip(goals, poses.values()):
            self.assertLessEqual(max(abs(x), abs(y)), 25.0)                          # inside the area
            self.assertGreaterEqual(math.hypot(x-pose[0], y-pose[1]), look_m-1.0)    # not what a robot looks at
        self.assertGreater(math.dist(*goals), look_m)                                # each its own way
        # A place that could not be reached is left alone for a while, and what is next to it.
        explorer.put_off.append((*goals[0], 1300.0+config['revisit_retry_s']))
        again = explorer.rounds(searches, {}, grid, poses, now=1300.0)
        self.assertGreater(math.dist(grid.world(*again[0][1]), goals[0]), explore.PUT_OFF_M)
        later = explorer.rounds(searches, {}, grid, poses, now=1300.0+config['revisit_retry_s']+1)
        self.assertEqual(later[0][1], rounds[0][1])


if __name__ == '__main__':
    unittest.main()
