"""The bodies of the robot models (bodies.json), and the scenes that use them.

A robot of robots*.json names its model with "body": "hunter_2". Its entry then gets every
key of that model; the keys written in the entry itself win. Keys that start with "_" are
notes for the people who fill the file, never read here.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BODIES_FILE = ROOT / 'bodies.json'


def read_scene(path):
    """The JSON of a scene file. With "extends": "<another scene file, next to it>", it is
    that scene with this file's keys over it: `exploration` is merged key by key, and
    its `robots` are added to the other's (a robot with the same id: its keys replace
    that robot's)."""
    path = Path(path)
    scene = json.loads(path.read_text())
    parent = scene.pop('extends', None)
    if parent is None:
        return scene
    base = read_scene(path.parent/parent)
    robots = [dict(robot) for robot in base.get('robots', [])]
    for robot in scene.pop('robots', []):
        known = next((r for r in robots if r.get('id') == robot.get('id')), None)
        if known is None:
            robots.append(robot)
        else:
            known.update(robot)
    exploration = dict(base.get('exploration') or {})
    exploration.update(scene.pop('exploration', None) or {})
    base.update(scene)
    base['robots'] = robots
    if exploration:
        base['exploration'] = exploration
    return base


def load_scene(path):
    """A scene file (robots*.json), each robot completed with the body of its model."""
    scene = read_scene(path)
    if not BODIES_FILE.exists():
        return scene
    bodies = json.loads(BODIES_FILE.read_text())
    robots = []
    for robot in scene.get('robots', []):
        robots.append(with_body(robot, bodies))
    scene['robots'] = robots
    return scene


def with_body(robot, bodies):
    """`robot` with the keys of the model it names; itself when it names none."""
    name = robot.get('body')
    if name is None:
        return robot
    if name not in bodies:
        raise KeyError(f"robot {robot.get('id')}: no body '{name}' in bodies.json")
    merged = {}
    for key, value in bodies[name].items():
        if key.startswith('_'):
            continue
        merged[key] = value
    merged.update(robot)
    return merged
