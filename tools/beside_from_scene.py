#!/usr/bin/env python3
"""Write into a scene file where a robot stands next to another one right now, read from the
scene that is running: its "beside" offset [metres ahead, metres to the left, heading in degrees].

A scene places a robot with "beside" once, when it starts, from where both robots stand at
that moment. So before every restart of a scene whose maps agree: stop both robots, run this,
then restart the scene without moving them.

    python3 tools/beside_from_scene.py robots.duo.json http://192.168.14.55:8094

Read-only towards the robots: one GET of /api/state. Refuses to write while a robot moves,
while a pose is old, or while the running scene has not found the two maps to agree.
"""
import json
import math
import re
import sys
import urllib.request

POSE_AGE_MAX_S = 5.0     # the pose of a robot that has not been heard for longer is not used


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    path, site = sys.argv[1], sys.argv[2].rstrip('/')
    scene = json.load(open(path))
    placed = [robot for robot in scene['robots'] if robot.get('beside')]
    if len(placed) != 1:
        sys.exit(f'{path} : il faut exactement un robot avec "beside", trouvé {len(placed)}')
    robot_id, anchor_id = placed[0]['id'], placed[0]['beside']['robot']
    state = json.load(urllib.request.urlopen(site+'/api/state', timeout=6))
    robots = {robot['id']: robot for robot in state['robots']}
    tasks = state['exploration']['robots']
    for name in (robot_id, anchor_id):
        robot = robots.get(name)
        if robot is None or not robot.get('pose'):
            sys.exit(f'{name} : pas de position dans la scène qui tourne')
        if robot.get('age') is None or robot['age'] > POSE_AGE_MAX_S:
            sys.exit(f"{name} : dernière position vieille de {robot.get('age')} s, rien n'est écrit")
        speed = (tasks.get(name) or {}).get('v') or 0.0
        if abs(speed) > 0.01 or (tasks.get(name) or {}).get('status') == 'moving':
            sys.exit(f"{name} roule ({speed:+.2f} m/s) : arrête les deux robots, puis relance cette commande")
    checks = [entry for entry in state['exploration'].get('check') or [] if entry['robot'] == robot_id]
    if not checks or checks[0]['state'] != 'ok':
        found = checks[0]['state'] if checks else 'aucune comparaison'
        sys.exit(f"les deux cartes ne sont pas déclarées d'accord par la scène ({found}) : rien n'est écrit")
    anchor, pose = robots[anchor_id]['pose'], robots[robot_id]['pose']
    dx, dy = pose[0]-anchor[0], pose[1]-anchor[1]
    cos, sin = math.cos(anchor[3]), math.sin(anchor[3])
    ahead, left = cos*dx+sin*dy, -sin*dx+cos*dy
    heading = math.degrees((pose[3]-anchor[3]+math.pi) % (2*math.pi)-math.pi)
    text = open(path).read()
    pattern = re.compile(r'("beside": \{\s*"robot": "%s",\s*"offset": \[)[^\]]*(\])' % re.escape(anchor_id))
    if len(pattern.findall(text)) != 1:
        sys.exit(f'{path} : le bloc "beside" n\'a pas la forme attendue, rien n\'est écrit')
    before = placed[0]['beside']['offset']
    written = '%.2f, %.2f, %.1f' % (ahead, left, heading)
    open(path, 'w').write(pattern.sub(lambda match: match.group(1)+written+match.group(2), text))
    print(f'{robot_id} à côté de {anchor_id} : {before} -> [{written}] écrit dans {path} '
          f"(cartes d'accord à {checks[0]['match']*100:.0f} %)")
    print('Relance la scène sans bouger les robots.')


if __name__ == '__main__':
    main()
