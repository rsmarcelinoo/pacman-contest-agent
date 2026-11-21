"""
Train the Q-learning weights of my_team.py with parallel self-contained games.

Each round:
  1. every worker copies the current master weights to its own file,
  2. plays `--games` training games (capture.py -x) on random maps, half as
     red and half as blue, against the chosen opponent,
  3. the master weights become the average of all workers' weights.

Usage (from the pacman-agent folder, venv active):
    python scripts/train.py --rounds 5 --games 4 -o baseline_team
    python scripts/train.py --rounds 5 --games 4 -o self      # vs frozen copy of ourselves
    python scripts/train.py --bake                            # write my_team_trained.py

Master weights live in training/weights.json. `--reset` starts again from the
hand-set DEFAULT_WEIGHTS in my_team.py.
"""
import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTEST = os.path.join(ROOT, 'pacman-contest', 'src', 'contest')
TEAM = os.path.join(ROOT, 'my_team.py')
OUT = os.path.join(ROOT, 'training')
MASTER = os.path.join(OUT, 'weights.json')


def default_weights():
    """Read DEFAULT_WEIGHTS out of my_team.py without importing the contest package."""
    src = open(TEAM).read()
    block = re.search(r'DEFAULT_WEIGHTS = (\{.*?\n\})', src, re.S).group(1)
    return eval(block)


def frozen_copy(path):
    """Copy of my_team.py that never learns (opponent for self-play)."""
    src = open(TEAM).read().replace('self.training = num_training > 0', 'self.training = False')
    if os.path.exists(MASTER):   # the frozen opponent plays with the current master weights
        w = json.load(open(MASTER))
        src = bake_into(src, w)
    open(path, 'w').write(src)
    return path


def bake_into(src, weights):
    body = json.dumps(weights, indent=4, sort_keys=True)
    return re.sub(r'DEFAULT_WEIGHTS = \{.*?\n\}', lambda _: 'DEFAULT_WEIGHTS = ' + body, src, count=1, flags=re.S)


def worker(wid, round_no, games, opponent):
    wfile = os.path.join(OUT, f'worker_{wid}.json')
    shutil.copy(MASTER, wfile)
    we_red = wid % 2 == 0
    red, blue = (TEAM, opponent) if we_red else (opponent, TEAM)
    seed = random.randint(0, 10 ** 6)
    # -n games+1: capture.py divides by the number of non-training games
    cmd = [sys.executable, 'capture.py', '-r', red, '-b', blue, '-q', '-l', 'RANDOM',
           '-x', str(games), '-n', str(games + 1)]
    env = dict(os.environ, PACMAN_WEIGHTS=wfile, PYTHONHASHSEED=str(seed))
    out = subprocess.run(cmd, cwd=CONTEST, capture_output=True, text=True, env=env)
    text = out.stdout + out.stderr
    m = re.search(r'The (Red|Blue) team (?:wins|has returned)', text)
    if 'Traceback' in text:
        print(f'worker {wid} crashed:\n{text[-1500:]}')
        return None
    won = None if not m else (m.group(1) == ('Red' if we_red else 'Blue'))
    return wfile, won


def average(files):
    acc = {}
    for f in files:
        for role, w in json.load(open(f)).items():
            for k, v in w.items():
                acc.setdefault(role, {}).setdefault(k, []).append(v)
    return {r: {k: sum(v) / len(v) for k, v in w.items()} for r, w in acc.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rounds', type=int, default=5)
    p.add_argument('--games', type=int, default=4, help='training games per worker per round')
    p.add_argument('-j', '--jobs', type=int, default=os.cpu_count())
    p.add_argument('-o', '--opponent', default='baseline_team', help="'self' or a team file/name")
    p.add_argument('--reset', action='store_true')
    p.add_argument('--bake', action='store_true', help='write my_team_trained.py with master weights')
    args = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    if args.reset or not os.path.exists(MASTER):
        json.dump(default_weights(), open(MASTER, 'w'), indent=2, sort_keys=True)

    if args.bake:
        dst = os.path.join(OUT, 'my_team_trained.py')
        open(dst, 'w').write(bake_into(open(TEAM).read(), json.load(open(MASTER))))
        print('wrote', dst)
        return

    for rnd in range(1, args.rounds + 1):
        if args.opponent == 'self':
            opponent = frozen_copy(os.path.join(OUT, 'frozen_team.py'))
        elif os.path.exists(args.opponent):
            opponent = os.path.abspath(args.opponent)
        else:
            opponent = args.opponent
        with ThreadPoolExecutor(max_workers=args.jobs) as ex:
            res = list(ex.map(lambda w: worker(w, rnd, args.games, opponent), range(args.jobs)))
        res = [r for r in res if r]
        new = average([f for f, _ in res])
        json.dump(new, open(MASTER, 'w'), indent=2, sort_keys=True)
        wins = sum(1 for _, w in res if w)
        print(f'round {rnd}: last-game wins {wins}/{len(res)}')
        for role, w in new.items():
            top = ', '.join(f'{k}={v:.1f}' for k, v in sorted(w.items()))
            print(f'   {role}: {top}')


if __name__ == '__main__':
    main()
