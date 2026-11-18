"""
Evaluate our team against an opponent on random maps, playing both colours.

Usage (from the pacman-agent folder, venv active):
    python scripts/eval.py                       # 20 games vs baseline_team
    python scripts/eval.py -n 40 -o agents/old/my_team.py -j 8

Each game runs in its own process (this is only the local test harness;
the agent itself never uses threads/processes).
"""
import argparse
import os
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTEST = os.path.join(ROOT, 'pacman-contest', 'src', 'contest')


def play(team, opponent, seed, we_are_red):
    red, blue = (team, opponent) if we_are_red else (opponent, team)
    cmd = [sys.executable, 'capture.py', '-r', red, '-b', blue, '-q', '-l', f'RANDOM{seed}']
    out = subprocess.run(cmd, cwd=CONTEST, capture_output=True, text=True)
    text = out.stdout + out.stderr

    m = re.search(r'The (Red|Blue) team (?:wins by (\d+)|has returned at least)', text)
    if m:
        winner = m.group(1)
        margin = int(m.group(2)) if m.group(2) else 99   # 99 = won by eating all food
    elif 'Tie game' in text:
        winner, margin = None, 0
    else:
        winner, margin = 'ERROR', 0

    our_colour = 'Red' if we_are_red else 'Blue'
    if winner == 'ERROR':
        result = 'error'
    elif winner is None:
        result = 'tie'
    else:
        result = 'win' if winner == our_colour else 'loss'
    warnings = len(re.findall(r'took too long', text))
    crashed = 'crashed' in text or 'Traceback' in text
    return dict(seed=seed, red=we_are_red, result=result,
                margin=margin if result == 'win' else -margin,
                warnings=warnings, crashed=crashed, tail=text[-600:])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('-t', '--team', default=os.path.join(ROOT, 'my_team.py'))
    p.add_argument('-o', '--opponent', default='baseline_team')
    p.add_argument('-n', '--games', type=int, default=20, help='total games (half as red)')
    p.add_argument('-j', '--jobs', type=int, default=os.cpu_count())
    p.add_argument('-s', '--seed', type=int, default=None)
    args = p.parse_args()

    rng = random.Random(args.seed)
    seeds = [rng.randint(0, 10 ** 6) for _ in range((args.games + 1) // 2)]
    jobs = [(s, red) for s in seeds for red in (True, False)][:args.games]

    team = os.path.abspath(args.team)
    opp = args.opponent if args.opponent.endswith('team') and not os.path.exists(args.opponent) \
        else os.path.abspath(args.opponent)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        results = list(ex.map(lambda j: play(team, opp, *j), jobs))

    for r in results:
        flag = ' CRASH' if r['crashed'] else ''
        flag += f" warn={r['warnings']}" if r['warnings'] else ''
        print(f"seed {r['seed']:>7} {'red ' if r['red'] else 'blue'}  {r['result']:<5} {r['margin']:>4}{flag}")
        if r['result'] == 'error' or r['crashed']:
            print('   ', r['tail'].replace('\n', '\n    '))

    n = len(results)
    wins = sum(r['result'] == 'win' for r in results)
    ties = sum(r['result'] == 'tie' for r in results)
    losses = sum(r['result'] == 'loss' for r in results)
    avg_margin = sum(r['margin'] for r in results) / n
    print(f"\n{wins}W {ties}T {losses}L of {n}  win rate {wins / n:.0%}  avg margin {avg_margin:+.1f}  "
          f"warnings {sum(r['warnings'] for r in results)}  crashes {sum(r['crashed'] for r in results)}")


if __name__ == '__main__':
    main()
