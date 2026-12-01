"""
Improve the contest weights by win rate (hill climbing / (1+1) evolution strategy).
Meant to run unattended for hours; safe to stop (Ctrl+C) and restart at any time.

Each iteration:
  1. candidate = current best weights with a few of them randomly scaled
     (signs are kept, so "bad things" stay bad and "good things" stay good);
  2. candidate plays the best on --games random maps (both colours, same maps);
  3. if it wins clearly, it plays a second batch on new maps to confirm
     (filters out lucky streaks);
  4. accepted -> it becomes the new best (saved immediately).

Files (all in training/):
  best_weights.json   current best, resumed on restart
  tune_log.txt        one line per iteration
  tune/               temporary team files

Usage (from the pacman-agent folder, venv active):
    python scripts/tune.py                    # run until stopped
    python scripts/tune.py --hours 8          # stop after 8 hours
    python scripts/tune.py --apply            # write best_weights.json into my_team.py
    python scripts/tune.py --pool --hours 8   # judge vs the opponent pool (see opponents.py)

--pool mode: candidate and best play the SAME sampled opponents on the same maps/colours;
each pair of games is compared (win 20 / tie 10 / loss 0, plus margin clipped to +-10).
W-L in the log = paired games the candidate did better/worse in; "margin" = total score gain.
Opponents we do badly against are sampled up to 5x more often.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval import play                                   # noqa: E402
from train import bake_into, default_weights, TEAM, OUT  # noqa: E402
from opponents import load_pool                          # noqa: E402

BEST = os.path.join(OUT, 'best_weights.json')
LOG = os.path.join(OUT, 'tune_log.txt')
TMP = os.path.join(OUT, 'tune')
FIXED = {'go_home', 'bias'}   # rule-like / irrelevant to the choice of action


def write_team(weights, name):
    path = os.path.join(TMP, name)
    with open(path, 'w') as fh:
        fh.write(bake_into(open(TEAM).read(), weights))
    return path


def mutate(weights, rng, n_changes, sigma):
    cand = json.loads(json.dumps(weights))
    keys = [(r, k) for r, w in cand.items() for k in w if k not in FIXED and w[k] != 0]
    changed = []
    for role, k in rng.sample(keys, min(n_changes, len(keys))):
        factor = math.exp(rng.gauss(0, sigma))
        cand[role][k] *= factor
        changed.append(f'{role[:3]}.{k} x{factor:.2f}')
    return cand, changed


def match(cand_file, best_file, games, jobs, rng):
    """Paired games: every map is played once as red and once as blue."""
    seeds = [rng.randint(0, 10 ** 6) for _ in range(games // 2)]
    jobs_list = [(s, red) for s in seeds for red in (True, False)]
    with ThreadPoolExecutor(max_workers=jobs) as ex:
        res = list(ex.map(lambda j: play(cand_file, best_file, *j), jobs_list))
    w = sum(r['result'] == 'win' for r in res)
    l = sum(r['result'] == 'loss' for r in res)
    margin = sum(r['margin'] for r in res)
    errors = sum(r['result'] == 'error' or r['crashed'] or r['warnings'] > 0 for r in res)
    return w, l, margin, errors


def game_score(r):
    """Win 20, tie 10, loss 0, plus the score margin clipped to +-10 (so 'win big' beats 'win small')."""
    pts = {'win': 20, 'tie': 10}.get(r['result'], 0)
    return pts + max(-10, min(10, r['margin']))


class PoolMatch:
    """Candidate and best each play the same sampled pool opponents on the same maps and colours.
    Opponents that the best weights do badly against are sampled more often (adaptive focus)."""

    def __init__(self, include_slow=False):
        self.pool = load_pool(include_slow, exclude_held_out=True)
        self.stats = {n: [0.0, 0] for n, _ in self.pool}   # name -> [sum of best's score, games]
        self._seed_from_league()

    def _seed_from_league(self):
        """Start from opponents/RESULTS.md so hard opponents are favoured from the first iteration."""
        path = os.path.join(os.path.dirname(OUT), 'opponents', 'RESULTS.md')
        if not os.path.exists(path):
            return
        for line in open(path):
            cells = [c.strip() for c in line.strip().strip('|').split('|')]
            if len(cells) >= 5 and cells[0] in self.stats and cells[1].isdigit():
                w, t, l = int(cells[1]), int(cells[2]), int(cells[3])
                m = float(cells[4])
                n = w + t + l
                self.stats[cells[0]] = [20 * w + 10 * t + n * max(-10.0, min(10.0, m)), n]

    def weight(self, name):
        """Games vs opponents we always crush say nothing (both versions win), so they are rarely picked."""
        tot, n = self.stats[name]
        avg = tot / n if n else 15.0          # unknown opponent: treat as medium
        hard = max(0.0, min(1.0, (30.0 - avg) / 30.0))   # 0 = always crushed, 1 = always lose
        return 0.2 + 10.0 * hard ** 2

    def __call__(self, cand_file, best_file, games, jobs, rng):
        names = [n for n, _ in self.pool]
        path = dict(self.pool)
        k = max(1, games // 2)
        picks = rng.choices(names, weights=[self.weight(n) for n in names], k=k)
        jobs_list = [(o, rng.randint(0, 10 ** 6), red) for o in picks for red in (True,)]
        jobs_list = [(o, s, red) for o, s, _ in jobs_list for red in (True, False)]
        tasks = [(f, o, s, red) for o, s, red in jobs_list for f in (cand_file, best_file)]
        with ThreadPoolExecutor(max_workers=jobs) as ex:
            res = list(ex.map(lambda t: play(t[0], path[t[1]], t[2], t[3]), tasks))
        cand_r, best_r = res[0::2], res[1::2]
        for (o, _, _), r in zip(jobs_list, best_r):
            self.stats[o][0] += game_score(r)
            self.stats[o][1] += 1
        w = sum(game_score(c) > game_score(b) for c, b in zip(cand_r, best_r))   # paired comparisons
        l = sum(game_score(c) < game_score(b) for c, b in zip(cand_r, best_r))
        gain = sum(game_score(c) - game_score(b) for c, b in zip(cand_r, best_r))
        # crashes / forfeits always count; a single slow move in the whole batch is tolerated
        errors = sum(r['result'] == 'error' or r['crashed'] for r in cand_r)
        warnings = sum(r['warnings'] for r in cand_r)
        errors += warnings if warnings > 1 else 0
        return w, l, int(gain), errors


def log(line):
    stamp = time.strftime('%Y-%m-%d %H:%M')
    print(f'{stamp}  {line}', flush=True)
    with open(LOG, 'a') as fh:
        fh.write(f'{stamp}  {line}\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--games', type=int, default=16, help='games per batch (even)')
    p.add_argument('-j', '--jobs', type=int, default=os.cpu_count())
    p.add_argument('--hours', type=float, default=None)
    p.add_argument('--changes', type=int, default=3, help='weights changed per candidate')
    p.add_argument('--sigma', type=float, default=0.35, help='size of changes (log scale)')
    p.add_argument('--apply', action='store_true', help='bake best_weights.json into my_team.py')
    p.add_argument('--pool', action='store_true',
                   help='judge candidates against the opponent pool (opponents/) instead of head-to-head')
    p.add_argument('--slow', action='store_true', help='with --pool: also use slow opponents')
    args = p.parse_args()

    os.makedirs(TMP, exist_ok=True)
    if not os.path.exists(BEST):
        json.dump(default_weights(), open(BEST, 'w'), indent=2, sort_keys=True)
    best = json.load(open(BEST))

    if args.apply:
        baked = bake_into(open(TEAM).read(), best)   # read BEFORE opening for writing
        if 'class QAgent' not in baked:
            sys.exit('refusing to write: my_team.py looks broken')
        with open(TEAM, 'w') as fh:
            fh.write(baked)
        print('my_team.py DEFAULT_WEIGHTS <- training/best_weights.json')
        return

    rng = random.Random()
    deadline = time.time() + args.hours * 3600 if args.hours else None
    it, accepted = 0, 0
    judge = match
    if args.pool:
        judge = PoolMatch(args.slow)
        log(f'pool: {len(judge.pool)} opponents: {", ".join(n for n, _ in judge.pool)}')
    log(f'start: {"pool" if args.pool else "head-to-head"}, {args.games} games/batch, '
        f'{args.changes} changes, sigma {args.sigma}')
    broken = 0
    while deadline is None or time.time() < deadline:
        it += 1
        cand, changed = mutate(best, rng, args.changes, args.sigma)
        best_file = write_team(best, 'best_team.py')
        cand_file = write_team(cand, 'cand_team.py')

        w, l, m, err = judge(cand_file, best_file, args.games, args.jobs, rng)
        broken = broken + 1 if err >= args.games else 0
        if broken >= 3:   # every game failing = our team file is broken; don't spin for hours
            log('STOP: all games failed 3 iterations in a row - check my_team.py')
            sys.exit(1)
        verdict = 'rejected'
        if err == 0 and w - l >= max(2, args.games // 8) and m > 0:
            w2, l2, m2, err2 = judge(cand_file, best_file, args.games, args.jobs, rng)
            w, l, m, err = w + w2, l + l2, m + m2, err + err2
            if err == 0 and w2 > l2 and m2 > 0:
                verdict = 'ACCEPTED'
                best = cand
                accepted += 1
                json.dump(best, open(BEST, 'w'), indent=2, sort_keys=True)
            else:
                verdict = 'rejected on confirm'
        log(f'it {it:4d}  {w}W-{l}L margin {m:+d}{" ERR" + str(err) if err else ""}  '
            f'{verdict:<20} [{", ".join(changed)}]  (accepted so far: {accepted})')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nstopped; best weights are in training/best_weights.json')
