"""
Opponent pool: other teams' public agents + our own custom test teams.

    python scripts/opponents.py fetch            # download external teams (pinned commits)
    python scripts/opponents.py screen           # 2 games each vs baseline: does it run? how slow?
    python scripts/opponents.py league -n 6      # our my_team.py vs every pool opponent
    python scripts/opponents.py list             # show the pool

Files:
  opponents/sources.json   which public repos/files/commits we use (committed)
  opponents/external/      downloaded team files (git-ignored: other people's code)
  opponents/custom/        test teams we wrote ourselves (committed)
  opponents/pool.json      result of `screen`: status + seconds per game (committed)
  opponents/RESULTS.md     result of `league` (committed)

The pool used by `tune.py --pool` = every custom team + every external team
that `screen` marked ok and fast enough.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval import play, ROOT   # noqa: E402

OPP = os.path.join(ROOT, 'opponents')
EXT = os.path.join(OPP, 'external')
CUSTOM = os.path.join(OPP, 'custom')
SOURCES = os.path.join(OPP, 'sources.json')
POOL = os.path.join(OPP, 'pool.json')
RESULTS = os.path.join(OPP, 'RESULTS.md')
SLOW = 240   # seconds per game; slower teams are kept out of the tuning pool


def custom_teams():
    return sorted(os.path.join(CUSTOM, f) for f in os.listdir(CUSTOM)
                  if f.endswith('.py') and not f.startswith('_'))


def load_pool(include_slow=False):
    """[(name, path)] usable as opponents."""
    pool = [('custom/' + os.path.basename(p)[:-3], p) for p in custom_teams()]
    info = json.load(open(POOL)) if os.path.exists(POOL) else {}
    for name, r in sorted(info.items()):
        path = os.path.join(EXT, name + '.py')
        if r['status'] == 'ok' and os.path.exists(path) and (include_slow or r['seconds'] <= SLOW):
            pool.append((name, path))
    return pool


def fetch(_args):
    os.makedirs(EXT, exist_ok=True)
    ok = 0
    for s in json.load(open(SOURCES)):
        dst = os.path.join(EXT, s['name'] + '.py')
        if os.path.exists(dst):
            ok += 1
            continue
        url = f"https://raw.githubusercontent.com/{s['repo']}/{s['commit']}/{s['path']}"
        try:
            data = urllib.request.urlopen(url, timeout=30).read()
            open(dst, 'wb').write(data)
            ok += 1
        except Exception as e:   # repo deleted / made private
            print(f"  skip {s['name']}: {e}")
    print(f'{ok} external teams in opponents/external/')


def screen(args):
    files = sorted(f[:-3] for f in os.listdir(EXT) if f.endswith('.py'))
    if args.only:
        files = [f for f in files if f in args.only]
    jobs = [(n, s, red) for n in files for s, red in ((101, True), (202, False))]

    def run(job):
        name, seed, red = job
        # here the *external* team is "ours" from play()'s point of view
        return name, play(os.path.join(EXT, name + '.py'), 'baseline_team', seed, red, timeout=args.timeout)

    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        res = list(ex.map(run, jobs))
    info = json.load(open(POOL)) if os.path.exists(POOL) else {}
    for name in files:
        rs = [r for n, r in res if n == name]
        bad = [r for r in rs if r['crashed'] or r['result'] == 'error']
        status = 'ok'
        if bad:
            status = 'crash'
        elif any(r['warnings'] for r in rs):
            status = 'timeouts'
        info[name] = dict(status=status, seconds=round(max(r['seconds'] for r in rs)),
                          vs_baseline=' '.join(r['result'] for r in rs))
        print(f"{name:<28} {status:<9} {info[name]['seconds']:>4}s  vs baseline: {info[name]['vs_baseline']}")
        if bad and args.verbose:
            print('   ', bad[0]['tail'][-300:].replace('\n', '\n    '))
    json.dump(info, open(POOL, 'w'), indent=1, sort_keys=True)


def league(args):
    team = os.path.abspath(args.team)
    pool = load_pool(include_slow=args.slow)
    rng = random.Random(args.seed)
    seeds = [rng.randint(0, 10 ** 6) for _ in range(args.games // 2)]
    jobs = [(name, path, s, red) for name, path in pool for s in seeds for red in (True, False)]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        res = list(ex.map(lambda j: (j[0], play(team, j[1], j[2], j[3])), jobs))

    rows = []
    for name, _ in pool:
        rs = [r for n, r in res if n == name]
        w = sum(r['result'] == 'win' for r in rs)
        t = sum(r['result'] == 'tie' for r in rs)
        l = sum(r['result'] == 'loss' for r in rs)
        m = sum(r['margin'] for r in rs) / len(rs)
        rows.append((name, w, t, l, m, sum(r['warnings'] for r in rs), sum(r['crashed'] for r in rs)))
    rows.sort(key=lambda r: (r[1] - r[3], r[4]))
    tw, tt, tl = (sum(r[i] for r in rows) for i in (1, 2, 3))

    lines = [f'# League: `{os.path.relpath(team, ROOT)}` vs opponent pool', '',
             f'{time.strftime("%Y-%m-%d %H:%M")} · {len(pool)} opponents × {len(seeds) * 2} games '
             f'(each map as red and blue) · contest time limits on (`-c`) · {time.time() - t0:.0f}s', '',
             f'**Total: {tw}W {tt}T {tl}L** ({tw / max(1, tw + tt + tl):.0%} wins)', '',
             'Sorted hardest first. Margin = our score minus theirs (99 = all food eaten).', '',
             '| Opponent | W | T | L | avg margin | our warnings | our crashes |', '|---|---|---|---|---|---|---|']
    lines += [f'| {n} | {w} | {t} | {l} | {m:+.1f} | {wa} | {c} |' for n, w, t, l, m, wa, c in rows]
    open(args.out, 'w').write('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('fetch')
    s = sub.add_parser('screen')
    s.add_argument('-j', '--jobs', type=int, default=os.cpu_count())
    s.add_argument('--timeout', type=int, default=600)
    s.add_argument('--only', nargs='*')
    s.add_argument('-v', '--verbose', action='store_true')
    lg = sub.add_parser('league')
    lg.add_argument('-t', '--team', default=os.path.join(ROOT, 'my_team.py'))
    lg.add_argument('-n', '--games', type=int, default=4, help='games per opponent (even)')
    lg.add_argument('-j', '--jobs', type=int, default=os.cpu_count())
    lg.add_argument('-s', '--seed', type=int, default=1)
    lg.add_argument('--slow', action='store_true', help='include slow teams')
    lg.add_argument('--out', default=RESULTS)
    sub.add_parser('list')
    args = p.parse_args()
    if args.cmd == 'list':
        for name, path in load_pool(include_slow=True):
            print(name)
    else:
        {'fetch': fetch, 'screen': screen, 'league': league}[args.cmd](args)


if __name__ == '__main__':
    main()
