"""
Opponent pool: other teams' public agents + our own custom test teams.

    python scripts/opponents.py fetch            # download external teams (pinned commits)
    python scripts/opponents.py screen           # 2 games each vs baseline: does it run? how slow?
    python scripts/opponents.py league -n 6      # our my_team.py vs every pool opponent
    python scripts/opponents.py list             # show the pool
    python scripts/opponents.py compare -t A.py -o B.py   # merge gate: hard + held-out opponents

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
# Opponent data (sources.json, pool.json, RESULTS.md, FINDINGS.md) and the named test sets are kept
# local and git-ignored: they are about other students' teams. opponents/sets.local.json holds
#   held_out:   never used by tune.py --pool, only by `compare` (honest overfitting check)
#   extra_hard: strong teams that joined after the last league, always in the hard group of `compare`
_SETS = json.load(open(os.path.join(OPP, 'sets.local.json'))) if os.path.exists(os.path.join(OPP, 'sets.local.json')) else {}
HELD_OUT = _SETS.get('held_out', [])
EXTRA_HARD = _SETS.get('extra_hard', [])


STUB = """# loader stub written by opponents.py fetch: the real team is in external/{name}/
import importlib.util, os
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '{name}', 'my_team.py')
_s = importlib.util.spec_from_file_location('{name}_team', _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
create_team = _m.create_team
"""


def custom_teams():
    return sorted(os.path.join(CUSTOM, f) for f in os.listdir(CUSTOM)
                  if f.endswith('.py') and not f.startswith('_'))


def hardest(k=10):
    """The k opponents we did worst against in the last league (opponents/RESULTS.md)."""
    rows = []
    if not os.path.exists(RESULTS):
        return []
    for line in open(RESULTS):
        c = [x.strip() for x in line.strip().strip('|').split('|')]
        if len(c) >= 5 and c[1].isdigit() and c[0] not in HELD_OUT:
            rows.append((int(c[1]) - int(c[3]), float(c[4]), c[0]))
    return [n for _, _, n in sorted(rows)[:k]]


def load_pool(include_slow=False, exclude_held_out=False):
    """[(name, path)] usable as opponents."""
    pool = [('custom/' + os.path.basename(p)[:-3], p) for p in custom_teams()]
    info = json.load(open(POOL)) if os.path.exists(POOL) else {}
    for name, r in sorted(info.items()):
        path = os.path.join(EXT, name + '.py')
        if r['status'] == 'ok' and os.path.exists(path) and (include_slow or r['seconds'] <= SLOW):
            pool.append((name, path))
    if exclude_held_out:
        pool = [(n, p) for n, p in pool if n not in HELD_OUT]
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
            if s.get('files'):
                # team that reads files next to itself (e.g. weights.json): own folder + loader stub
                sub = os.path.join(EXT, s['name'])
                os.makedirs(sub, exist_ok=True)
                for f in s['files']:
                    furl = f"https://raw.githubusercontent.com/{s['repo']}/{s['commit']}/{f}"
                    open(os.path.join(sub, os.path.basename(f)), 'wb').write(
                        urllib.request.urlopen(furl, timeout=30).read())
                open(os.path.join(sub, 'my_team.py'), 'wb').write(data)
                data = STUB.format(name=s['name']).encode()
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


def compare(args):
    """Paired test of two team files: same opponents, maps and colours. The merge gate."""
    a, b = os.path.abspath(args.team), os.path.abspath(args.other)
    pool = dict(load_pool(include_slow=True))
    hard = (args.only or hardest(args.hard) + EXTRA_HARD) + (args.extra or [])
    groups = {'hard': list(dict.fromkeys(hard)),   # no duplicates
              'held-out': [] if args.only else HELD_OUT}
    # teams not screened into pool.json yet (e.g. just added): use the downloaded file
    for o in groups['hard'] + groups['held-out']:
        if o not in pool:
            path = os.path.join(EXT, o + '.py')
            if not os.path.exists(path):
                sys.exit(f'unknown opponent {o}: run `opponents.py fetch` first')
            pool[o] = path
    rng = random.Random(args.seed)
    seeds = [rng.randint(0, 10 ** 6) for _ in range(args.games // 2)]
    jobs = [(g, o, s, red, f) for g, opps in groups.items() for o in opps
            for s in seeds for red in (True, False) for f in (a, b)]
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        res = list(ex.map(lambda j: play(j[4], pool[j[1]], j[2], j[3]), jobs))
    pts = {'win': 1.0, 'tie': 0.5}
    print(f'A = {os.path.relpath(a, ROOT)}   B = {os.path.relpath(b, ROOT)}   {args.games} games per opponent')
    for g, opps in groups.items():
        if not opps:
            continue
        print(f'\n[{g}]  {"opponent":<22}{"A W-T-L":>10}{"B W-T-L":>10}{"A-B pts":>9}{"A-B margin":>12}')
        tot = [0.0, 0.0, 0, 0]
        for o in opps:
            ra = [r for j, r in zip(jobs, res) if j[0] == g and j[1] == o and j[4] == a]
            rb = [r for j, r in zip(jobs, res) if j[0] == g and j[1] == o and j[4] == b]
            wtl = lambda rs: '-'.join(str(sum(r['result'] == k for r in rs)) for k in ('win', 'tie', 'loss'))
            pa, pb = sum(pts.get(r['result'], 0) for r in ra), sum(pts.get(r['result'], 0) for r in rb)
            ma, mb = sum(r['margin'] for r in ra), sum(r['margin'] for r in rb)
            tot[0] += pa; tot[1] += pb; tot[2] += ma; tot[3] += mb
            print(f'       {o:<22}{wtl(ra):>10}{wtl(rb):>10}{pa - pb:>+9.1f}{ma - mb:>+12d}')
        n = len(opps) * args.games
        print(f'       {"TOTAL":<22}{tot[0] / n:>9.0%} {tot[1] / n:>9.0%}{tot[0] - tot[1]:>+9.1f}{tot[2] - tot[3]:>+12d}')
    bad = [(j[4] == a and 'A' or 'B', r) for j, r in zip(jobs, res) if r['crashed'] or r['warnings']]
    print(f'\nwarnings/crashes: A {sum(1 for t, _ in bad if t == "A")}, B {sum(1 for t, _ in bad if t == "B")}')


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
    c = sub.add_parser('compare', help='paired gate: team A vs team B on hard + held-out opponents')
    c.add_argument('-t', '--team', default=os.path.join(ROOT, 'my_team.py'), help='team A')
    c.add_argument('-o', '--other', required=True, help='team B')
    c.add_argument('-n', '--games', type=int, default=8, help='games per opponent (even)')
    c.add_argument('--hard', type=int, default=10, help='number of hardest opponents')
    c.add_argument('--only', nargs='*', help='use these opponents instead')
    c.add_argument('--extra', nargs='*', help='add these opponents to the hard group')
    c.add_argument('-j', '--jobs', type=int, default=os.cpu_count())
    c.add_argument('-s', '--seed', type=int, default=7)
    sub.add_parser('list')
    args = p.parse_args()
    if args.cmd == 'list':
        for name, path in load_pool(include_slow=True):
            print(name)
    else:
        {'fetch': fetch, 'screen': screen, 'league': league, 'compare': compare}[args.cmd](args)


if __name__ == '__main__':
    main()
