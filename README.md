# Pacman Contest Agent

Our team for the **EUTOPIA Pacman Capture-the-Flag contest** (UPF, Artificial Intelligence 24304, 2026-27).
The whole agent lives in **`my_team.py`**; that is the only file the tournament uses.

- Test run: **23 Nov** · Deadline: **3 Dec 23:59** · Final run: **4 Dec**
- Limits we design around: **1 s per move** (3 warnings or one move > 3 s = forfeit), **15 s** start-up,
  no threads, no printing.

---

## Tactic in one paragraph

Two **approximate Q-learning** agents: every move is scored as `Q(s,a) = w · f(s,a)` — a weighted sum of
hand-designed features — and the best-scoring legal action is played. There are two feature/weight sets,
**offense** and **defense**. The first agent starts as the attacker and the second as the defender, but
roles switch dynamically. Both agents share an **enemy tracker** (a probabilistic belief over where each
unseen opponent is), so the defender can hunt invaders it cannot see. The weights start hand-tuned and are
refined by Q-learning in training games; in the contest learning is off and the weights are frozen.

---

## Setup

```bash
git clone <this repo> && cd pacman-contest-agent
git submodule update --init --remote
uv venv --python 3.8 venv          # or: python3.8 -m venv venv
source venv/bin/activate
cd pacman-contest && uv pip install -e . && uv pip install -r requirements.txt && cd ..
```

## Running

```bash
# watch one game (from pacman-contest/src/contest)
python capture.py -r ../../../my_team.py -b baseline_team -l RANDOM7

# win rate over many random maps, both colours, in parallel (from repo root)
python scripts/eval.py -n 30                                  # vs baseline_team
python scripts/eval.py -n 30 -o path/to/other_team.py         # vs any other version

# training (from repo root)
python scripts/train.py --rounds 8 --games 2 --reset          # vs baseline_team
python scripts/train.py --rounds 8 --games 2 -o self          # vs a frozen copy of ourselves
python scripts/train.py --bake                                # -> training/my_team_trained.py

# weight tuning by win rate (long unattended runs; resumable)
python scripts/tune.py --hours 8                              # log: training/tune_log.txt
python scripts/tune.py --pool --hours 8                       # judged vs the opponent pool (recommended)
python scripts/tune.py --apply                                # best weights -> my_team.py

# opponent pool: other teams' public agents + our custom test teams
python scripts/opponents.py fetch                             # download them (git-ignored)
python scripts/opponents.py league -n 4                       # my_team.py vs all -> opponents/RESULTS.md
```

---

## Code structure (`my_team.py`)

| Section | What it does |
|---|---|
| `create_team` | Builds the two agents (attacker + defender) sharing **one weights dict**. Loads saved weights only when training. |
| **Parameters** | `MOVE_BUDGET`, ghost danger radius, raid settings, learning rates (`ALPHA`, `GAMMA`, `EPSILON`), and `DEFAULT_WEIGHTS` — the frozen contest weights for each role. |
| `TEAM_STATE` | Per-colour dict shared by our two agents: the tracker, current roles, "quiet turns" counter. |
| `EnemyTracker` | Bayesian filter over each opponent's position (see below). |
| `QAgent` | The agent. Subclasses `OffensiveAgent` / `DefensiveAgent` only set the starting role. |
| &nbsp;&nbsp;`_analyse_map` | Run once at start-up: free cells, neighbours, our **home border** cells, and **dead-end depth** of every cell. |
| &nbsp;&nbsp;`current_role` | Dynamic role assignment each turn. |
| &nbsp;&nbsp;`update_tracking` | Advances and corrects the tracker once per turn. |
| &nbsp;&nbsp;`choose_action` | Safety net: calls `_choose_action`; on any exception plays a random legal move (re-raises if `PACMAN_DEBUG` is set). |
| &nbsp;&nbsp;`_choose_action` | Plans the attacker's food target, evaluates `Q` for each legal action under a time guard, picks the best. |
| &nbsp;&nbsp;`_plan_food_target` | Attacker route planning: Dijkstra with extra cost near ghosts (seen or believed) and in dead-end pockets; target = cheapest food minus a cluster bonus. |
| &nbsp;&nbsp;`_race_plan` / `_race_filter` | Escape race: `T[x]` = earliest a ghost can be on cell x, `L[x]` = latest we can stand on x and still reach home or a capsule first (one backward heap sweep). Attacker only targets food it can reach and escape from, and drops moves with `L < 1`. After 20 moves without progress it ignores unseen ghosts for 12 moves (standoff breaker); with nothing safe it holds a sticky crossing point. |
| &nbsp;&nbsp;`_feint_setup` / `_feint_waypoint` | Feint against guards that mirror our attacker: wait at a lure opening, dip one cell in when clearly safe, then strike at the opening where we are ahead of every ghost (`FEINT_*`). |
| &nbsp;&nbsp;`_cut_region` / `_cut_action` | Region-cut defence: the defender moves to the cell that leaves the invader the smallest reachable region of our food and capsules before we can catch it, instead of chasing (`CUT_*`). |
| &nbsp;&nbsp;`escape_action` | Adversarial escape search (minimax vs chasing ghosts). **Off** by default (`ESCAPE_ENABLED`). |
| &nbsp;&nbsp;`offense_features` / `defense_features` | The features (below). |
| &nbsp;&nbsp;`_reward`, `_learn`, `final` | Q-learning update (training only), save weights at game end. |

### Per-move pipeline

```
choose_action
 ├─ update_tracking      tracker: predict enemy move, apply noisy distance / visibility / eaten food
 ├─ current_role         offense or defense for this turn
 ├─ _plan_food_target   offense only: safest food target (feeds the dist_food feature)
 ├─ (_learn)             training only: update weights from the previous transition
 └─ for each legal action: Q = features(successor) · weights[role]   (stop at 0.8 s)
```

### Map analysis
- **Home border**: the column on our side next to the midline — where food is deposited and where we
  wait for invaders.
- **Dead-end depth**: cells with only one exit are peeled away repeatedly; the depth of a peeled cell is how
  many steps it takes to get back to a cell with an escape route. Entering a deep dead end with a ghost
  nearby is how attackers die, so it is a feature.

### Enemy tracker (`EnemyTracker`)
An exact belief (probability per cell) for each opponent, like the CS188 ghostbusters HMM:
1. **Predict**: the enemy that moved just before us spreads its probability to neighbouring cells.
2. **Correct** with every piece of evidence we have:
   - visible (within 5 of us or our teammate) → exact position;
   - not visible → it is *not* within 5 of either of our agents;
   - noisy sonar distance → `P(noisy | true distance)`;
   - `is_pacman` is always known → which half of the map it is in;
   - food/capsule that vanished from our side → an invader is exactly there;
   - visible invader suddenly gone far from its border → it was eaten, back to spawn.
3. If the belief becomes impossible, it is re-initialised from all consistent cells.

Measured: unseen **invaders** are located with a mean error of ~1 cell (median 0).

### Features

All distances are divided by `width + height` so weights mean the same on every map size.

**Offense** — `eats_food`, `dist_food`, `return_cost` (= carrying × distance home), `deposit`,
`ghost_adjacent`, `ghost_near`, `trapped` (dead end deeper than the nearby ghost lets us escape),
`dist_capsule` / `eats_capsule` (only when chased), `died`, `go_home` (forced return at the end or when
food left ≤ 2), `stop`, `reverse`.
Scared ghosts with enough timer left are ignored as threats.

**Defense** — `on_defense` (stay on our side), `num_invaders`, `invader_dist` (to the visible *or believed*
invader), `kills_invader`, `patrol_dist` (border cell nearest to where the closest enemy probably is),
`scared_close` (when we are scared: keep distance 2, don't touch), `stop`, `reverse`.
With two defenders and two invaders, invaders are split to minimise total distance.

### Dynamic roles
- **Attacker → defender** when 2 invaders are in, or when we lead with < 80 moves left (only once it is not
  carrying food).
- **Attacker → defender** (helper) when it is home, empty-handed and an invader is within `HELP_DIST` = 14 steps.
- **Scared raid** (`SCARED_RAID`): a defender that has been scared for more than 10 moves cannot catch anyone,
  so it attacks until the timer runs low (only with > 30 moves left).
- **Defender → raider** (`RAID_ENABLED`, **off**): after 40 team turns without invaders the defender grabs at
  most 2 food and returns. Tested against the same agent without raids: lost 11W–23L, so it is disabled.

### Escape search (`escape_action`, `ESCAPE_ENABLED`, **off**)
When our Pacman sees a dangerous ghost, a minimax search on a lightweight grid model (our moves vs. the
ghosts' chasing moves, memoised, iterative deepening within 0.5 s) picks the move: leaves are death, reaching
home, eating a capsule, or a heuristic (ghost distance, dead ends, distance home/food).
It made the attacker too passive: vs the same agent without it, trigger at 6 → 5W–30L, trigger at 3 →
17W–20L, only when carrying food → 18W–20L. What actually reduced deaths was making the `trapped` feature
look at **every visible ghost** (deaths/game vs baseline 0.62 → 0.38). Kept in the code for experiments.

### Learning
- Update: `w_i ← w_i + α · (r + γ · max_a' Q(s',a') − Q(s,a)) · f_i`, with α = 0.001, γ = 0.9, ε = 0.1,
  TD error clipped to ±100. `go_home` is a rule and is not learned.
- Reward (from state differences between our turns), ×10 (`REWARD_SCALE`): +10 per point scored, +1 per food
  picked up, −20 (−2 per carried food) on death, −1 per food we lose, +5 per invader eaten (it was next to us
  and became a ghost), −0.1 per step.
- **Lesson learned:** with unscaled rewards (α = 0.01) the hand-set weights (~±100) were pulled towards the
  much smaller real returns; frequent features shrank fastest and the balance broke — the trained team lost
  5W–24L to the hand-set one. Scaling the rewards ×10 and α ÷10 made training stable.
- `scripts/train.py` runs parallel workers on random maps (half as red, half as blue), then averages their
  weights each round. Learned weights are pasted into `DEFAULT_WEIGHTS` only if they beat the current ones
  head-to-head (`scripts/eval.py`).

### Weight tuning (`scripts/tune.py`)
TD learning did not beat the hand-set weights, so the weights are improved by **win rate** directly:
a candidate is the current best with 3 weights randomly scaled (signs kept); it plays the best on 16 random
maps (each map as red and as blue). If it wins clearly (+2 net wins and positive margin) it must win again on
16 new maps before being accepted. Accepted weights go to `training/best_weights.json`; `--apply` writes them
into `DEFAULT_WEIGHTS`. Any timeout warning or crash rejects the candidate.

With `--pool`, the candidate and the best instead play the **same sampled opponents from the pool** on
the same maps and colours, and each pair of games is compared (win 20 / tie 10 / loss 0, plus the margin
clipped to ±10). Opponents we do badly against are sampled up to 5× more often. This matters:
weights that beat our own previous version did not get better against other teams.

## Opponent pool (`opponents/`)
About 110 sparring partners: public entries from other teams (2019–2026) plus 12 custom edge-case teams
we wrote (`opponents/custom/`). The list of other teams' repos (`opponents/sources.json`), the downloaded
code, the league results and our notes on them are kept **local only** (git-ignored): they are about other
students' work. `scripts/opponents.py fetch` downloads the teams listed in a local `sources.json`.

---

## Repo layout

```
my_team.py            the agent (only file used in the contest)
scripts/eval.py       batch evaluation: win rate, margin, timeouts, crashes
scripts/train.py      parallel Q-learning training, --bake to export trained weights
scripts/tune.py       hill-climbing of the weights by win rate (head-to-head or --pool; overnight runs)
scripts/opponents.py  opponent pool: fetch / screen / league
opponents/            custom/ test teams (other teams' data is local only)
training/             training output (weights.json, logs); worker files are git-ignored
pacman-contest/       contest framework (git submodule, do not modify)
```

## Results log

| Version | vs baseline | Notes |
|---|---|---|
| Step 1: features + hand weights | 20/20 wins | no timeouts |
| Step 2: + tracker, belief defence, dynamic roles | 30/30 wins | raiding ≈ neutral vs our own copy (15W 2T 13L) |
| Step 3a: Q-learning, unscaled rewards, 128 games vs baseline | — | **worse**: 5W 1T 24L vs hand weights |
| Step 4: escape search | — | **worse**: 5W 5T 30L vs same agent without it → disabled |
| Fix: `trapped` uses every visible ghost | deaths 0.62 → 0.38/game | kept |
| Raids off | — | 23W 6T 11L vs raids on → raids disabled |
| Step 3b: Q-learning, scaled rewards, 128 games vs baseline | — | equal: 17W 4T 19L vs hand weights (margin −0.1) |
| Step 3c: + 128 self-play games vs frozen copy | — | **worse**: 10W 4T 26L vs hand weights (learned to under-value defence) |
| Hand weights, tracker, trap fix, no raids, no escape | 30/30 wins, avg margin +23.3 | |
| Tuned weights (29 changes, `tune.py` head-to-head) | 38W 1T 1L, margin +45.2 | 46W 8T 26L vs hand weights |
| Time limits now enforced in tests (`-c`) | — | still 0 warnings, 0 crashes |
| **Current `main`** vs 82-team pool | — | **183W 105T 39L**; loses to the five strongest 2026 teams |
| **+ route planning + crash safety net** (26 Nov) | 20W 0T 0L, margin +40.0 | gate vs previous: hard +4.0 pts (42% → 48%), held-out +8.5 pts (26% → 48%). Intercept, flex, late-risk, raids, escape tested too: not merged (see FINDINGS) |
| Pool-tuned weights (5 changes, tuned on the agent without route) | — | **worse** on top of route: hard −8.5, held-out −3.0 → not applied |
| **+ escape race** (2 Dec) | 20W 0T 0L, margin +22.8 | gate vs previous (15 hard incl. 5 new top teams): hard +6.0 pts, held-out −0.5. Region-cut defence, bank-at-8, other slacks tested: not merged (see FINDINGS) |
| **+ feint, helper defender, region-cut defence** (2 Dec) | 20W 0T 0L, margin +17.2 | gate vs previous: hard +3.0 pts, held-out +4.5. Duo attack and helper-without-feint tested: not merged |
| **+ scared raid** (2 Dec) | 20W 0T 0L, margin +21.2 | gate vs previous: hard +5.0 pts; held-out −1.0, re-run with 16 games/team: +5.0 |
| **+ pool-tuned weights** (4 changes, overnight 2–3 Dec) | 20W 0T 0L, margin +32.8 | gate vs previous (20 hard teams incl. this year's tournament top 10): hard +6.0 pts, held-out +4.0. Earlier lead protection (200/350 moves) and race modes tested: not merged |
| **Final (`74a1eff`) vs 112-team pool** (3 Dec) | — | **261W 147T 36L** (59% wins, 8% losses; was 183W 105T 39L vs 82 teams on 21 Nov), 0 warnings, 0 crashes in 444 games with contest time limits |

## Branches

`main` holds the current best agent. Experiments go in their own branches (or variant files)
and are merged only if they pass the gate: `python scripts/opponents.py compare -t <new> -o <main copy>`,
i.e. better on the 10 hardest pool opponents **and** not worse on the 5 held-out teams.
