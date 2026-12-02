# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html
#
# Team agent: approximate Q-learning agents (Q(s,a) = w . f(s,a)) with
# role-specific feature sets, map analysis (home border, dead ends) and a
# per-move time guard. Learning is only active in training games (-x N);
# in the contest the weights below are frozen.

import itertools
import json
import os
import random
import time
from collections import deque

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Directions, Actions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveAgent', second='DefensiveAgent', num_training=0):
    """
    Agent `first` starts as attacker, `second` as defender.
    Both agents share ONE weights dict (per role), so whatever either of them
    learns while playing a role is used by the other when it takes that role.
    """
    num_training = int(num_training)
    weights = {r: util.Counter(w) for r, w in DEFAULT_WEIGHTS.items()}
    if num_training > 0:
        load_weights(weights)
    return [eval(first)(first_index, num_training=num_training, weights=weights),
            eval(second)(second_index, num_training=num_training, weights=weights)]


def load_weights(weights):
    """Training only: continue from the weights saved by previous training games."""
    if os.path.exists(WEIGHTS_FILE):
        with open(WEIGHTS_FILE) as fh:
            for role, w in json.load(fh).items():
                weights[role] = util.Counter(w)


def save_weights(weights):
    with open(WEIGHTS_FILE, 'w') as fh:
        json.dump({r: dict(w) for r, w in weights.items()}, fh, indent=2, sort_keys=True)


##############
# Parameters #
##############

MOVE_BUDGET = 0.8          # seconds we allow ourselves per move (hard limit is 1s)
GHOST_DANGER_RADIUS = 5    # an enemy ghost closer than this is a threat
SAFE_SCARED_MARGIN = 2     # scared ghost is harmless if timer > distance + margin
RAID_ENABLED = False         # defender raids when idle (tested: loses 11-23 vs no raids)
RAID_AFTER_QUIET_TURNS = 40  # defender raids after this many team turns without invaders
RAID_CARRY_LIMIT = 2         # a raiding defender returns home once carrying this much

# Escape search (Pacman chased by a ghost). Tested vs the same agent without it:
# trigger 6 -> 5W 30L, trigger 3 -> 17W 20L, only when carrying -> 18W 20L. Off.
ESCAPE_ENABLED = False
ESCAPE_TRIGGER = 6           # a dangerous ghost this close (maze distance) triggers the search
ESCAPE_BUDGET = 0.5          # seconds the search may use
ESCAPE_MAX_DEPTH = 10        # our moves
ESCAPE_DEATH = 1000.0
ESCAPE_HOME = 300.0
ESCAPE_CAPSULE = 250.0

# Learning hyper-parameters (only used when num_training > 0)
ALPHA = 0.001
REWARD_SCALE = 10.0          # puts returns on the same scale as the hand-set weights
TD_CLIP = 100.0              # clip the TD error so one event cannot wreck the weights
FIXED_FEATURES = {'go_home'}  # rule-like features that are not learned
GAMMA = 0.9
EPSILON = 0.1
# Training scripts point each worker to its own file through PACMAN_WEIGHTS
WEIGHTS_FILE = os.environ.get(
    'PACMAN_WEIGHTS', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.json'))

# Hand-set starting weights. Features are normalised to roughly [0, 1] so the
# magnitudes are comparable. Training refines these; the final values are
# pasted back here before submission.
DEFAULT_WEIGHTS = {
    "defense": {
        "bias": 0.0,
        "invader_dist": -39.829297752299254,
        "kills_invader": 159.09116782969753,
        "num_invaders": -70.68802292123439,
        "on_defense": 130.6836179475249,
        "patrol_dist": -45.659985928563046,
        "reverse": -0.48606807864437307,
        "scared_close": -25.070176757372415,
        "stop": -5.7475777906609204
    },
    "offense": {
        "bias": 0.0,
        "deposit": 54.26469191677906,
        "died": -333.71525801050194,
        "dist_capsule": -108.6389239833683,
        "dist_food": -30.34052499398276,
        "eats_capsule": 143.13467049433615,
        "eats_food": 18.620555469461436,
        "ghost_adjacent": -91.67488376816758,
        "ghost_near": -16.970220700045225,
        "go_home": -100.0,
        "return_cost": -2.27993792683357,
        "reverse": -1.8091274976121872,
        "stop": -8.416965932336845,
        "trapped": -106.5981142313231
    }
}


############################
# Shared team state        #
############################

# One entry per team colour (True = red), so that local games of our team
# against a copy of itself don't mix up their information.
# Escape race (attacker safety): only stand where we can still get home (or to a
# capsule) before any ghost can be there.
RACE_ENABLED = True
RACE_UNSEEN_SLACK = 0      # unseen ghosts: assume they are this many moves further than their likely cells
RACE_BELIEF_MIN = 0.15     # belief cells with at least this share of the top cell are "likely"
STALL_TURNS = 20           # attacker moves without eating/banking before the standoff breaker kicks in
COMMIT_TURNS = 12          # how long the breaker ignores ghosts we cannot see
RACE_INF = 10 ** 6

# Feint mode (attacker stuck at the border with nothing safe to eat): lure the guards to
# the opening with the best switch, then sprint to an opening we reach before any ghost.
FEINT_ENABLED = True
FEINT_LEAD = 1            # moves ahead of every ghost we need at the opening to strike
FEINT_CAP = 20             # cap on side distances (unreachable / far openings)
FEINT_DWELL = 3            # moves to wait at a lure opening before baiting elsewhere
FEINT_DIP = True           # step one cell in at the lure point when it is clearly safe
FEINT_DIP_MARGIN = 2       # ...i.e. we would still be this many moves ahead of every ghost
# Idle attacker helps: while it is a ghost on our side with nothing to carry (and, if
# HELP_ONLY_BLOCKED, the escape race found no safe food), it hunts an invader within HELP_DIST.
HELP_DIST = 14
HELP_ONLY_BLOCKED = False

# Region-cut defence: move so that the invader can safely reach as little as
# possible (its side, our dots, the capsule) before one of our ghosts gets there.
CUT_ENABLED = True
CUT_UNSEEN = True
CUT_FOOD_W = 2.0
CUT_CAPSULE_W = 40.0
CUT_ESCAPE_W = 1000.0
CUT_DIST_W = 0.5

RACE_CUT_INF = 10 ** 6
# Scared raid: after they eat our capsule our ghosts are useless (and edible) at home for up to
# 40 moves, but on their side they are ordinary Pacmen, so the scared defender attacks meanwhile.
SCARED_RAID = 10           # 0 = off; attack while scared for more than this many moves
TEAM_STATE = {}


class EnemyTracker:
    """
    Exact belief over each opponent's position (HMM filtering, like the
    CS188 ghostbusters project), shared by both of our agents.

    Evidence used every turn:
      * visible enemies (within 5 of us or our teammate) -> exact position
      * noisy sonar distance -> P(noisy | true manhattan distance)
      * enemy not visible -> it is NOT within 5 of either of our agents
      * enemy `is_pacman` flag (always known) -> which half of the map it is in
      * food that vanished from our side -> an invader is exactly there
    """

    def __init__(self, agent, game_state):
        self.agent = agent
        self.cells = agent.cells
        self.neighbours = agent.neighbours
        self.mid = agent.width // 2
        self.our_side_is_left = agent.red
        self.enemies = agent.get_opponents(game_state)
        self.spawn = {i: game_state.get_initial_agent_position(i) for i in self.enemies}
        self.beliefs = {i: util.Counter({self.spawn[i]: 1.0}) for i in self.enemies}
        self.last_seen = {i: None for i in self.enemies}
        self.last_defended = None

    def on_our_side(self, cell):
        return (cell[0] < self.mid) == self.our_side_is_left

    # -- prediction: one enemy moved since the last update
    def elapse(self, i):
        new = util.Counter()
        for c, p in self.beliefs[i].items():
            if p <= 0:
                continue
            moves = self.neighbours[c] + [c]
            share = p / len(moves)
            for n in moves:
                new[n] += share
        self.beliefs[i] = new

    # -- correction with this turn's observation
    def observe(self, game_state, agent):
        team_pos = [game_state.get_agent_position(t) for t in agent.get_team(game_state)]
        my_pos = game_state.get_agent_position(agent.index)
        noisy = game_state.get_agent_distances()

        # Our food/capsules that vanished since the last update by either of us
        defended = set(agent.get_food_you_are_defending(game_state).as_list()) | \
            set(agent.get_capsules_you_are_defending(game_state))
        eaten = list(self.last_defended - defended) if self.last_defended is not None else []
        self.last_defended = defended

        for i in self.enemies:
            st = game_state.get_agent_state(i)
            pos = st.get_position()
            if pos is not None:
                pos = (int(pos[0]), int(pos[1]))
                self.beliefs[i] = util.Counter({pos: 1.0})
                self.last_seen[i] = (pos, st.is_pacman)
                continue

            # Was visible last turn and vanished while far from its border:
            # it got eaten and is back at spawn.
            if self.last_seen[i] is not None:
                last_pos, was_pacman = self.last_seen[i]
                self.last_seen[i] = None
                if was_pacman and not st.is_pacman and \
                        min(agent.dist(last_pos, b) for b in agent.home_border) > 1:
                    self.beliefs[i] = util.Counter({self.spawn[i]: 1.0})
                    continue

            new = util.Counter()
            for c, p in self.beliefs[i].items():
                if p <= 0:
                    continue
                if self.on_our_side(c) != st.is_pacman:
                    continue
                if any(util.manhattan_distance(c, t) <= 5 for t in team_pos if t):
                    continue
                if noisy is not None:
                    p *= game_state.get_distance_prob(util.manhattan_distance(c, my_pos), noisy[i])
                if p > 0:
                    new[c] = p
            if new.total_count() == 0:
                new = self._reinitialise(st.is_pacman, team_pos, my_pos, noisy, i, game_state)
            new.normalize()
            self.beliefs[i] = new

        # Food just eaten on our side pins down an invisible invader
        for f in eaten:
            cands = [i for i in self.enemies
                     if game_state.get_agent_state(i).is_pacman
                     and game_state.get_agent_state(i).get_position() is None]
            if cands:
                who = max(cands, key=lambda i: self.beliefs[i][f])
                self.beliefs[who] = util.Counter({f: 1.0})

    def _reinitialise(self, is_pacman, team_pos, my_pos, noisy, i, game_state):
        """Belief collapsed (inconsistent evidence): restart from all plausible cells."""
        new = util.Counter()
        for c in self.cells:
            if self.on_our_side(c) != is_pacman:
                continue
            if any(util.manhattan_distance(c, t) <= 5 for t in team_pos if t):
                continue
            p = 1.0
            if noisy is not None:
                p = game_state.get_distance_prob(util.manhattan_distance(c, my_pos), noisy[i])
            if p > 0:
                new[c] = p
        if new.total_count() == 0:
            new[self.spawn[i]] = 1.0
        return new

    def most_likely(self, i):
        return self.beliefs[i].arg_max()


##########
# Agents #
##########

class QAgent(CaptureAgent):
    """
    Base class: approximate Q-learning over hand-designed features.
    Subclasses define `role` and `get_features`.
    """
    role = 'offense'

    def __init__(self, index, time_for_computing=.1, num_training=0, weights=None):
        super().__init__(index, time_for_computing)
        self.num_training = num_training
        self.training = num_training > 0
        self.weights = weights if weights is not None else \
            {r: util.Counter(w) for r, w in DEFAULT_WEIGHTS.items()}
        self.start = None
        self.last_state = None
        self.last_action = None
        self.last_role = None

    # ------------------------------------------------------------------ setup

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)
        self._analyse_map(game_state)
        # The first of our agents to register in a game (re)creates the team state
        team = self.get_team(game_state)
        if self.index == min(team) or self.red not in TEAM_STATE:
            TEAM_STATE[self.red] = {
                'tracker': EnemyTracker(self, game_state),
                'roles': {},
                'quiet_turns': 0,     # our turns in a row with no invader
            }

    @property
    def team_state(self):
        return TEAM_STATE[self.red]

    @property
    def tracker(self):
        return self.team_state['tracker']

    def _analyse_map(self, game_state):
        walls = game_state.get_walls()
        self.width, self.height = walls.width, walls.height
        # Normaliser for distances: rough upper bound of maze distances
        self.norm = float(self.width + self.height)

        self.cells = [(x, y) for x in range(self.width) for y in range(self.height)
                      if not walls[x][y]]
        cell_set = set(self.cells)
        self.neighbours = {c: [n for n in self._adjacent(c) if n in cell_set] for c in self.cells}

        # Home border: our side's column adjacent to the midline
        mid = self.width // 2
        border_x = mid - 1 if self.red else mid
        self.home_border = [(border_x, y) for y in range(self.height) if not walls[border_x][y]]

        self.dead_end_depth = self._compute_dead_ends()
        self.home_dist = self._multi_source_dist(self.home_border)

    @staticmethod
    def _adjacent(cell):
        x, y = cell
        return [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]

    def _compute_dead_ends(self):
        """
        Depth of each cell inside a dead end = number of steps needed to get
        back to a cell that has an escape route (a cell on a cycle).
        Cells not in a dead end get depth 0.
        Done by repeatedly peeling cells with <= 1 remaining neighbour.
        """
        degree = {c: len(self.neighbours[c]) for c in self.cells}
        removed = set()
        queue = deque(c for c in self.cells if degree[c] <= 1)
        while queue:
            c = queue.popleft()
            if c in removed:
                continue
            removed.add(c)
            for n in self.neighbours[c]:
                if n not in removed:
                    degree[n] -= 1
                    if degree[n] <= 1:
                        queue.append(n)

        depth = {c: 0 for c in self.cells}
        core = [c for c in self.cells if c not in removed]
        if not core:          # maze is a tree: no meaningful dead-end info
            return depth
        # BFS from the core into the peeled (dead-end) cells
        frontier = deque(core)
        seen = set(core)
        while frontier:
            c = frontier.popleft()
            for n in self.neighbours[c]:
                if n not in seen:
                    seen.add(n)
                    depth[n] = depth[c] + 1
                    frontier.append(n)
        return depth

    # ---------------------------------------------------------------- helpers

    def get_successor(self, game_state, action):
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    def dist(self, a, b):
        return self.get_maze_distance(a, b)

    def dist_home(self, pos):
        return min(self.dist(pos, b) for b in self.home_border)

    def moves_left(self, game_state):
        """Moves this agent still gets (timeleft counts all four agents)."""
        return game_state.data.timeleft // 4

    def visible_enemies(self, game_state):
        out = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.get_position() is not None:
                out.append((i, st))
        return out

    def dangerous_ghosts(self, game_state, pos):
        """(distance, state) of visible enemy ghosts that can eat us at `pos`."""
        out = []
        for _, st in self.visible_enemies(game_state):
            if st.is_pacman:
                continue
            d = self.dist(pos, st.get_position())
            if st.scared_timer > d + SAFE_SCARED_MARGIN:
                continue
            out.append((d, st))
        return out

    def num_invaders(self, game_state):
        """Enemies on our side. `is_pacman` is known even when they are not visible."""
        return sum(1 for i in self.get_opponents(game_state)
                   if game_state.get_agent_state(i).is_pacman)

    def our_lead(self, game_state):
        return self.get_score(game_state)   # already signed for our colour

    def current_role(self, game_state):
        """
        Dynamic roles on top of the default (first = attacker, second = defender):
          * attacker helps defending when 2 invaders are in, or when we are
            ahead near the end (only once it has nothing to bring home);
          * defender raids when nobody has attacked us for a while, and comes
            back as soon as an invader appears.
        """
        ts = self.team_state
        invaders = self.num_invaders(game_state)
        me = game_state.get_agent_state(self.index)
        carrying = me.num_carrying
        moves_left = self.moves_left(game_state)
        lead = self.our_lead(game_state)
        protect_lead = lead > 0 and moves_left < 80

        if self.role == 'offense':
            role = 'offense'
            if carrying == 0 and (invaders >= 2 or protect_lead):
                role = 'defense'
            elif carrying == 0 and invaders and not me.is_pacman and me.scared_timer == 0 and \
                    (not HELP_ONLY_BLOCKED or ts.get('blocked', {}).get(self.index)):
                my_pos = game_state.get_agent_position(self.index)
                if any(self.dist(my_pos, p) <= HELP_DIST for p in self.invader_positions(game_state)
                       if p is not None):
                    role = 'defense'
        else:
            role = 'defense'
            if RAID_ENABLED and invaders == 0 and ts['quiet_turns'] >= RAID_AFTER_QUIET_TURNS \
                    and moves_left > 40 and not protect_lead:
                role = 'offense'
        if SCARED_RAID and role == 'defense' and me.scared_timer > SCARED_RAID and moves_left > 30:
            role = 'offense'
        ts['roles'][self.index] = role
        return role

    def teammate_role(self, game_state):
        mate = [i for i in self.get_team(game_state) if i != self.index][0]
        return self.team_state['roles'].get(mate)

    def update_tracking(self, game_state):
        """Called once per turn, before deciding."""
        tracker = self.tracker
        # Exactly one enemy moved since the previous agent's turn: the one
        # whose index comes just before ours.
        moved = (self.index - 1) % game_state.get_num_agents()
        if moved in tracker.enemies and self.get_previous_observation() is not None:
            tracker.elapse(moved)
        tracker.observe(game_state, self)
        if self.num_invaders(game_state) == 0:
            self.team_state['quiet_turns'] += 1
        else:
            self.team_state['quiet_turns'] = 0

    def invader_positions(self, game_state):
        """Exact positions of visible invaders, else most likely belief positions."""
        out = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if not st.is_pacman:
                continue
            pos = st.get_position()
            out.append(pos if pos is not None else self.tracker.most_likely(i))
        return out

    # --------------------------------------------------------------- Q-values

    def get_q(self, game_state, action, role):
        return self.get_features(game_state, action, role) * self.weights[role]

    def get_features(self, game_state, action, role):
        if role == 'offense':
            return self.offense_features(game_state, action)
        return self.defense_features(game_state, action)

    def choose_action(self, game_state):
        """Never crash: any exception costs the whole game, so fall back to a safe move."""
        try:
            return self._choose_action(game_state)
        except Exception:
            if os.environ.get('PACMAN_DEBUG'):   # development: show the bug
                raise
            actions = game_state.get_legal_actions(self.index)
            moving = [a for a in actions if a != Directions.STOP]
            return random.choice(moving or actions)

    def _choose_action(self, game_state):
        t0 = time.time()
        self.update_tracking(game_state)
        role = self.current_role(game_state)

        if self.training and self.last_state is not None:
            self._learn(self.last_state, self.last_action, self.last_role, game_state)

        actions = game_state.get_legal_actions(self.index)
        self.food_target = self._plan_food_target(game_state) if role == 'offense' else None
        self.race_L, self.waypoint, self.force_home = None, None, False
        if RACE_ENABLED and role == 'offense':
            self._race_plan(game_state)
            actions = self._race_filter(game_state, actions)

        # Chased by a ghost: the escape search overrides the Q-policy
        if ESCAPE_ENABLED and role == 'offense':
            esc = self.escape_action(game_state, t0)
            if esc in actions:
                self.last_state, self.last_action, self.last_role = game_state, esc, role
                return esc

        if CUT_ENABLED and role == 'defense' and not self.training:
            cut = self._cut_action(game_state, actions)
            if cut is not None:
                self.last_state, self.last_action, self.last_role = game_state, cut, role
                return cut

        best_val, best_actions = float('-inf'), []
        for a in actions:
            if time.time() - t0 > MOVE_BUDGET:
                break
            v = self.get_q(game_state, a, role)
            if v > best_val:
                best_val, best_actions = v, [a]
            elif v == best_val:
                best_actions.append(a)
        if not best_actions:  # out of time before evaluating anything
            best_actions = [a for a in actions if a != Directions.STOP] or actions

        action = random.choice(best_actions)
        if self.training and random.random() < EPSILON:
            action = random.choice(actions)

        self.last_state, self.last_action, self.last_role = game_state, action, role
        return action

    # ------------------------------------------------------------ escape search

    def escape_action(self, game_state, t0):
        """
        Short adversarial search used when we are a Pacman and a dangerous
        ghost is close. Runs on a lightweight grid model (not GameState):
          * we pick any move (max node),
          * each threatening ghost moves to a neighbour that gets it closest
            to us (worst case among ties) - ghosts are modelled as chasers,
          * leaves: death, reaching home, eating a capsule, or a heuristic.
        Iterative deepening until ESCAPE_BUDGET; returns None if no threat.
        """
        me = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)
        ghosts = [st.get_position() for d, st in self.dangerous_ghosts(game_state, my_pos)
                  if d <= ESCAPE_TRIGGER]
        if not me.is_pacman or not ghosts:
            return None
        ghosts = tuple(sorted((int(x), int(y)) for x, y in ghosts))
        carrying = me.num_carrying
        capsules = set(self.get_capsules(game_state))
        food_dist = self._multi_source_dist(self.get_food(game_state).as_list())

        legal = game_state.get_legal_actions(self.index)
        moves = {}
        for a in legal:
            dx, dy = Actions.direction_to_vector(a)
            moves[a] = (int(my_pos[0] + dx), int(my_pos[1] + dy))

        best_action, depth = None, 1
        while depth <= ESCAPE_MAX_DEPTH and time.time() - t0 < ESCAPE_BUDGET:
            memo = {}
            try:
                vals = {a: self._esc_after_my_move(p, ghosts, depth - 1, carrying, capsules,
                                                   food_dist, memo, t0)
                        for a, p in moves.items()}
            except TimeoutError:
                break
            top = max(vals.values())
            cands = [a for a, v in vals.items() if v == top]
            # Prefer not stopping when values tie
            best_action = next((a for a in cands if a != Directions.STOP), cands[0])
            if top <= -ESCAPE_DEATH / 2:
                break          # every line loses: deeper search will not help
            depth += 1
        return best_action

    def _esc_after_my_move(self, pos, ghosts, depth, carrying, capsules, food_dist, memo, t0):
        """Value after we moved to `pos`: a MIN node where the ghosts reply."""
        if pos in ghosts:
            return -ESCAPE_DEATH - depth            # walked into a ghost (dying later is less bad)
        if not self._is_pacman_cell(pos):
            return ESCAPE_HOME + 10 * carrying + depth
        if pos in capsules:
            return ESCAPE_CAPSULE + depth
        key = (pos, ghosts, depth)
        if key in memo:
            return memo[key]
        if time.time() - t0 > ESCAPE_BUDGET:
            raise TimeoutError

        # Each ghost only considers chasing moves (those that minimise its
        # distance to us); the min over all their combinations is the worst case.
        per_ghost = []
        for g in ghosts:
            opts = self.neighbours[g] + [g]
            best = min(self.dist(o, pos) for o in opts)
            per_ghost.append([o for o in opts if self.dist(o, pos) == best])
        replies = {tuple(sorted(combo)) for combo in itertools.product(*per_ghost)}

        val = float('inf')
        for new_ghosts in replies:
            if pos in new_ghosts:
                v = -ESCAPE_DEATH - depth
            elif depth == 0:
                v = self._esc_eval(pos, new_ghosts, carrying, food_dist)
            else:
                v = max(self._esc_after_my_move(n, new_ghosts, depth - 1, carrying, capsules,
                                                food_dist, memo, t0)
                        for n in self.neighbours[pos] + [pos])
            val = min(val, v)
        memo[key] = val
        return val

    def _esc_eval(self, pos, ghosts, carrying, food_dist):
        g = min(self.dist(pos, gh) for gh in ghosts)
        score = 10.0 * min(g, 6)
        depth = self.dead_end_depth.get(pos, 0)
        if depth > 0 and 2 * depth >= g:
            score -= 40.0                            # inside a dead end the ghost can close
        if carrying > 0:
            score -= 3.0 * self.home_dist[pos]
        else:
            score -= 1.0 * food_dist.get(pos, 0)
        return score

    def _is_pacman_cell(self, pos):
        """True if standing on `pos` makes us a Pacman (enemy half)."""
        return (pos[0] >= self.width // 2) if self.red else (pos[0] < self.width // 2)

    def _multi_source_dist(self, sources):
        """BFS distance from every cell to the nearest of `sources`."""
        dist = {}
        frontier = deque()
        for s in sources:
            s = (int(s[0]), int(s[1]))
            dist[s] = 0
            frontier.append(s)
        while frontier:
            c = frontier.popleft()
            for n in self.neighbours[c]:
                if n not in dist:
                    dist[n] = dist[c] + 1
                    frontier.append(n)
        return dist

    # ------------------------------------------------------------ features

    def _base_move_features(self, game_state, action, features):
        if action == Directions.STOP:
            features['stop'] = 1.0
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev:
            features['reverse'] = 1.0

    def offense_features(self, game_state, action):
        f = util.Counter()
        f['bias'] = 1.0
        succ = self.get_successor(game_state, action)
        my_state = succ.get_agent_state(self.index)
        my_pos = my_state.get_position()
        old_pos = game_state.get_agent_position(self.index)
        old_state = game_state.get_agent_state(self.index)

        # Death: we were teleported back to spawn
        if my_pos == self.start and self.dist(old_pos, self.start) > 1:
            f['died'] = 1.0
            return f

        food = self.get_food(game_state)
        food_list = self.get_food(succ).as_list()
        if food[int(my_pos[0])][int(my_pos[1])]:
            f['eats_food'] = 1.0
        target = getattr(self, 'food_target', None)
        waypoint = getattr(self, 'waypoint', None)
        if waypoint is not None:
            f['dist_food'] = self.dist(my_pos, waypoint) / self.norm
        elif target is not None and target in food_list:
            f['dist_food'] = self.dist(my_pos, target) / self.norm
        elif food_list:
            f['dist_food'] = min(self.dist(my_pos, p) for p in food_list) / self.norm

        # Carrying food is worth nothing until it is returned home
        carrying = my_state.num_carrying
        home_d = self.dist_home(my_pos)
        f['return_cost'] = carrying * home_d / self.norm
        delivered = my_state.num_returned - old_state.num_returned
        if delivered > 0:
            f['deposit'] = delivered / 5.0

        # Threats
        ghosts = self.dangerous_ghosts(game_state, my_pos)
        if ghosts and my_state.is_pacman:
            g_d = min(d for d, _ in ghosts)
            if g_d <= 1:
                f['ghost_adjacent'] = 1.0
            # Entering a dead end deeper than the ghost lets us get back out of.
            # Checked for every visible ghost: by the time it is close it is too late.
            depth = self.dead_end_depth.get((int(my_pos[0]), int(my_pos[1])), 0)
            if depth > 0 and 2 * depth >= g_d:
                f['trapped'] = 1.0
            if g_d <= GHOST_DANGER_RADIUS:
                f['ghost_near'] = (GHOST_DANGER_RADIUS + 1 - g_d) / GHOST_DANGER_RADIUS
                caps = self.get_capsules(succ)
                if caps:
                    f['dist_capsule'] = min(self.dist(my_pos, c) for c in caps) / self.norm
                if my_pos in self.get_capsules(game_state):
                    f['eats_capsule'] = 1.0

        # End-game / time-out: bring food home no matter what
        food_left = len(food.as_list())
        # A raiding defender only grabs a little and hurries back
        raid_full = self.role == 'defense' and carrying >= RAID_CARRY_LIMIT
        must_return = carrying > 0 and (
            food_left <= 2 or self.moves_left(game_state) <= home_d + 5 or raid_full
            or getattr(self, 'force_home', False))
        if must_return:
            f['go_home'] = home_d / self.norm

        self._base_move_features(game_state, action, f)
        return f

    def defense_features(self, game_state, action):
        f = util.Counter()
        f['bias'] = 1.0
        succ = self.get_successor(game_state, action)
        my_state = succ.get_agent_state(self.index)
        my_pos = my_state.get_position()

        f['on_defense'] = 0.0 if my_state.is_pacman else 1.0
        # is_pacman is always known, so this also counts invisible invaders;
        # it drops when our move eats an invader (it respawns as a ghost)
        f['num_invaders'] = self.num_invaders(succ)

        scared = my_state.scared_timer > 0
        visible_invaders = [st for _, st in self.visible_enemies(game_state) if st.is_pacman]
        target = self._defense_target(game_state)

        if not scared and any(st.get_position() == my_pos for st in visible_invaders):
            f['kills_invader'] = 1.0   # we step onto an invader and eat it
        elif target is not None:
            d = self.dist(my_pos, target)
            if scared:
                # Shadow the invader from distance 2 without touching it
                f['invader_dist'] = abs(d - 2) / self.norm
                if d <= 1:
                    f['scared_close'] = 1.0
            else:
                f['invader_dist'] = d / self.norm
        else:
            f['patrol_dist'] = self.dist(my_pos, self._patrol_target(game_state)) / self.norm

        self._base_move_features(game_state, action, f)
        return f

    def _defense_target(self, game_state):
        """
        Invader to chase (exact if visible, else most likely position).
        With two defenders and two invaders, split them so that the total
        distance is minimal instead of both chasing the same one.
        """
        targets = self.invader_positions(game_state)
        if not targets:
            return None
        my_pos = game_state.get_agent_position(self.index)
        if len(targets) >= 2 and self.teammate_role(game_state) == 'defense':
            mate = [i for i in self.get_team(game_state) if i != self.index][0]
            mate_pos = game_state.get_agent_position(mate)
            a, b = targets[0], targets[1]
            if self.dist(my_pos, a) + self.dist(mate_pos, b) <= \
                    self.dist(my_pos, b) + self.dist(mate_pos, a):
                return a
            return b
        return min(targets, key=lambda t: self.dist(my_pos, t))


    # ------------------------------------------------------------ region-cut defence

    def _cut_region(self, inv, ours):
        """Cells the invader at `inv` can reach strictly before any of our ghosts
        (`ours[c]` = our arrival time at c), moving only through such cells."""
        region = {inv: 0}
        frontier = deque([inv])
        while frontier:
            c = frontier.popleft()
            d = region[c] + 1
            for n in self.neighbours[c]:
                # our ghosts cannot eat it on its own side
                if n not in region and (self._is_pacman_cell(n) or d < ours.get(n, RACE_CUT_INF)):
                    region[n] = d
                    frontier.append(n)
        return region

    def _cut_action(self, game_state, actions):
        """Defender move from a one-step look at the invader's safe region, or None."""
        me = game_state.get_agent_state(self.index)
        if me.scared_timer > 0 or me.is_pacman:
            return None
        target = None
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if not st.is_pacman:
                continue
            pos = st.get_position()
            if pos is None:
                if not CUT_UNSEEN:
                    continue
                pos = self.tracker.most_likely(i)
                if pos is None:
                    continue
            pos = (int(pos[0]), int(pos[1]))
            if target is None or pos == self._defense_target(game_state):
                target = pos
        if target is None:
            return None
        # A teammate that is a ghost on our side also blocks cells (it moves after the invader)
        mate_dist = None
        mate = [i for i in self.get_team(game_state) if i != self.index][0]
        mst = game_state.get_agent_state(mate)
        if not mst.is_pacman and mst.scared_timer == 0 and mst.get_position() is not None \
                and self.team_state['roles'].get(mate) == 'defense':
            mate_dist = self._multi_source_dist([mst.get_position()])
        food = set(self.get_food_you_are_defending(game_state).as_list())
        caps = set(self.get_capsules_you_are_defending(game_state))
        best, best_cost = None, None
        for a in actions:
            succ = game_state.generate_successor(self.index, a)
            st = succ.get_agent_state(self.index)
            if st.is_pacman:
                continue
            m = st.get_position()
            m = (int(m[0]), int(m[1]))
            if m == target:
                return a                      # we eat it now
            ours = self._multi_source_dist([m])
            if mate_dist is not None:
                ours = {c: min(d, mate_dist.get(c, RACE_CUT_INF)) for c, d in ours.items()}
            # the invader moves next, so it must get to a cell strictly earlier than us
            region = self._cut_region(target, ours)
            cost = CUT_DIST_W * ours.get(target, 0)
            if any(self._is_pacman_cell(c) for c in region):
                cost += CUT_ESCAPE_W
            cost += CUT_FOOD_W * sum(1 for c in region if c in food)
            if any(c in caps for c in region):
                cost += CUT_CAPSULE_W
            if a == Directions.STOP:
                cost += 0.1
            if best_cost is None or cost < best_cost:
                best, best_cost = a, cost
        return best

    def _plan_food_target(self, game_state):
        """
        Dijkstra from our position where steps near danger cost extra:
        next to a visible dangerous ghost = blocked, within 3 = +15, near a ghost's
        believed position = +3, pocket cells while a ghost is within 6 = +4 per depth.
        Target = food with the lowest cost, minus a bonus for food clusters.
        """
        import heapq
        my_pos = game_state.get_agent_position(self.index)
        food = self.get_food(game_state).as_list()
        if not food or my_pos is None:
            return None
        ghosts = [st.get_position() for _, st in self.visible_enemies(game_state)
                  if not st.is_pacman and st.scared_timer <= 3]
        believed = []
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.get_position() is None and not st.is_pacman:
                g = self.tracker.most_likely(i)
                if g is not None:
                    believed.append(g)
        ghost_near = any(self.dist(my_pos, g) <= 6 for g in ghosts)
        extra = {}
        for c in self.cells:
            cost = 0.0
            for g in ghosts:
                d = abs(c[0] - g[0]) + abs(c[1] - g[1])
                if d <= 1:
                    cost += 1000.0
                elif d <= 3:
                    cost += 15.0
            for g in believed:
                if abs(c[0] - g[0]) + abs(c[1] - g[1]) <= 2:
                    cost += 3.0
            if ghost_near:
                cost += 4.0 * self.dead_end_depth.get(c, 0)
            if cost:
                extra[c] = cost
        start = (int(my_pos[0]), int(my_pos[1]))
        dist = {start: 0.0}
        heap = [(0.0, start)]
        while heap:
            d, c = heapq.heappop(heap)
            if d > dist.get(c, 1e18):
                continue
            for n in self.neighbours[c]:
                nd = d + 1.0 + extra.get(n, 0.0)
                if nd < dist.get(n, 1e18):
                    dist[n] = nd
                    heapq.heappush(heap, (nd, n))
        food_set = set(food)
        def value(f):
            cluster = sum(1 for g in food_set if abs(g[0] - f[0]) + abs(g[1] - f[1]) <= 2) - 1
            return dist.get(f, 1e18) - 1.5 * cluster
        return min(food, key=value)

    # ------------------------------------------------------------ escape race

    def _enemy_side_bfs(self, sources):
        """Moves from the nearest source to every enemy-side cell (a ghost stays a ghost there)."""
        dist = {}
        frontier = deque()
        for s in sources:
            if s not in dist and self._is_pacman_cell(s):
                dist[s] = 0
                frontier.append(s)
        while frontier:
            c = frontier.popleft()
            for n in self.neighbours[c]:
                if n not in dist and self._is_pacman_cell(n):
                    dist[n] = dist[c] + 1
                    frontier.append(n)
        return dist

    def _ghost_times(self, game_state, relaxed):
        """T[x]: earliest move after which a ghost that can eat us may stand on x."""
        T = {}
        for i in self.get_opponents(game_state):
            st = game_state.get_agent_state(i)
            if st.is_pacman:
                continue
            pos = st.get_position()
            if pos is not None:
                cells, delay = [(int(pos[0]), int(pos[1]))], 0
            elif relaxed:
                continue          # standoff breaker: unseen ghosts react only once they see us
            else:
                belief = self.tracker.beliefs[i]
                top = max(belief.values()) if belief else 0
                if top <= 0:
                    continue
                cells = [c for c, p in belief.items() if p >= RACE_BELIEF_MIN * top]
                delay = RACE_UNSEEN_SLACK
            harmless = st.scared_timer
            for c, d in self._enemy_side_bfs(cells).items():
                t = max(d + delay, harmless)
                if t < T.get(c, RACE_INF):
                    T[c] = t
        return T

    def _escape_deadline(self, game_state, T):
        """L[x]: latest move we may stand on x and still reach home or a capsule ahead of
        every ghost. One max-heap sweep backwards from the exits."""
        import heapq
        caps = set(self.get_capsules(game_state))
        L, heap = {}, []
        for c in self.cells:
            if not self._is_pacman_cell(c):
                L[c] = RACE_INF
            elif c in caps:
                L[c] = T.get(c, RACE_INF) - 1
            else:
                continue
            heap.append((-L[c], c))
        heapq.heapify(heap)
        while heap:
            neg, c = heapq.heappop(heap)
            if -neg < L[c]:
                continue
            for n in self.neighbours[c]:
                if not self._is_pacman_cell(n):
                    continue
                cand = min(T.get(n, RACE_INF) - 1, -neg - 1)
                if cand > L.get(n, -RACE_INF):
                    L[n] = cand
                    heapq.heappush(heap, (-cand, n))
        return L

    def _safe_reach(self, start, L):
        """Earliest arrival at every cell we can reach without breaking the escape deadline."""
        arrive = {start: 0}
        frontier = deque([start])
        while frontier:
            c = frontier.popleft()
            t = arrive[c] + 1
            for n in self.neighbours[c]:
                if n not in arrive and t <= L.get(n, -RACE_INF):
                    arrive[n] = t
                    frontier.append(n)
        return arrive

    def _race_plan(self, game_state):
        """Sets self.race_L (move filter), self.food_target / self.waypoint / self.force_home."""
        me = game_state.get_agent_state(self.index)
        start = game_state.get_agent_position(self.index)
        start = (int(start[0]), int(start[1]))
        # progress = carrying more or having banked more since our last move
        rec = self.team_state.setdefault('progress', {}).get(self.index)
        stall = 0
        if rec is not None:
            carry0, ret0, stall = rec
            if me.num_carrying > carry0 or me.num_returned > ret0:
                stall = 0
            else:
                stall += 1
                if stall >= STALL_TURNS + COMMIT_TURNS:
                    stall = 0
        self.team_state['progress'][self.index] = (me.num_carrying, me.num_returned, stall)
        relaxed = stall >= STALL_TURNS

        T = self._ghost_times(game_state, relaxed)
        L = self._escape_deadline(game_state, T)
        arrive = self._safe_reach(start, L)
        self.race_L = L
        food = self.get_food(game_state).as_list()
        safe = [f for f in food if f in arrive]
        self.team_state.setdefault('blocked', {})[self.index] = not safe
        if safe:
            fs = set(food)
            def value(f):
                cluster = sum(1 for g in fs if abs(g[0] - f[0]) + abs(g[1] - f[1]) <= 2) - 1
                return arrive[f] - 1.5 * cluster
            self.food_target = min(safe, key=value)
        elif me.num_carrying > 0:
            self.force_home = True
        else:
            # nothing safe to eat: wait at the crossing with the most room in front of it
            def room(b):
                ahead = [n for n in self.neighbours[b] if self._is_pacman_cell(n)]
                t = min((T.get(n, RACE_INF) for n in ahead), default=0)
                near_food = min((self.dist(b, f) for f in food), default=0)
                return min(t, 15) - 0.3 * near_food - 0.1 * self.dist(start, b)
            fw = self._feint_waypoint(game_state, T, start) if FEINT_ENABLED else None
            if fw is not None:
                self.waypoint = fw
                return
            # sticky: keep the chosen crossing for a while instead of pacing along the border
            wp = self.team_state.setdefault('waypoint', {}).get(self.index)
            if wp is None or wp[1] <= 0:
                wp = (max(self.home_border, key=room), COMMIT_TURNS)
            self.team_state['waypoint'][self.index] = (wp[0], wp[1] - 1)
            self.waypoint = wp[0]


    # ------------------------------------------------------------ feint mode

    def _side_dist(self, src, enemy_side):
        """BFS from src that never leaves one half of the map (cached per map)."""
        cache = self.__dict__.setdefault('_side_cache', {})
        key = (src, enemy_side)
        if key not in cache:
            d = {src: 0}
            q = deque([src])
            while q:
                c = q.popleft()
                for n in self.neighbours[c]:
                    if n not in d and self._is_pacman_cell(n) == enemy_side:
                        d[n] = d[c] + 1
                        q.append(n)
            cache[key] = d
        return cache[key]

    def _feint_setup(self):
        """Openings (our border cell, their cell) and, for each, the best switch:
        how many moves the guard mirroring us there loses if we run to another opening."""
        if hasattr(self, '_feint_gain'):
            return
        self._openings = [(b, n) for b in self.home_border for n in self.neighbours[b]
                          if self._is_pacman_cell(n)]
        self._feint_gain = {}
        for a, an in self._openings:
            du = self._side_dist(a, False)
            dt = self._side_dist(an, True)
            self._feint_gain[a] = max(
                (min(dt.get(bn, FEINT_CAP), FEINT_CAP) - min(du.get(b, FEINT_CAP), FEINT_CAP)
                 for b, bn in self._openings if b != a), default=0)

    def _feint_waypoint(self, game_state, T, start):
        """Opening to strike through now, else the opening to lure the guards to."""
        self._feint_setup()
        if len(self._openings) < 2:
            return None
        if self._is_pacman_cell(start):
            # back from a dip: straight to the lure point
            lure = self.team_state.get('lure', {}).get(self.index)
            if lure and lure[0] is not None and self.dist(start, lure[0]) <= 2:
                return lure[0]
            return None
        du = self._side_dist(start, False)
        strike = [(du[b], b) for b, bn in self._openings
                  if b in du and T.get(bn, RACE_INF) - (du[b] + 1) >= FEINT_LEAD]
        lures = self.team_state.setdefault('lure', {})
        if strike:
            lures.pop(self.index, None)
            return min(strike)[1]
        # Bait sequence: wait FEINT_DWELL moves at a lure opening, then move on to the
        # next-best one, so the guards get dragged back and forth
        a, dwell, used = lures.get(self.index) or (None, 0, ())
        if a is None or (start == a and dwell >= FEINT_DWELL):
            if a is not None:
                used = used + (a,)
            cands = [o for o in self._feint_gain if o not in used and o != a]
            if not cands:
                used, cands = (), [o for o in self._feint_gain if o != a] or list(self._feint_gain)
            a = max(cands, key=lambda o: self._feint_gain[o] - 0.1 * du.get(o, FEINT_CAP))
            dwell = 0
        if start == a:
            dwell += 1
        lures[self.index] = (a, dwell, used)
        # Dip: at the lure point, step one cell into their side when we stay well ahead of every ghost
        if start == a and FEINT_DIP:
            L = self.race_L or {}
            dips = [n for n in self.neighbours[a] if self._is_pacman_cell(n) and L.get(n, -1) >= FEINT_DIP_MARGIN]
            if dips and dwell % 2 == 1:
                return dips[0]
        return a

    def _race_filter(self, game_state, actions):
        """Keep the moves that respect the escape deadline (or the least bad ones)."""
        L = getattr(self, 'race_L', None)
        if not L:
            return actions
        x, y = game_state.get_agent_position(self.index)
        def nxt(a):
            dx, dy = Actions.direction_to_vector(a)
            return int(x + dx), int(y + dy)
        ok = [a for a in actions if L.get(nxt(a), -RACE_INF) >= 1]
        if ok:
            return ok
        best = max(L.get(nxt(a), -RACE_INF) for a in actions)
        return [a for a in actions if L.get(nxt(a), -RACE_INF) == best]

    def _patrol_target(self, game_state):
        """
        No invaders: wait at the border cell closest to where the nearest
        enemy most likely is (that is where it will cross).
        """
        tracker = self.tracker
        guesses = [tracker.most_likely(i) for i in tracker.enemies]
        guesses = [g for g in guesses if g is not None]
        if guesses:
            nearest = min(guesses, key=lambda g: min(self.dist(g, b) for b in self.home_border))
            return min(self.home_border, key=lambda b: self.dist(b, nearest))
        food = self.get_food_you_are_defending(game_state).as_list()
        if not food:
            return self.start
        return min(self.home_border,
                   key=lambda b: sum(self.dist(b, p) for p in food) / len(food))

    # ------------------------------------------------------------ learning

    def _reward(self, prev, cur):
        """
        Reward for the transition prev -> cur (our action + the 3 other agents),
        scaled by REWARD_SCALE so returns live on the same scale as the weights.
        """
        r = -0.1
        p_st, c_st = prev.get_agent_state(self.index), cur.get_agent_state(self.index)
        r += 10.0 * (self.get_score(cur) - self.get_score(prev))      # food delivered
        if c_st.num_carrying > p_st.num_carrying:
            r += 1.0                                                   # food picked up
        p_pos, c_pos = prev.get_agent_position(self.index), cur.get_agent_position(self.index)
        if c_pos == self.start and self.dist(p_pos, self.start) > 1:
            r -= 20.0 + 2.0 * p_st.num_carrying                        # we died
        lost = len(self.get_food_you_are_defending(prev).as_list()) - \
            len(self.get_food_you_are_defending(cur).as_list())
        r -= 1.0 * max(lost, 0)                                        # enemy ate our food
        # Invader eaten: it was a visible Pacman next to us and is a ghost again
        for i in self.get_opponents(prev):
            e_prev = prev.get_agent_state(i)
            if e_prev.is_pacman and e_prev.get_position() is not None and \
                    self.dist(p_pos, e_prev.get_position()) <= 1 and \
                    not cur.get_agent_state(i).is_pacman:
                r += 5.0
        return REWARD_SCALE * r

    def _learn(self, prev, action, role, cur):
        r = self._reward(prev, cur)
        nxt = max(self.get_q(cur, a, role) for a in cur.get_legal_actions(self.index))
        feats = self.get_features(prev, action, role)
        diff = (r + GAMMA * nxt) - feats * self.weights[role]
        diff = max(-TD_CLIP, min(TD_CLIP, diff))
        for k, v in feats.items():
            if k in FIXED_FEATURES:
                continue
            self.weights[role][k] += ALPHA * diff * v

    def final(self, game_state):
        if self.training and self.last_state is not None:
            self._learn(self.last_state, self.last_action, self.last_role, game_state)
            save_weights(self.weights)
        self.last_state = None
        CaptureAgent.final(self, game_state)


class OffensiveAgent(QAgent):
    role = 'offense'


class DefensiveAgent(QAgent):
    role = 'defense'
