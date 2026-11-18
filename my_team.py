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
    """Agent `first` starts as attacker, `second` as defender."""
    return [eval(first)(first_index, num_training=int(num_training)),
            eval(second)(second_index, num_training=int(num_training))]


##############
# Parameters #
##############

MOVE_BUDGET = 0.8          # seconds we allow ourselves per move (hard limit is 1s)
GHOST_DANGER_RADIUS = 5    # an enemy ghost closer than this is a threat
SAFE_SCARED_MARGIN = 2     # scared ghost is harmless if timer > distance + margin

# Learning hyper-parameters (only used when num_training > 0)
ALPHA = 0.01
GAMMA = 0.9
EPSILON = 0.1
WEIGHTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'weights.json')

# Hand-set starting weights. Features are normalised to roughly [0, 1] so the
# magnitudes are comparable. Training refines these; the final values are
# pasted back here before submission.
DEFAULT_WEIGHTS = {
    'offense': {
        'bias': 0.0,
        'eats_food': 10.0,
        'dist_food': -20.0,
        'return_cost': -4.0,
        'deposit': 50.0,
        'ghost_adjacent': -100.0,
        'ghost_near': -10.0,
        'trapped': -40.0,
        'died': -200.0,
        'dist_capsule': -20.0,
        'eats_capsule': 30.0,
        'go_home': -100.0,
        'stop': -5.0,
        'reverse': -1.0,
    },
    'defense': {
        'bias': 0.0,
        'on_defense': 100.0,
        'num_invaders': -100.0,
        'invader_dist': -30.0,
        'kills_invader': 100.0,
        'patrol_dist': -10.0,
        'scared_close': -50.0,
        'stop': -10.0,
        'reverse': -1.0,
    },
}


##########
# Agents #
##########

class QAgent(CaptureAgent):
    """
    Base class: approximate Q-learning over hand-designed features.
    Subclasses define `role` and `get_features`.
    """
    role = 'offense'

    def __init__(self, index, time_for_computing=.1, num_training=0):
        super().__init__(index, time_for_computing)
        self.num_training = num_training
        self.training = num_training > 0
        self.weights = {r: util.Counter(w) for r, w in DEFAULT_WEIGHTS.items()}
        self.start = None
        self.last_state = None
        self.last_action = None
        self.last_role = None
        self.last_food_lost = None   # last position where enemy ate our food

    # ------------------------------------------------------------------ setup

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)
        self._analyse_map(game_state)
        if self.training:
            self._load_weights()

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

    def current_role(self, game_state):
        """Hook for dynamic role assignment (step 2)."""
        return self.role

    # --------------------------------------------------------------- Q-values

    def get_q(self, game_state, action, role):
        return self.get_features(game_state, action, role) * self.weights[role]

    def get_features(self, game_state, action, role):
        if role == 'offense':
            return self.offense_features(game_state, action)
        return self.defense_features(game_state, action)

    def choose_action(self, game_state):
        t0 = time.time()
        role = self.current_role(game_state)

        if self.training and self.last_state is not None:
            self._learn(self.last_state, self.last_action, self.last_role, game_state)

        self._update_memory(game_state)

        actions = game_state.get_legal_actions(self.index)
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

    def _update_memory(self, game_state):
        """Remember where the enemy last ate our food (useful for defence)."""
        prev = self.get_previous_observation()
        if prev is None:
            return
        before = set(self.get_food_you_are_defending(prev).as_list())
        now = set(self.get_food_you_are_defending(game_state).as_list())
        eaten = before - now
        if eaten:
            my_pos = game_state.get_agent_position(self.index)
            self.last_food_lost = min(eaten, key=lambda f: self.dist(my_pos, f))
        # If an invader is visible, the stale memory is no longer needed
        if any(st.is_pacman for _, st in self.visible_enemies(game_state)):
            self.last_food_lost = None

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
        if food_list:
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
            if g_d <= GHOST_DANGER_RADIUS:
                f['ghost_near'] = (GHOST_DANGER_RADIUS + 1 - g_d) / GHOST_DANGER_RADIUS
                # Entering a dead end deeper than the ghost can't follow us out of
                depth = self.dead_end_depth.get((int(my_pos[0]), int(my_pos[1])), 0)
                if depth > 0 and 2 * depth >= g_d:
                    f['trapped'] = 1.0
                caps = self.get_capsules(succ)
                if caps:
                    f['dist_capsule'] = min(self.dist(my_pos, c) for c in caps) / self.norm
                if my_pos in self.get_capsules(game_state):
                    f['eats_capsule'] = 1.0

        # End-game / time-out: bring food home no matter what
        food_left = len(food.as_list())
        must_return = carrying > 0 and (
            food_left <= 2 or self.moves_left(game_state) <= home_d + 5)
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

        invaders_now = [st for _, st in self.visible_enemies(game_state) if st.is_pacman]
        invaders = [st for _, st in self.visible_enemies(succ) if st.is_pacman]
        f['num_invaders'] = len(invaders)

        scared = my_state.scared_timer > 0
        if not scared and any(st.get_position() == my_pos for st in invaders_now):
            f['kills_invader'] = 1.0   # we step onto an invader and eat it
        elif invaders:
            d = min(self.dist(my_pos, st.get_position()) for st in invaders)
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

    def _patrol_target(self, game_state):
        """Last place we lost food, else the border cell closest to our food."""
        if self.last_food_lost is not None:
            return self.last_food_lost
        food = self.get_food_you_are_defending(game_state).as_list()
        if not food:
            return self.start
        return min(self.home_border,
                   key=lambda b: sum(self.dist(b, p) for p in food) / len(food))

    # ------------------------------------------------------------ learning

    def _reward(self, prev, cur):
        """Reward for the transition prev -> cur (our action + the 3 others)."""
        r = -0.1
        p_st, c_st = prev.get_agent_state(self.index), cur.get_agent_state(self.index)
        sign = 1 if self.red else -1
        r += 10.0 * sign * (cur.get_score() - prev.get_score())
        if c_st.num_carrying > p_st.num_carrying:
            r += 1.0
        p_pos, c_pos = prev.get_agent_position(self.index), cur.get_agent_position(self.index)
        if c_pos == self.start and self.dist(p_pos, self.start) > 1:
            r -= 20.0 + 2.0 * p_st.num_carrying
        lost = len(self.get_food_you_are_defending(prev).as_list()) - \
            len(self.get_food_you_are_defending(cur).as_list())
        r -= 1.0 * max(lost, 0)
        p_inv = sum(1 for _, s in self.visible_enemies(prev) if s.is_pacman)
        c_inv = sum(1 for _, s in self.visible_enemies(cur) if s.is_pacman)
        if c_inv < p_inv and not p_st.is_pacman:
            r += 5.0
        return r

    def _learn(self, prev, action, role, cur):
        r = self._reward(prev, cur)
        nxt = max(self.get_q(cur, a, role) for a in cur.get_legal_actions(self.index))
        feats = self.get_features(prev, action, role)
        diff = (r + GAMMA * nxt) - feats * self.weights[role]
        for k, v in feats.items():
            self.weights[role][k] += ALPHA * diff * v

    def final(self, game_state):
        if self.training and self.last_state is not None:
            self._learn(self.last_state, self.last_action, self.last_role, game_state)
            self._save_weights()
        self.last_state = None
        CaptureAgent.final(self, game_state)

    def _load_weights(self):
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE) as fh:
                data = json.load(fh)
            for role, w in data.items():
                self.weights[role] = util.Counter(w)

    def _save_weights(self):
        data = {}
        if os.path.exists(WEIGHTS_FILE):
            with open(WEIGHTS_FILE) as fh:
                data = json.load(fh)
        data[self.role] = dict(self.weights[self.role])
        with open(WEIGHTS_FILE, 'w') as fh:
            json.dump(data, fh, indent=2)


class OffensiveAgent(QAgent):
    role = 'offense'


class DefensiveAgent(QAgent):
    role = 'defense'
