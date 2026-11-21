"""
Shared helpers for our custom test opponents (not part of the submitted agent).
capture.py adds this folder to sys.path when it loads a team from it, so the
teams can `from _common import Bot`.
"""
import random

from contest.capture_agents import CaptureAgent
from contest.game import Directions, Actions


class Bot(CaptureAgent):
    """Small toolbox: map facts, enemy views and a greedy step towards targets."""

    def register_initial_state(self, gs):
        CaptureAgent.register_initial_state(self, gs)
        self.start = gs.get_agent_position(self.index)
        walls = gs.get_walls()
        self.walls = walls
        self.width, self.height = walls.width, walls.height
        self.cells = [(x, y) for x in range(self.width) for y in range(self.height) if not walls[x][y]]
        bx = self.width // 2 - 1 if self.red else self.width // 2
        self.border = [(bx, y) for y in range(self.height) if not walls[bx][y]]
        self.mid_y = self.height / 2.0

    # --- state facts ---------------------------------------------------------
    def pos(self, gs):
        return gs.get_agent_position(self.index)

    def me(self, gs):
        return gs.get_agent_state(self.index)

    def moves_left(self, gs):
        return gs.data.timeleft // 4

    def on_home_side(self, p):
        return p[0] <= self.width // 2 - 1 if self.red else p[0] >= self.width // 2

    def enemies(self, gs):
        """Visible enemies: list of (index, position, is_pacman, scared_timer)."""
        out = []
        for i in self.get_opponents(gs):
            st = gs.get_agent_state(i)
            p = st.get_position()
            if p is not None:
                out.append((i, p, st.is_pacman, st.scared_timer))
        return out

    def threats(self, gs, margin=2):
        """Positions of visible ghosts that can eat us (we are on their side)."""
        return [p for _, p, pac, sc in self.enemies(gs) if not pac and sc <= margin]

    def invaders(self, gs):
        return [p for _, p, pac, _ in self.enemies(gs) if pac]

    def food(self, gs):
        return self.get_food(gs).as_list()

    def lost_food(self, gs):
        """Our food that vanished since our last turn: an invader is there."""
        prev = self.get_previous_observation()
        if prev is None:
            return []
        now = set(self.get_food_you_are_defending(gs).as_list())
        return [f for f in self.get_food_you_are_defending(prev).as_list() if f not in now]

    # --- movement ------------------------------------------------------------
    def succ_pos(self, gs, a):
        x, y = gs.get_agent_position(self.index)
        dx, dy = Actions.direction_to_vector(a)
        return int(x + dx), int(y + dy)

    def step_to(self, gs, targets, avoid=(), allow_stop=False):
        """Legal action that gets closest (maze distance) to any target, never
        stepping onto a cell in `avoid` unless there is no other choice."""
        acts = [a for a in gs.get_legal_actions(self.index) if allow_stop or a != Directions.STOP] \
            or gs.get_legal_actions(self.index)
        if not targets:
            return random.choice(acts)
        avoid = set(avoid)
        best, best_d = [], None
        for a in acts:
            p = self.succ_pos(gs, a)
            d = min(self.get_maze_distance(p, t) for t in targets)
            if p in avoid:
                d += 1000
            if best_d is None or d < best_d:
                best, best_d = [a], d
            elif d == best_d:
                best.append(a)
        return random.choice(best)

    def danger_cells(self, gs, radius=1):
        """Cells within `radius` of a threatening ghost (only matters when we are Pacman)."""
        out = set()
        for g in self.threats(gs):
            for c in self.cells:
                if abs(c[0] - g[0]) + abs(c[1] - g[1]) <= radius + 1 and \
                        self.get_maze_distance(c, g) <= radius:
                    out.add(c)
        return out

    def flee_home(self, gs):
        return self.step_to(gs, self.border, avoid=self.danger_cells(gs))

    def defend(self, gs, post=None):
        """Chase visible invaders, else go where our food vanished, else stand at `post`."""
        inv = self.invaders(gs)
        if self.me(gs).scared_timer > 0 and inv:      # scared: keep distance 2
            p = self.pos(gs)
            acts = [a for a in gs.get_legal_actions(self.index) if a != Directions.STOP]
            return max(acts, key=lambda a: -abs(min(self.get_maze_distance(self.succ_pos(gs, a), i)
                                                    for i in inv) - 2))
        if inv:
            return self.step_to(gs, inv)
        lost = self.lost_food(gs)
        if lost:
            self.last_lost = lost
        target = getattr(self, 'last_lost', None)
        if target and self.pos(gs) in target:
            self.last_lost = None
            target = None
        if target:
            return self.step_to(gs, target)
        post = post or min(self.border, key=lambda b: abs(b[1] - self.mid_y))
        return self.step_to(gs, [post], allow_stop=True)
