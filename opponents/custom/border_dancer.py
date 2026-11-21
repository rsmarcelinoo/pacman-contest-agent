"""Attacker that steps in and out across the border to bait our defender, grabbing only the food
closest to the border (1 at a time); the other agent shadows our attacker along its own border.
Tests our defender's patience and our attacker against a man-marking defender."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Dancer(first_index), Shadow(second_index)]


class Dancer(Bot):
    def choose_action(self, gs):
        p = self.pos(gs)
        if self.me(gs).num_carrying or self.threats(gs):
            return self.flee_home(gs)
        food = self.food(gs)
        near = sorted(food, key=lambda f: min(self.get_maze_distance(f, b) for b in self.border))[:6]
        return self.step_to(gs, near, avoid=self.danger_cells(gs, radius=2))


class Shadow(Bot):
    def choose_action(self, gs):
        inv = self.invaders(gs)
        if inv or self.lost_food(gs) or self.me(gs).scared_timer:
            return self.defend(gs)
        ghosts = [p for _, p, pac, _ in self.enemies(gs) if not pac]
        if ghosts:   # stand on the border cell level with the visible enemy
            g = min(ghosts, key=lambda q: self.get_maze_distance(self.pos(gs), q))
            post = min(self.border, key=lambda b: abs(b[1] - g[1]))
            return self.step_to(gs, [post], allow_stop=True)
        return self.defend(gs)
