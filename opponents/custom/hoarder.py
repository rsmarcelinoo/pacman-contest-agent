"""Attacker never banks until almost all food is eaten (or time is nearly up); avoids ghosts.
The other agent defends. Edge case: huge carried loads - big swings if we catch it."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Hoarder(first_index), Defender(second_index)]


class Hoarder(Bot):
    def choose_action(self, gs):
        food = self.food(gs)
        carry = self.me(gs).num_carrying
        home = min(self.get_maze_distance(self.pos(gs), b) for b in self.border)
        if carry and (len(food) <= 2 or self.moves_left(gs) < home + 8):
            return self.flee_home(gs)
        return self.step_to(gs, food, avoid=self.danger_cells(gs, radius=2))


class Defender(Bot):
    def choose_action(self, gs):
        return self.defend(gs)
