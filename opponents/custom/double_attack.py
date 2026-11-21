"""Both agents attack, one on the top half of the food and one on the bottom; return at 4 carried.
Tests our defence against two invaders at once."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Raider(first_index, top=True), Raider(second_index, top=False)]


class Raider(Bot):
    def __init__(self, index, top=True, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.top = top

    def choose_action(self, gs):
        food = self.food(gs)
        carry = self.me(gs).num_carrying
        if carry >= 4 or len(food) <= 2 or (carry and self.moves_left(gs) < 40):
            return self.flee_home(gs)
        if self.threats(gs) and carry:
            return self.flee_home(gs)
        mine = [f for f in food if (f[1] >= self.mid_y) == self.top] or food
        return self.step_to(gs, mine, avoid=self.danger_cells(gs))
