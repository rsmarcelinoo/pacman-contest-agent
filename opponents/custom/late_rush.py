"""Both defend for most of the game and both attack in the last 120 moves.
Edge case: our end-game role switch (attacker -> defender when leading) must react."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Late(first_index), Late(second_index)]


class Late(Bot):
    def choose_action(self, gs):
        left = self.moves_left(gs)
        carry = self.me(gs).num_carrying
        if left > 120:
            return self.defend(gs)
        home = min(self.get_maze_distance(self.pos(gs), b) for b in self.border)
        if carry and (left < home + 4 or self.threats(gs)):
            return self.flee_home(gs)
        return self.step_to(gs, self.food(gs), avoid=self.danger_cells(gs))
