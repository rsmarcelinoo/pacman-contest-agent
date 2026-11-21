"""Both agents run at the nearest food ignoring all ghosts and go home after every single pellet.
Edge case: very aggressive, dies a lot, but floods our side constantly."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Kamikaze(first_index), Kamikaze(second_index)]


class Kamikaze(Bot):
    def choose_action(self, gs):
        if self.me(gs).num_carrying >= 1:
            return self.step_to(gs, self.border)
        return self.step_to(gs, self.food(gs))
