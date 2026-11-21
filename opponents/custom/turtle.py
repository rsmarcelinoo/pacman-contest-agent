"""Never attacks. Two ghosts guard the border at 1/3 and 2/3 height and chase every invader.
Tests whether our attacker can score at all against a wall of defenders (else: tie)."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Guard(first_index, 1 / 3.), Guard(second_index, 2 / 3.)]


class Guard(Bot):
    def __init__(self, index, frac, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.frac = frac

    def choose_action(self, gs):
        post = min(self.border, key=lambda b: abs(b[1] - self.frac * self.height))
        return self.defend(gs, post)
