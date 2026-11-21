"""Both attack until they lead by at least 1 point, then both turtle at home for the rest of the game.
A real tactic in this contest: score once, then defend everything."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [LeadTurtle(first_index, 1 / 3.), LeadTurtle(second_index, 2 / 3.)]


class LeadTurtle(Bot):
    def __init__(self, index, frac, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.frac = frac

    def choose_action(self, gs):
        lead = self.get_score(gs)
        carry = self.me(gs).num_carrying
        if lead > 0 and not carry:
            post = min(self.border, key=lambda b: abs(b[1] - self.frac * self.height))
            return self.defend(gs, post)
        if carry >= 2 or (carry and (self.threats(gs) or lead + carry > 0)):
            return self.flee_home(gs)
        return self.step_to(gs, self.food(gs), avoid=self.danger_cells(gs, radius=2))
