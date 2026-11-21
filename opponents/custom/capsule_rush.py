"""Goes straight for our capsule; while our ghosts are scared BOTH agents invade and eat greedily,
then they run home before the timer ends. Tests our scared-ghost behaviour and capsule defence."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Rusher(first_index, lead=True), Rusher(second_index, lead=False)]


class Rusher(Bot):
    def __init__(self, index, lead, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.lead = lead

    def our_ghosts_scared(self, gs):
        timers = [gs.get_agent_state(i).scared_timer for i in self.get_opponents(gs)]
        return min(timers)

    def choose_action(self, gs):
        scared = self.our_ghosts_scared(gs)
        carry = self.me(gs).num_carrying
        caps = self.get_capsules(gs)
        p = self.pos(gs)
        if scared > 0:
            home = min(self.get_maze_distance(p, b) for b in self.border)
            if carry and scared < home + 3:
                return self.flee_home(gs)
            return self.step_to(gs, self.food(gs))
        if carry:
            return self.flee_home(gs)
        if caps and self.lead:
            return self.step_to(gs, caps, avoid=self.danger_cells(gs))
        if caps:
            return self.defend(gs)
        return self.step_to(gs, self.food(gs), avoid=self.danger_cells(gs, radius=2))
