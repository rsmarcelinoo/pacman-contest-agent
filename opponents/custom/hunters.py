"""Two ghosts that stay home and hunt our Pacman: they chase it when visible and otherwise move
towards the noisy distance reading. Tests how our attacker survives being actively hunted."""
from _common import Bot


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Hunter(first_index), Hunter(second_index)]


class Hunter(Bot):
    def choose_action(self, gs):
        inv = self.invaders(gs)
        if inv or self.lost_food(gs) or self.me(gs).scared_timer:
            return self.defend(gs)
        # guess: home-side cell whose distance best matches the noisy readings of enemy Pacmen
        noisy = gs.get_agent_distances()
        p = self.pos(gs)
        guesses = []
        for i in self.get_opponents(gs):
            if gs.get_agent_state(i).is_pacman:
                d = noisy[i]
                home = [c for c in self.cells if self.on_home_side(c)]
                guesses.append(min(home, key=lambda c: abs(abs(c[0] - p[0]) + abs(c[1] - p[1]) - d)))
        if guesses:
            return self.step_to(gs, guesses)
        return self.defend(gs)
