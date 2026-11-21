"""Uniformly random legal moves (never STOP). Edge case: unpredictable movement for our tracker."""
import random
from contest.capture_agents import CaptureAgent
from contest.game import Directions


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Rnd(first_index), Rnd(second_index)]


class Rnd(CaptureAgent):
    def choose_action(self, gs):
        acts = [a for a in gs.get_legal_actions(self.index) if a != Directions.STOP]
        return random.choice(acts or gs.get_legal_actions(self.index))
