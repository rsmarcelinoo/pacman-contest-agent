"""Never moves. Edge case: enemies that stay at spawn forever (does our tracker or defender get stuck?
we should simply eat all their food)."""
from contest.capture_agents import CaptureAgent
from contest.game import Directions


def create_team(first_index, second_index, is_red, num_training=0, **kw):
    return [Statue(first_index), Statue(second_index)]


class Statue(CaptureAgent):
    def choose_action(self, gs):
        return Directions.STOP
