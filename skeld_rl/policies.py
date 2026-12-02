"""Non-learning crew policies used for baseline experiments."""
from .config import INTERACT, ACTION_NAMES
from .navigation import bfs_first_move

def scripted_bfs_crew_action(env, agent):
    pending = [env.task_sites[name] for name, owner in env.task_owner.items()
               if owner == agent and not env.tasks_done[name]]
    action, _ = bfs_first_move(env.positions[agent], pending)
    return action if action is not None else INTERACT


def random_crew_action(rng):
    """Uniformly sample one of the five original actions."""
    return rng.randrange(len(ACTION_NAMES))
