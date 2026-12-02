"""Run and evaluate the original random and BFS baselines."""
import random
import numpy as np
from .environment import SkeldMultiAgentEnv
from .policies import scripted_bfs_crew_action, random_crew_action

def run_bfs_episode(seed=99, plot=True, env_factory=SkeldMultiAgentEnv):
    if plot:
        from .renderer import render_skeld
    env = env_factory()
    obs, infos = env.reset(seed=seed)
    if plot:
        render_skeld(env)
    history = []
    while env.agents:
        actions = {a: scripted_bfs_crew_action(env, a) for a in env.agents}
        obs, rewards, terminations, truncations, infos = env.step(actions)
        if env.last_events:
            history.append((env.step_count, list(env.last_events)))
    if plot:
        # Final frame uses the environment's retained positions and task completion.
        render_skeld(env)
    print("Outcome:", env.outcome, "| Steps:", env.step_count,
          "| Tasks done:", sum(env.tasks_done.values()), "/6")
    print("Events (first 20):", history[:20])
    return env


def evaluate_baseline(policy="bfs", episodes=30, seed_start=200, env_factory=SkeldMultiAgentEnv):
    if policy not in {"bfs", "random"}:
        raise ValueError(f"Unknown baseline: {policy}")
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    stats = {"tasks_completed": [], "length": [], "outcome": []}
    for ep in range(episodes):
        env = env_factory()
        obs, _ = env.reset(seed=seed_start + ep)
        crew_rng = random.Random(100_000 + seed_start + ep)
        while env.agents:
            actions = {
                a: scripted_bfs_crew_action(env, a) if policy == "bfs" else random_crew_action(crew_rng)
                for a in env.agents
            }
            obs, rewards, terminations, truncations, infos = env.step(actions)
        stats["tasks_completed"].append(sum(env.tasks_done.values()))
        stats["length"].append(env.step_count)
        stats["outcome"].append(env.outcome)
    return {
        "policy": policy,
        "episodes": episodes,
        "crew_win_rate": round(stats["outcome"].count("tasks_completed") / episodes, 3),
        "avg_tasks_completed": round(float(np.mean(stats["tasks_completed"])), 3),
        "avg_steps": round(float(np.mean(stats["length"])), 1),
        "all_eliminated_rate": round(stats["outcome"].count("all_crewmates_eliminated") / episodes, 3),
        "timeout_rate": round(stats["outcome"].count("time_limit") / episodes, 3),
    }
