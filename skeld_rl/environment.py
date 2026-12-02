"""PettingZoo simulator: three crew agents and a scripted internal impostor."""
import random
import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .config import ROWS, COLS, CREWS, MOVE_DELTAS, INTERACT
from .map_layout import walkable, map_image, TASK_SITES, all_floor_cells, neighbors
from .navigation import manhattan, bfs_first_move

class SkeldMultiAgentEnv(ParallelEnv):
    metadata = {"name": "skeld_multiagent_v1", "render_modes": ["human"], "is_parallelizable": True}

    def __init__(self, max_steps=500, visibility_radius=6, kill_range=1, kill_cooldown=15):
        self.possible_agents = list(CREWS)
        self.agents = []
        self.max_steps = int(max_steps)
        self.visibility_radius = int(visibility_radius)
        self.kill_range = int(kill_range)
        self.kill_cooldown_steps = int(kill_cooldown)
        self.render_mode = "human"
        self.map = walkable
        self.map_image = map_image
        self.task_sites = dict(TASK_SITES)
        self.rng = random.Random()

        self._action_spaces = {a: spaces.Discrete(5) for a in CREWS}
        self._observation_spaces = {
            a: spaces.Dict({
                "self_pos": spaces.Box(0, 1, shape=(2,), dtype=np.float32),
                # An 9×9 local view of walls/floor helps agents plan turns.
                "local_walkable": spaces.Box(0, 1, shape=(9, 9), dtype=np.float32),
                # Six task slots: [assigned, completed, delta_row, delta_col].
                "tasks": spaces.Box(-1, 1, shape=(6, 4), dtype=np.float32),
                # Nearby player slots: [delta_row, delta_col, visible]. NO role flag.
                "nearby_players": spaces.Box(-1, 1, shape=(3, 3), dtype=np.float32),
                "team_progress": spaces.Box(0, 1, shape=(1,), dtype=np.float32),
            }) for a in CREWS
        }
        self.reset()

    def action_space(self, agent):
        return self._action_spaces[agent]

    def observation_space(self, agent):
        return self._observation_spaces[agent]

    def reset(self, seed=None, options=None):
        self.rng = random.Random(seed)
        self.agents = list(CREWS)
        self.positions = {}
        self.eliminated_crews = set()  # Kept for rendering after an episode finishes.
        self.tasks_done = {t: False for t in self.task_sites}
        self.task_owner = {}
        self.step_count = 0
        self.cooldown = 0
        self.outcome = None
        self.last_events = []

        # Randomly assign two tasks per crewmate.
        shuffled_tasks = list(self.task_sites)
        self.rng.shuffle(shuffled_tasks)
        for i, task_name in enumerate(shuffled_tasks):
            self.task_owner[task_name] = CREWS[i // 2]

        # Distinct starting cells; avoid task cells and close-range starting kills.
        valid_starts = [p for p in all_floor_cells if p not in self.task_sites.values()]
        crew_starts = self.rng.sample(valid_starts, 3)
        for agent, pos in zip(CREWS, crew_starts):
            self.positions[agent] = pos
        distant_starts = [p for p in valid_starts
                          if p not in crew_starts
                          and min(manhattan(p, c) for c in crew_starts) >= 8]
        self.impostor_pos = self.rng.choice(distant_starts)

        observations = {a: self.observe(a) for a in self.agents}
        infos = {a: {"events": [], "outcome": None} for a in self.agents}
        return observations, infos

    def _valid_step(self, position, action):
        if action not in MOVE_DELTAS:
            return position, False
        dr, dc = MOVE_DELTAS[action]
        candidate = (position[0] + dr, position[1] + dc)
        if 0 <= candidate[0] < ROWS and 0 <= candidate[1] < COLS and walkable[candidate]:
            return candidate, True
        return position, False

    def _scripted_impostor_action(self):
        visible = [a for a in self.agents
                   if manhattan(self.impostor_pos, self.positions[a]) <= self.visibility_radius]
        if visible:
            action, _ = bfs_first_move(self.impostor_pos, [self.positions[a] for a in visible])
            if action in MOVE_DELTAS:
                return action
        valid = [a for a, _ in neighbors(self.impostor_pos)]
        return self.rng.choice(valid) if valid else None

    def _reassign_unfinished_tasks(self, eliminated_agent):
        survivors = [a for a in self.agents if a != eliminated_agent]
        if not survivors:
            return
        for task, owner in list(self.task_owner.items()):
            if owner == eliminated_agent and not self.tasks_done[task]:
                counts = {a: sum(not self.tasks_done[t] and self.task_owner[t] == a
                                 for t in self.task_sites) for a in survivors}
                new_owner = min(survivors, key=lambda a: (counts[a], a))
                self.task_owner[task] = new_owner
                self.last_events.append(f"{task} reassigned to {new_owner}")

    def observe(self, agent):
        r, c = self.positions[agent]
        own_pos = np.array([r / (ROWS - 1), c / (COLS - 1)], dtype=np.float32)

        local_floor = np.zeros((9, 9), dtype=np.float32)
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                rr, cc = r + dr, c + dc
                if 0 <= rr < ROWS and 0 <= cc < COLS:
                    local_floor[dr + 4, dc + 4] = float(walkable[rr, cc])

        task_features = np.zeros((6, 4), dtype=np.float32)
        for i, (name, pos) in enumerate(self.task_sites.items()):
            if self.task_owner[name] == agent:
                task_features[i] = [
                    1, float(self.tasks_done[name]),
                    (pos[0] - r) / (ROWS - 1),
                    (pos[1] - c) / (COLS - 1),
                ]

        # Other players are anonymous; fixed role-index ordering would leak identity.
        others = [self.positions[a] for a in self.agents if a != agent] + [self.impostor_pos]
        visible = sorted([p for p in others if manhattan((r, c), p) <= self.visibility_radius],
                         key=lambda p: (manhattan((r, c), p), p[0], p[1]))
        people = np.zeros((3, 3), dtype=np.float32)
        for i, p in enumerate(visible[:3]):
            people[i] = [
                (p[0] - r) / self.visibility_radius,
                (p[1] - c) / self.visibility_radius,
                1.0,
            ]
        progress = np.array([sum(self.tasks_done.values()) / len(self.task_sites)], dtype=np.float32)
        return {"self_pos": own_pos, "local_walkable": local_floor,
                "tasks": task_features, "nearby_players": people,
                "team_progress": progress}

    def state(self):
        """Privileged world state for a potential MAPPO critic; NEVER pass to crew actors."""
        positions = []
        for agent in CREWS:
            p = self.positions[agent]
            positions += [p[0] / (ROWS - 1), p[1] / (COLS - 1), float(agent in self.agents)]
        positions += [self.impostor_pos[0] / (ROWS - 1), self.impostor_pos[1] / (COLS - 1)]
        positions += [float(self.tasks_done[t]) for t in self.task_sites]
        return np.asarray(positions, dtype=np.float32)

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Episode is over; call reset()")
        old_agents = list(self.agents)
        if set(actions) != set(old_agents):
            raise ValueError(f"Expected one action for each living crew: {old_agents}")

        rewards = {a: -0.01 for a in old_agents}
        terminations = {a: False for a in old_agents}
        truncations = {a: False for a in old_agents}
        self.last_events = []

        # Actions are chosen on the same pre-step world state.
        impostor_action = self._scripted_impostor_action()
        next_positions = {}
        for agent in old_agents:
            action = int(actions[agent])
            if not self.action_space(agent).contains(action):
                raise ValueError(f"Invalid action {action} for {agent}")
            next_pos, is_legal = self._valid_step(self.positions[agent], action)
            if action in MOVE_DELTAS and not is_legal:
                rewards[agent] -= 0.05
            next_positions[agent] = next_pos

        next_impostor, _ = self._valid_step(self.impostor_pos, impostor_action)
        self.positions.update(next_positions)
        self.impostor_pos = next_impostor

        # Immediate capture after simultaneous movement; no reporting/voting phases.
        eliminated = None
        nearby = [a for a in old_agents
                  if manhattan(self.impostor_pos, self.positions[a]) <= self.kill_range]
        if nearby and self.cooldown == 0:
            eliminated = min(nearby, key=lambda a: (manhattan(self.impostor_pos, self.positions[a]), a))
            self.last_events.append(f"{eliminated} eliminated")
            rewards[eliminated] -= 3.0
            for a in old_agents:
                if a != eliminated:
                    rewards[a] -= 0.5
            self.agents.remove(eliminated)
            self.eliminated_crews.add(eliminated)
            self.cooldown = self.kill_cooldown_steps
            self._reassign_unfinished_tasks(eliminated)
        else:
            self.cooldown = max(0, self.cooldown - 1)

        # Interactions are one full turn: no movement for INTERACT.
        for agent in list(self.agents):
            if int(actions[agent]) == INTERACT:
                for task, cell in self.task_sites.items():
                    if (not self.tasks_done[task] and self.task_owner[task] == agent
                            and self.positions[agent] == cell):
                        self.tasks_done[task] = True
                        self.last_events.append(f"{agent} completed {task}")
                        for living in self.agents:
                            rewards[living] += 2.0
                        break

        self.step_count += 1
        game_over = False
        if all(self.tasks_done.values()):
            self.outcome = "tasks_completed"
            game_over = True
            for a in self.agents:
                rewards[a] += 10.0
        elif not self.agents:
            self.outcome = "all_crewmates_eliminated"
            game_over = True
        elif self.step_count >= self.max_steps:
            self.outcome = "time_limit"
            game_over = True

        if eliminated:
            terminations[eliminated] = True
        if game_over:
            for a in old_agents:
                if self.outcome == "time_limit":
                    truncations[a] = not terminations[a]
                else:
                    terminations[a] = True
            self.agents = []

        observations = {a: self.observe(a) for a in self.agents}
        infos = {a: {"events": list(self.last_events),
                     "outcome": self.outcome,
                     "step_count": self.step_count,
                     "completed_tasks": sum(self.tasks_done.values())}
                 for a in old_agents}
        return observations, rewards, terminations, truncations, infos

    def render(self):
        from .renderer import render_skeld
        return render_skeld(self)

    def close(self):
        import matplotlib.pyplot as plt
        plt.close("all")
