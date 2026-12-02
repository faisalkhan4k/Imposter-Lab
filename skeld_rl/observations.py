"""Optional numerical adapter for future neural-network training notebooks."""
import numpy as np

OBS_KEYS = ("self_pos", "local_walkable", "tasks", "nearby_players", "team_progress")
OBS_SIZE = 117

def flatten_observation(observation):
    """Flatten ONLY the private observation, never the privileged global state."""
    features = np.concatenate(
        [np.asarray(observation[key], dtype=np.float32).reshape(-1) for key in OBS_KEYS]
    )
    if features.shape != (OBS_SIZE,):
        raise ValueError(f"Expected {OBS_SIZE} features, got {features.shape}")
    return features
