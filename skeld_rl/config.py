"""Shared grid dimensions, agent names, actions and asset paths."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSET_DIR = PROJECT_ROOT / "assets"
MAP_PATH = ASSET_DIR / "skeld" / "skeld_layout.png"

ROWS, COLS = 28, 48
CREWS = ("crew_0", "crew_1", "crew_2")
UP, DOWN, LEFT, RIGHT, INTERACT = range(5)
ACTION_NAMES = ("UP", "DOWN", "LEFT", "RIGHT", "INTERACT")
MOVE_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
