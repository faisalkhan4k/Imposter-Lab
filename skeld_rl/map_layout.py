"""Load the reference image and construct the original 48×28 walkability grid."""
from collections import deque
import numpy as np
from PIL import Image
from .config import MAP_PATH, ROWS, COLS, MOVE_DELTAS

if not MAP_PATH.is_file():
    raise FileNotFoundError(f"Missing map asset: {MAP_PATH}")

map_image = np.asarray(Image.open(MAP_PATH).convert("RGB"))
height_px, width_px = map_image.shape[:2]

# Recognize the two blue fills, excluding black space and gray/white borders.
red = map_image[:, :, 0].astype(np.int16)
green = map_image[:, :, 1].astype(np.int16)
blue = map_image[:, :, 2].astype(np.int16)
walkable_pixels = (blue > 180) & ((blue - red) > 25) & ((blue - green) > 20)

walkable = np.zeros((ROWS, COLS), dtype=bool)
for r in range(ROWS):
    y0, y1 = round(r * height_px / ROWS), round((r + 1) * height_px / ROWS)
    for c in range(COLS):
        x0, x1 = round(c * width_px / COLS), round((c + 1) * width_px / COLS)
        walkable[r, c] = walkable_pixels[y0:y1, x0:x1].mean() >= 0.5


def neighbors(pos):
    r, c = pos
    for action, (dr, dc) in MOVE_DELTAS.items():
        nr, nc = r + dr, c + dc
        if 0 <= nr < ROWS and 0 <= nc < COLS and walkable[nr, nc]:
            yield action, (nr, nc)


all_floor_cells = [tuple(x) for x in np.argwhere(walkable)]
visited = {all_floor_cells[0]}
queue = deque(visited)
while queue:
    for _, nxt in neighbors(queue.popleft()):
        if nxt not in visited:
            visited.add(nxt)
            queue.append(nxt)

assert len(visited) == len(all_floor_cells), "Map became disconnected; adjust grid resolution"

def nearest_floor(fraction_x, fraction_y):
    """Find the walkable grid cell closest to a location on the reference image."""
    r0 = round(fraction_y * (ROWS - 1))
    c0 = round(fraction_x * (COLS - 1))
    return min(all_floor_cells, key=lambda p: (p[0] - r0) ** 2 + (p[1] - c0) ** 2)


# Chosen blue-room centers; labels intentionally generic, since the uploaded map is unlabeled.
TASK_SITES = {
    "T1": nearest_floor(0.05, 0.41),
    "T2": nearest_floor(0.15, 0.19),
    "T3": nearest_floor(0.16, 0.69),
    "T4": nearest_floor(0.35, 0.38),
    "T5": nearest_floor(0.36, 0.60),
    "T6": nearest_floor(0.95, 0.42),
}
assert len(set(TASK_SITES.values())) == 6, "Tasks must be on distinct cells"
