"""Matplotlib rendering, kept separate from the simulation and training."""
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt

from .config import ROWS, COLS, CREWS
from .map_layout import map_image
from .sprites import load_sprites

def render_map_grid():
    """Show the original background with the logical cell boundaries."""
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(map_image, extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5))
    ax.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
    ax.grid(which="minor", alpha=0.18)
    ax.set_title("The provided map with the 48 × 28 movement grid")
    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)
    plt.show()
    return fig

def render_skeld(env, reveal_impostor=True, show_grid=False, figsize=(13, 8)):
    crew_img, impostor_img = load_sprites()
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(env.map_image, extent=(-0.5, COLS - 0.5, ROWS - 0.5, -0.5))

    # The original grid positions remain unchanged. Offsets below are for drawing only.
    # Keep track of all displayed characters, including eliminated crew.
    characters = [(agent, env.positions[agent]) for agent in CREWS]
    characters.append(("impostor", env.impostor_pos))
    occupants = defaultdict(list)
    for name, cell in characters:
        occupants[cell].append(name)

    offsets = {
        1: [(0.0, 0.0)],
        2: [(-0.28, 0.0), (0.28, 0.0)],
        3: [(-0.28, -0.20), (0.28, -0.20), (0.0, 0.26)],
        4: [(-0.26, -0.23), (0.26, -0.23), (-0.26, 0.23), (0.26, 0.23)],
    }
    render_offsets = {}
    render_sizes = {}
    for cell, names in occupants.items():
        for i, name in enumerate(names):
            render_offsets[name] = offsets[len(names)][i]
            render_sizes[name] = 1.35 if len(names) == 1 else 1.03

    # Task markers are drawn below character sprites.
    for name, pos in env.task_sites.items():
        r, c = pos
        done = env.tasks_done[name]
        ax.scatter(c, r, s=150, marker="s", c="#47d17a" if done else "#ffdf5c",
                   edgecolors="#1a2733", linewidths=1.2, zorder=4)
        ax.text(c, r, "✓" if done else name[-1], ha="center", va="center",
                fontsize=9, fontweight="bold", zorder=5, color="#101820")

    def draw_character(img, name, position, label, zorder, faded=False):
        r, c = position
        dx, dy = render_offsets[name]
        height = render_sizes[name]
        width = height * img.shape[1] / img.shape[0]
        # Keep sprites fully inside the plotted map, even at row/column zero.
        cx = min(max(c + dx, -0.5 + width / 2 + 0.03), COLS - 0.5 - width / 2 - 0.03)
        cy = min(max(r + dy, -0.5 + height / 2 + 0.03), ROWS - 0.5 - height / 2 - 0.03)
        ax.imshow(img,
                  extent=(cx - width / 2, cx + width / 2,
                          cy + height / 2, cy - height / 2),
                  interpolation="bilinear", alpha=0.38 if faded else 1,
                  zorder=zorder)
        ax.annotate(label, (cx, cy), xytext=(0, 15), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, fontweight="bold",
                    color="white", zorder=zorder + 1,
                    bbox={"facecolor": "#122238", "edgecolor": "none",
                          "alpha": 0.85, "boxstyle": "round,pad=0.16"})
        if faded:
            ax.scatter(cx, cy, marker="x", s=140, linewidths=2,
                       color="white", zorder=zorder + 2)

    # All three crewmates use the exact same Green.webp sprite.
    for i, agent in enumerate(CREWS):
        eliminated = agent in env.eliminated_crews
        label = f"C{i}" if reveal_impostor else f"P{i + 1}"
        if eliminated:
            label += " KO"
        draw_character(crew_img, agent, env.positions[agent], label,
                       zorder=10 + i * 3, faded=eliminated)

    # The impostor is only revealed in developer/debug view.
    imp_image = impostor_img if reveal_impostor else crew_img
    imp_label = "IMP" if reveal_impostor else "P4"
    draw_character(imp_image, "impostor", env.impostor_pos,
                   imp_label, zorder=22)

    ax.set_xlim(-0.5, COLS - 0.5)
    ax.set_ylim(ROWS - 0.5, -0.5)
    ax.set_aspect("equal")
    alive_count = len(CREWS) - len(env.eliminated_crews)
    ax.set_title(f"Skeld v1 | Step {env.step_count} | Tasks {sum(env.tasks_done.values())}/6"
                 f" | Alive crew: {alive_count} | Outcome: {env.outcome}")
    if show_grid:
        ax.set_xticks(np.arange(-0.5, COLS, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, ROWS, 1), minor=True)
        ax.grid(which="minor", color="white", alpha=.16, linewidth=.4)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout()
    plt.show()
    return fig
