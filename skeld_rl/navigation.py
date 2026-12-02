"""Manhattan distance and shortest-path search on the original floor map."""
from collections import deque
from .config import INTERACT
from .map_layout import neighbors

def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def bfs_first_move(start, targets):
    """Return (first_action, path_length) for a shortest route to any target."""
    targets = set(targets)
    if not targets:
        return None, None
    if start in targets:
        return INTERACT, 0

    q = deque([(start, None, 0)])
    visited = {start}
    while q:
        current, first, distance = q.popleft()
        for action, nxt in neighbors(current):
            if nxt in visited:
                continue
            next_first = action if first is None else first
            if nxt in targets:
                return next_first, distance + 1
            visited.add(nxt)
            q.append((nxt, next_first, distance + 1))
    return None, None
