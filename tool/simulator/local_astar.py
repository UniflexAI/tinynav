"""Local A* guidance for the planning simulator and NumPy OCC users."""
from heapq import heappop, heappush
from math import hypot
from time import monotonic, perf_counter
import numpy as np
from scipy.ndimage import distance_transform_edt

MOVES = [(x, y, hypot(x, y)) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]

def search(blocked, start, goal):
    frontier = [(0., 0., start)]
    parent = {}
    best = {start: 0.}
    nx, ny = blocked.shape
    while frontier:
        _, cost, cell = heappop(frontier)
        if cost != best[cell]:
            continue
        if cell == goal:
            result = [goal]
            while result[-1] != start:
                result.append(parent[result[-1]])
            return result[::-1]
        x, y = cell
        for dx, dy, weight in MOVES:
            a, b = dest = x + dx, y + dy
            if not (0 <= a < nx and 0 <= b < ny) or blocked[dest]:
                continue
            if dx and dy and (blocked[a, y] or blocked[x, b]):
                continue
            new = cost + weight
            if new < best.get(dest, float("inf")):
                best[dest], parent[dest] = new, cell
                heappush(frontier, (new+hypot(a-goal[0], b-goal[1]), new, dest))
    return []

class GridRoute:
    """Cache detours in world coordinates and refresh when local OCC invalidates them.

    Mask data uses x-major order, with resolution and origin in metres.
    The caller supplies 3D world position and goal and owns collision checking.
    """
    def __init__(self):
        self.route = None
        self.display = []
        self.searches = []
        self.goal = None
        self.last_check = 0
        self.last_search = 0

    def update(self, mask, pos, goal):
        goal = np.asarray(goal)
        pos = np.asarray(pos)
        if self.goal is None or not np.array_equal(self.goal, goal):
            self.route, self.display = None, []
            self.last_check = self.last_search = 0
            self.goal = goal.copy()
        now = monotonic()
        if mask is None or now-self.last_check < .48:
            return self.route
        self.last_check = now
        res = mask["resolution"]
        origin = np.array(mask["origin"])
        shape = np.array([mask["height"], mask["width"]])
        occupancy = np.asarray(mask["data"], dtype=np.uint8).reshape(shape) > 0
        if not occupancy.any():
            return self.route
        def cells(points):
            return np.floor((points-origin)/res).astype(int)
        def line(a, b):
            n = max(2, int(np.linalg.norm(b-a)/(.45*res))+1)
            return np.linspace(a, b, n)
        def in_map(c):
            return ((c>=0)&(c<shape)).all(axis=1)
        # The map already has 20 cm OCC dilation. Account for chassis width on the centerline.
        blocked = distance_transform_edt(~occupancy)*res <= .20
        def hits(points):
            c = cells(points)
            c = c[in_map(c)]
            return bool(blocked[tuple(c.T)].any())
        if self.route is not None:
            nearest = np.linalg.norm(self.route[:, :2]-pos[:2], axis=1).argmin()
            tail = self.route[nearest:, :2]
            if np.linalg.norm(tail[0]-pos[:2]) < .50 and not hits(tail):
                if np.linalg.norm(self.route[-1,:2]-pos[:2]) < .65 and not hits(line(pos[:2], goal[:2])):
                    self.route, self.display = None, []
                    return None
                if len(tail)>8 or np.linalg.norm(pos[:2]-goal[:2])<1.:
                    return self.route
        elif not hits(line(pos[:2], goal[:2])):
            return None
        if now-self.last_search < 1.:
            return self.route
        self.last_search = now
        begin = perf_counter()
        start = cells(pos[:2])
        finish = np.clip(cells(goal[:2]), 2, shape-3)
        free = np.argwhere(~blocked)
        if len(free) and in_map(start[None])[0]:
            if blocked[tuple(start)]:
                # Allow search to leave the current occupied clearance buffer only from this cell.
                blocked[tuple(start)] = False
            if blocked[tuple(finish)]:
                finish = free[np.argmin(np.linalg.norm(free-finish, axis=1))]
            found = search(blocked, tuple(start), tuple(finish))
        else:
            found = []
        self.searches.append(dict(ms=(perf_counter()-begin)*1000, found=bool(found),
                                  xy=pos[:2].tolist()))
        if not found:
            self.route, self.display = None, []
            return None
        points = origin + (np.asarray(found)+.5)*res
        # Shortcut grid stair-steps only where the entire segment clears the inflated map.
        simplified = [points[0]]
        i = 0
        while i < len(points)-1:
            j = len(points)-1
            while j > i+1 and hits(line(points[i], points[j])):
                j -= 1
            simplified.append(points[j])
            i = j
        dense = np.concatenate([np.linspace(a,b,max(2,int(np.linalg.norm(b-a)/res)+1),endpoint=False)
                                for a,b in zip(simplified,simplified[1:])] + [points[-1:]])
        self.route = np.column_stack((dense, np.full(len(dense),goal[2])))
        self.display = np.asarray(simplified).tolist()
        self.searches[-1]["ms"] = (perf_counter()-begin)*1000
        return self.route
