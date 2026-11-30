"""
Lab 2 (part B) - Path planning for our Braitenberg vehicle.
The robot gets a MAP of the room, plans a path with BFS, Dijkstra or A*,
then follows it with the go-to-goal behaviour (waypoints) of braitenberg_nav.py.

Run:
    python planner.py                     # A* in the U-shape room
    python planner.py astar random        # planner, layout
    python planner.py compare ushape      # BFS vs Dijkstra vs A* side by side
    python planner.py replan ushape       # a new box is not on the map: plan again
Planners: bfs, dijkstra, astar, compare, replan
Layouts : empty, pillars, wall, ushape, random
"""
import sys
import heapq
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import braitenberg_nav as nav

# ---------------- Parameters (students modify these) ----------------
CELL = 0.10            # size of one grid cell (m)
INFLATE = 0.15         # obstacles are grown by this much (robot radius + margin) (m)
DIAGONAL = True        # allow 8 moves (True) or only 4 moves (False)
H_WEIGHT = 1.0         # A*: f = g + H_WEIGHT * h   (1 = optimal, >1 = faster but maybe longer)


# ---------------- The map ----------------
def make_grid(segs, circles):
    """Occupancy grid: grid[i, j] = 1 if the cell (row i = y, column j = x) is blocked."""
    W, H = nav.ARENA
    nx, ny = int(round(W / CELL)), int(round(H / CELL))
    grid = np.zeros((ny, nx), dtype=int)
    for i in range(ny):
        for j in range(nx):
            x, y = (j + 0.5) * CELL, (i + 0.5) * CELL
            # clearance from the cell centre to the nearest object (without the robot body)
            if nav.collision(x, y, segs, circles) + nav.ROBOT_RADIUS < INFLATE:
                grid[i, j] = 1
    return grid


def to_cell(x, y):
    return int(y / CELL), int(x / CELL)


def to_xy(cell):
    i, j = cell
    return ((j + 0.5) * CELL, (i + 0.5) * CELL)


def neighbours(grid, cell):
    i, j = cell
    moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    if DIAGONAL:
        moves += [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    for di, dj in moves:
        a, b = i + di, j + dj
        if 0 <= a < grid.shape[0] and 0 <= b < grid.shape[1] and grid[a, b] == 0:
            if di and dj and (grid[i, b] or grid[a, j]):
                continue                   # do not cut a corner of an obstacle
            yield (a, b), np.hypot(di, dj)


def heuristic(a, b):
    """Straight-line (Euclidean) distance in cells: never more than the true cost."""
    return np.hypot(a[0] - b[0], a[1] - b[1])


# ---------------- The planners ----------------
def bfs(grid, start, goal):
    """Breadth-first search: fewest MOVES (ignores that a diagonal is longer)."""
    parent, queue, expanded = {start: None}, deque([start]), []
    while queue:
        c = queue.popleft()
        expanded.append(c)
        if c == goal:
            break
        for n, _ in neighbours(grid, c):
            if n not in parent:
                parent[n] = c
                queue.append(n)
    return parent, expanded


def best_first(grid, start, goal, use_h):
    """Dijkstra (use_h=False) or A* (use_h=True). Expands the node with the smallest f = g + h."""
    g = {start: 0.0}
    parent, closed, expanded = {start: None}, set(), []
    open_list = [(0.0, 0.0, start)]
    while open_list:
        f, gc, c = heapq.heappop(open_list)
        if c in closed:
            continue
        closed.add(c)
        expanded.append(c)
        if c == goal:
            break
        for n, step in neighbours(grid, c):
            new_g = gc + step
            if new_g < g.get(n, np.inf):
                g[n] = new_g
                parent[n] = c
                h = H_WEIGHT * heuristic(n, goal) if use_h else 0.0
                heapq.heappush(open_list, (new_g + h, new_g, n))
    return parent, expanded


def plan(grid, start, goal, method="astar"):
    if method == "bfs":
        parent, expanded = bfs(grid, start, goal)
    else:
        parent, expanded = best_first(grid, start, goal, use_h=(method == "astar"))
    if goal not in parent:
        return None, expanded
    path, c = [], goal
    while c is not None:
        path.append(c)
        c = parent[c]
    return path[::-1], expanded


def path_length(path):
    return sum(np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(path, path[1:])) * CELL


def line_free(grid, a, b):
    """True if the straight line between cells a and b crosses only free cells."""
    n = int(max(abs(a[0] - b[0]), abs(a[1] - b[1])) * 3) + 1
    for t in np.linspace(0, 1, n):
        i, j = int(round(a[0] + t * (b[0] - a[0]))), int(round(a[1] + t * (b[1] - a[1])))
        if grid[i, j]:
            return False
    return True


def to_waypoints(grid, path):
    """Keep only the cells where the robot must turn (line-of-sight shortcut)."""
    wps, k = [path[0]], 0
    while k < len(path) - 1:
        m = len(path) - 1
        while m > k + 1 and not line_free(grid, path[k], path[m]):
            m -= 1
        wps.append(path[m])
        k = m
    return [to_xy(c) for c in wps[1:]]


# ---------------- Replanning: the map is out of date ----------------
NEW_OBSTACLE = (1.2, 1.4, 0.20)   # a box that is in the room but NOT on the robot's map
REPLAN = True                     # False: follow the old plan blindly


def drive_with_replanning(layout):
    """The map is the layout; the real room also has NEW_OBSTACLE.
    Each step the LiDAR hits are written into the grid. If the planned path
    now crosses a blocked cell, A* plans again from where the robot is.
    (To keep it simple, the robot here knows its true pose: no odometry error.)"""
    segs, circles = nav.make_world(layout)
    grid = make_grid(segs, circles)                      # the robot's map
    real_circles = circles + [NEW_OBSTACLE]              # the real room
    goal = to_cell(*nav.GOAL)
    x, y, th = nav.START
    path, _ = plan(grid, to_cell(x, y), goal)
    plans = [path]
    wps = to_waypoints(grid, path); wps[-1] = tuple(nav.GOAL)
    wp, traj, result, k = 0, [(x, y)], "TIMEOUT", 0
    grow = int(np.ceil(INFLATE / CELL))
    for k in range(nav.STEPS):
        scan = nav.lidar(x, y, th, segs, real_circles)
        changed = False
        for r, a in zip(scan, nav.RAY_ANGLES):
            if r < nav.LIDAR_RANGE - 0.05:                     # the ray hit something
                hi, hj = to_cell(x + r * np.cos(th + a), y + r * np.sin(th + a))
                for di in range(-grow, grow + 1):
                    for dj in range(-grow, grow + 1):
                        i, j = hi + di, hj + dj
                        if (0 <= i < grid.shape[0] and 0 <= j < grid.shape[1] and grid[i, j] == 0
                                and np.hypot(di, dj) * CELL <= INFLATE):
                            grid[i, j] = 1
                            changed = True
        here = to_cell(x, y)
        if REPLAN and changed and any(grid[c] for c in path if c != here):
            grid[here] = 0                                     # the robot's own cell is free
            new_path, _ = plan(grid, here, goal)
            if new_path is not None:
                path = new_path
                plans.append(path)
                wps = to_waypoints(grid, path) or [tuple(nav.GOAL)]
                wps[-1] = tuple(nav.GOAL)
                wp = 0
        v, omega = nav.go_to_goal((x, y, th), np.array(wps[wp]))
        v_l, v_r = nav.wheel_speeds(v, omega)
        x += (v_l + v_r) / 2 * nav.DT * np.cos(th)
        y += (v_l + v_r) / 2 * nav.DT * np.sin(th)
        th = nav.wrap(th + (v_r - v_l) * nav.DT / nav.WHEEL_BASE)
        traj.append((x, y))
        if nav.collision(x, y, segs, real_circles) < 0:
            result = "COLLISION"
            break
        if np.hypot(x - wps[wp][0], y - wps[wp][1]) < nav.GOAL_TOL:
            if wp < len(wps) - 1:
                wp += 1
            else:
                result = "REACHED"
                break
    return dict(result=result, time=(k + 1) * nav.DT, replans=len(plans) - 1, plans=plans,
                traj=np.array(traj), grid=grid, segs=segs, circles=real_circles)


# ---------------- Drawing and main ----------------
def draw_grid(ax, grid, title):
    ax.imshow(grid, origin="lower", cmap="Greys", vmin=0, vmax=1.6,
              extent=(0, nav.ARENA[0], 0, nav.ARENA[1]))
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")


def main():
    method = sys.argv[1] if len(sys.argv) > 1 else "astar"
    layout = sys.argv[2] if len(sys.argv) > 2 else "ushape"
    if method == "replan":
        out = drive_with_replanning(layout)
        print(f"replan={REPLAN} layout={layout} result={out['result']} time={out['time']:.1f}s "
              f"replans={out['replans']}")
        fig, ax = plt.subplots(figsize=(6, 4.6))
        draw_grid(ax, out["grid"], f"replanning={REPLAN}: {out['result']}, {out['replans']} replans")
        ax.add_patch(plt.Circle(NEW_OBSTACLE[:2], NEW_OBSTACLE[2], color="#C2412D", alpha=0.7))
        for p in out["plans"]:
            q = np.array([to_xy(c) for c in p])
            ax.plot(q[:, 0], q[:, 1], ":", color="#9A6300", lw=1.2)
        ax.plot(out["traj"][:, 0], out["traj"][:, 1], "-", color="#0F6E68", lw=2.5)
        ax.plot(*nav.GOAL, "*", color="#F2B33D", ms=18, mec="#9A6300")
        plt.tight_layout()
        plt.savefig(f"plan_replan_{layout}.png", dpi=120)
        plt.show()
        return
    room_state = nav.rng.bit_generator.state
    segs, circles = nav.make_world(layout)
    grid = make_grid(segs, circles)
    start, goal = to_cell(*nav.START[:2]), to_cell(*nav.GOAL)
    methods = ["bfs", "dijkstra", "astar"] if method == "compare" else [method]

    fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4.2), squeeze=False)
    for ax, m in zip(axes[0], methods):
        path, expanded = plan(grid, start, goal, m)
        if path is None:
            print(f"{m}: NO PATH")
            continue
        print(f"planner={m} layout={layout} expanded={len(expanded)} cells "
              f"path={len(path)} cells length={path_length(path):.2f} m")
        draw_grid(ax, grid, f"{m}: {len(expanded)} cells expanded, path {path_length(path):.2f} m")
        e = np.array([to_xy(c) for c in expanded])
        ax.plot(e[:, 0], e[:, 1], "s", color="#F2B33D", ms=3, alpha=0.6)
        p = np.array([to_xy(c) for c in path])
        ax.plot(p[:, 0], p[:, 1], "-", color="#0F6E68", lw=2.5)
        ax.plot(*nav.START[:2], "go")
        ax.plot(*nav.GOAL, "*", color="#F2B33D", ms=18, mec="#9A6300")

    if method != "compare":
        # drive along the planned path with the waypoint behaviour
        nav.WAYPOINTS = to_waypoints(grid, path)
        nav.WAYPOINTS[-1] = tuple(nav.GOAL)
        nav.rng.bit_generator.state = room_state          # rebuild the same room
        out = nav.simulate("waypoints", layout)
        print(f"drive: waypoints={len(nav.WAYPOINTS)} result={out['result']} "
              f"time={out['steps'] * nav.DT:.1f}s min_clearance={out['min_clear']:.3f}m "
              f"distance_to_lamp={out['goal_dist']:.2f}m")
        t = out["true"]
        ax = axes[0][0]
        ax.plot(t[:, 0], t[:, 1], "--", color="#C2412D", lw=1.5)
        w = np.array(nav.WAYPOINTS)
        ax.plot(w[:, 0], w[:, 1], "x", color="#C2412D", ms=9, mew=2)
    plt.tight_layout()
    plt.savefig(f"plan_{method}_{layout}.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
