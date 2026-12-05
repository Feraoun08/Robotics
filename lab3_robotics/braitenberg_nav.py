"""
Lab 2 - Our Braitenberg vehicle becomes a real robot.
Target seeking with obstacle avoidance, LiDAR, encoders and odometry.

Run:
    python braitenberg_nav.py                 # mode fsm, layout pillars
    python braitenberg_nav.py goal empty      # mode, layout
Modes  : goal, waypoints, avoid, wall, fsm, brait
         (hybrid = state machine following planned waypoints, used by planner.py)
Layouts: empty, pillars, wall, ushape, random
"""
import sys
import numpy as np
import matplotlib.pyplot as plt

# ---------------- Parameters (students modify these) ----------------
# The vehicle (same body as in Lab 1)
WHEEL_BASE = 0.10            # L, distance between the wheels (m)
WHEEL_RADIUS = 0.02          # r, wheel radius used by the odometry (m)
RADIUS_ERROR = 0.00          # real right wheel is (1 + RADIUS_ERROR) * r
TICKS_PER_REV = 360          # encoder ticks for one turn of the wheel
V_WHEEL_MAX = 0.30           # maximum wheel speed (m/s)
ROBOT_RADIUS = 0.07          # size of the body, used for collisions (m)

# The 2D LiDAR
N_RAYS = 72                  # one ray every 5 degrees
LIDAR_RANGE = 2.0            # maximum range (m)
LIDAR_NOISE = 0.01           # standard deviation of the noise (m)

# The behaviours
GOAL = np.array([3.5, 2.5])  # the lamp = the target (m)
GOAL_TOL = 0.10              # "reached" when closer than this (m)
V_MAX = 0.20                 # forward speed when the way is free (m/s)
K_OMEGA = 2.0                # go-to-goal gain on the heading error
WRAP_ANGLE = True            # wrap the heading error into [-pi, pi]
SAFE_DIST = 0.35             # obstacle closer than this in front -> avoid (m)
TURN_SPEED = 1.5             # turning speed while avoiding (rad/s)
D_REF = 0.40                 # wall following: wanted distance to the wall (m)
KP_WALL = 3.0                # wall following: proportional gain
WAYPOINTS = [(3.0, 0.5), (3.0, 2.5), (1.0, 2.5), (1.0, 0.5)]

# Braitenberg mode (light sensors + proximity, Lab 1 model)
I0, D0 = 2.0, 0.5            # lamp intensity and distance scale
B_BRAIT = 0.20               # base speed b (m/s)
K_LIGHT = 0.15               # light gain (inhibitory, uncrossed = vehicle 3a)
K_PROX = 0.40                # proximity gain (inhibitory, crossed)
PROX_RANGE = 0.50            # proximity sensor range (m)

# Simulation
DT, STEPS = 0.05, 1500       # time step (s), number of steps (75 s)
START = (0.4, 0.4, np.radians(0))   # initial pose x, y, theta
SEED = 1                     # random seed (noise and "random" layout)
ARENA = (4.0, 3.0)           # width and height of the room (m)

rng = np.random.default_rng(SEED)


# ---------------- The world ----------------
def make_world(layout):
    """Return (segments, circles). A segment is (x1, y1, x2, y2), a circle (x, y, radius)."""
    W, H = ARENA
    segs = [(0, 0, W, 0), (W, 0, W, H), (W, H, 0, H), (0, H, 0, 0)]
    circles = []
    if layout == "pillars":
        circles = [(1.3, 0.9, 0.18), (2.2, 1.6, 0.22), (2.9, 2.0, 0.15), (1.6, 2.2, 0.15)]
    elif layout == "wall":
        segs += [(2.0, 0.0, 2.0, 1.9)]
    elif layout == "ushape":
        segs += [(2.0, 0.9, 2.9, 0.9), (2.9, 0.9, 2.9, 2.1), (2.9, 2.1, 2.0, 2.1)]
    elif layout == "random":
        while len(circles) < 6:
            x, y, r = rng.uniform(0.9, W - 0.7), rng.uniform(0.6, H - 0.6), rng.uniform(0.12, 0.25)
            if np.hypot(x - GOAL[0], y - GOAL[1]) > r + 0.35:
                circles.append((x, y, r))
    return segs, circles


def ray_cast(ox, oy, angles, segs, circles):
    """Distance from (ox, oy) to the first object along each angle (max LIDAR_RANGE)."""
    dx, dy = np.cos(angles), np.sin(angles)
    dist = np.full(len(angles), LIDAR_RANGE)
    for (x1, y1, x2, y2) in segs:
        ex, ey = x2 - x1, y2 - y1
        den = dx * ey - dy * ex
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((x1 - ox) * ey - (y1 - oy) * ex) / den     # distance along the ray
            u = ((x1 - ox) * dy - (y1 - oy) * dx) / den     # position on the segment
        hit = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
        dist = np.where(hit, np.minimum(dist, t), dist)
    for (cx, cy, r) in circles:
        fx, fy = ox - cx, oy - cy
        b = fx * dx + fy * dy
        c = fx ** 2 + fy ** 2 - r ** 2
        disc = b ** 2 - c
        t = -b - np.sqrt(np.maximum(disc, 0))
        hit = (disc >= 0) & (t > 0)
        dist = np.where(hit, np.minimum(dist, t), dist)
    return dist


def collision(x, y, segs, circles):
    """Clearance between the body and the nearest object (negative = collision)."""
    best = np.inf
    for (x1, y1, x2, y2) in segs:
        ex, ey = x2 - x1, y2 - y1
        u = np.clip(((x - x1) * ex + (y - y1) * ey) / (ex ** 2 + ey ** 2), 0, 1)
        best = min(best, np.hypot(x - x1 - u * ex, y - y1 - u * ey))
    for (cx, cy, r) in circles:
        best = min(best, np.hypot(x - cx, y - cy) - r)
    return best - ROBOT_RADIUS


# ---------------- Sensors ----------------
RAY_ANGLES = np.linspace(-np.pi, np.pi, N_RAYS, endpoint=False)   # relative to the heading


def lidar(x, y, theta, segs, circles):
    """One scan: list of ranges r_i for the angles RAY_ANGLES (robot frame)."""
    r = ray_cast(x, y, theta + RAY_ANGLES, segs, circles)
    r = r + rng.normal(0, LIDAR_NOISE, N_RAYS)
    return np.clip(r, 0.0, LIDAR_RANGE)


def sector_min(scan, a_from, a_to):
    """Smallest range between two angles in degrees (0 = front, + = left)."""
    a = np.degrees(RAY_ANGLES)
    return scan[(a >= a_from) & (a <= a_to)].min()


def sectors(scan):
    return {"front": sector_min(scan, -30, 30),
            "left": sector_min(scan, 30, 120),
            "right": sector_min(scan, -120, -30),
            "left_side": sector_min(scan, 75, 105),
            "right_side": sector_min(scan, -105, -75)}


def light_sensors(x, y, theta):
    """Lab 1 light sensors at +/- 30 degrees (vehicle 3a)."""
    s = []
    for side in (+1, -1):
        to_l = GOAL - np.array([x, y])
        d = np.linalg.norm(to_l)
        alpha = np.arctan2(to_l[1], to_l[0]) - (theta + side * np.radians(30))
        s.append(I0 / (1 + (d / D0) ** 2) * (1 + np.cos(alpha)) / 2)
    return s                                   # [s_L, s_R]


# ---------------- Behaviours: each one returns (v, omega) ----------------
def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def go_to_goal(pose, goal):
    x, y, theta = pose
    heading_to_goal = np.arctan2(goal[1] - y, goal[0] - x)
    e = heading_to_goal - theta
    if WRAP_ANGLE:
        e = wrap(e)
    omega = K_OMEGA * e
    v = V_MAX * max(0.0, np.cos(e))            # slow down when not facing the goal
    return v, omega


def avoid(sec):
    if sec["front"] < SAFE_DIST:               # blocked: turn on the spot
        return 0.0, TURN_SPEED if sec["left"] > sec["right"] else -TURN_SPEED
    return V_MAX, 0.0                          # free: go straight (wander)


def follow_wall(sec, side="right"):
    """Keep the wall on one side (right or left) at distance D_REF."""
    sign = 1 if side == "right" else -1        # right wall -> turn left at corners
    if sec["front"] < SAFE_DIST:
        return 0.0, sign * TURN_SPEED          # corner ahead: turn away from the wall
    e = min(sec[side + "_side"] - D_REF, 0.3)  # > 0 : too far from the wall
    return V_MAX, -sign * KP_WALL * e          # too far -> turn toward the wall


def braitenberg(x, y, theta, scan):
    s_l, s_r = light_sensors(x, y, theta)
    p_l = max(0.0, 1 - sector_min(scan, 0, 60) / PROX_RANGE)
    p_r = max(0.0, 1 - sector_min(scan, -60, 0) / PROX_RANGE)
    v_l = B_BRAIT - K_LIGHT * s_l - K_PROX * p_r      # light: uncrossed (-)
    v_r = B_BRAIT - K_LIGHT * s_r - K_PROX * p_l      # walls: crossed (-)
    return (v_r + v_l) / 2, (v_r - v_l) / WHEEL_BASE


class Controller:
    """State machine: GO_TO_GOAL <-> FOLLOW_WALL (go around the obstacle)."""
    def __init__(self):
        self.state = "GO_TO_GOAL"
        self.side = "right"
        self.dist_at_hit = np.inf

    def step(self, pose, scan, goal):
        sec = sectors(scan)
        x, y, theta = pose
        dist = np.hypot(goal[0] - x, goal[1] - y)
        a = np.degrees(wrap(np.arctan2(goal[1] - y, goal[0] - x) - theta))
        clear_to_goal = sector_min(scan, a - 30, a + 30) > min(dist, SAFE_DIST + 0.2)
        if self.state == "GO_TO_GOAL" and sec["front"] < SAFE_DIST:
            self.state = "FOLLOW_WALL"         # obstacle hit: go around it
            self.side = "right" if sec["left"] > sec["right"] else "left"
            self.dist_at_hit = dist
        elif (self.state == "FOLLOW_WALL" and clear_to_goal
              and dist < self.dist_at_hit - 0.1):
            self.state = "GO_TO_GOAL"          # way to the goal is free again
        if self.state == "GO_TO_GOAL":
            return go_to_goal(pose, goal)
        return follow_wall(sec, self.side)


# ---------------- From (v, omega) to the wheels ----------------
def wheel_speeds(v, omega):
    v_r = v + omega * WHEEL_BASE / 2           # inverse kinematics
    v_l = v - omega * WHEEL_BASE / 2
    biggest = max(abs(v_l), abs(v_r))
    if biggest > V_WHEEL_MAX:                  # saturation: scale both wheels
        v_l, v_r = v_l * V_WHEEL_MAX / biggest, v_r * V_WHEEL_MAX / biggest
    return v_l, v_r


# ---------------- Simulation ----------------
def simulate(mode, layout):
    segs, circles = make_world(layout)
    x, y, th = START                           # true pose
    ox, oy, oth = START                        # odometry pose (what the robot believes)
    meter_per_tick = 2 * np.pi * WHEEL_RADIUS / TICKS_PER_REV
    rest_l = rest_r = 0.0                      # part of a tick not yet counted
    ctrl = Controller()
    wp = 0
    true_path, odo_path, states, headings = [(x, y)], [(ox, oy)], [], [th]
    result, min_clear = "TIMEOUT", np.inf
    total_turn = 0.0                           # total rotation of the body (rad)
    wall_err = []                              # wall mode: |d - D_REF| at each step
    scan = lidar(x, y, th, segs, circles)
    for k in range(STEPS):
        pose = (ox, oy, oth)                   # the robot only knows its odometry
        scan = lidar(x, y, th, segs, circles)
        goal = np.array(WAYPOINTS[wp]) if mode in ("waypoints", "hybrid") else GOAL
        if mode == "goal" or mode == "waypoints":
            v, omega = go_to_goal(pose, goal)
        elif mode == "avoid":
            v, omega = avoid(sectors(scan))
        elif mode == "wall":
            sec = sectors(scan)
            v, omega = follow_wall(sec)
            wall_err.append(abs(sec["right_side"] - D_REF))
        elif mode == "brait":
            v, omega = braitenberg(x, y, th, scan)
        else:
            v, omega = ctrl.step(pose, scan, goal)
        states.append(ctrl.state if mode in ("fsm", "hybrid") else mode)
        v_l, v_r = wheel_speeds(v, omega)

        # true motion: the real right wheel may be a little bigger
        dl, dr = v_l * DT, v_r * DT * (1 + RADIUS_ERROR)
        x += (dl + dr) / 2 * np.cos(th)
        y += (dl + dr) / 2 * np.sin(th)
        th = wrap(th + (dr - dl) / WHEEL_BASE)
        total_turn += abs(dr - dl) / WHEEL_BASE

        # encoders count whole ticks of each wheel (as if both radii were r)
        rest_l += v_l * DT / meter_per_tick
        rest_r += v_r * DT / meter_per_tick
        n_l, n_r = int(rest_l), int(rest_r)
        rest_l, rest_r = rest_l - n_l, rest_r - n_r

        # odometry
        ds_l, ds_r = n_l * meter_per_tick, n_r * meter_per_tick
        ds, dth = (ds_r + ds_l) / 2, (ds_r - ds_l) / WHEEL_BASE
        ox += ds * np.cos(oth)
        oy += ds * np.sin(oth)
        oth = wrap(oth + dth)

        true_path.append((x, y))
        headings.append(th)
        odo_path.append((ox, oy))
        clear = collision(x, y, segs, circles)
        min_clear = min(min_clear, clear)
        if clear < 0:
            result = "COLLISION"
            break
        if np.hypot(ox - goal[0], oy - goal[1]) < GOAL_TOL:
            if mode in ("waypoints", "hybrid") and wp < len(WAYPOINTS) - 1:
                wp += 1
            elif mode != "wall" and mode != "avoid":
                result = "REACHED"
                break
        if mode == "brait" and abs(v_l) + abs(v_r) < 0.002:
            result = "STOPPED"
            break
    return dict(true=np.array(true_path), odo=np.array(odo_path), states=states,
                headings=np.array(headings),
                result=result, steps=k + 1, min_clear=min_clear, segs=segs,
                circles=circles, scan=scan, pose=(x, y, th),
                odo_error=np.hypot(x - ox, y - oy),
                goal_dist=np.hypot(x - GOAL[0], y - GOAL[1]),
                total_turn=total_turn,
                wall_err=np.mean(wall_err) if wall_err else np.nan)


# ---------------- Drawing ----------------
def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "fsm"
    layout = sys.argv[2] if len(sys.argv) > 2 else "pillars"
    out = simulate(mode, layout)
    print(f"mode={mode} layout={layout} result={out['result']} steps={out['steps']} "
          f"time={out['steps'] * DT:.1f}s min_clearance={out['min_clear']:.3f}m "
          f"odometry_error={out['odo_error']:.3f}m distance_to_lamp={out['goal_dist']:.2f}m "
          f"total_turn={np.degrees(out['total_turn']):.0f}deg")
    if mode == "wall":
        print(f"mean wall error |d - D_REF| = {out['wall_err']:.3f} m")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.6, 1]})
    for (x1, y1, x2, y2) in out["segs"]:
        ax.plot([x1, x2], [y1, y2], "k-", lw=3)
    for (cx, cy, r) in out["circles"]:
        ax.add_patch(plt.Circle((cx, cy), r, color="0.4"))
    p = out["true"]
    if mode == "fsm":
        avoid_mask = np.array([s == "FOLLOW_WALL" for s in out["states"]])
        ax.plot(p[:, 0], p[:, 1], color="#0F6E68", lw=1.8, label="true path")
        q = p[1:][avoid_mask]
        ax.plot(q[:, 0], q[:, 1], ".", color="#C2412D", ms=3, label="FOLLOW_WALL state")
    else:
        ax.plot(p[:, 0], p[:, 1], color="#0F6E68", lw=1.8, label="true path")
    ax.plot(out["odo"][:, 0], out["odo"][:, 1], "--", color="#9A6300", lw=1, label="odometry")
    ax.plot(*p[0], "go", label="start")
    ax.plot(*p[-1], "ks", label="end")
    if mode == "waypoints":
        w = np.array(WAYPOINTS)
        ax.plot(w[:, 0], w[:, 1], "x", color="#C2412D", ms=10, mew=2, label="waypoints")
    elif mode not in ("avoid", "wall"):
        ax.plot(*GOAL, "*", color="#F2B33D", ms=22, mec="#9A6300", label="lamp (goal)")
    ax.set_xlim(-0.1, ARENA[0] + 0.1); ax.set_ylim(-0.1, ARENA[1] + 0.1)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.set_title(f"mode {mode}, layout {layout}: {out['result']}")
    ax.legend(loc="lower right", fontsize=7, markerscale=0.6)

    # last LiDAR scan, in the robot frame (front = up)
    a = RAY_ANGLES + np.pi / 2
    ax2.plot(out["scan"] * np.cos(a), out["scan"] * np.sin(a), ".", color="#C2412D")
    ax2.plot(0, 0, "^", color="#0F6E68", ms=12)
    ax2.set_xlim(-LIDAR_RANGE, LIDAR_RANGE); ax2.set_ylim(-LIDAR_RANGE, LIDAR_RANGE)
    ax2.set_aspect("equal"); ax2.grid(alpha=0.3)
    ax2.set_title("last LiDAR scan (robot frame, front = up)")
    plt.tight_layout()
    plt.savefig(f"nav_{mode}_{layout}.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()
