"""
Lab 4B without hardware: the Arduino program behaviours.ino, simulated in Python.

Same layers, same constants, same logic as behaviours.ino:
    ESCAPE > AVOID > SEEK_LIGHT > WANDER      (the first active layer drives the motors)
The robot is our Braitenberg car in the room of braitenberg_nav.py (same folder):
    - one ultrasonic sensor looking forward (with noise, sometimes a bad echo or no echo)
    - two light sensors (LDR) read with analogRead (0..1023), the lamp is the light
    - two motors driven with PWM (-255..255)
The program runs every 50 ms, like loop() with millis().

Run:
    python arduino_sim.py bench 20 none     # test bench: distance in cm, light: none / left / right
    python arduino_sim.py run pillars        # the car in a room: empty, pillars, wall, gap, ushape
    python arduino_sim.py plot pillars       # raw and filtered distance (like the Serial Plotter)
    python arduino_sim.py hold 25            # hold a box still at 25 cm: count the AVOID lines
Change a parameter without editing the file (like changing a constant and uploading again):
    python arduino_sim.py hold 25 HYST_CM=0
    python arduino_sim.py plot pillars FILTER_W=1.0
    python arduino_sim.py run pillars DELAY_IN_SEEK_MS=500
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
import braitenberg_nav as nav

# ---------------- parameters (same names as in behaviours.ino) ----------------
PERIOD_MS = 50            # control loop period (20 Hz)
ESCAPE_CM = 10            # closer than this: back up
SAFE_CM = 25              # closer than this: turn away
HYST_CM = 8               # avoid stays on until distance > SAFE_CM + HYST_CM
LIGHT_MIN = 40            # below this difference the light is "not seen"
BASE = 150                # base PWM (0..255)
K_LIGHT = 0.4             # light steering gain
FILTER_W = 0.4            # weight of the new reading in the filter (1.0 = no filter)
DELAY_IN_SEEK_MS = 0      # Part 1: put 500 to imitate delay(500) inside seekLightB
# simulated hardware
BAD_ECHO = 0.03           # probability of one absurd reading (3 cm)
LOST_ECHO = 0.02          # probability of no echo (reads 400 cm)
NOISE_CM = 1.0            # normal noise of the ultrasonic sensor (cm)
PWM_TO_MS = 0.30 / 255    # PWM 255 = 0.30 m/s wheel speed
TIME_LIMIT = 90.0         # seconds


# ---------------- sensors ----------------
def read_distance_cm(x, y, th, segs, circles):
    """Distance sensor in front (cone of +/-40 deg), with noise and sometimes wrong values."""
    ang = th + np.radians(np.arange(-40, 41, 5))
    d = nav.ray_cast(x, y, ang, segs, circles).min() * 100 - nav.ROBOT_RADIUS * 100
    u = nav.rng.random()
    if u < BAD_ECHO:
        return 3.0
    if u < BAD_ECHO + LOST_ECHO:
        return 400.0
    return float(np.clip(d + nav.rng.normal(0, NOISE_CM), 2, 400))


LAMP_RANGE = 2.0          # the lamp (a strong flashlight) is still well seen at this distance (m)


def read_ldrs(x, y, th):
    """Two LDRs looking 30 deg to each side, analogRead value 0..1023 (more light = bigger)."""
    vals = []
    for side in (+1, -1):
        dx, dy = nav.GOAL[0] - x, nav.GOAL[1] - y
        d = np.hypot(dx, dy)
        alpha = np.arctan2(dy, dx) - (th + side * np.radians(30))
        vals.append(int(np.clip(1023 / (1 + (d / LAMP_RANGE) ** 2) * (1 + np.cos(alpha)) / 2 + nav.rng.normal(0, 5), 0, 1023)))
    return vals[0], vals[1]


# ---------------- the program (a copy of behaviours.ino) ----------------
class Arduino:
    def __init__(self):
        self.filtered = 400.0
        self.avoid_on = False

    def read_distance_filtered(self, raw):
        self.filtered = (1 - FILTER_W) * self.filtered + FILTER_W * raw
        return self.filtered

    def escapeB(self, d):
        return (True, -BASE, -BASE // 2, "ESCAPE") if d < ESCAPE_CM else (False, 0, 0, "ESCAPE")

    def avoidB(self, d):
        if not self.avoid_on and d < SAFE_CM:
            self.avoid_on = True
        elif self.avoid_on and d > SAFE_CM + HYST_CM:
            self.avoid_on = False
        return (True, BASE, -BASE, "AVOID") if self.avoid_on else (False, 0, 0, "AVOID")

    def seekLightB(self, sl, sr):
        diff = sl - sr
        if abs(diff) < LIGHT_MIN and max(sl, sr) < 300:
            return (False, 0, 0, "SEEK")
        turn = int(K_LIGHT * diff)
        return (True, int(np.clip(BASE - turn, -255, 255)), int(np.clip(BASE + turn, -255, 255)), "SEEK")

    def wanderB(self):
        return (True, BASE, BASE, "WANDER")

    def loop(self, d, sl, sr, use_seek=True):
        layers = [self.escapeB(d), self.avoidB(d), self.seekLightB(sl, sr) if use_seek else self.wanderB(), self.wanderB()]
        for active, left, right, name in layers:       # the first active layer wins
            if active:
                return left, right, name


# ---------------- test bench (Part 2): wheels in the air ----------------
def bench(dist_cm, light):
    ard = Arduino()
    sl, sr = {"none": (100, 100), "left": (700, 200), "right": (200, 700)}[light]
    for _ in range(10):                                  # let the filter settle on this distance
        d = ard.read_distance_filtered(dist_cm)
    left, right, name = ard.loop(d, sl, sr)
    side = lambda p: "forward" if p > 0 else ("backward" if p < 0 else "stopped")
    print(f"distance={dist_cm} cm, light={light} (LDR left={sl}, right={sr})")
    print(f"  -> {name} drives: left wheel PWM {left:+d} ({side(left)}), right wheel PWM {right:+d} ({side(right)})")


# ---------------- hold a box still (Part 4): wheels in the air ----------------
def hold(dist_cm, seconds=10, seed=1):
    nav.rng = np.random.default_rng(seed)
    ard = Arduino()
    last, lines = "", 0
    for k in range(int(seconds * 1000 / PERIOD_MS)):
        raw = float(np.clip(dist_cm + nav.rng.normal(0, NOISE_CM), 2, 400))   # a hand is never perfectly still
        d = ard.read_distance_filtered(raw)
        name = ard.loop(d, 100, 100)[2]
        if name != last:
            if name == "AVOID":
                lines += 1
            last = name
    print(f"box held at {dist_cm} cm for {seconds} s, HYST_CM={HYST_CM}: AVOID printed {lines} times")


# ---------------- the car in a room (Parts 1, 3, 5) ----------------
def make_room(layout):
    if layout == "gap":                                  # two boxes 30 cm apart, the lamp behind them
        W, H = nav.ARENA
        segs = [(0, 0, W, 0), (W, 0, W, H), (W, H, 0, H), (0, H, 0, 0)]
        return segs, [(2.35, 1.55, 0.2), (2.75, 2.15, 0.2)]
    return nav.make_world(layout)


def run(layout, use_seek=True, seed=1):
    nav.rng = np.random.default_rng(seed)
    segs, circles = make_room(layout)
    x, y, th = nav.START
    ard = Arduino()
    path, names, raws, filts, log = [(x, y)], [], [], [], []
    result, last, blind_until, cmd, min_clear = "TIMEOUT", "", -1.0, (0, 0, ""), np.inf
    steps = int(TIME_LIMIT * 1000 / PERIOD_MS)
    for k in range(steps):
        t_ms = k * PERIOD_MS
        if t_ms >= blind_until:                          # the robot can look and decide
            raw = read_distance_cm(x, y, th, segs, circles)
            d = ard.read_distance_filtered(raw)
            sl, sr = read_ldrs(x, y, th)
            cmd = ard.loop(d, sl, sr, use_seek)
            if cmd[2] == "SEEK" and DELAY_IN_SEEK_MS > 0:
                blind_until = t_ms + PERIOD_MS + DELAY_IN_SEEK_MS    # delay(): blind, keeps driving
            raws.append(raw); filts.append(d)
            if cmd[2] != last:
                log.append(f"{t_ms} ms -> {cmd[2]}"); last = cmd[2]
        names.append(cmd[2])
        v_l, v_r = cmd[0] * PWM_TO_MS, cmd[1] * PWM_TO_MS
        dt = PERIOD_MS / 1000
        x += (v_l + v_r) / 2 * np.cos(th) * dt; y += (v_l + v_r) / 2 * np.sin(th) * dt
        th = nav.wrap(th + (v_r - v_l) / nav.WHEEL_BASE * dt)
        path.append((x, y))
        c = nav.collision(x, y, segs, circles)
        min_clear = min(min_clear, c)
        if c < 0:
            result = "COLLISION"; break
        if np.hypot(x - nav.GOAL[0], y - nav.GOAL[1]) < 0.15:
            result = "REACHED"; break
    t = (k + 1) * PERIOD_MS / 1000
    counts = {n: sum(1 for a, b in zip([""] + names, names) if a != b and b == n) for n in ("ESCAPE", "AVOID", "SEEK", "WANDER")}
    return dict(path=np.array(path), names=names, log=log, result=result, time=t, counts=counts, segs=segs, circles=circles, min_clear=min_clear,
                raws=np.array(raws), filts=np.array(filts))


COLORS = {"ESCAPE": "#111111", "AVOID": "#C2412D", "SEEK": "#E0A100", "WANDER": "#0F6E68"}


def main():
    # any argument NAME=value changes a parameter, e.g.  HYST_CM=0  FILTER_W=1.0  DELAY_IN_SEEK_MS=500
    args, tag = [], ""
    for a in sys.argv[1:]:
        if "=" in a:
            name, val = a.split("=", 1)
            if name not in globals():
                sys.exit(f"unknown parameter {name}")
            globals()[name] = type(globals()[name])(float(val)) if not isinstance(globals()[name], bool) else val.lower() in ("1", "true")
            print(f"[{name} = {globals()[name]}]")
            tag += f"_{name}{val}"
        else:
            args.append(a)
    sys.argv = [sys.argv[0]] + args
    mode = sys.argv[1] if len(sys.argv) > 1 else "run"
    if mode == "bench":
        bench(float(sys.argv[2]) if len(sys.argv) > 2 else 100, sys.argv[3] if len(sys.argv) > 3 else "none"); return
    if mode == "hold":
        hold(float(sys.argv[2]) if len(sys.argv) > 2 else SAFE_CM); return
    layout = sys.argv[2] if len(sys.argv) > 2 else "pillars"
    use_seek = not (len(sys.argv) > 3 and sys.argv[3] == "noseek")
    if not use_seek:
        tag = "_noseek" + tag                            # each run keeps its own picture for the report
    o = run(layout, use_seek)
    print(f"room={layout} result={o['result']} time={o['time']:.1f}s closest={o['min_clear']*100:.0f}cm  layer changes: "
          + ", ".join(f"{n}={c}" for n, c in o["counts"].items()))
    print("Serial log (first 15 lines):")
    for line in o["log"][:15]:
        print("   ", line)
    if mode == "plot":
        fig, ax = plt.subplots(figsize=(10, 4))
        n = min(len(o["raws"]), 200)
        tt = np.arange(n) * PERIOD_MS
        ax.plot(tt, np.minimum(o["raws"][:n], 100), color="#888888", lw=1, label="raw")
        ax.plot(tt, np.minimum(o["filts"][:n], 100), color="#0F6E68", lw=2.5, label="filtered")
        ax.axhline(SAFE_CM, color="#C2412D", ls="--", lw=1); ax.axhline(ESCAPE_CM, color="#111111", ls=":", lw=1)
        ax.set_xlabel("time (ms)"); ax.set_ylabel("distance (cm)"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title(f"Serial Plotter: raw and filtered distance (FILTER_W = {FILTER_W})")
        plt.tight_layout(); plt.savefig(f"plotter_{layout}{tag}.png", dpi=120); print(f"saved plotter_{layout}{tag}.png"); plt.show(); return
    fig, ax = plt.subplots(figsize=(7, 5.3))
    for (x1, y1, x2, y2) in o["segs"]:
        ax.plot([x1, x2], [y1, y2], "k-", lw=3)
    for (cx, cy, r) in o["circles"]:
        ax.add_patch(plt.Circle((cx, cy), r, color="0.5"))
    p = o["path"]
    for name, c in COLORS.items():
        m = np.array([nm == name for nm in o["names"]])
        if m.any():
            ax.plot(p[1:][m, 0], p[1:][m, 1], ".", ms=3, color=c, label=name)
    ax.plot(*nav.GOAL, "*", ms=20, color="#F2B33D", mec="#9A6300")
    ax.set_xlim(-0.05, 4.05); ax.set_ylim(-0.05, 3.05); ax.set_aspect("equal"); ax.legend(loc="lower right", fontsize=8, markerscale=3)
    ax.set_title(f"{layout}: {o['result']} in {o['time']:.1f} s")
    plt.tight_layout(); plt.savefig(f"arduino_{layout}{tag}.png", dpi=120); print(f"saved arduino_{layout}{tag}.png"); plt.show()


if __name__ == "__main__":
    main()
