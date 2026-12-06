"""Skyrmion sign: rigid skyrmions drifting at constant velocity,
created stochastically by a fixed write head.
v_d = (beta/alpha) * v_s,   v_s = -(p a^3 / 2 e S) j
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.spatial import cKDTree

# Physical parameters (SI)
P = 0.5            # spin polarisation
A = 0.5e-9         # lattice constant (m)
E = 1.602e-19      # electron charge (C)
S = 1.0            # spin per site (hbar units)
J = 5e10           # current density (A m^-2), realistic racetrack value
BETA_OVER_ALPHA = 1.0
D = 50e-9          # bit spacing (m)

V_S = -(P * A**3 / (2 * E * S)) * J      # m/s
V_D_SI = BETA_OVER_ALPHA * V_S           # m/s
V_D = V_D_SI / D                         # bit spacings per real second

# Nucleation statistics per write attempt: 0, 1 or 2 skyrmions
COUNTS = [0, 1, 2]
PROBS = [0.2, 0.6, 0.2]
PAIR_GAP = 0.5    # distance of the second skyrmion behind the first

# Playback
OUTPUT = "sign_big.gif"
FPS = 25
TARGET_SPEED = 10.0                      # columns per second on screen
SLOWDOWN = abs(V_D) / TARGET_SPEED       # real time -> screen time factor
DT_FRAME = 1 / (FPS * SLOWDOWN)          # real time per frame (s)

# Layout and appearance
SCALE = 2                  # each font pixel becomes SCALE x SCALE write attempts
N_LANES = 7 * SCALE + 4
WINDOW = 70                # visible columns
HEAD = WINDOW - 3.0        # x position of the write head
RADIUS = 0.19              # skyrmion radius (m_z = 0), in bit spacings
WALL = 0.07                # domain wall width, in bit spacings
PIX = 16                   # colour pixels per bit spacing
ARROWS = 4                 # arrows per bit spacing

# 5x7 font, each row is 5 bits
FONT = {
    "A": [14, 17, 17, 31, 17, 17, 17], "B": [30, 17, 17, 30, 17, 17, 30],
    "C": [14, 17, 16, 16, 16, 17, 14], "D": [30, 17, 17, 17, 17, 17, 30],
    "E": [31, 16, 16, 30, 16, 16, 31], "F": [31, 16, 16, 30, 16, 16, 16],
    "G": [14, 17, 16, 23, 17, 17, 15], "H": [17, 17, 17, 31, 17, 17, 17],
    "I": [14, 4, 4, 4, 4, 4, 14],      "J": [7, 2, 2, 2, 2, 18, 12],
    "K": [17, 18, 20, 24, 20, 18, 17], "L": [16, 16, 16, 16, 16, 16, 31],
    "M": [17, 27, 21, 21, 17, 17, 17], "N": [17, 25, 21, 19, 17, 17, 17],
    "O": [14, 17, 17, 17, 17, 17, 14], "P": [30, 17, 17, 30, 16, 16, 16],
    "Q": [14, 17, 17, 17, 21, 18, 13], "R": [30, 17, 17, 30, 20, 18, 17],
    "S": [15, 16, 16, 14, 1, 1, 30],   "T": [31, 4, 4, 4, 4, 4, 4],
    "U": [17, 17, 17, 17, 17, 17, 14], "V": [17, 17, 17, 17, 17, 10, 4],
    "W": [17, 17, 17, 21, 21, 21, 10], "X": [17, 17, 10, 4, 10, 17, 17],
    "Y": [17, 17, 10, 4, 4, 4, 4],     "Z": [31, 1, 2, 4, 8, 16, 31],
    " ": [0, 0, 0, 0, 0, 0, 0],        "!": [4, 4, 4, 4, 4, 0, 4],
}


def build_sign(text):
    """Return the write targets (one per attempt) and the message length."""
    pts, col = [], 0
    for ch in text.upper():
        if ch not in FONT:
            raise ValueError(f"Character {ch!r} is not in the font")
        for row, bits in enumerate(FONT[ch]):
            for c in range(5):
                if bits & (1 << (4 - c)):
                    for i in range(SCALE):
                        for k in range(SCALE):
                            x = col + c * SCALE + i
                            lane = 2 + (6 - row) * SCALE + k
                            pts.append((x, lane))
        col += 6 * SCALE
    if not pts:
        raise ValueError("The message has no visible characters")
    return np.array(pts, dtype=float), col


def nucleate(targets, rng):
    """Each attempt creates 0, 1 or 2 skyrmions (the second one trails)."""
    n = rng.choice(COUNTS, size=len(targets), p=PROBS)
    first = targets[n >= 1]
    second = targets[n == 2] + (PAIR_GAP, 0)
    pos = np.vstack((first, second))
    pos[:, 0] += HEAD + 1          # everything starts ahead of the write head
    stats = np.bincount(n, minlength=3)
    return pos, stats


def positions(pos0, t):
    """Rigid drift x(t) = x0 + v_d t. A skyrmion exists once it passes the head."""
    pos = pos0.copy()
    pos[:, 0] += V_D * t           # V_D < 0: motion to the left
    return pos[(pos[:, 0] <= HEAD) & (pos[:, 0] > -2)]


def grid(per_unit):
    x = (np.arange(WINDOW * per_unit) + 0.5) / per_unit - 0.5
    y = (np.arange(N_LANES * per_unit) + 0.5) / per_unit - 0.5
    return np.meshgrid(x, y)


def spins(X, Y, pos):
    """Magnetisation (mx, my, mz) set by the nearest skyrmion at each point."""
    # a far-away dummy keeps the tree valid when the track is empty
    all_pos = np.vstack((pos, (-1e3, -1e3)))
    pts = np.column_stack((X.ravel(), Y.ravel()))
    r, i = cKDTree(all_pos).query(pts)
    d = pts - all_pos[i]
    u = np.clip(r / WALL, 1e-9, 50)    # clip avoids sinh overflow
    theta = 2 * np.arctan2(np.sinh(RADIUS / WALL), np.sinh(u))
    phi = np.arctan2(d[:, 1], d[:, 0])  # Neel profile
    m = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
         np.cos(theta))
    return [c.reshape(X.shape) for c in m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="SKYRMIONS!")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    targets, length = build_sign(args.text)
    pos0, stats = nucleate(targets, np.random.default_rng(args.seed))
    print(f"{len(targets)} attempts: {stats[0]} empty, {stats[1]} single, "
          f"{stats[2]} double -> {len(pos0)} skyrmions")

    X, Y = grid(PIX)
    Xa, Ya = grid(ARROWS)

    fig, ax = plt.subplots(figsize=(15, 4.8))
    extent = (-0.5, WINDOW - 0.5, -0.5, N_LANES - 0.5)
    empty = positions(pos0, 0)
    img = ax.imshow(spins(X, Y, empty)[2], origin="lower", extent=extent,
                    cmap="magma_r", vmin=-1, vmax=1, interpolation="bilinear")
    mx, my, _ = spins(Xa, Ya, empty)
    arrows = ax.quiver(Xa, Ya, mx, my, pivot="middle", scale_units="xy",
                       scale=1 / (0.9 / ARROWS), width=0.0006)
    ax.axvline(HEAD + 0.5, color="tab:blue", ls="--", lw=1.5,
               label="write head")
    ax.legend(loc="upper left", fontsize=8)
    ax.set(xlabel="x (bit spacings)", ylabel="lane")
    ax.set_yticks(range(0, N_LANES, 2))
    ax.set_title(f"j = {J:.0e} A/m², v = {abs(V_D_SI):.1f} m/s, "
                 f"slowed by {SLOWDOWN:.1e}x")
    fig.colorbar(img, ax=ax, label="$m_z$", pad=0.01)
    fig.tight_layout()

    def update(frame):
        pos = positions(pos0, frame * DT_FRAME)
        img.set_data(spins(X, Y, pos)[2])
        mx, my, _ = spins(Xa, Ya, pos)
        arrows.set_UVC(mx, my)
        return img, arrows

    # run until the whole message has been written and has left the window
    frames = int(np.ceil((length + HEAD + 2) / abs(V_D) / DT_FRAME))
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / FPS,
                         repeat=False, cache_frame_data=False)
    anim.save(OUTPUT, writer=PillowWriter(fps=FPS), dpi=100)
    print("saved", OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()