"""Skyrmion sign: rigid skyrmions drifting at constant velocity.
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

# Playback
OUTPUT = "sign_small.gif"
FPS = 25
TARGET_SPEED = 5.0                       # columns per second on screen
SLOWDOWN = abs(V_D) / TARGET_SPEED       # real time -> screen time factor
DT_FRAME = 1 / (FPS * SLOWDOWN)          # real time per frame (s)

# Layout and appearance
N_LANES = 11
WINDOW = 40       # visible columns
RADIUS = 0.40     # skyrmion radius (m_z = 0), in bit spacings
WALL = 0.10       # domain wall width, in bit spacings
PIX = 20          # colour pixels per bit spacing
ARROWS = 5        # arrows per bit spacing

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
    """Return initial skyrmion positions and the periodic track length."""
    pts, col = [], 0
    for ch in text.upper():
        if ch not in FONT:
            raise ValueError(f"Character {ch!r} is not in the font")
        for row, bits in enumerate(FONT[ch]):
            lane = 8 - row  # letters use lanes 2..8
            for c in range(5):
                if bits & (1 << (4 - c)):
                    pts.append((col + c, lane))
        col += 6
    if not pts:
        raise ValueError("The message has no visible characters")
    length = max(col + 6, WINDOW)
    pos = np.array(pts, dtype=float)
    pos[:, 0] = (pos[:, 0] + WINDOW) % length  # enter from the right
    return pos, length


def positions(pos0, length, t):
    """Rigid drift along x: x(t) = x0 + v_d t, periodic. t in real seconds."""
    pos = pos0.copy()
    pos[:, 0] = (pos[:, 0] + V_D * t) % length
    return pos


def grid(per_unit):
    x = (np.arange(WINDOW * per_unit) + 0.5) / per_unit - 0.5
    y = (np.arange(N_LANES * per_unit) + 0.5) / per_unit - 0.5
    return np.meshgrid(x, y)


def spins(X, Y, pos, length):
    """Magnetisation (mx, my, mz) set by the nearest skyrmion at each point."""
    # copies shifted by one track length take care of the periodic boundary
    all_pos = np.vstack([pos + (k * length, 0) for k in (-1, 0, 1)])
    pts = np.column_stack((X.ravel(), Y.ravel()))
    r, i = cKDTree(all_pos).query(pts)
    d = pts - all_pos[i]
    theta = 2 * np.arctan2(np.sinh(RADIUS / WALL),
                           np.sinh(np.maximum(r, 1e-9) / WALL))
    phi = np.arctan2(d[:, 1], d[:, 0])  # Neel profile
    m = (np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
         np.cos(theta))
    return [c.reshape(X.shape) for c in m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", default="SKYRMIONS!")
    args = ap.parse_args()

    pos0, length = build_sign(args.text)
    X, Y = grid(PIX)
    Xa, Ya = grid(ARROWS)

    fig, ax = plt.subplots(figsize=(12, 3.8))
    extent = (-0.5, WINDOW - 0.5, -0.5, N_LANES - 0.5)
    img = ax.imshow(spins(X, Y, pos0, length)[2], origin="lower", extent=extent,
                    cmap="magma_r", vmin=-1, vmax=1, interpolation="bilinear")
    mx, my, _ = spins(Xa, Ya, pos0, length)
    arrows = ax.quiver(Xa, Ya, mx, my, pivot="middle", scale_units="xy",
                       scale=1 / (0.9 / ARROWS), width=0.0009)
    ax.set(xlabel="x (bit spacings)", ylabel="lane")
    ax.set_yticks(range(N_LANES))
    ax.set_title(f"j = {J:.0e} A/m², v = {abs(V_D_SI):.1f} m/s, "
                 f"slowed by {SLOWDOWN:.1e}x")
    fig.colorbar(img, ax=ax, label="$m_z$", pad=0.01)
    fig.tight_layout()

    def update(frame):
        pos = positions(pos0, length, frame * DT_FRAME)
        img.set_data(spins(X, Y, pos, length)[2])
        mx, my, _ = spins(Xa, Ya, pos, length)
        arrows.set_UVC(mx, my)
        return img, arrows

    frames = int(round(length / abs(V_D) / DT_FRAME))  # one full loop
    anim = FuncAnimation(fig, update, frames=frames, interval=1000 / FPS,
                         repeat=False, cache_frame_data=False)
    anim.save(OUTPUT, writer=PillowWriter(fps=FPS), dpi=100)
    print("saved", OUTPUT)
    plt.close(fig)


if __name__ == "__main__":
    main()
