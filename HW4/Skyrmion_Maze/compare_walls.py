"""Edge and annihilation comparison: game vs mumax3.  Needs compare.py in the same folder.

Usage: python compare_walls.py wall_game.csv folder_with_the_mumax_outputs
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from compare import measure_magnetisation, natural_key

KEYS = ("x_nm", "y_nm", "diameter_nm", "negative_cells", "topological_charge")


def load_case(folder):
    rows = []
    for path in sorted(folder.glob("s*.ovf"), key=natural_key):
        r = measure_magnetisation(np.loadtxt(path, comments="#")[:, :3].reshape(220, 220, 3))
        alive = r["negative_cells"] > 0
        rows.append((r["x"], r["y"], r["diameter"] if alive else 0.0, r["negative_cells"],
                     r["topological_charge"] if alive else 0.0))
    data = dict(zip(KEYS, np.array(rows).T))
    data["t_ns"] = 0.05 * np.arange(len(rows))
    return data


def death_time(d):
    dead = np.flatnonzero(d["negative_cells"] < 4)  # same threshold as the game
    return d["t_ns"][dead[0]] if dead.size else None


game = np.genfromtxt(sys.argv[1], delimiter=",", names=True, dtype=None, encoding="utf-8")
cases = list(dict.fromkeys(game["case"]))
fig, ax = plt.subplots(len(cases), 3, figsize=(14, 3.2 * len(cases)), squeeze=False)
print(f"{'case':12s} {'destroyed at (ns): mumax3 / game':34s} trajectory RMS (nm)")
for row, name in zip(ax, cases):
    g = game[game["case"] == name]
    folder = Path(f"{name}.out")
    if not list(folder.glob("s*.ovf")):
        print(f"{name:12s} no mumax3 output in {folder}")
        continue
    r = load_case(folder)
    n = min(len(g), len(r["t_ns"]))
    both = (r["negative_cells"][:n] >= 4) & (g["negative_cells"][:n] >= 4)
    err = np.hypot(r["x_nm"][:n] - g["x_nm"][:n], r["y_nm"][:n] - g["y_nm"][:n])[both]
    rms = np.sqrt(np.mean(err**2)) if err.size else np.nan
    print(f"{name:12s} {str(death_time(r)) + ' / ' + str(death_time(g)):34s} {rms:.2f}")
    for d, label, style in ((r, "mumax3", "-"), (g, "game", "--")):
        row[0].plot(d["x_nm"], d["y_nm"], style, label=label)
        row[1].plot(d["t_ns"], d["diameter_nm"], style, label=label)
        row[2].plot(d["t_ns"], d["topological_charge"], style, label=label)
    row[0].axvline(80, color="k", lw=1)  # wall face: cell 130 of 220
    row[0].set(title=f"{name}: trajectory", xlabel="x (nm)", ylabel="y (nm)")
    row[1].set(title="Diameter", xlabel="t (ns)", ylabel="nm")
    row[2].set(title="Topological charge", xlabel="t (ns)", ylabel="Q")
    row[0].legend()
fig.tight_layout()
fig.savefig("wall_comparison.png", dpi=200)
plt.show()