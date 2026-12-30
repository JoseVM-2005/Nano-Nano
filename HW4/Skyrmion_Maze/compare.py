#!/usr/bin/env python3
"""Compare the browser skyrmion simulation with MuMax3 OVF snapshots.

Usage:
    python compare.py path/to/mumax_output game_run.csv

The MuMax3 output in the supplied HTML uses AutoSave(m, 100e-12), so the
first snapshot is assumed to be at 0.1 ns. Override this if your files include
an explicit t=0 snapshot:
    python compare.py mumax_output game_run.csv --first-time-ns 0

The game CSV can contain only t_ns,x_nm,y_nm (legacy), or the extra shape
columns exported by the updated recorder described alongside this script.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NX, NY, CELL_NM = 220, 220, 4.0


def natural_key(path: Path):
    """Sort m2.ovf before m10.ovf."""
    return [int(part) if part.isdigit() else part.lower()
            for part in re.split(r"(\d+)", path.name)]


def measure_magnetisation(m: np.ndarray) -> dict[str, float]:
    """Measure centre/shape from mz and Q from the full magnetisation field."""
    mz = m[:, :, 2]
    valid = np.isfinite(mz) & (mz < 0)
    n = int(valid.sum())
    if n == 0:
        return dict(x=np.nan, y=np.nan, diameter=np.nan, major=np.nan,
                    minor=np.nan, ellipticity=np.nan, axis_angle=np.nan,
                    negative_cells=0, mz_min=float(np.nanmin(mz)),
                    topological_charge=np.nan)

    w = np.where(valid, 1.0 - mz, 0.0)
    total = w.sum()
    xx, yy = np.meshgrid(np.arange(NX) + 0.5, np.arange(NY) + 0.5)
    cx = float((w * xx).sum() / total)
    cy = float((w * yy).sum() / total)

    cxx = float((w * (xx - cx) ** 2).sum() / total)
    cyy = float((w * (yy - cy) ** 2).sum() / total)
    cxy = float((w * (xx - cx) * (yy - cy)).sum() / total)
    root = np.hypot(cxx - cyy, 2 * cxy)
    lam_max = max(0.0, 0.5 * (cxx + cyy + root))
    lam_min = max(0.0, 0.5 * (cxx + cyy - root))

    major = CELL_NM * np.sqrt(lam_max)
    minor = CELL_NM * np.sqrt(lam_min)
    # Central-difference topological charge, evaluated only where the centre
    # and its four neighbours belong to the magnetic film.
    valid_m = np.linalg.norm(m, axis=2) > 0.5
    centre = m[1:-1, 1:-1]
    dxm = (m[1:-1, 2:] - m[1:-1, :-2]) / (2 * CELL_NM)
    dym = (m[2:, 1:-1] - m[:-2, 1:-1]) / (2 * CELL_NM)
    stencil = (valid_m[1:-1, 1:-1] & valid_m[1:-1, 2:] &
               valid_m[1:-1, :-2] & valid_m[2:, 1:-1] &
               valid_m[:-2, 1:-1])
    q_density = np.einsum("...i,...i->...", centre,
                          np.cross(dxm, dym))
    topological_charge = float(
        np.sum(q_density[stencil]) * CELL_NM**2 / (4 * np.pi)
    )

    return {
        "x": CELL_NM * (cx - NX / 2),
        "y": CELL_NM * (cy - NY / 2),
        "diameter": 2 * CELL_NM * np.sqrt(n / np.pi),
        "major": major,
        "minor": minor,
        "ellipticity": major / minor if minor > 1e-12 else np.nan,
        "axis_angle": np.degrees(0.5 * np.arctan2(2 * cxy, cxx - cyy)),
        "negative_cells": n,
        "mz_min": float(np.nanmin(mz)),
        "topological_charge": topological_charge,
    }


def load_mumax(folder: Path, sample_ns: float, first_time_ns: float):
    files = sorted(folder.glob("m*.ovf"), key=natural_key)
    if not files:
        sys.exit(f"No m*.ovf files found in {folder}")

    rows = []
    for path in files:
        raw = np.loadtxt(path, comments="#")
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if raw.shape[1] < 3 or raw.shape[0] != NX * NY:
            raise ValueError(
                f"{path}: expected {NX * NY} rows with at least 3 columns; "
                f"got {raw.shape}. Check NX/NY and OVF text format."
            )
        m = raw[:, :3].reshape(NY, NX, 3)
        rows.append(measure_magnetisation(m))

    data = {key: np.array([row[key] for row in rows], dtype=float)
            for key in rows[0]}
    data["t"] = first_time_ns + sample_ns * np.arange(len(files))
    return data, files


def load_game(path: Path):
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float,
                         encoding="utf-8")
    if data.size == 0:
        raise ValueError(f"No data rows in {path}")
    if data.ndim == 0:
        data = np.array([data])
    names = data.dtype.names or ()
    required = ("t_ns", "x_nm", "y_nm")
    missing = [name for name in required if name not in names]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")

    out = {"t": data["t_ns"], "x": data["x_nm"], "y": data["y_nm"]}
    aliases = {
        "diameter": "diameter_nm",
        "major": "major_sigma_nm",
        "minor": "minor_sigma_nm",
        "ellipticity": "ellipticity",
        "axis_angle": "axis_angle_deg",
        "negative_cells": "negative_cells",
        "topological_charge": "topological_charge",
    }
    for key, column in aliases.items():
        if column in names:
            out[key] = data[column]
    order = np.argsort(out["t"])
    return {key: value[order] for key, value in out.items()}


def derivative(values, time):
    return np.gradient(values, time) if len(time) > 1 else np.full_like(values, np.nan)


def fit_motion(data, skip_ns):
    keep = data["t"] >= skip_ns
    if keep.sum() < 2:
        return np.nan, np.nan, np.nan, np.nan
    vx = np.polyfit(data["t"][keep], data["x"][keep], 1)[0]
    vy = np.polyfit(data["t"][keep], data["y"][keep], 1)[0]
    return np.hypot(vx, vy), np.degrees(np.arctan2(vy, vx)), vx, vy


def rms(values):
    values = np.asarray(values)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values ** 2))) if values.size else np.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mumax_folder", type=Path)
    parser.add_argument("game_csv", type=Path)
    parser.add_argument("--sample-ns", type=float, default=0.1,
                        help="MuMax3 autosave interval in ns (default: 0.1)")
    parser.add_argument("--first-time-ns", type=float, default=0.0,
                        help="time of first OVF snapshot in ns (default: 0.0)")
    parser.add_argument("--skip-ns", type=float, default=0.5,
                        help="exclude early transient from fitted motion")
    parser.add_argument("--out", default="comparison",
                        help="output filename stem (default: comparison)")
    args = parser.parse_args()

    mumax, files = load_mumax(args.mumax_folder, args.sample_ns,
                              args.first_time_ns)
    game = load_game(args.game_csv)

    print("\nInitial positions:")
    print(f"MuMax3: ({mumax['x'][0]:.2f}, {mumax['y'][0]:.2f}) nm")
    print(f"Game:   ({game['x'][0]:.2f}, {game['y'][0]:.2f}) nm")

    print("\nCoordinate ranges:")
    print(f"MuMax3 x: {mumax['x'].min():.2f} to {mumax['x'].max():.2f}")
    print(f"Game   x: {game['x'].min():.2f} to {game['x'].max():.2f}")
    print(f"MuMax3 y: {mumax['y'].min():.2f} to {mumax['y'].max():.2f}")
    print(f"Game   y: {game['y'].min():.2f} to {game['y'].max():.2f}")

    # Restrict to the common time interval and interpolate game data at MuMax times.
    t0 = max(mumax["t"][0], game["t"][0])
    t1 = min(mumax["t"][-1], game["t"][-1])
    if t1 <= t0:
        sys.exit(f"No overlapping time range: MuMax [{mumax['t'][0]}, "
                 f"{mumax['t'][-1]}] ns, game [{game['t'][0]}, "
                 f"{game['t'][-1]}] ns")

    keep = (mumax["t"] >= t0) & (mumax["t"] <= t1)
    ref = {key: value[keep] for key, value in mumax.items()}
    t = ref["t"]
    aligned = {"t": t}
    for key, values in game.items():
        if key == "t":
            continue
        aligned[key] = np.interp(t, game["t"], values)

    dx = aligned["x"] - ref["x"]
    dy = aligned["y"] - ref["y"]
    dx = aligned["x"] - ref["x"]
    dy = aligned["y"] - ref["y"]

    print("Mean dx:", np.mean(dx), "nm")
    print("Mean dy:", np.mean(dy), "nm")
    print("Std dx:", np.std(dx), "nm")
    print("Std dy:", np.std(dy), "nm")

    dx_corrected = dx - dx[0]
    dy_corrected = dy - dy[0]
    dr = np.hypot(dx_corrected, dy_corrected)

    print("Offset-corrected position error:")
    print(f"RMS: {rms(dr):.3f} nm")
    print(f"Max: {np.max(dr):.3f} nm")

    # Velocities are calculated after interpolation onto the same time grid.
    for prefix, data in (("mumax", ref), ("game", aligned)):
        data["vx"] = derivative(data["x"], t)
        data["vy"] = derivative(data["y"], t)
        data["speed"] = np.hypot(data["vx"], data["vy"])
        data["hall_angle"] = np.degrees(np.arctan2(data["vy"], data["vx"]))

    mumax_fit = fit_motion(ref, args.skip_ns)
    game_fit = fit_motion(aligned, args.skip_ns)

    print(f"\nLoaded {len(files)} MuMax3 snapshots.")
    print(f"Compared {len(t)} samples over {t[0]:.3f}–{t[-1]:.3f} ns.")
    print("\nFitted motion (after transient cut):")
    print("                 MuMax3       Game       Difference")
    print(f"speed (m/s)      {mumax_fit[0]:10.3f} {game_fit[0]:10.3f} "
          f"{game_fit[0]-mumax_fit[0]:+12.3f}")
    print(f"Hall angle (°)   {mumax_fit[1]:10.3f} {game_fit[1]:10.3f} "
          f"{game_fit[1]-mumax_fit[1]:+12.3f}")
    print(f"vx (m/s)         {mumax_fit[2]:10.3f} {game_fit[2]:10.3f} "
          f"{game_fit[2]-mumax_fit[2]:+12.3f}")
    print(f"vy (m/s)         {mumax_fit[3]:10.3f} {game_fit[3]:10.3f} "
          f"{game_fit[3]-mumax_fit[3]:+12.3f}")

    print("\nTime-dependent agreement:")
    print(f"position error:  RMS {rms(dr):.3f} nm, max {np.nanmax(dr):.3f} nm")
    print(f"velocity error:  RMS vx {rms(aligned['vx']-ref['vx']):.3f} m/s, "
          f"vy {rms(aligned['vy']-ref['vy']):.3f} m/s")
    print(f"speed error:     RMS {rms(aligned['speed']-ref['speed']):.3f} m/s")
    angle_diff = (aligned["hall_angle"] - ref["hall_angle"] + 180) % 360 - 180
    print(f"Hall-angle error: RMS {rms(angle_diff):.3f}°")

    has_shape = "diameter" in aligned
    if has_shape:
        print(f"diameter error:  RMS {rms(aligned['diameter']-ref['diameter']):.3f} nm")
        if "ellipticity" in aligned:
            print(f"ellipticity err: RMS "
                  f"{rms(aligned['ellipticity']-ref['ellipticity']):.4f}")
        if "topological_charge" in aligned:
            print(f"topological Q err: RMS "
                  f"{rms(aligned['topological_charge']-ref['topological_charge']):.4f}")
    else:
        print("\nShape comparison unavailable: game CSV has only x/y. "
              "Use the updated recorder to export diameter and shape columns.")

    # Save aligned values so the comparison can be inspected numerically.
    output = {
        "t_ns": t, "mumax_x_nm": ref["x"], "game_x_nm": aligned["x"],
        "mumax_y_nm": ref["y"], "game_y_nm": aligned["y"],
        "dx_nm": dx, "dy_nm": dy, "dr_nm": dr,
        "mumax_vx_m_s": ref["vx"], "game_vx_m_s": aligned["vx"],
        "mumax_vy_m_s": ref["vy"], "game_vy_m_s": aligned["vy"],
        "mumax_speed_m_s": ref["speed"], "game_speed_m_s": aligned["speed"],
        "hall_angle_difference_deg": angle_diff,
    }
    if has_shape:
        output["mumax_diameter_nm"] = ref["diameter"]
        output["game_diameter_nm"] = aligned["diameter"]
        output["diameter_difference_nm"] = aligned["diameter"] - ref["diameter"]
    if "topological_charge" in aligned:
        output["mumax_topological_charge"] = ref["topological_charge"]
        output["game_topological_charge"] = aligned["topological_charge"]
        output["topological_charge_difference"] = (
            aligned["topological_charge"] - ref["topological_charge"]
        )
    columns = np.column_stack(list(output.values()))
    np.savetxt(f"{args.out}_aligned.csv", columns, delimiter=",",
               header=",".join(output), comments="", fmt="%.7g")



    # Diagnostic plots.
    fig, ax = plt.subplots(3, 2, figsize=(13, 12))
    ax[0, 0].plot(ref["x"], ref["y"], "o-", ms=3, label="MuMax3")
    ax[0, 0].plot(aligned["x"], aligned["y"], "--", label="Game")
    ax[0, 0].set(title="Skyrmion trajectory", xlabel="x (nm)", ylabel="y (nm)")
    ax[0, 0].axis("equal")
    ax[0, 0].legend()

    ax[0, 1].plot(t, dr, "o-")
    ax[0, 1].set(title="Position difference", xlabel="Time (ns)",
                 ylabel="Distance (nm)")
    ax[0, 1].set_yscale("log")
    ax[0, 1].grid(True, which="both", alpha=0.3)

    ax[1, 0].plot(t, ref["vx"], label="MuMax3 $v_x$")
    ax[1, 0].plot(t, aligned["vx"], "--", label="Game $v_x$")
    ax[1, 0].plot(t, ref["vy"], label="MuMax3 $v_y$")
    ax[1, 0].plot(t, aligned["vy"], "--", label="Game $v_y$")
    ax[1, 0].set(title="Velocity components", xlabel="Time (ns)",
                 ylabel="Velocity (m/s)")
    ax[1, 0].legend()

    ax[1, 1].plot(t, ref["speed"], label="MuMax3")
    ax[1, 1].plot(t, aligned["speed"], "--", label="Game")
    ax[1, 1].set(title="Skyrmion speed", xlabel="Time (ns)",
                 ylabel="Speed (m/s)")
    ax[1, 1].legend()

    ax[2, 0].plot(t, ref["hall_angle"], label="MuMax3")
    ax[2, 0].plot(t, aligned["hall_angle"], "--", label="Game")
    ax[2, 0].set(title="Instantaneous Hall angle", xlabel="Time (ns)",
                 ylabel="Angle (°)")
    ax[2, 0].legend()

    if has_shape:
        ax[2, 1].plot(t, ref["diameter"], label="MuMax3 diameter")
        ax[2, 1].plot(t, aligned["diameter"], "--", label="Game diameter")
        ax[2, 1].set(title="Skyrmion size", xlabel="Time (ns)",
                     ylabel="Effective diameter (nm)")
        ax2 = ax[2, 1].twinx()
        if "ellipticity" in aligned:
            ax2.plot(t, ref["ellipticity"], label="MuMax3 ellipticity",
                     color="tab:green", alpha=0.7)
            ax2.plot(t, aligned["ellipticity"], "--",
                     label="Game ellipticity", color="tab:orange", alpha=0.7)
            ax2.set_ylabel("Ellipticity (major/minor)")
            lines, labels = ax[2, 1].get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax[2, 1].legend(lines + lines2, labels + labels2, fontsize=8)
        else:
            ax[2, 1].legend()
    else:
        ax[2, 1].plot(t, ref["hall_angle"], label="MuMax3 Hall angle")
        ax[2, 1].plot(t, aligned["hall_angle"], "--", label="Game Hall angle")
        ax[2, 1].set(title="Hall angle", xlabel="Time (ns)", ylabel="Angle (°)")
        ax[2, 1].legend()

    for a in ax.flat:
        a.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{args.out}.png", dpi=200)
    plt.show()

if __name__ == "__main__":
    main()
