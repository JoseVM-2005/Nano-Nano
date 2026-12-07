"""kerr_sim.py  –  Simulated Kerr microscopy view of the skyrmion sign.

Produces a side-by-side comparison:
  Left  : the 'designed' m_z field (what the simulation knows)
  Right : what a real Kerr microscope would show
           = PSF-blurred difference image (m_z − m_z_saturation) + noise

Kerr setup taken from Tristan et al. (Nat. Electron. 2025):
  λ = 445 nm  (blue LED),  NA = 1.3  (oil immersion, n = 1.5)
  → FWHM of Gaussian PSF  =  0.51 λ / NA  ≈  174 nm

Usage:
  python kerr_sim.py --text "NANO" --frame 60
  python kerr_sim.py --text "SKYRMIONS!" --frame 0 --noise 0.03
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

# ── reuse everything from the sign simulation ──────────────────────────────
from skyrmion_sign_2 import (
    build_sign, nucleate, positions, grid, spins,
    PIX, N_LANES, WINDOW, D, HEAD, DT_FRAME,
)

# ── Kerr / optical parameters ──────────────────────────────────────────────
WAVELENGTH  = 445e-9          # blue LED peak (m)
NA          = 1.3             # numerical aperture (×100, oil n = 1.5)

# Gaussian PSF: FWHM = 0.51 λ / NA  (Rayleigh-equivalent)
FWHM_PSF    = 0.51 * WAVELENGTH / NA                      # metres
SIGMA_PSF_M = FWHM_PSF / (2 * np.sqrt(2 * np.log(2)))    # metres
PX_SIZE_M   = D / PIX                                      # metres per simulation pixel
SIGMA_PSF_PX = SIGMA_PSF_M / PX_SIZE_M                    # pixels
frame_id = 200


def kerr_image(mz, sigma_px, noise_level, rng):
    """
    Simulate a Kerr difference image from an m_z map.

    Steps mirror the experimental procedure in Tristan et al.:
      1. Subtract the saturated background  (m_z_sat = +1 everywhere)
           → only magnetic deviations remain; uniform background vanishes
      2. Convolve with Gaussian PSF  (diffraction-limited optics)
      3. Add Gaussian read-out noise
    """
    delta_mz = mz - 1.0                              # step 1: difference image
    blurred  = gaussian_filter(delta_mz, sigma=sigma_px)   # step 2: PSF blur
    noise    = rng.normal(0.0, noise_level, size=mz.shape) # step 3: noise
    return blurred + noise


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text",    default="SKYRMIONS!",
                    help="Message to display (default: SKYRMIONS!)")
    ap.add_argument("--seed",    type=int, default=0,
                    help="RNG seed for nucleation")
    ap.add_argument("--frame",   type=int, default=frame_id,
                    help="Animation frame to snapshot (default: 40)")
    ap.add_argument("--noise",   type=float, default=0.02,
                    help="Noise amplitude as fraction of full contrast (default: 0.02)")
    ap.add_argument("--out",     default="gaussian.png",
                    help="Output filename (default: kerr_comparison.png)")
    args = ap.parse_args()

    # ── print key numbers ──────────────────────────────────────────────────
    print(f"Optical PSF:  λ = {WAVELENGTH*1e9:.0f} nm,  NA = {NA}")
    print(f"  FWHM = {FWHM_PSF*1e9:.0f} nm  →  σ = {SIGMA_PSF_M*1e9:.0f} nm")
    print(f"  Pixel size  = {PX_SIZE_M*1e9:.2f} nm")
    print(f"  σ in pixels = {SIGMA_PSF_PX:.1f} px")
    print(f"  Bit spacing = {D*1e9:.0f} nm  ({D/PIX*1e9:.2f} nm / simulation pixel)")
    print(f"  PSF covers  ≈ {SIGMA_PSF_M/D:.1f} bit spacings (1 font pixel = 2 bit spacings)")

    # ── build sign and take a snapshot ────────────────────────────────────
    targets, _ = build_sign(args.text)
    pos0, _    = nucleate(targets, np.random.default_rng(args.seed))
    pos        = positions(pos0, args.frame * DT_FRAME)

    X, Y       = grid(PIX)
    _, _, mz   = spins(X, Y, pos)

    # ── Kerr simulation ───────────────────────────────────────────────────
    rng  = np.random.default_rng(args.seed + 999)
    kerr = kerr_image(mz, SIGMA_PSF_PX, args.noise, rng)

    # ── plot ──────────────────────────────────────────────────────────────
    extent = (-0.5, WINDOW - 0.5, -0.5, N_LANES - 0.5)

    fig, ax = plt.subplots(figsize=(12, 5.0))

    # Simulated Kerr difference image
    # background (Δm_z ≈ 0) → white;  skyrmion cores (Δm_z < 0) → dark
    kerr_min = kerr.min()
    im_k = ax.imshow(kerr, origin="lower", extent=extent,
                     cmap="gray_r", vmin=kerr_min, vmax=0,
                     interpolation="bilinear")
    ax.set(xlabel="x (bit spacings)", ylabel="lane")

    # write-head marker — inside axes so it's always visible
    ax.axvline(HEAD + 0.5, color="tab:blue", ls="--", lw=1.5,
               label="write head")
    ax.legend(loc="upper right", fontsize=8,
              framealpha=0.7, borderpad=0.4, handlelength=1.2)

    # colorbar that matches the axes height exactly
    from mpl_toolkits.axes_grid1 import make_axes_locatable
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="2%", pad=0.06)
    fig.colorbar(im_k, cax=cax, label="$\\Delta m_z$  (Kerr signal)")

    ax.set_title(
        f"Simulated Kerr image  -  "
        f'"{args.text}"  ·  '
        f"$\\lambda$ = {WAVELENGTH*1e9:.0f} nm,  NA = {NA},  "
        f"PSF $\\sigma$ ≈ {SIGMA_PSF_M*1e9:.0f} nm,  "
        f"D = {D*1e9:.0f} nm/bit",
        fontsize=9, pad=4)

    fig.tight_layout()
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"\nSaved → {args.out}")
    plt.show()


if __name__ == "__main__":
    main()