"""Locally emitted and escaping flux, as in Mummery et al. (2025, Fig. 2).

    python validation/escaping_flux.py [--out FILE]

Runs `zig build escaping-flux` for the four profiles of that figure and plots
them the same way:

- Schwarzschild, finite ISCO stress (delta_J = 0.053, Rule et al. 2025), the
  flux in the gas rest frame and the part that escapes the black hole;
- Schwarzschild and Kerr a = 0.9 with (near) vanishing stress
  (delta_J = 1e-4), escaping.

M = 10 M_sun and Mdot = 0.1 L_Edd / (eta(a) c^2), with eta(a) = 1 - E_isco
the accretion efficiency (the paper's footnote 2). The escaping flux is
[1 - f_bh(r)] sigma T^4, f_bh being the fraction of photons emitted at r
(isotropic in the gas frame) that end in the horizon. No returning
radiation.

The paper's axis reads erg/s/cm^2, but its values match these in W m^-2
(fullkerr works in SI): kerrzbb gives sigma T^4 = 2.2e22 erg s^-1 cm^-2 at
10.7 r_g for these parameters, as the Newtonian estimate 3 G M Mdot f / (8 pi
r^3) does, and the figure shows ~2e19 there. This plot uses W m^-2.

With --returning the profiles include returning radiation (rflag): the disc
and the plunging region both absorb it and re-emit it thermally, inside the
ISCO from r_+ (1.012) outwards. The escaping fraction is unchanged. The
figure then shows the irradiated profiles in full colour over the originals
(faint), and their ratio below.
"""

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
MASS = 10.0
EDDINGTON_FRACTION = 0.1
MDOT_EDD_PER_MSUN = 0.1402  # L_Edd / c^2 for 1 M_sun, in 1e18 g/s (as fullkerr)

# (key, spin, delta_J)
CASES = [("s_finite", 0.0, 0.053), ("s_vanish", 0.0, 1e-4), ("k_vanish", 0.9, 1e-4)]


def isco(a):
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = math.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - math.copysign(math.sqrt((3 - z1) * (3 + z1 + 2 * z2)), a)


def mdot(a):
    """True accretion rate in 1e18 g/s: 0.1 L_Edd / (eta(a) c^2)."""
    eta = 1 - math.sqrt(1 - 2 / (3 * isco(a)))
    return EDDINGTON_FRACTION * MDOT_EDD_PER_MSUN * MASS / eta


def profile(a, delta_j, n_r, r_max, returning=False):
    """r, sigma T^4 (W m^-2), f_bh, and sigma T^4 with returning radiation (or None)."""
    cmd = ["zig", "build", "escaping-flux", "-Doptimize=ReleaseFast", "--",
           repr(a), repr(delta_j), repr(MASS), repr(mdot(a)), str(n_r), repr(r_max), "1" if returning else "0"]
    out = subprocess.run(cmd, cwd=REPO, check=True, capture_output=True, text=True).stdout
    cols = np.loadtxt(out.splitlines(), unpack=True)
    r, flux, f_bh = cols[:3]
    flux_rr = cols[3] * 1e-3 if returning else None
    return r, flux * 1e-3, f_bh, flux_rr  # erg s^-1 cm^-2 -> W m^-2


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "validation" / "escaping_flux.png")
    ap.add_argument("--n-r", type=int, default=300)
    ap.add_argument("--r-max", type=float, default=25.0)
    ap.add_argument("--returning", action="store_true", help="include returning radiation")
    args = ap.parse_args()

    p = {key: profile(a, dj, args.n_r, args.r_max, args.returning) for key, a, dj in CASES}

    if args.returning:
        fig, (ax, rx) = plt.subplots(2, 1, figsize=(6.4, 7.2), sharex=True, layout="constrained",
                                     gridspec_kw={"height_ratios": [2.6, 1]})
    else:
        fig, ax = plt.subplots(figsize=(6.4, 5.0))
        rx = None
    curves = [  # (case, escaping?, colour, style, width, label)
        ("s_finite", False, "black", "--", 1.6, "Schwarzschild\n(finite stress, rest frame)"),
        ("s_finite", True, "blue", "-", 1.6, "Schwarzschild\n(finite stress, escaping)"),
        ("s_vanish", True, "green", ":", 1.8, "Schwarzschild\n(vanishing stress, escaping)"),
        ("k_vanish", True, "red", ":", 1.8, "Kerr $a = 0.9$\n(vanishing stress, escaping)"),
    ]
    for key, escaping, colour, ls, lw, label in curves:
        r, f, fb, frr = p[key]
        weight = (1 - fb) if escaping else 1.0
        if frr is None:
            ax.loglog(r, weight * f, color=colour, ls=ls, lw=lw, label=label)
        else:
            ax.loglog(r, weight * f, color=colour, ls=ls, lw=lw, alpha=0.3)
            ax.loglog(r, weight * frr, color=colour, ls=ls, lw=lw, label=label)
    if rx is not None:
        for key, colour, ls, label in [("s_finite", "blue", "-", "Schwarzschild, finite stress"),
                                       ("s_vanish", "green", ":", "Schwarzschild, vanishing stress"),
                                       ("k_vanish", "red", ":", "Kerr $a = 0.9$, vanishing stress")]:
            r, f, _, frr = p[key]
            rx.plot(r, frr / f - 1, color=colour, ls=ls, lw=1.8, label=label)
        rx.set_xscale("log")
        rx.set_yscale("symlog", linthresh=0.1, linscale=1.5)
        rx.set_ylim(-0.02, 2e4)
        rx.axhline(0, color="0.6", lw=0.8)
        rx.set_ylabel("fractional increase\nfrom returning radiation")
        rx.legend(frameon=False, fontsize=8, loc="upper right")
        ax.plot([], [], color="0.5", alpha=0.3, lw=1.6, label="without returning\nradiation (faint)")
    bottom = rx if rx is not None else ax
    bottom.set_xlim(1.25, 22)
    ticks = [1.5, 2, 3, 4, 6, 10, 20]
    bottom.set_xticks(ticks, [f"{t:g}" for t in ticks])
    bottom.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(2e14, 8e20)
    bottom.set_xlabel(r"Radius $r/r_g$")
    ax.set_ylabel(r"Local emitted flux $\sigma T^4$ [W m$^{-2}$]")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    if rx is None:
        fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=170)
    print(f"wrote {args.out}")
    for key, a, dj in CASES:
        r, f, fb, frr = p[key]
        f = f if frr is None else frr
        i = np.nanargmax((1 - fb) * f)
        print(f"{key}: a = {a}, delta_J = {dj}, mdot = {mdot(a):.4f} 1e18 g/s, r_isco = {isco(a):.3f}; "
              f"escaping flux peaks at r = {r[i]:.2f} ({(1 - fb[i]) * f[i]:.2e} W m^-2)")


if __name__ == "__main__":
    main()
