#!/usr/bin/env python3
"""Spectra of kerrzbb for smooth one-parameter sweeps about a baseline.

For each parameter the script varies that parameter over a range with all
others fixed at the baseline and writes one figure with

  top:    E^2 N(E) for each value, coloured by the parameter value, with the
          baseline spectrum dashed black;
  bottom: the ratio to the baseline spectrum.

It also writes scaling_checks.png. For norm, distance, mdot, mass and fcol the
spectrum follows exactly from the baseline one, since the disc temperature
scales as T ∝ fcol (mdot / M^2)^(1/4) at fixed r/r_g, the emitting area as M^2,
and the colour-corrected intensity as fcol^-4. Writing the photon flux per bin
for scale factor s = T/T0 and amplitude A,

    N_bin(edges) = A s^3 N_bin,base(edges / s),

with (A, s) = (norm/norm0, 1), ((D0/D)^2, 1), (1, (mdot/mdot0)^(1/4)),
((M/M0)^2, (M/M0)^(-1/2)) and ((fcol/fcol0)^(-4), fcol/fcol0). The check
panels plot the largest relative deviation from this prediction, restricted
to bins within 1e-4 of the spectral peak in E^2 N(E), together with the
bolometric energy flux and the peak energy against parameter. Deviations at
the level of the internal energy-grid interpolation are expected; anything
larger points to an error in how that parameter enters the model.

Spin, inclination, eta and r_in have no such exact scaling; those sweeps are
for checking by eye (monotonic peak shifts, smoothness, no jumps between
neighbouring values). The inclination panel overlays the Newtonian cos(i)
bolometric flux, normalised at the lowest inclination, as a guide.

Usage:
    python validation/parameter_sweeps.py [--out DIR] [--n N] [--fast]
        [--only a,incl,...] [--limb-darkening] [--returning-radiation]
        [--eta ETA] [--a A] [--incl I]

Requires the shared library (`zig build lib -Doptimize=ReleaseSafe`) and the
Python bindings importable (pip install -e python, or run from the repo root).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, LogNorm
from matplotlib.cm import ScalarMappable

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from kerrzbb import KerrzBB  # noqa: E402

# Single-hue sequential map (light -> dark blue); the baseline is drawn in black.
CMAP = LinearSegmentedColormap.from_list("seq", ["#a9c8ea", "#0b3a75"])

EDGES = np.geomspace(1e-3, 1e2, 501)  # wide enough for the bolometric flux
MID = np.sqrt(EDGES[1:] * EDGES[:-1])
WIDTH = np.diff(EDGES)


A_MIN = 1e-3  # smallest |a| passed to the model


def clip_spin(a):
    """Clip |a| < A_MIN to sign(a) * A_MIN (a = 0 goes to +A_MIN)."""
    a = np.asarray(a, dtype=float)
    small = np.abs(a) < A_MIN
    return np.where(small, np.where(a < 0, -A_MIN, A_MIN), a)


def r_ms(a):
    """Marginally stable orbit in r_g (Bardeen, Press & Teukolsky 1972)."""
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = np.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - np.sign(a) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def sweeps(base, n):
    """name -> (values, log axis?, label, exact scaling (A, s) or None)."""
    rms = r_ms(base["a"])
    return {
        "a": (clip_spin(np.linspace(-0.998, 0.998, n)), False, r"spin $a$", None),
        "incl": (np.linspace(5.0, 85.0, n), False, r"inclination (deg)", None),
        "eta": (np.linspace(0.0, 1.0, n), False, r"$\eta$", None),
        "r_in": (np.geomspace(rms, 10 * rms, n), True, r"$r_{\rm in}$ ($r_g$)", None),
        "mdot": (np.geomspace(0.1, 10.0, n), True, r"$\dot M$ ($10^{18}$ g/s)",
                 lambda x, b: (1.0, (x / b) ** 0.25)),
        "mass": (np.geomspace(3.0, 30.0, n), True, r"$M$ ($M_\odot$)",
                 lambda x, b: ((x / b) ** 2, (x / b) ** -0.5)),
        "fcol": (np.linspace(1.0, 2.5, n), False, r"$f_{\rm col}$",
                 lambda x, b: ((x / b) ** -4, x / b)),
        "distance": (np.geomspace(1.0, 30.0, n), True, r"$D$ (kpc)",
                     lambda x, b: ((b / x) ** 2, 1.0)),
        "norm": (np.geomspace(0.1, 10.0, n), True, r"norm",
                 lambda x, b: (x / b, 1.0)),
    }


def e2n(flux):
    return MID**2 * flux / WIDTH


def bolometric(flux):
    """Energy flux in keV cm^-2 s^-1."""
    return np.sum(flux * MID)


def peak_energy(flux):
    """Peak of E^2 N(E), refined by a parabola in log-log through three bins."""
    y = np.log(e2n(flux))
    k = int(np.clip(np.argmax(y), 1, len(y) - 2))
    x = np.log(MID[k - 1:k + 2])
    c = np.polyfit(x, y[k - 1:k + 2], 2)
    return float(np.exp(-c[1] / (2 * c[0]))) if c[0] < 0 else float(MID[k])


def evaluate(model, params, edges=EDGES):
    p = dict(params)
    p["a"] = float(clip_spin(p["a"]))
    if p.get("r_in") is None:
        p.pop("r_in", None)
    return model(edges, **p)


def plot_sweep(name, values, logscale, label, spectra, base_flux, out):
    norm = (LogNorm if logscale else Normalize)(values.min(), values.max())
    fig, (ax, rax) = plt.subplots(2, 1, sharex=True, figsize=(6.5, 6.5),
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    for v, f in zip(values, spectra):
        c = CMAP(norm(v))
        ax.loglog(MID, e2n(f), color=c, lw=1.2)
        with np.errstate(divide="ignore", invalid="ignore"):
            rax.semilogx(MID, f / base_flux, color=c, lw=1.2)
    ax.loglog(MID, e2n(base_flux), color="k", ls="--", lw=1.2, label="baseline")
    rax.axhline(1, color="k", ls="--", lw=0.8)

    ymax = max(e2n(f).max() for f in spectra + [base_flux])
    ax.set_ylim(ymax * 1e-5, ymax * 3)
    ax.set_ylabel(r"$E^2 N(E)$ (keV$^2$ ph cm$^{-2}$ s$^{-1}$ keV$^{-1}$)")
    ax.legend(loc="lower center", frameon=False, fontsize=8)
    ax.grid(True, which="major", lw=0.3, alpha=0.4)

    # Ratio panel: restrict the y-range to bins where the baseline is significant,
    # otherwise the exponential cutoff dominates the axis.
    good = e2n(base_flux) > 1e-4 * e2n(base_flux).max()
    ratios = np.array([f[good] / base_flux[good] for f in spectra])
    lo, hi = np.nanmin(ratios), np.nanmax(ratios)
    if hi / max(lo, 1e-300) > 30:
        rax.set_yscale("log")
        rax.set_ylim(max(lo, 1e-6) / 1.5, hi * 1.5)
    else:
        pad = 0.05 * (hi - lo + 1e-12)
        rax.set_ylim(lo - pad, hi + pad)
    rax.set_xlim(MID[good].min() / 2, MID[good].max() * 2)
    rax.set_ylabel("ratio to baseline")
    rax.set_xlabel("E (keV)")
    rax.grid(True, which="major", lw=0.3, alpha=0.4)

    sm = ScalarMappable(norm=norm, cmap=CMAP)
    fig.colorbar(sm, ax=[ax, rax], label=label, pad=0.02)
    fig.suptitle(f"kerrzbb: sweep in {name}", fontsize=11)
    path = out / f"sweep_{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(REPO / "validation" / "sweeps"))
    ap.add_argument("--n", type=int, default=11, help="values per sweep")
    ap.add_argument("--only", default="", help="comma-separated parameters")
    ap.add_argument("--fast", action="store_true", help="coarse ray-tracing grid")
    ap.add_argument("--a", type=float, default=0.5, help="baseline spin")
    ap.add_argument("--incl", type=float, default=30.0, help="baseline inclination")
    ap.add_argument("--eta", type=float, default=0.0, help="baseline eta")
    ap.add_argument("--limb-darkening", action="store_true")
    ap.add_argument("--returning-radiation", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    options = dict(n_theta=32, n_rho=32, n_outer=16) if args.fast else {}
    model = KerrzBB(**options)

    a0 = float(clip_spin(args.a))
    if a0 != args.a:
        print(f"baseline spin {args.a} clipped to {a0} (|a| < {A_MIN})")
    base = dict(a=a0, incl=args.incl, mass=10.0, mdot=1.0, distance=10.0,
                eta=args.eta, fcol=1.7, norm=1.0, r_in=None,
                limb_darkening=args.limb_darkening,
                returning_radiation=args.returning_radiation)
    table = sweeps(base, args.n)
    names = [s for s in args.only.split(",") if s] or list(table)
    unknown = set(names) - set(table)
    if unknown:
        ap.error(f"unknown parameters: {', '.join(sorted(unknown))}")

    base_flux = evaluate(model, base)
    print(f"kerrzbb {model.version}; baseline: "
          + ", ".join(f"{k}={v}" for k, v in base.items()))

    results = {}
    for name in names:
        values, logscale, label, scaling = table[name]
        t0 = time.perf_counter()
        spectra = [evaluate(model, dict(base, **{name: float(v)})) for v in values]
        # r_in sweep: baseline is r_in = r_ms, i.e. the first value.
        path = plot_sweep(name, values, logscale, label, spectra, base_flux, out)
        results[name] = (values, logscale, label, scaling, spectra)
        print(f"  {name:9s} {len(values)} spectra in {time.perf_counter() - t0:6.1f} s"
              f" -> {path}")

    plot_checks(model, base, base_flux, results, out)


def plot_checks(model, base, base_flux, results, out):
    """Exact-scaling residuals, bolometric flux and peak energy, one row per sweep."""
    names = list(results)
    fig, axes = plt.subplots(len(names), 3, figsize=(10, 2.1 * len(names)),
                             squeeze=False)
    base_bol = bolometric(base_flux)
    base_pk = peak_energy(base_flux)
    print("  exact-scaling checks (max |relative deviation| near the peak):")
    for i, name in enumerate(names):
        values, logscale, label, scaling, spectra = results[name]
        bol = np.array([bolometric(f) for f in spectra]) / base_bol
        epk = np.array([peak_energy(f) for f in spectra])
        ax_res, ax_bol, ax_pk = axes[i]

        if scaling is not None:
            dev = []
            for v, f in zip(values, spectra):
                amp, s = scaling(v, base[name])
                pred = amp * s**3 * evaluate(model, base, EDGES / s)
                good = e2n(pred) > 1e-4 * e2n(pred).max()
                dev.append(np.max(np.abs(f[good] / pred[good] - 1)))
            dev = np.array(dev)
            nz = dev > 0  # the baseline value reproduces itself exactly
            ax_res.plot(values[nz], dev[nz], "o-", color="#0b3a75", ms=4, lw=1)
            ax_res.set_yscale("log")
            print(f"    {name:9s} {dev.max():.2e}")
            amp_s = np.array([scaling(v, base[name]) for v in values], dtype=float)
            ax_bol.plot(values, amp_s[:, 0] * amp_s[:, 1] ** 4, color="k", ls="--",
                        lw=1, label="expected")
            ax_pk.plot(values, amp_s[:, 1] * base_pk, color="k", ls="--", lw=1,
                       label="expected")
        else:
            ax_res.text(0.5, 0.5, "no exact scaling", ha="center", va="center",
                        transform=ax_res.transAxes, color="0.4", fontsize=9)
            ax_res.set_axis_off()
            if name == "incl":
                c = np.cos(np.radians(values))
                ax_bol.plot(values, bol[0] * c / c[0], color="k", ls=":", lw=1,
                            label=r"Newtonian $\cos i$")
        ax_bol.plot(values, bol, "o-", color="#0b3a75", ms=4, lw=1, label="kerrzbb")
        ax_pk.plot(values, epk, "o-", color="#0b3a75", ms=4, lw=1, label="kerrzbb")

        for ax in (ax_res, ax_bol, ax_pk):
            if logscale:
                ax.set_xscale("log")
            ax.grid(True, lw=0.3, alpha=0.4)
            ax.tick_params(labelsize=7)
            ax.set_xlabel(label, fontsize=8)
        for ax, y in ((ax_bol, bol), (ax_pk, epk)):
            lo, hi = y.min(), y.max()
            if hi / lo > 10:
                ax.set_yscale("log")
            else:  # show near-constant quantities as constant, not as offset noise
                mid = 0.5 * (hi + lo)
                half = max(0.5 * (hi - lo), 0.05 * mid) * 1.15
                ax.set_ylim(mid - half, mid + half)
                ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax_res.set_ylabel(f"{name}\nmax |N/N$_{{\\rm pred}}$ − 1|", fontsize=8)
        ax_bol.set_ylabel(r"$F_{\rm bol}/F_{\rm bol,0}$", fontsize=8)
        ax_pk.set_ylabel(r"$E_{\rm peak}$ (keV)", fontsize=8)
        ax_bol.legend(fontsize=6, frameon=False)
    fig.suptitle("kerrzbb: exact-scaling residuals, bolometric flux (0.001–100 keV) "
                 "and peak of $E^2N(E)$", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    path = out / "scaling_checks.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  -> {path}")


if __name__ == "__main__":
    main()
