#!/usr/bin/env python3
"""How XSPEC kerrbb's energy binning makes oscillating residuals.

runkbb.f integrates each bin with the trapezoid rule, linear in N against E,
through power-law values at the bin edges and every (scaled) table energy
inside the bin. Each segment is a chord; where N(E) is convex (the Wien tail)
the chord lies above the curve. A bin's error is the sum of its chord errors,
roughly sum(d^3) over its segment lengths d, so it depends on where the edges
fall between table energies. With 0.01-dex table energies and different bin
widths that phase drifts from bin to bin, and the error beats with period
1 / |1/dt - 1/db| in ln E.

Figure (validation/runkbb_binning/runkbb_binning_<tag>.png, no title):
  (a) E^2 N(E) with the zoomed bins marked;
  (b) runkbb's integrand / smooth spectrum - 1 across a few consecutive bins,
      with bin edges, table energies, and each bin's integrated error;
  (c) runkbb bin integral / accurate integral - 1 for every bin, the
      oscillation, with the bins of (b) highlighted.

The smooth spectrum is a cubic spline in ln N against ln E through the table
nodes, which passes through every node. Needs only numpy, scipy, matplotlib
and kerrbb.fits (no XSPEC).

Usage:
    python validation/runkbb_binning_demo.py --table kerrbb.fits [--a 0.9043 --incl 60]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from xspec_kerrbb import load_table, runkbb_binned, runkbb_edge_value, scaling, table_binned  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", required=True)
    ap.add_argument("--a", type=float, default=0.9042770266532898)
    ap.add_argument("--incl", type=float, default=60.0)
    ap.add_argument("--eta-index", type=int, default=0)
    ap.add_argument("--rflag", type=int, default=0)
    ap.add_argument("--lflag", type=int, default=0)
    ap.add_argument("--mass", type=float, default=10.0)
    ap.add_argument("--mdot", type=float, default=1.0)
    ap.add_argument("--dist", type=float, default=10.0)
    ap.add_argument("--fcol", type=float, default=1.7)
    ap.add_argument("--emin", type=float, default=0.01)
    ap.add_argument("--emax", type=float, default=50.0)
    ap.add_argument("--nbins", type=int, default=300)
    ap.add_argument("--zoom-level", type=float, default=1e-2,
                    help="zoom around the tail energy where E^2 N falls to this fraction of its peak")
    ap.add_argument("--n-zoom", type=int, default=5, help="consecutive bins in panel (b)")
    ap.add_argument("--out-dir", default=str(HERE / "runkbb_binning"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.interpolate import CubicSpline

    eta, spin, incl, energy, flux0 = load_table(args.table)
    ia = int(np.argmin(np.abs(spin - args.a)))
    ii = int(np.argmin(np.abs(incl - args.incl)))
    if not (np.isclose(spin[ia], args.a, atol=1e-6) and np.isclose(incl[ii], args.incl)):
        print(f"using the nearest table node a = {spin[ia]:.6g}, i = {incl[ii]:g}")
    f0 = flux0[(args.rflag, args.lflag)][args.eta_index, ii, ia]
    phys = dict(mass=args.mass, mdot=args.mdot, distance=args.dist, fcol=args.fcol)
    ca, cc = scaling(**phys)
    e0, F = energy * ca, cc * f0
    pos = F > 0
    spline = CubicSpline(np.log(e0[pos]), np.log(F[pos]))
    smooth = lambda E: np.exp(spline(np.log(E)))  # noqa: E731

    edges = np.geomspace(args.emin, args.emax, args.nbins + 1)
    emid = np.sqrt(edges[1:] * edges[:-1])
    rk = runkbb_binned(edges, energy, f0, **phys)
    acc = table_binned(edges, energy, f0, n_gl=16, **phys)
    err = rk / acc - 1
    p = emid**2 * acc / np.diff(edges)
    good = p > 1e-4 * p.max()

    # zoom: n_zoom bins starting where the tail crosses zoom_level x peak
    k_pk = int(np.argmax(p))
    k0 = k_pk + int(np.argmax(p[k_pk:] < args.zoom_level * p.max()))
    zoom = np.arange(k0, k0 + args.n_zoom)

    dt = np.log(e0[1] / e0[0])
    db = np.log(edges[1] / edges[0])
    beat = 1 / abs(1 / dt - 1 / db)

    fig = plt.figure(figsize=(11, 9), constrained_layout=True)
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1.5, 1.1])
    axa, axb, axc = (fig.add_subplot(gs[k]) for k in range(3))

    # (a) context
    axa.loglog(emid, p, "k", lw=1.2)
    axa.axvspan(edges[zoom[0]], edges[zoom[-1] + 1], color="C1", alpha=0.3)
    axa.set_xlim(edges[0], edges[-1])
    axa.set_ylim(p.max() * 1e-5, p.max() * 3)
    axa.set_xlabel("E (keV)")
    axa.set_ylabel(r"$E^2 N(E)$")
    axa.text(0.02, 0.9, f"(a)  kerrbb table node a = {spin[ia]:.4g}, i = {incl[ii]:g}°, "
             f"$\\eta$ = {eta[args.eta_index]:g}, rflag = {args.rflag}, lflag = {args.lflag}; "
             f"M = {args.mass:g}, $\\dot M$ = {args.mdot:g}, D = {args.dist:g}, $f_{{\\rm col}}$ = {args.fcol:g}",
             transform=axa.transAxes, fontsize=8)

    # (b) integrand inside the zoomed bins
    cols = plt.cm.tab10(np.arange(args.n_zoom) % 10)
    for c, k in zip(cols, zoom):
        lo, hi = edges[k], edges[k + 1]
        fl, _, n2 = runkbb_edge_value(lo, e0, F)
        fh, n3, _ = runkbb_edge_value(hi, e0, F)
        inner = np.arange(n2, n3 + 1) if n3 >= n2 else np.array([], int)
        xs = np.concatenate([[lo], e0[inner], [hi]])
        ys = np.concatenate([[fl], F[inner], [fh]])
        Ed = np.linspace(lo, hi, 400)
        ratio = np.interp(Ed, xs, ys) / smooth(Ed) - 1
        axb.fill_between(Ed, 0, 100 * ratio, color=c, alpha=0.35, lw=0)
        axb.plot(Ed, 100 * ratio, c=c, lw=1.3)
        axb.plot(xs[1:-1], 100 * (ys[1:-1] / smooth(xs[1:-1]) - 1), "o", c="k", ms=4, zorder=5)
        axb.plot([lo, hi], [100 * (fl / smooth(lo) - 1), 100 * (fh / smooth(hi) - 1)], "s", c=c, ms=4,
                 mec="k", zorder=5)
        axb.text(0.5 * (lo + hi), 1.0, f"bin error\n{100 * err[k]:+.3f}%\n{len(inner)} node{'s' if len(inner) != 1 else ''}",
                 transform=axb.get_xaxis_transform(), ha="center", va="top", fontsize=8, color=c)
    for k in np.append(zoom, zoom[-1] + 1):
        axb.axvline(edges[k], c="0.4", ls="--", lw=0.8)
    for e in e0[(e0 > edges[zoom[0]]) & (e0 < edges[zoom[-1] + 1])]:
        axb.axvline(e, c="0.75", ls=":", lw=0.8)
    axb.axhline(0, c="k", lw=0.6)
    axb.set_xlim(edges[zoom[0]], edges[zoom[-1] + 1])
    top = max(axb.get_ylim()[1], 1e-6)
    axb.set_ylim(min(axb.get_ylim()[0], -0.05 * top), 1.45 * top)
    axb.set_xlabel("E (keV)")
    axb.set_ylabel("runkbb integrand / smooth $N(E)$ $-$ 1 (%)")
    axb.text(0.01, 0.76, "(b)  dashed: bin edges (squares: power-law edge values);  "
             "dotted, dots: table energies $e_j\\,c_a$;  shaded: chord excess",
             transform=axb.transAxes, fontsize=8)

    # (c) per-bin error over the band
    axc.semilogx(emid[good], 100 * err[good], "k.-", lw=0.6, ms=2.5)
    axc.semilogx(emid[zoom], 100 * err[zoom], "o", mfc="none", mec="C1", ms=8, mew=1.5)
    axc.axhline(0, c="0.6", lw=0.5)
    axc.set_xlim(edges[0], edges[-1])
    axc.set_xlabel("E (keV)")
    axc.set_ylabel("runkbb / accurate integral $-$ 1 (%)")
    axc.text(0.02, 0.88, f"(c)  table step {dt:.4f}, bin step {db:.4f} in ln E: beat period {beat:.3f} "
             f"in ln E = {beat / db:.1f} bins.  Bins with $E^2N$ > 1e-4 of peak; circles: bins in (b)",
             transform=axc.transAxes, fontsize=8)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"a{spin[ia]:.4g}_i{incl[ii]:g}_r{args.rflag}l{args.lflag}"
    fig.savefig(out / f"runkbb_binning_{tag}.png", dpi=140)
    print("wrote", out / f"runkbb_binning_{tag}.png")
    print("zoomed bins:", ", ".join(f"[{edges[k]:.3f}, {edges[k + 1]:.3f}] keV {100 * err[k]:+.4f}%" for k in zoom))


if __name__ == "__main__":
    main()
