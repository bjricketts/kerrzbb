#!/usr/bin/env python3
"""XSPEC kerrbb through xspectrampoline, and a check of its binning.

xspectrampoline (pip install xspectrampoline) bundles the XSPEC model library
but not its model data. Put kerrbb.fits where it looks, i.e.

    $(python -c "import xspectrampoline as x; print(x.get_HEADAS())")/spectral/modelData/kerrbb.fits

or set HEADAS to a full HEASoft install.

`kerrbb_binned` returns XSPEC's photon flux per bin (photons cm^-2 s^-1).
`table_binned` integrates the same table accurately (cubic spline in
ln FLUX0 vs ln E, 8-point Gauss-Legendre in ln E per bin), using runkbb.f's
scaling N(E) = cc FLUX0(E / ca), ca = Mdd^(1/4) M^(-1/2) fcol,
cc = M^2 D^-2 fcol^-4 ca^2. At table nodes in (eta, a, i) the two differ only
by XSPEC's own energy binning, which is what `--self-check` measures over the
whole grid. The kerrzbb comparison can then be split into
(kerrzbb vs accurate table) x (XSPEC binning).

Usage:
    python validation/xspec_kerrbb.py --self-check [--table PATH] [--out-dir DIR]
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from kerrbb_table_extract import COLUMNS  # noqa: E402,F401
from grid_comparison import load_table  # noqa: E402

PARAM_ORDER = ("eta", "a", "incl", "mass", "mdot", "distance", "fcol", "rflag", "lflag", "norm")

_model = None


def _kerrbb():
    global _model
    if _model is None:
        import xspectrampoline
        _model = xspectrampoline.get_libraries().get_model("C_kerrbb")
    return _model


def kerrbb_binned(edges, *, eta, a, incl, mass, mdot, distance, fcol=1.7,
                  rflag=0, lflag=0, norm=1.0):
    """XSPEC kerrbb photon flux per bin (photons cm^-2 s^-1)."""
    edges = np.ascontiguousarray(edges, dtype=np.float64)
    vals = dict(eta=eta, a=a, incl=incl, mass=mass, mdot=mdot, distance=distance,
                fcol=fcol, rflag=rflag, lflag=lflag, norm=norm)
    p = np.array([vals[k] for k in PARAM_ORDER], dtype=np.float64)
    out = np.zeros(edges.size - 1)
    err = np.zeros(edges.size - 1)
    _kerrbb()(edges, p, out, err)
    return out


def scaling(mass, mdot, distance, fcol):
    ca = mdot**0.25 * mass**-0.5 * fcol
    cc = mass**2 / distance**2 * fcol**-4 * ca**2
    return ca, cc


def table_binned(edges, energy, flux0, *, mass, mdot, distance, fcol=1.7, n_gl=8):
    """Accurate bin integral of cc FLUX0(E / ca) for one table spectrum."""
    from scipy.interpolate import CubicSpline
    ca, cc = scaling(mass, mdot, distance, fcol)
    pos = flux0 > 0
    spline = CubicSpline(np.log(energy[pos]), np.log(flux0[pos]))
    lo_t, hi_t = np.log(energy[pos][0]), np.log(energy[pos][-1])
    x, w = np.polynomial.legendre.leggauss(n_gl)
    le = np.log(edges)
    mid, half = 0.5 * (le[1:] + le[:-1]), 0.5 * (le[1:] - le[:-1])
    lnE = mid[:, None] + half[:, None] * x[None, :]          # observed ln E
    lnEt = lnE - np.log(ca)                                   # table ln E
    inside = (lnEt >= lo_t) & (lnEt <= hi_t)
    n = np.where(inside, np.exp(spline(np.clip(lnEt, lo_t, hi_t))), 0.0)
    # dE = E d ln E
    return cc * np.sum(n * np.exp(lnE) * w[None, :], axis=1) * half


def runkbb_edge_value(E, e0, F):
    """runkbb.f's flux density at an energy: power law between bracketing table
    energies (E^(-2/3) below the table, 1e-20 above). Returns (N, n1, n2)."""
    if E < e0[0]:
        return F[0] * (e0[0] / E) ** (2 / 3), 0, 0
    if E > e0[-1]:
        return 1e-20, e0.size - 1, e0.size - 1
    n = int(np.argmin(np.abs(E - e0)))
    nb = n + (1 if E - e0[n] >= 0 else -1)
    n1, n2 = min(n, nb), max(n, nb)
    slope = (np.log10(F[n2]) - np.log10(F[n1])) / (np.log10(e0[n2]) - np.log10(e0[n1]))
    return F[n1] * 10 ** (slope * (np.log10(E) - np.log10(e0[n1]))), n1, n2


def runkbb_binned(edges, energy, flux0, *, mass, mdot, distance, fcol=1.7):
    """Transcription of runkbb.f's energy binning for one table spectrum
    (i.e. at a node in eta, a, i): power-law values at the bin edges, then the
    trapezoid rule, linear in N against E, over the edges and every table
    energy inside the bin. Reproduces XSPEC kerrbb to ~4e-6 (runkbb works in
    single precision)."""
    ca, cc = scaling(mass, mdot, distance, fcol)
    e0, F = energy * ca, cc * flux0
    out = np.empty(edges.size - 1)
    for i in range(out.size):
        f1, _, n2 = runkbb_edge_value(edges[i], e0, F)
        f2, n3, _ = runkbb_edge_value(edges[i + 1], e0, F)
        i1 = 0.5 * (f1 + F[n2]) * (e0[n2] - edges[i])
        i2 = 0.5 * (f2 + F[n3]) * (edges[i + 1] - e0[n3])
        if n3 > n2:
            out[i] = np.sum(0.5 * (F[n2:n3] + F[n2 + 1:n3 + 1]) * np.diff(e0[n2:n3 + 1])) + i1 + i2
        elif n3 == n2:
            out[i] = i1 + i2
        else:
            out[i] = 0.5 * (f1 + f2) * (edges[i + 1] - edges[i])
    return out


def self_check(args):
    eta, spin, incl, energy, flux0 = load_table(args.table)
    edges = np.geomspace(args.emin, args.emax, args.nbins + 1)
    emid = np.sqrt(edges[1:] * edges[:-1])
    phys = dict(mass=args.mass, mdot=args.mdot, distance=args.dist, fcol=args.fcol)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "xspec_selfcheck.npz"
    shape = (2, 2, eta.size, spin.size, incl.size)
    if cache.exists():
        d = np.load(cache)
        xs, ref, done = d["xs"], d["ref"], d["done"]
    else:
        xs = np.full(shape + (args.nbins,), np.nan)
        ref = np.full_like(xs, np.nan)
        done = np.zeros(shape, bool)
    todo = [idx for idx in np.ndindex(*shape) if not done[idx]]
    for n, (r, l, ie, ia, ii) in enumerate(todo):
        xs[r, l, ie, ia, ii] = kerrbb_binned(edges, eta=eta[ie], a=spin[ia], incl=incl[ii],
                                             rflag=r, lflag=l, **phys)
        ref[r, l, ie, ia, ii] = table_binned(edges, energy, flux0[(r, l)][ie, ii, ia], **phys)
        done[r, l, ie, ia, ii] = True
        if n % 500 == 499 or n == len(todo) - 1:
            np.savez(cache, xs=xs, ref=ref, done=done, eta=eta, spin=spin, incl=incl, edges=edges)
            print(f"{n + 1}/{len(todo)}", flush=True)

    # Metric as in grid_comparison.py: largest |xs/ref - 1| where E^2 N > threshold x peak
    p = emid**2 * ref / np.diff(edges)
    good = (ref > 0) & (p > args.threshold * np.nanmax(p, axis=-1, keepdims=True))
    dev = np.where(good, xs / ref - 1, np.nan)
    worst = np.nanmax(np.abs(dev), axis=-1)
    med = np.nanmedian(dev, axis=-1)
    print("XSPEC binned / accurate table integral - 1, at table nodes")
    print(f"  bins with E^2N > {args.threshold:g} x peak; {args.nbins} bins {args.emin}-{args.emax} keV")
    for r in range(2):
        for l in range(2):
            w = worst[r, l]
            print(f"  rflag={r} lflag={l}: median-of-median {np.nanmedian(med[r, l]):+.2e}, "
                  f"max |dev| median {np.nanmedian(w):.2e}, 99th pct {np.nanpercentile(w, 99):.2e}, "
                  f"max {np.nanmax(w):.2e}")
    np.savez(out / "xspec_selfcheck_metrics.npz", worst=worst, med=med, eta=eta, spin=spin, incl=incl)
    return worst, med


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--table", default=None)
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "grid_comparison"))
    ap.add_argument("--mass", type=float, default=10.0)
    ap.add_argument("--mdot", type=float, default=1.0)
    ap.add_argument("--dist", type=float, default=10.0)
    ap.add_argument("--fcol", type=float, default=1.7)
    ap.add_argument("--emin", type=float, default=0.1)
    ap.add_argument("--emax", type=float, default=50.0)
    ap.add_argument("--nbins", type=int, default=200)
    ap.add_argument("--threshold", type=float, default=1e-3)
    args = ap.parse_args()
    if args.table is None:
        import xspectrampoline
        args.table = Path(xspectrampoline.get_HEADAS()) / "spectral" / "modelData" / "kerrbb.fits"
    if args.self_check:
        self_check(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
