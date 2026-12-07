#!/usr/bin/env python3
"""Parameter bias from fitting kerrbb spectra with kerrzbb, at every table node.

For each node of kerrbb's table the kerrbb spectrum is treated as the data and
kerrzbb as the model. The best-fit shift of kerrzbb's free parameters is found
in the linear approximation from kerrzbb's Jacobian:

    delta = (J^T W J)^-1 J^T W r,   r = N_kerrbb / N_kerrzbb - 1,  J = d ln N / d theta,

with W the photon-flux weights w ~ E N(E) of the table energies (uniform in
ln E) inside a band in E / E_pk (--band, default 0.1-3 E_pk, roughly
0.5-10 keV for a soft-state stellar-mass black hole). For Poisson data with C
counts in the band the covariance is (C J^T W J)^-1, so:

  bias          delta, in physical units (a; ln Mdot, i.e. fractional Mdot;
                inclination in degrees). Independent of the counts.
  bias / sigma  at C counts: delta sqrt(C) / sqrt(diag (J^T W J)^-1). Grows as
                sqrt(C); reported at --counts (default 1e7).
  misfit        C sum w (r - J delta)^2: the chi^2 the fit cannot remove,
                to compare with the scatter sqrt(2 N_bins) of chi^2 itself.

The scaling with M, Mdot, D and fcol only shifts the spectrum in energy and
normalisation, so with the band defined in E / E_pk the results hold for any
of them. kerrzbb is rescaled to kerrbb's kiloparsec (--kerrbb-kpc, as in
grid_comparison.py) so the known normalisation offset is not absorbed into
the parameters. Effective area is ignored.

Fit configurations (M, D, fcol and eta fixed throughout):
  a_mdot       spin and accretion rate free (continuum fitting with M, D, i known)
  a_mdot_incl  spin, accretion rate and inclination free

Outputs in --out-dir (default validation/fit_bias):
  fit_bias.npz          all per-node results (reused by --plot-only)
  fit_bias.csv          one row per node and configuration
  fit_bias_summary.png  |bias| against spin for each parameter and configuration
  fit_bias_a_rflag{r}.png
                        signed spin bias over (spin, incl), configuration a_mdot

Usage:
    zig build lib -Doptimize=ReleaseFast
    python validation/fit_bias.py [--table PATH] [--jobs N] [--band 0.1 3]
    python validation/fit_bias.py --plot-only
"""

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))
from grid_comparison import (HALF_WIDTH, NG, NS, NTH, default_table, load_table,  # noqa: E402
                             supported_spin)

KPC_IAU = 3.0856775814913673e21
# Jacobian columns as returned for free=("a", "incl", "mdot") (PARAMETERS order).
COLS = ("a", "incl", "mdot")
CONFIGS = {"a_mdot": ("a", "mdot"), "a_mdot_incl": ("a", "mdot", "incl")}
LABELS = {"a": r"$\delta a$", "mdot": r"$\delta \dot M / \dot M$", "incl": r"$\delta i$ (deg)"}
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
REDS = ["#fde0dd", "#f9b1aa", "#f07f75", "#dc3c3d", "#b02a2b", "#7f1d1e"]

_MODEL = None


def _init_worker():
    global _MODEL
    from kerrzbb import KerrzBB
    _MODEL = KerrzBB(n_threads=1)


def node_bias(energy, kbb, kz, jac, band):
    """Linearised fit of kerrzbb (kz, jac: d N / d COLS) to kerrbb (kbb) for each config."""
    p = energy**2 * kbb
    if not (np.isfinite(kz).all() and np.isfinite(jac).all() and (p > 0).any()):
        return None
    e_pk = energy[np.argmax(p)]
    sel = (kbb > 0) & (kz > 0) & (energy >= band[0] * e_pk) & (energy <= band[1] * e_pk)
    if sel.sum() < 5:
        return None
    w = energy[sel] * kbb[sel]
    w = w / w.sum()
    r = kbb[sel] / kz[sel] - 1
    jrel = jac[sel] / kz[sel, None]          # d ln N / d (a, incl, mdot); mdot = 1 -> d ln N / d ln mdot
    out = {"n_bins": int(sel.sum()), "norm_only": float(np.sum(w * (r - np.sum(w * r)) ** 2))}
    for name, free in CONFIGS.items():
        k = [COLS.index(f) for f in free]
        J = jrel[:, k]
        F = J.T @ (w[:, None] * J)
        Finv = np.linalg.inv(F)
        delta = Finv @ (J.T @ (w * r))
        resid = r - J @ delta
        out[name] = {"delta": dict(zip(free, delta)),
                     "sigma1": dict(zip(free, np.sqrt(np.diag(Finv)))),   # sigma x sqrt(counts)
                     "misfit": float(np.sum(w * resid**2))}                # chi^2 per count
    return out


def evaluate_spin(task):
    from kerrzbb import KerrzBBError
    rflag, lflag, ia, a, etas, incls, energy, face_on, kbb, scale, band = task
    edges = np.empty(2 * energy.size)
    edges[0::2] = energy * (1 - HALF_WIDTH)
    edges[1::2] = energy * (1 + HALF_WIDTH)
    width = edges[1::2] - edges[0::2]
    res = {}
    errors = []
    t0 = time.perf_counter()
    for ii, incl in enumerate(incls):
        incl_eval = incl if incl > 0 else face_on
        for ie, eta in enumerate(etas):
            try:
                flux, jac = _MODEL(edges, a=a, incl=incl_eval, mass=1.0, mdot=1.0, distance=1.0,
                                   eta=eta, fcol=1.0, norm=1.0, limb_darkening=bool(lflag),
                                   returning_radiation=bool(rflag), free=COLS)
            except KerrzBBError as err:
                errors.append((eta, incl, str(err)))
                continue
            kz = flux[0::2] / width * scale
            jc = jac[0::2] / width[:, None] * scale
            res[(ie, ii)] = node_bias(energy, kbb[ie, ii], kz, jc, band)
    return rflag, lflag, ia, res, errors, time.perf_counter() - t0


def empty_store():
    shape = (2, 2, NG, NTH, NS)
    st = {"done": np.zeros(shape, bool), "norm_only": np.full(shape, np.nan),
          "n_bins": np.zeros(shape, int)}
    for name, free in CONFIGS.items():
        st[f"{name}_misfit"] = np.full(shape, np.nan)
        for f in free:
            st[f"{name}_delta_{f}"] = np.full(shape, np.nan)
            st[f"{name}_sigma1_{f}"] = np.full(shape, np.nan)
    return st


def run(args, eta, spin, incl, energy, ref, st, cache):
    scale = (KPC_IAU / args.kerrbb_kpc) ** 2 if args.kerrbb_kpc > 0 else 1.0
    tasks = []
    for rflag in args.rflag:
        for lflag in args.lflag:
            for ia in range(NS):
                if not supported_spin(spin[ia]) or st["done"][rflag, lflag, :, :, ia].all():
                    continue
                kbb = ref[rflag, lflag][:, :, ia]          # [eta, incl, E]
                tasks.append((rflag, lflag, ia, float(spin[ia]), [float(e) for e in eta],
                              [float(i) for i in incl], energy, args.face_on_incl, kbb, scale,
                              tuple(args.band)))
    if not tasks:
        print("all nodes already evaluated")
        return
    tasks.sort(key=lambda t: (-t[0], -abs(t[3])))
    print(f"evaluating {len(tasks) * NG * NTH} spectra with Jacobians in {len(tasks)} tasks "
          f"on {args.jobs} processes")
    t_start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_worker) as pool:
        futures = [pool.submit(evaluate_spin, t) for t in tasks]
        for n, fut in enumerate(as_completed(futures), 1):
            rflag, lflag, ia, res, errors, secs = fut.result()
            for (ie, ii), o in res.items():
                idx = (rflag, lflag, ie, ii, ia)
                st["done"][idx] = True
                if o is None:
                    continue
                st["norm_only"][idx] = o["norm_only"]
                st["n_bins"][idx] = o["n_bins"]
                for name, free in CONFIGS.items():
                    st[f"{name}_misfit"][idx] = o[name]["misfit"]
                    for f in free:
                        st[f"{name}_delta_{f}"][idx] = o[name]["delta"][f]
                        st[f"{name}_sigma1_{f}"][idx] = o[name]["sigma1"][f]
            for e, i, msg in errors:
                print(f"  rflag={rflag} lflag={lflag} a={spin[ia]:+.4f} i={i:g} eta={e:g}: {msg}")
            el = time.perf_counter() - t_start
            print(f"  [{n}/{len(tasks)}] rflag={rflag} lflag={lflag} a={spin[ia]:+.4f} {secs:.1f} s; "
                  f"remaining ~{el / n * (len(tasks) - n) / 60:.1f} min", flush=True)
            if n % 20 == 0:
                np.savez_compressed(cache, **st, band=np.array(args.band))
    np.savez_compressed(cache, **st, band=np.array(args.band))


# ------------------------------------------------------------------ report


def bias_over_sigma(st, name, f, counts):
    return st[f"{name}_delta_{f}"] * np.sqrt(counts) / st[f"{name}_sigma1_{f}"]


def report(st, eta, spin, counts, n_bins_fit):
    for name, free in CONFIGS.items():
        print(f"\nconfiguration {name} (free: {', '.join(free)}); bias / sigma and misfit at "
              f"{counts:.0e} counts; misfit scatter sqrt(2 N) = {np.sqrt(2 * n_bins_fit):.0f} "
              f"for {n_bins_fit} bins")
        for r in (0, 1):
            for ie in range(NG):
                done = st["done"][r, :, ie]
                parts = []
                for f in free:
                    d = np.abs(st[f"{name}_delta_{f}"][r, :, ie][done])
                    bs = np.abs(bias_over_sigma(st, name, f, counts)[r, :, ie][done])
                    unit = " deg" if f == "incl" else ""
                    parts.append(f"|d{f}| median {np.nanmedian(d):.1e}{unit}, 95th "
                                 f"{np.nanpercentile(d, 95):.1e}{unit}, >1 sigma "
                                 f"{100 * np.nanmean(bs > 1):.0f}%")
                mis = st[f"{name}_misfit"][r, :, ie][done] * counts
                print(f"  rflag={r} eta={eta[ie]:g}: " + "; ".join(parts)
                      + f"; misfit chi^2 median {np.nanmedian(mis):.2g}, 95th "
                        f"{np.nanpercentile(mis, 95):.2g}")


def write_csv(path, st, eta, spin, incl, counts):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        head = ["config", "rflag", "lflag", "eta", "a", "incl_deg"]
        for f in COLS:
            head += [f"bias_{f}", f"sigma_{f}_at_counts", f"bias_over_sigma_{f}"]
        head += ["misfit_chi2_at_counts", "norm_only_chi2_at_counts"]
        w.writerow(head + [f"(counts = {counts:.3g})"])
        for name, free in CONFIGS.items():
            for idx in np.ndindex(*st["done"].shape):
                if not st["done"][idx] or not np.isfinite(st[f"{name}_misfit"][idx]):
                    continue
                r, l, ie, ii, ia = idx
                row = [name, r, l, f"{eta[ie]:g}", f"{spin[ia]:.6g}", f"{incl[ii]:g}"]
                for f in COLS:
                    if f in free:
                        d = st[f"{name}_delta_{f}"][idx]
                        s = st[f"{name}_sigma1_{f}"][idx] / np.sqrt(counts)
                        row += [f"{d:.4e}", f"{s:.4e}", f"{d / s:.4g}"]
                    else:
                        row += ["", "", ""]
                row += [f"{st[f'{name}_misfit'][idx] * counts:.4g}",
                        f"{st['norm_only'][idx] * counts:.4g}"]
                w.writerow(row)


# ------------------------------------------------------------------- plots


def plot_summary(path, st, eta, spin, counts):
    """Median and 95th percentile of |bias| over (lflag, incl) against spin."""
    import matplotlib.pyplot as plt

    rows = [("a_mdot", "a"), ("a_mdot", "mdot"), ("a_mdot_incl", "a"), ("a_mdot_incl", "mdot"),
            ("a_mdot_incl", "incl")]
    ies = [0, 1, NG - 1]
    colors = [BLUES[2], BLUES[4], BLUES[6]]
    xi = np.arange(NS)
    ticks = [k for k, a in enumerate(spin) if np.isclose(a, [-0.9, -0.5, 0.0, 0.5, 0.9043,
                                                              0.99029, 0.99825, 0.9999],
                                                         atol=5e-5).any()]
    fig, axes = plt.subplots(len(rows), 2, figsize=(10, 2.3 * len(rows) + 0.8), sharex=True,
                             sharey="row", constrained_layout=True)
    for row, (name, f) in enumerate(rows):
        for col, r in enumerate((0, 1)):
            ax = axes[row, col]
            for ie, c in zip(ies, colors):
                d = np.abs(st[f"{name}_delta_{f}"][r, :, ie])          # [lflag, incl, spin]
                d = d.reshape(-1, NS)
                ok = st["done"][r, :, ie].reshape(-1, NS)
                d = np.where(ok, d, np.nan)
                with np.errstate(all="ignore"):
                    med = np.nanmedian(d, 0)
                    p95 = np.nanpercentile(d, 95, 0)
                ax.plot(xi, med, color=c, lw=2, label=f"$\\eta$ = {eta[ie]:g}, median")
                ax.plot(xi, p95, color=c, lw=1, ls="--", label=f"$\\eta$ = {eta[ie]:g}, 95th")
            ax.set_yscale("log")
            ax.grid(axis="y", color="0.92", lw=0.6)
            ax.text(0.02, 0.92, f"rflag = {r}; free: {', '.join(CONFIGS[name])}",
                    transform=ax.transAxes, va="top", fontsize=8)
            if col == 0:
                ax.set_ylabel("|" + LABELS[f] + "|")
    for ax in axes[-1]:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{spin[k]:.4g}" for k in ticks], rotation=60, fontsize=7)
        ax.set_xlabel("a (table node)")
    axes[0, 1].legend(fontsize=7, ncol=3, loc="lower left", frameon=False)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_spin_bias(path, st, rflag, eta, spin, incl):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, SymLogNorm

    cmap = LinearSegmentedColormap.from_list("div", BLUES[::-1] + ["#efefef"] + REDS)
    cmap.set_bad("0.75")
    norm = SymLogNorm(linthresh=1e-4, vmin=-0.1, vmax=0.1, base=10)
    fig, axes = plt.subplots(2, NG, figsize=(3.2 * NG, 7.6), sharex=True, sharey=True,
                             constrained_layout=True)
    im = None
    for lflag in (0, 1):
        for ie in range(NG):
            ax = axes[lflag, ie]
            z = np.where(st["done"][rflag, lflag, ie], st["a_mdot_delta_a"][rflag, lflag, ie],
                         np.nan)
            im = ax.imshow(z, origin="lower", aspect="auto", norm=norm, cmap=cmap,
                           interpolation="nearest")
            ax.text(0.03, 0.97, f"lflag={lflag}, $\\eta$={eta[ie]:g}", transform=ax.transAxes,
                    va="top", fontsize=8, color="0.15",
                    bbox=dict(fc="white", ec="none", alpha=0.7, pad=1.5))
            if lflag == 1:
                ticks = list(range(0, NS, 5)) + [NS - 1]
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{spin[k]:.4g}" for k in ticks], rotation=90, fontsize=6)
                ax.set_xlabel("a (table node)")
            if ie == 0:
                ax.set_yticks(range(0, NTH, 2))
                ax.set_yticklabels([f"{incl[k]:g}" for k in range(0, NTH, 2)], fontsize=7)
                ax.set_ylabel("i (deg)")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, extend="both")
    cb.set_label(r"spin bias $a_{\rm kerrzbb} - a_{\rm kerrbb}$ (a, $\dot M$ free; symlog, "
                 r"linear within $\pm 10^{-4}$)")
    fig.text(0.5, -0.01, f"rflag = {rflag}. Red: kerrzbb fits a higher spin to kerrbb's spectrum. "
             "Grey: unsupported spin.", ha="center", fontsize=8)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--table", type=Path, default=default_table())
    ap.add_argument("--out-dir", type=Path, default=HERE / "fit_bias")
    ap.add_argument("--rflag", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--lflag", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--band", type=float, nargs=2, default=[0.1, 3.0], metavar=("LO", "HI"),
                    help="fit band in E / E_pk (E_pk: peak of E^2 N)")
    ap.add_argument("--counts", type=float, default=1e7,
                    help="total counts in the band for bias / sigma and the misfit chi^2")
    ap.add_argument("--fit-bins", type=int, default=400,
                    help="number of spectral bins, only for the sqrt(2 N) misfit reference")
    ap.add_argument("--kerrbb-kpc", type=float, default=3.085e21)
    ap.add_argument("--face-on-incl", type=float, default=0.1)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()

    if args.table is None or not Path(args.table).is_file():
        ap.error(f"kerrbb table not found ({args.table}); pass --table or set HEADAS")
    eta, spin, incl, energy, flux0 = load_table(args.table)
    ref = np.empty((2, 2, NG, NTH, NS, energy.size))
    for (r, l), f in flux0.items():
        ref[r, l] = f
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache = args.out_dir / "fit_bias.npz"
    if cache.is_file():
        c = np.load(cache)
        st = {k: c[k] for k in c.files if k != "band"}
        if not np.allclose(c["band"], args.band):
            if args.plot_only:
                ap.error(f"cache was made with --band {list(c['band'])}")
            print("band changed: recomputing")
            st = empty_store()
    else:
        st = empty_store()
    if not args.plot_only:
        run(args, eta, spin, incl, energy, ref, st, cache)

    report(st, eta, spin, args.counts, args.fit_bins)
    write_csv(args.out_dir / "fit_bias.csv", st, eta, spin, incl, args.counts)
    plot_summary(args.out_dir / "fit_bias_summary.png", st, eta, spin, args.counts)
    for r in args.rflag:
        plot_spin_bias(args.out_dir / f"fit_bias_a_rflag{r}.png", st, r, eta, spin, incl)
    print("wrote", args.out_dir)


if __name__ == "__main__":
    main()
