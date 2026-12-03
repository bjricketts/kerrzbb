#!/usr/bin/env python3
"""kerrzbb against XSPEC kerrbb, binned, at every node of kerrbb's table.

XSPEC kerrbb is called through xspectrampoline (see xspec_kerrbb.py). Each
node is also compared with an accurate bin integral of the same table, so the
binned residual splits into

    kerrzbb / XSPEC = (kerrzbb / table integral) x (table integral / XSPEC),

the second factor being XSPEC's own energy binning (runkbb's trapezoid rule).

Run `python validation/xspec_kerrbb.py --self-check` first: its cache
(xspec_selfcheck.npz, same --out-dir and physical parameters) supplies the
XSPEC and table-integral spectra. Nodes kerrzbb does not support (a = -1, 0)
are skipped; i = 0 is evaluated at --face-on-incl.

Outputs in --out-dir:
  binned_kerrzbb.npz            kerrzbb spectra (resumable cache)
  binned_summary_rflag{r}.png   max |kerrzbb/XSPEC - 1| and max |kerrzbb/table - 1|
                                over (spin, incl), per (lflag, eta)
  binned_spin_profile.png       median and max deviation against spin
  binned_where_rflag{r}.png     where in energy the max deviation (vs table) sits,
                                E_worst / E_pk, with E_pk the peak of E^2 N at that node
  binned_deviation_at_energy_rflag{r}.png
                                signed kerrzbb / table - 1 at E / E_pk = 0.1, 0.3, 1, 3
  binned_residual_vs_energy.png percentiles over all nodes of kerrzbb / table - 1
                                against E / E_pk, with the median against XSPEC
  binned_eta_inclination.png    eta > 0 diagnostic: deviation and smoothness across
                                inclination nodes at one spin (--diag-spin)

Usage:
    python validation/binned_comparison.py [--rflag 0 1] [--plot-only]
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))

A_MIN, A_MAX = 1e-3, 0.9999


def evaluate(args, d, cache):
    from kerrzbb import KerrzBB
    eta, spin, incl, edges = d["eta"], d["spin"], d["incl"], d["edges"]
    shape = d["done"].shape
    if cache.exists():
        c = np.load(cache)
        kz, done = c["kz"], c["done"]
    else:
        kz = np.full(shape + (edges.size - 1,), np.nan)
        done = np.zeros(shape, bool)
    # one model per lflag so the returning-radiation kernel (keyed on a, lflag)
    # and the image (keyed on a, i) stay cached through the inner loops
    models = [KerrzBB(n_threads=args.threads), KerrzBB(n_threads=args.threads)]
    phys = dict(mass=args.mass, mdot=args.mdot, distance=args.dist, fcol=args.fcol)
    t0, n = time.time(), 0
    for ia, a in enumerate(spin):
        if not (A_MIN <= abs(a) <= A_MAX):
            continue
        for ii, i in enumerate(incl):
            i_eval = args.face_on_incl if i == 0 else i
            for l in (0, 1):
                for r in args.rflag:
                    for ie, e in enumerate(eta):
                        if done[r, l, ie, ia, ii]:
                            continue
                        kz[r, l, ie, ia, ii] = models[l](
                            edges, a=float(a), incl=float(i_eval), eta=float(e),
                            limb_darkening=bool(l), returning_radiation=bool(r), **phys)
                        done[r, l, ie, ia, ii] = True
                        n += 1
        np.savez(cache, kz=kz, done=done)
        print(f"a={a:+.4f} done, {n} spectra, {time.time() - t0:.0f} s", flush=True)
    return kz, done


def deviations(d, kz, done, threshold):
    edges = d["edges"]
    emid = np.sqrt(edges[1:] * edges[:-1])
    ref, xs = d["ref"], d["xs"]
    p = emid**2 * ref / np.diff(edges)
    good = (ref > 0) & (p > threshold * np.nanmax(p, axis=-1, keepdims=True)) & done[..., None]

    def worst(num, den):
        dev = np.where(good, num / den - 1, np.nan)
        k = np.nanargmax(np.where(np.isnan(dev), -1, np.abs(dev)), axis=-1)
        w = np.take_along_axis(dev, k[..., None], -1)[..., 0]
        return np.where(done, w, np.nan), np.where(done, np.nanmedian(dev, axis=-1), np.nan)

    return worst(kz, xs), worst(kz, ref), worst(ref, xs)


def plot(args, d, kz, done, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    eta, spin, incl = d["eta"], d["spin"], d["incl"]
    (w_xs, m_xs), (w_tb, m_tb), (w_bin, m_bin) = deviations(d, kz, done, args.threshold)
    np.savez(out / "binned_metrics.npz", worst_xspec=w_xs, median_xspec=m_xs,
             worst_table=w_tb, median_table=m_tb, worst_binning=w_bin, eta=eta, spin=spin, incl=incl)

    for r in args.rflag:
        if not done[r].any():
            continue
        fig, axes = plt.subplots(4, eta.size, figsize=(2.6 * eta.size, 10), sharex=True, sharey=True,
                                 constrained_layout=True)
        norm = LogNorm(1e-4, 1e-1)
        xi = np.arange(spin.size)
        for l in (0, 1):
            for row, (w, lab) in enumerate([(w_xs, "XSPEC"), (w_tb, "table")]):
                for ie in range(eta.size):
                    ax = axes[2 * l + row, ie]
                    im = ax.pcolormesh(xi, incl, np.abs(w[r, l, ie]).T, norm=norm, cmap="viridis",
                                       shading="nearest")
                    if ie == 0:
                        ax.set_ylabel(f"lflag={l}, vs {lab}\ni (deg)")
                    if 2 * l + row == 0:
                        ax.text(0.03, 0.92, f"$\\eta$={eta[ie]:.1f}", transform=ax.transAxes,
                                color="w", fontsize=9)
        ticks = [k for k, a in enumerate(spin) if np.isclose(a, [-0.9, -0.5, 0.0, 0.5, 0.9043, 0.99029,
                                                                  0.99825, 0.9999], atol=5e-5).any()]
        for ax in axes[-1]:
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{spin[k]:.4g}" for k in ticks], rotation=70, fontsize=7)
            ax.set_xlabel("a (table node index)")
        fig.colorbar(im, ax=axes, shrink=0.6,
                     label=f"max |kerrzbb/ref - 1| where $E^2N$ > {args.threshold:g} peak")
        fig.savefig(out / f"binned_summary_rflag{r}.png", dpi=130)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, constrained_layout=True)
    xi = np.arange(spin.size)
    for r in args.rflag:
        for l in (0, 1):
            ax = axes[r, l] if len(args.rflag) > 1 else axes[0, l]
            for ie, c in zip([0, eta.size - 1], ["C0", "C3"]):
                sel = (slice(None),) if False else ()
                med = np.nanmedian(m_xs[r, l, ie], axis=-1)
                mx = np.nanmax(np.abs(w_xs[r, l, ie]), axis=-1)
                ax.plot(xi, np.abs(med), c=c, ls="-", label=f"$\\eta$={eta[ie]:.0f}: |median dev| (median over i)")
                ax.plot(xi, mx, c=c, ls=":", label=f"$\\eta$={eta[ie]:.0f}: max |dev| over i")
            ax.plot(xi, np.nanmax(np.abs(w_bin[r, l, 0]), axis=-1), c="0.5", lw=1,
                    label="XSPEC binning alone (max)")
            ax.set_yscale("log")
            ax.set_ylim(1e-5, 0.3)
            ax.text(0.02, 0.92, f"rflag={r}, lflag={l}", transform=ax.transAxes)
            ax.set_ylabel("|kerrzbb / XSPEC - 1|")
    ticks = [k for k, a in enumerate(spin) if np.isclose(a, [-0.9, 0.0, 0.5, 0.9043, 0.99029, 0.99825, 0.9999],
                                                         atol=5e-5).any()]
    for ax in axes[-1]:
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{spin[k]:.4g}" for k in ticks], rotation=60, fontsize=8)
        ax.set_xlabel("a (table node index)")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.savefig(out / "binned_spin_profile.png", dpi=130)
    plt.close(fig)

    # eta > 0 diagnostic: kerrzbb / table - 1 against inclination at one spin,
    # several energies and eta. Node-to-node structure with the same sign for
    # every eta points at the table; kerrzbb is smooth in i by construction.
    edges = d["edges"]
    emid = np.sqrt(edges[1:] * edges[:-1])
    ia = int(np.argmin(np.abs(spin - args.diag_spin)))
    if done[0, 0, :, ia].all():
        ref = d["ref"]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        p0 = emid**2 * ref[0, 0, 0, ia, 12]
        e_pk = emid[np.argmax(p0)]
        for ie, ls in zip([0, 1, 3, eta.size - 1], ["-", "--", "-.", ":"]):
            for f, c in zip([1, 2, 4], ["C0", "C1", "C3"]):
                j = int(np.argmin(np.abs(emid - f * e_pk)))
                axes[0].plot(incl, kz[0, 0, ie, ia, :, j] / ref[0, 0, ie, ia, :, j] - 1, c=c, ls=ls, marker=".",
                             label=f"$\\eta$={eta[ie]:.1f}, E={f}$E_{{pk}}$" if ie in (0, eta.size - 1) or f == 1 else None)
        axes[0].set_xlabel("i (deg)")
        axes[0].set_ylabel(f"kerrzbb / table integral $-$ 1  (a = {spin[ia]:.4g})")
        axes[0].legend(fontsize=7, ncol=2)
        j = int(np.argmin(np.abs(emid - 2 * e_pk)))
        for ie, c in zip([0, eta.size - 1], ["C0", "C3"]):
            for arr, ls, lab in [(ref, "-", "table"), (kz, "--", "kerrzbb")]:
                y = np.log(arr[0, 0, ie, ia, :, j])
                axes[1].plot(incl[1:-1], np.diff(y, 2), c=c, ls=ls, marker=".", label=f"{lab}, $\\eta$={eta[ie]:.0f}")
        axes[1].set_xlabel("i (deg)")
        axes[1].set_ylabel(r"$\Delta^2_i \ln N$ at $E = 2E_{\rm pk}$")
        axes[1].legend(fontsize=8)
        fig.savefig(out / "binned_eta_inclination.png", dpi=130)
        plt.close(fig)

    for r in args.rflag:
        for l in (0, 1):
            for ie in (0, eta.size - 1):
                w = np.abs(w_xs[r, l, ie])
                print(f"rflag={r} lflag={l} eta={eta[ie]:.1f}: max|dev| vs XSPEC median {np.nanmedian(w):.2e}, "
                      f"max {np.nanmax(w):.2e}; vs table median {np.nanmedian(np.abs(w_tb[r, l, ie])):.2e}")


def plot_where(args, d, kz, done, out):
    """Where in energy the deviations sit, relative to each node's E^2 N peak E_pk."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import SymLogNorm, TwoSlopeNorm

    eta, spin, incl, edges = d["eta"], d["spin"], d["incl"], d["edges"]
    emid = np.sqrt(edges[1:] * edges[:-1])
    ref, xs = d["ref"], d["xs"]
    p = emid**2 * ref / np.diff(edges)
    pmax = np.nanmax(p, axis=-1, keepdims=True)
    e_pk = emid[np.nanargmax(np.where(np.isfinite(p), p, -1), axis=-1)]
    good = (ref > 0) & (p > args.threshold * pmax) & done[..., None]
    x = emid / e_pk[..., None]
    dev_tb = np.where(good, kz / ref - 1, np.nan)        # kerrzbb / accurate table integral - 1
    dev_xs = np.where(good, kz / xs - 1, np.nan)         # kerrzbb / XSPEC - 1

    xi = np.arange(spin.size)
    ticks = [k for k, a in enumerate(spin) if np.isclose(a, [-0.9, -0.5, 0.0, 0.5, 0.9043, 0.99029,
                                                              0.99825, 0.9999], atol=5e-5).any()]

    def spin_axis(axes):
        for ax in axes:
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{spin[k]:.4g}" for k in ticks], rotation=70, fontsize=7)
            ax.set_xlabel("a (table node index)")

    # 1. location of the worst deviation (vs table), E_worst / E_pk
    k = np.nanargmax(np.where(np.isnan(dev_tb), -1, np.abs(dev_tb)), axis=-1)
    loc = np.where(done, np.take_along_axis(x, k[..., None], -1)[..., 0], np.nan)
    val = np.where(done, np.take_along_axis(dev_tb, k[..., None], -1)[..., 0], np.nan)
    lo = np.nanmedian(np.where(good, x, np.nan).min(-1)[done])
    hi = np.nanmedian(np.where(good, x, np.nan).max(-1)[done])
    norm = TwoSlopeNorm(0.0, np.log10(lo), np.log10(hi))
    for r in args.rflag:
        if not done[r].any():
            continue
        fig, axes = plt.subplots(2, eta.size, figsize=(2.6 * eta.size, 5.6), sharex=True, sharey=True,
                                 constrained_layout=True)
        for l in (0, 1):
            for ie in range(eta.size):
                ax = axes[l, ie]
                ax.set_facecolor("0.85")
                im = ax.pcolormesh(xi, incl, np.log10(loc[r, l, ie]).T, norm=norm, cmap="RdBu_r",
                                   shading="nearest")
                small = np.abs(val[r, l, ie]) < args.where_floor
                ax.contourf(xi, incl, small.T.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"])
                if ie == 0:
                    ax.set_ylabel(f"lflag={l}\ni (deg)")
                if l == 0:
                    ax.text(0.03, 0.92, f"$\\eta$={eta[ie]:.1f}", transform=ax.transAxes, fontsize=9)
        spin_axis(axes[-1])
        fig.colorbar(im, ax=axes, shrink=0.8, label=r"$\log_{10}(E_{\rm worst}/E_{\rm pk})$, kerrzbb vs table")
        fig.text(0.5, -0.02, f"rflag = {r}. Energies searched: $E^2N$ > {args.threshold:g} peak "
                 f"(median {lo:.2g}-{hi:.2g} $E_{{\\rm pk}}$; dark red = top of that window). "
                 f"Hatched: max |dev| < {args.where_floor:g}, location not meaningful.",
                 ha="center", fontsize=8)
        fig.savefig(out / f"binned_where_rflag{r}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    # 2. signed deviation at fixed E / E_pk (vs table), lflag = 0
    targets = [0.1, 0.3, 1.0, 3.0]   # the 0.1-50 keV band rarely reaches lower in E / E_pk
    lx = np.log(x)

    def at(dev, lxs, t):
        o = np.full(dev.shape[:-1], np.nan)
        for idx in np.ndindex(*dev.shape[:-1]):
            y, xx = dev[idx], lxs[idx]
            ok = np.isfinite(y)
            if ok.sum() > 2 and xx[ok][0] <= np.log(t) <= xx[ok][-1]:
                o[idx] = np.interp(np.log(t), xx[ok], y[ok])
        return o

    for r in args.rflag:
        if not done[r].any():
            continue
        fig, axes = plt.subplots(len(targets), eta.size, figsize=(2.6 * eta.size, 2.5 * len(targets) + 0.6),
                                 sharex=True, sharey=True, constrained_layout=True)
        snorm = SymLogNorm(linthresh=1e-3, vmin=-0.1, vmax=0.1, base=10)
        for row, t in enumerate(targets):
            v = at(dev_tb[r, 0], lx[r, 0], t)
            for ie in range(eta.size):
                ax = axes[row, ie]
                ax.set_facecolor("0.85")
                im = ax.pcolormesh(xi, incl, v[ie].T, norm=snorm, cmap="RdBu_r", shading="nearest")
                if ie == 0:
                    ax.set_ylabel(f"E = {t:g} $E_{{\\rm pk}}$\ni (deg)")
                if row == 0:
                    ax.text(0.03, 0.92, f"$\\eta$={eta[ie]:.1f}", transform=ax.transAxes, fontsize=9)
        spin_axis(axes[-1])
        fig.colorbar(im, ax=axes, shrink=0.6, label="kerrzbb / table $-$ 1 (symlog; linear within $\\pm$0.1%)")
        fig.text(0.5, -0.01, f"rflag = {r}, lflag = 0 (lflag = 1 is similar).  Grey: unsupported spin, or "
                 f"energy outside the $E^2N$ > {args.threshold:g} peak window.", ha="center", fontsize=8)
        fig.savefig(out / f"binned_deviation_at_energy_rflag{r}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)

    # 3. distribution over all nodes against E / E_pk (vs table), XSPEC median for reference
    xb = np.geomspace(lo / 1.5, hi * 1.2, 61)
    xc = np.sqrt(xb[1:] * xb[:-1])
    ies = [0, 1, eta.size - 1]

    def bands(X, Y):
        ok = np.isfinite(Y)
        X, Y = X[ok], Y[ok]
        b = np.digitize(X, xb) - 1
        q = np.full((xc.size, 5), np.nan)
        for kk in range(xc.size):
            y = Y[b == kk]
            if y.size > 200:
                q[kk] = np.percentile(y, [0.5, 16, 50, 84, 99.5])
        return q

    fig, axes = plt.subplots(len(args.rflag), len(ies), figsize=(4.2 * len(ies), 3.3 * len(args.rflag)),
                             sharex=True, sharey="row", constrained_layout=True, squeeze=False)
    for row, r in enumerate(args.rflag):
        for col, ie in enumerate(ies):
            ax = axes[row, col]
            q = bands(x[r, :, ie].ravel(), dev_tb[r, :, ie].ravel())
            ax.fill_between(xc, 100 * q[:, 0], 100 * q[:, 4], color="C3", alpha=0.15, lw=0, label="0.5-99.5%")
            ax.fill_between(xc, 100 * q[:, 1], 100 * q[:, 3], color="C3", alpha=0.4, lw=0, label="16-84%")
            ax.plot(xc, 100 * q[:, 2], c="C3", lw=1.4, label="median, vs table")
            qx = bands(x[r, :, ie].ravel(), dev_xs[r, :, ie].ravel())
            ax.plot(xc, 100 * qx[:, 2], c="C0", lw=1.0, ls="--", label="median, vs XSPEC")
            ax.axhline(0, c="k", lw=0.5)
            ax.axvline(1, c="0.5", lw=0.5, ls=":")
            ax.set_xscale("log")
            ax.set_yscale("symlog", linthresh=0.1)
            ax.axhspan(-0.1, 0.1, color="0.5", alpha=0.07, lw=0)
            ax.text(0.03, 0.92, f"rflag={r}, $\\eta$={eta[ie]:.1f}", transform=ax.transAxes, fontsize=9)
            if col == 0:
                ax.set_ylabel("kerrzbb / ref $-$ 1 (%)")
            if row == len(args.rflag) - 1:
                ax.set_xlabel(r"$E / E_{\rm pk}$  ($E_{\rm pk}$: peak of $E^2N$ at each node)")
    axes[0, 0].legend(fontsize=7, loc="lower left", title="both lflag, all supported (a, i)\nshaded: linear part of the symlog axis (|dev| < 0.1%);\ncurves bend at its edges", title_fontsize=7)
    fig.savefig(out / "binned_residual_vs_energy.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(HERE / "grid_comparison"))
    ap.add_argument("--rflag", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--mass", type=float, default=10.0)
    ap.add_argument("--mdot", type=float, default=1.0)
    ap.add_argument("--dist", type=float, default=10.0)
    ap.add_argument("--fcol", type=float, default=1.7)
    ap.add_argument("--face-on-incl", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--where-floor", type=float, default=2e-3,
                    help="hatch nodes whose max |deviation| is below this in binned_where_rflag*.png")
    ap.add_argument("--diag-spin", type=float, default=0.5, help="spin for binned_eta_inclination.png")
    args = ap.parse_args()

    out = Path(args.out_dir)
    sc = out / "xspec_selfcheck.npz"
    if not sc.exists():
        raise SystemExit(f"{sc} not found: run xspec_kerrbb.py --self-check --out-dir {out} first")
    d = dict(np.load(sc))
    cache = out / "binned_kerrzbb.npz"
    if args.plot_only:
        c = np.load(cache)
        kz, done = c["kz"], c["done"]
    else:
        kz, done = evaluate(args, d, cache)
    plot(args, d, kz, done, out)
    plot_where(args, d, kz, done, out)


if __name__ == "__main__":
    main()
