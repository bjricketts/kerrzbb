#!/usr/bin/env python3
"""kerrzbb against XSPEC kerrbb at every node of kerrbb's table.

kerrbb's table (kerrbb.fits) holds the differential photon spectrum FLUX0 for
M = 1 M_sun, Mdd = 1e18 g/s, D = 1 kpc and fcol = 1 on a grid of
6 eta x 46 spins x 18 inclinations x 601 energies, once for each (rflag, lflag)
(see kerrbb_table_extract.py). This script evaluates kerrzbb at every one of
those nodes, with the same parameters, so the comparison involves no
interpolation in (a, i, eta) on the kerrbb side.

kerrzbb returns photon fluxes per bin, so N(E) at a table energy E is taken
from a bin [E(1 - h), E(1 + h)] with h = 1e-4. The bin average differs from
N(E) by O(h^2), about 1e-8.

Nodes kerrzbb does not support are handled as follows:
  a = 0 and a = -1 (|a| < 1e-3 or |a| > 0.9999): skipped, shown as grey;
  i = 0: evaluated at i = 0.1 deg (--face-on-incl); cos i differs by 1.5e-6.

Outputs, in --out-dir (default validation/grid_comparison):
  grid_kerrzbb.npz   all spectra (both models) and the grids; reused on the
                     next run so plots can be redone with --plot-only
  metrics.csv        per node: largest deviation where E^2 N > threshold x
                     peak, the energy where it occurs, and the photon-flux
                     ratio over the same energies
  summary_rflag{r}.png
                     heatmaps of the largest deviation over (spin, incl),
                     one panel per (lflag, eta)
  nodes/rflag{r}_lflag{l}_eta{eta}.pdf
                     one page per inclination, one panel per spin, showing
                     kerrzbb / kerrbb - 1 against energy

Usage:
    zig build lib -Doptimize=ReleaseFast
    python validation/grid_comparison.py [--table PATH] [--rflag 0 1] [--jobs N]
    python validation/grid_comparison.py --plot-only

The table defaults to $HEADAS/../spectral/modelData/kerrbb.fits. Evaluation
runs in parallel over spins (one process per core, one thread each). A full run
of both rflag values is about 20,000 spectra; quick subsets can be selected
with --spin-index, --incl-index and --eta-index (0-based, see --list).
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
REPO = HERE.parent
sys.path.insert(0, str(REPO / "python"))
sys.path.insert(0, str(HERE))
from kerrbb_table_extract import COLUMNS, NENER, NG, NS, NTH, read_hdus  # noqa: E402

A_MIN, A_MAX = 1e-3, 0.9999
HALF_WIDTH = 1e-4


# ---------------------------------------------------------------- table


def default_table():
    headas = os.environ.get("HEADAS")
    if headas:
        return Path(headas).parent / "spectral" / "modelData" / "kerrbb.fits"
    return None


def load_table(path):
    """Grids and FLUX0 as {(rflag, lflag): array[eta, incl, spin, energy]}."""
    hdus = read_hdus(path)
    grid = np.frombuffer(hdus[1][1], dtype=">f4").reshape(4, 601)
    eta, spin, incl, energy = grid[0, :NG], grid[1, :NS], grid[2, :NTH], grid[3, :NENER]
    rows = np.frombuffer(hdus[2][1], dtype=">f4").reshape(-1, 4)
    flux0 = {}
    for key, col in COLUMNS.items():
        # Fortran order FLUX0(NS, NTH, NG, NENER) -> [eta, incl, spin, energy]
        a = rows[:, col].reshape((NENER, NG, NTH, NS))
        flux0[key] = np.transpose(a, (1, 2, 3, 0)).astype(np.float64)
    return (eta.astype(float), spin.astype(float), incl.astype(float),
            energy.astype(float), flux0)


def supported_spin(a):
    return A_MIN <= abs(a) <= A_MAX


# ------------------------------------------------------------ evaluation

_MODEL = None


def _init_worker():
    global _MODEL
    from kerrzbb import KerrzBB
    _MODEL = KerrzBB(n_threads=1)


def evaluate_spin(task):
    """kerrzbb N(E) for one (rflag, lflag, spin) over all requested (eta, incl)."""
    from kerrzbb import KerrzBBError
    rflag, lflag, ia, a, etas, incls, energy, face_on = task
    edges = np.empty(2 * energy.size)
    edges[0::2] = energy * (1 - HALF_WIDTH)
    edges[1::2] = energy * (1 + HALF_WIDTH)
    width = edges[1::2] - edges[0::2]
    out = np.full((len(etas), len(incls), energy.size), np.nan)
    errors = []
    t0 = time.perf_counter()
    # incl outer, eta inner: the ray tracing is cached on (a, i) and the
    # returning-radiation kernel on (a, lflag), so eta changes reuse both.
    for ii, incl in enumerate(incls):
        incl_eval = incl if incl > 0 else face_on
        for ie, eta in enumerate(etas):
            try:
                flux = _MODEL(edges, a=a, incl=incl_eval, mass=1.0, mdot=1.0,
                              distance=1.0, eta=eta, fcol=1.0, norm=1.0,
                              limb_darkening=bool(lflag),
                              returning_radiation=bool(rflag))
                out[ie, ii] = flux[0::2] / width
            except KerrzBBError as err:
                errors.append((eta, incl, str(err)))
    return rflag, lflag, ia, out, errors, time.perf_counter() - t0


def run(args, eta, spin, incl, energy, results, done, cache_path, ref):
    ie_sel = args.eta_index or list(range(NG))
    ii_sel = args.incl_index or list(range(NTH))
    ia_sel = args.spin_index or list(range(NS))
    tasks = []
    for rflag in args.rflag:
        for lflag in args.lflag:
            for ia in ia_sel:
                if not supported_spin(spin[ia]):
                    continue
                need = ~done[rflag, lflag][np.ix_(ie_sel, ii_sel, [ia])].all()
                if need or args.recompute:
                    tasks.append((rflag, lflag, ia, float(spin[ia]),
                                  [float(eta[k]) for k in ie_sel],
                                  [float(incl[k]) for k in ii_sel], energy,
                                  args.face_on_incl))
    if not tasks:
        print("all requested nodes already evaluated (use --recompute to redo)")
        return
    # Expensive tasks first (returning radiation, high spin).
    tasks.sort(key=lambda t: (-t[0], -abs(t[3])))
    n_spectra = len(tasks) * len(ie_sel) * len(ii_sel)
    print(f"evaluating {n_spectra} spectra in {len(tasks)} tasks on {args.jobs} processes")
    t_start = time.perf_counter()
    n_done = 0
    with ProcessPoolExecutor(max_workers=args.jobs, initializer=_init_worker) as pool:
        futures = [pool.submit(evaluate_spin, t) for t in tasks]
        for fut in as_completed(futures):
            rflag, lflag, ia, out, errors, secs = fut.result()
            for k, ie in enumerate(ie_sel):
                for m, ii in enumerate(ii_sel):
                    results[rflag, lflag, ie, ii, ia] = out[k, m]
                    done[rflag, lflag, ie, ii, ia] = True
            for e, i, msg in errors:
                print(f"  rflag={rflag} lflag={lflag} a={spin[ia]:+.4f} i={i:g} eta={e:g}: {msg}")
            n_done += 1
            elapsed = time.perf_counter() - t_start
            eta_s = elapsed / n_done * (len(tasks) - n_done)
            print(f"  [{n_done}/{len(tasks)}] rflag={rflag} lflag={lflag} a={spin[ia]:+.4f}"
                  f" {secs:.1f} s; elapsed {elapsed / 60:.1f} min, remaining ~{eta_s / 60:.1f} min",
                  flush=True)
            if n_done % 20 == 0:
                save(cache_path, eta, spin, incl, energy, ref, results, done)
    save(cache_path, eta, spin, incl, energy, ref, results, done)


def save(path, eta, spin, incl, energy, ref, results, done):
    np.savez_compressed(path, eta=eta, spin=spin, incl=incl, energy=energy,
                        kerrbb=ref, kerrzbb=results, done=done)


# --------------------------------------------------------------- metrics


def node_metrics(energy, ref, ours, threshold):
    """Largest |ratio - 1| and photon-flux ratio where E^2 N_ref > threshold x peak."""
    p = energy**2 * ref
    good = np.isfinite(ours) & (ref > 0) & (p > threshold * np.nanmax(p))
    if not good.any() or not np.isfinite(ours[good]).all():
        return np.nan, np.nan, np.nan
    dev = ours[good] / ref[good] - 1
    k = np.argmax(np.abs(dev))
    # Log-spaced energies: N E d(ln E) sums to the photon flux.
    ratio = np.sum(ours[good] * energy[good]) / np.sum(ref[good] * energy[good])
    return dev[k], energy[good][k], ratio


def all_metrics(eta, spin, incl, energy, ref, results, done, threshold):
    shape = results.shape[:-1]
    worst = np.full(shape, np.nan)
    worst_e = np.full(shape, np.nan)
    ratio = np.full(shape, np.nan)
    for idx in np.ndindex(*shape):
        if done[idx]:
            r, l = idx[0], idx[1]
            worst[idx], worst_e[idx], ratio[idx] = node_metrics(
                energy, ref[r, l][idx[2:]], results[idx], threshold)
    return worst, worst_e, ratio


def write_csv(path, eta, spin, incl, done, worst, worst_e, ratio):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["rflag", "lflag", "eta", "a", "incl_deg", "max_dev", "E_at_max_keV",
                    "flux_ratio"])
        for idx in np.ndindex(*worst.shape):
            if not done[idx]:
                continue
            r, l, ie, ii, ia = idx
            w.writerow([r, l, f"{eta[ie]:g}", f"{spin[ia]:.6g}", f"{incl[ii]:g}",
                        f"{worst[idx]:.4e}", f"{worst_e[idx]:.4g}", f"{ratio[idx]:.6f}"])


# ----------------------------------------------------------------- plots


def plot_summary(path, rflag, eta, spin, incl, worst, done, threshold):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    fig, axes = plt.subplots(2, NG, figsize=(3.2 * NG, 7.6), sharex=True, sharey=True)
    norm = LogNorm(1e-5, 1e-1)
    cmap = plt.get_cmap("viridis").copy()
    cmap.set_bad("0.85")
    im = None
    for lflag in (0, 1):
        for ie in range(NG):
            ax = axes[lflag, ie]
            z = np.abs(worst[rflag, lflag, ie])  # [incl, spin]
            z = np.where(done[rflag, lflag, ie], z, np.nan)
            im = ax.imshow(z, origin="lower", aspect="auto", norm=norm, cmap=cmap,
                           interpolation="nearest")
            ax.set_title(f"lflag={lflag}, eta={eta[ie]:g}", fontsize=9)
            if lflag == 1:
                ticks = list(range(0, NS, 5)) + [NS - 1]
                ax.set_xticks(ticks)
                ax.set_xticklabels([f"{spin[k]:.4g}" for k in ticks], rotation=90, fontsize=6)
                ax.set_xlabel("a (table node)")
            if ie == 0:
                ax.set_yticks(range(0, NTH, 2))
                ax.set_yticklabels([f"{incl[k]:g}" for k in range(0, NTH, 2)], fontsize=7)
                ax.set_ylabel("i (deg)")
    fig.colorbar(im, ax=axes, shrink=0.8,
                 label=f"max |kerrzbb/kerrbb - 1| where $E^2N$ > {threshold:g} peak")
    fig.suptitle(f"kerrzbb vs kerrbb table nodes, rflag = {rflag} (grey: not evaluated)")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_nodes(path, rflag, lflag, ie, eta, spin, incl, energy, ref, results, done,
               worst, threshold, face_on):
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    cols, rows = 8, 6
    with PdfPages(path) as pdf:
        for ii in range(NTH):
            if not done[rflag, lflag, ie, ii].any():
                continue
            fig, axes = plt.subplots(rows, cols, figsize=(17, 11), sharex=True)
            # Common energy range: where any evaluated node has E^2 N > 1e-6 peak.
            page_ref = ref[rflag, lflag, ie, ii]
            page_p = energy**2 * page_ref
            seen = (page_p > 1e-6 * page_p.max(axis=1, keepdims=True)) & (page_ref > 0)
            seen &= done[rflag, lflag, ie, ii][:, None]
            e_any = energy[seen.any(axis=0)] if seen.any() else energy
            page_worst = np.nanmax(np.abs(worst[rflag, lflag, ie, ii]))
            lim = max(1e-3, 1.3 * page_worst) if np.isfinite(page_worst) else 1e-2
            for ia in range(rows * cols):
                ax = axes.flat[ia]
                if ia >= NS:
                    ax.axis("off")
                    continue
                r = ref[rflag, lflag, ie, ii, ia]
                p = energy**2 * r
                ax.set_xscale("log")
                ax.set_ylim(-lim, lim)
                ax.axhline(0, color="k", lw=0.4)
                title = f"a={spin[ia]:+.6g}"
                if not done[rflag, lflag, ie, ii, ia]:
                    reason = "not supported" if not supported_spin(spin[ia]) else "not evaluated"
                    ax.text(0.5, 0.5, reason, transform=ax.transAxes, ha="center",
                            va="center", fontsize=7, color="0.4")
                    ax.set_title(title, fontsize=7)
                    continue
                o = results[rflag, lflag, ie, ii, ia]
                show = (r > 0) & (p > 1e-6 * p.max()) & np.isfinite(o)
                main = show & (p > threshold * p.max())
                dev = np.where(show, o / np.where(r > 0, r, 1) - 1, np.nan)
                ax.plot(energy, np.where(show & ~main, dev, np.nan), color="0.6", lw=0.8)
                ax.plot(energy, np.where(main, dev, np.nan), color="C0", lw=0.9)
                # Spectral shape for orientation.
                tw = ax.twinx()
                tw.loglog(energy[show], p[show] / p.max(), color="C1", lw=0.6, alpha=0.6)
                tw.set_ylim(1e-6, 3)
                tw.set_yticks([])
                w = worst[rflag, lflag, ie, ii, ia]
                ax.set_title(f"{title}  max {w:+.1e}", fontsize=7)
                ax.tick_params(labelsize=6)
            axes.flat[0].set_xlim(e_any.min(), e_any.max())
            i_label = f"{incl[ii]:g}" + (f" (evaluated at {face_on:g})" if incl[ii] == 0 else "")
            fig.suptitle(
                f"kerrzbb / kerrbb - 1 at table nodes: rflag={rflag}, lflag={lflag}, "
                f"eta={eta[ie]:g}, i={i_label} deg.  Blue: $E^2N$ > {threshold:g} peak; "
                f"grey: down to 1e-6 peak; orange: $E^2N$/peak (right, log). x: E (keV)",
                fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.97))
            pdf.savefig(fig)
            plt.close(fig)


# ------------------------------------------------------------------ main


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=default_table())
    parser.add_argument("--out-dir", type=Path, default=HERE / "grid_comparison")
    parser.add_argument("--rflag", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--lflag", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--spin-index", type=int, nargs="+")
    parser.add_argument("--incl-index", type=int, nargs="+")
    parser.add_argument("--eta-index", type=int, nargs="+")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--face-on-incl", type=float, default=0.1,
                        help="inclination (deg) used for the i = 0 nodes")
    parser.add_argument("--threshold", type=float, default=1e-3,
                        help="metrics use energies where E^2 N > threshold x peak")
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--no-node-plots", action="store_true",
                        help="skip the per-node PDFs (summaries and CSV only)")
    parser.add_argument("--list", action="store_true", help="print the grid and exit")
    args = parser.parse_args()

    if args.table is None or not Path(args.table).is_file():
        parser.error(f"kerrbb table not found ({args.table}); pass --table or set HEADAS")
    eta, spin, incl, energy, flux0 = load_table(args.table)
    if args.list:
        for name, g in (("eta", eta), ("spin", spin), ("incl", incl)):
            print(f"{name}:", ", ".join(f"{k}:{v:.6g}" for k, v in enumerate(g)))
        return

    ref = np.empty((2, 2, NG, NTH, NS, NENER))
    for (r, l), f in flux0.items():
        ref[r, l] = f
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = args.out_dir / "grid_kerrzbb.npz"
    if cache_path.is_file():
        cached = np.load(cache_path)
        results, done = cached["kerrzbb"], cached["done"]
        print(f"loaded {int(done.sum())} evaluated nodes from {cache_path}")
    else:
        results = np.full_like(ref, np.nan)
        done = np.zeros(ref.shape[:-1], dtype=bool)

    if not args.plot_only:
        run(args, eta, spin, incl, energy, results, done, cache_path, ref)

    worst, worst_e, ratio = all_metrics(eta, spin, incl, energy, ref, results, done,
                                        args.threshold)
    write_csv(args.out_dir / "metrics.csv", eta, spin, incl, done, worst, worst_e, ratio)
    for rflag in args.rflag:
        if not done[rflag].any():
            continue
        sel = done[rflag] & np.isfinite(worst[rflag])
        if sel.any():
            w = np.abs(worst[rflag][sel])
            print(f"rflag={rflag}: {int(sel.sum())} nodes; max |dev| median {np.median(w):.2e},"
                  f" 95th percentile {np.percentile(w, 95):.2e}, max {w.max():.2e}")
        plot_summary(args.out_dir / f"summary_rflag{rflag}.png", rflag, eta, spin, incl,
                     worst, done, args.threshold)
        if args.no_node_plots:
            continue
        (args.out_dir / "nodes").mkdir(exist_ok=True)
        for lflag in args.lflag:
            for ie in range(NG):
                if not done[rflag, lflag, ie].any():
                    continue
                path = args.out_dir / "nodes" / f"rflag{rflag}_lflag{lflag}_eta{eta[ie]:g}.pdf"
                plot_nodes(path, rflag, lflag, ie, eta, spin, incl, energy, ref, results,
                           done, worst, args.threshold, args.face_on_incl)
                print("wrote", path)
    print("wrote", args.out_dir / "metrics.csv")


if __name__ == "__main__":
    main()
