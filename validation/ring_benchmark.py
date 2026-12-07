#!/usr/bin/env python3
"""Benchmark of the disc-integration schemes for a line profile, stage 2.

    zig build ring-benchmark -Doptimize=ReleaseFast -- "$PWD/ring_benchmark_out"
    zig build ring-kernel -Doptimize=ReleaseFast -- "$PWD/ring_benchmark_out"
    python validation/ring_benchmark.py ring_benchmark_out

Stage 1 (validation/ring_benchmark.zig) traced every scheme with kerrz and
timed it, and validation/ring_kernel.zig computed and timed the line kernels
of the rings in compiled code (src/rings.zig). This stage bins the image
samples into the same line profile (emissivity r^-q,
isotropic, log-spaced bins in g), times that post-processing (numpy, one
thread), and measures the L1 error of every scheme against a reference built
from 48 Chebyshev rings of 256 samples with 48-node panels.

Writes OUT_DIR/results.csv and OUT_DIR/ring_benchmark.png, and prints a table.
Ray-tracing times and the ring kernels are compiled Zig; the histograms of
image samples are numpy. Times are on one thread; the ring kernels are also
timed on the threads ring-kernel was given (column "threaded post ms", and
the plot's third row, in which tracing and the histograms stay on one
thread). With --numpy-rings the ring kernels are also
computed in numpy (slow), and the numpy reference is checked against the
Zig one.
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fourier_rings as fr  # noqa: E402


def best_of(fn, reps=3):
    best, out = np.inf, None
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def load(out_dir, name, cols):
    return np.fromfile(out_dir / name, dtype="<f8").reshape(-1, cols)


def histogram(g, w, edges):
    out = np.zeros(len(edges) - 1)
    idx = np.searchsorted(edges, g, side="right") - 1
    ok = (idx >= 0) & (idx < len(out))
    np.add.at(out, idx[ok], w[ok])
    return out


def ring_arrays(out_dir, e, q):
    """Samples (Q, M) of g and the weight W = r^-q g^3 |J| for a ring set."""
    nr, m = e["n_radii"], e["m"]
    rows = load(out_dir, e["file"], 4).reshape(nr, m, 4)
    radii_rows = np.fromfile(out_dir / e["radii"], dtype="<f8")
    radii = radii_rows[:nr]
    g, jac = rows[..., 0], rows[..., 1]
    W = radii[:, None] ** (-q) * g**3 * jac
    return radii, radii_rows[nr:], g, W


def load_kernels(out_dir, q, n_bins):
    """Entries of kernel_manifest.json from validation/ring_kernel.zig, or []."""
    path = out_dir / "kernel_manifest.json"
    if not path.exists():
        return []
    km = json.loads(path.read_text())
    if km["q"] != q or km["bins"] != n_bins:
        sys.exit(f"{path} has q = {km['q']}, bins = {km['bins']}; rerun "
                 f"zig build ring-kernel -- OUT_DIR --q {q:g} --bins {n_bins}")
    return km["entries"]


def evaluate(out_dir, entries, kernels, incl, q, n_bins, panel_ns, numpy_rings):
    es = [e for e in entries if e.get("incl") == incl]
    ks = [k for k in kernels if k["incl"] == incl]
    ref_e = next(e for e in es if e["kind"] == "ring_ref")
    radii, _, g_ref, W_ref = ring_arrays(out_dir, ref_e, q)
    lo, hi = g_ref.min(), g_ref.max()
    edges = np.geomspace(0.98 * lo, 1.02 * hi, n_bins + 1)
    ref_k = next((k for k in ks if k["kind"] == "ring_ref"), None)
    if ref_k is not None:
        edges_zig = np.fromfile(out_dir / next(k for k in ks if k["kind"] == "edges")["file"], dtype="<f8")
        if not np.allclose(edges_zig, edges, rtol=1e-13, atol=0):
            sys.exit("bin edges of validation/ring_kernel.zig differ from this script's")
        ref = np.diff(np.fromfile(out_dir / ref_k["file"], dtype="<f8"))
    if ref_k is None or numpy_rings:
        ref_np = np.diff(fr.kernel_panels(fr.ChebRings(radii, g_ref, W_ref), edges, 48))
        if ref_k is not None:
            print(f"i = {incl:g}: numpy and Zig references differ by "
                  f"{np.abs(ref_np - ref).sum() / ref.sum():.1e} (L1)")
        else:
            ref = ref_np
    tot = ref.sum()

    def err(K):
        return float(np.abs(K - ref).sum() / tot)

    rows = []

    def add(scheme, setting, samples, rays, trace_s, post_s, K, threads=1, post_threads_s=None):
        post_threads_s = post_s if post_threads_s is None else post_threads_s
        rows.append(dict(incl=incl, scheme=scheme, setting=setting, samples=samples, rays=rays,
                         trace_ms=1e3 * trace_s, post_ms=1e3 * post_s,
                         total_ms=1e3 * (trace_s + post_s), threads=threads,
                         post_threads_ms=1e3 * post_threads_s,
                         total_threads_ms=1e3 * (trace_s + post_threads_s), l1_error=err(K)))

    for e in es:
        kind = e["kind"]
        if kind in ("image", "pixels"):
            d = load(out_dir, e["file"], 4)
            w, r, g = d[:, 0], d[:, 1], d[:, 2]
            post, K = best_of(lambda: histogram(g, w * g**3 * r ** (-q), edges))
            name = "boundary-fitted + histogram" if kind == "image" else "pixel grid + histogram"
            add(name, f"{e['n_theta']}x{e['n_rho']}", e["samples"], e.get("rays", e["samples"]),
                e["trace_s"], post, K)
        elif kind == "ring_gauss":
            setting = f"{e['n_radii']} radii, M={e['m']}"
            for k in ks:
                if k["kind"] == "ring_gauss" and (k["n_radii"], k["m"]) == (e["n_radii"], e["m"]):
                    G = np.fromfile(out_dir / k["file"], dtype="<f8")
                    add("rings, Gauss in log r", setting, e["samples"], e["samples"], e["trace_s"],
                        k["post_s"], np.diff(G), k.get("threads", 1), k.get("post_threads_s"))
            if ks and not numpy_rings:
                continue
            radii_g, wr, g, W = ring_arrays(out_dir, e, q)
            post, G = best_of(lambda: wr @ fr.cumulative(g, W, edges))
            add("rings, Gauss in log r (numpy)", setting, e["samples"],
                e["samples"], e["trace_s"], post, np.diff(G))
        elif kind == "ring_cheb":
            setting = f"Nc={e['n_radii']}, M={e['m']}"
            for k in ks:
                if k["kind"] == "ring_cheb" and (k["n_radii"], k["m"]) == (e["n_radii"], e["m"]):
                    G = np.fromfile(out_dir / k["file"], dtype="<f8")
                    add("rings, Chebyshev + split panels", f"{setting}, n={k['panel_n']}",
                        e["samples"], e["samples"], e["trace_s"], k["post_s"], np.diff(G),
                        k.get("threads", 1), k.get("post_threads_s"))
            if ks and not numpy_rings:
                continue
            radii_c, _, g, W = ring_arrays(out_dir, e, q)
            src = fr.ChebRings(radii_c, g, W)
            for n in panel_ns:
                post, G = best_of(lambda: fr.kernel_panels(src, edges, n), reps=2)
                add("rings, Chebyshev + split panels (numpy)", f"{setting}, n={n}",
                    e["samples"], e["samples"], e["trace_s"], post, np.diff(G))
    prim = next((e for e in es if e["kind"] == "primitives"), None)
    d2 = next((e for e in es if e["kind"] == "image_d2"), None)
    return rows, prim, d2


def print_table(rows, prim, d2):
    incl = rows[0]["incl"]
    print(f"\n=== i = {incl:g} deg")
    if prim:
        print(f"one ray {prim['ray_s']*1e6:.3f} us | with d/da, d/di {prim['ray_d2_s']*1e6:.3f} us | "
              f"one ring sample (contour + ray) {prim['ring_sample_s']*1e6:.3f} us")
    if d2:
        print(f"boundary-fitted 128x96 with d/da, d/di: {d2['trace_s']*1e3:.2f} ms")
    print(f"{'scheme':42s} {'setting':24s} {'rays':>9s} {'trace ms':>10s} {'post ms':>10s} "
          f"{'total ms':>10s} {'threaded post ms':>18s} {'L1 error':>9s}")
    for r in sorted(rows, key=lambda r: (r["scheme"], r["total_ms"])):
        threaded = f"{r['post_threads_ms']:10.2f} ({r['threads']:2d})" if r["threads"] > 1 else ""
        print(f"{r['scheme']:42s} {r['setting']:24s} {r['rays']:9d} {r['trace_ms']:10.2f} "
              f"{r['post_ms']:10.2f} {r['total_ms']:10.2f} {threaded:>18s} {r['l1_error']:9.1e}")


def plot(all_rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {
        "pixel grid + histogram": ("#f47230", "s"),
        "boundary-fitted + histogram": ("#257de0", "o"),
        "rings, Gauss in log r": ("#f2a600", "D"),
        "rings, Gauss in log r (numpy)": ("#b0b4b8", "d"),
        "rings, Chebyshev + split panels": ("#00b894", "^"),
        "rings, Chebyshev + split panels (numpy)": ("#7a8288", "v"),
    }
    incls = sorted({r["incl"] for r in all_rows})
    threads = max(r["threads"] for r in all_rows)
    panels = [("trace_ms", "ray tracing (Zig) [ms]"), ("total_ms", "tracing + post-processing [ms]")]
    if threads > 1:
        panels.append(("total_threads_ms", f"tracing + post-processing, {threads} threads [ms]"))
    fig, axes = plt.subplots(len(panels), len(incls), figsize=(3.4 * len(incls), 3.0 * len(panels) + 0.5),
                             squeeze=False)
    for col, incl in enumerate(incls):
        rows = [r for r in all_rows if r["incl"] == incl]
        for row, (key, label) in enumerate(panels):
            ax = axes[row, col]
            for scheme, (c, mk) in style.items():
                pts = sorted((r[key], r["l1_error"]) for r in rows if r["scheme"] == scheme)
                if pts:
                    x, y = zip(*pts)
                    ax.loglog(x, np.maximum(y, 1e-16), marker=mk, color=c, ls="none", ms=5, label=scheme)
            ax.set_xlabel(label)
            ax.grid(True, color="#e5e5e5", lw=0.6)
            ax.text(0.97, 0.97, f"$i={incl:g}^\\circ$", transform=ax.transAxes, ha="right", va="top")
            if col == 0:
                ax.set_ylabel("L1 error of binned line")
        # The post-processing rows share an x range, so the threaded gain shows.
        totals = axes[1:, col]
        lo = min(a.get_xlim()[0] for a in totals)
        hi = max(a.get_xlim()[1] for a in totals)
        for a in totals:
            a.set_xlim(lo, hi)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, loc="lower center", ncol=min(len(labels), 4))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=160)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--q", type=float, default=3.0, help="emissivity index (n ~ r^-q)")
    ap.add_argument("--bins", type=int, default=120, help="number of log bins in g")
    ap.add_argument("--panel-n", type=int, nargs="+", default=[16, 24, 32],
                    help="Gauss nodes per radial panel for --numpy-rings")
    ap.add_argument("--numpy-rings", action="store_true",
                    help="also compute the ring kernels and the reference in numpy")
    args = ap.parse_args()

    manifest = json.loads((args.out_dir / "manifest.json").read_text())
    entries = manifest["entries"]
    kernels = load_kernels(args.out_dir, args.q, args.bins)
    if not kernels:
        print("no kernel_manifest.json (zig build ring-kernel): ring kernels in numpy")
    print(f"a = {manifest['a']}, disc from the ISCO to r = {manifest['r_line_out']}, "
          f"emissivity r^-{args.q:g}, {args.bins} log bins in g")
    all_rows = []
    for incl in sorted({e["incl"] for e in entries}):
        rows, prim, d2 = evaluate(args.out_dir, entries, kernels, incl, args.q, args.bins, args.panel_n,
                                  args.numpy_rings)
        print_table(rows, prim, d2)
        all_rows += rows
    with open(args.out_dir / "results.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        wr.writeheader()
        wr.writerows(all_rows)
    plot(all_rows, args.out_dir / "ring_benchmark.png")
    print(f"\nwrote {args.out_dir / 'results.csv'} and {args.out_dir / 'ring_benchmark.png'}")


if __name__ == "__main__":
    main()
