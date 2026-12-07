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

Writes OUT_DIR/results.csv, OUT_DIR/ring_benchmark.png (error against time
for every scheme and sampling) and OUT_DIR/ring_convergence.png (error of
the Chebyshev rings against their sampling), and prints a table.
Ray-tracing times and the ring kernels are compiled Zig; the histograms of
image samples are numpy. Times are on one thread; the boundary-fitted and
ring tracing are also timed on one thread per CPU, and the ring kernels on
the threads ring-kernel was given (columns "threaded", and the plot's third
row, in which the pixel grid and the histograms stay on one thread). With
--numpy-rings the ring kernels are also
computed in numpy (slow), and the numpy reference is checked against the
Zig one.
"""

import argparse
import csv
import json
import os
import re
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

    def add(scheme, setting, e, post_s, K, threads=1, post_threads_s=None):
        """A row for stage-1 entry e; the threaded times fall back to the
        one-thread times where a step has no threaded version."""
        trace_s = e["trace_s"]
        trace_threads_s = e.get("trace_threads_s", trace_s)
        post_threads_s = post_s if post_threads_s is None else post_threads_s
        rows.append(dict(incl=incl, scheme=scheme, setting=setting, samples=e["samples"],
                         rays=e.get("rays", e["samples"]),
                         trace_ms=1e3 * trace_s, post_ms=1e3 * post_s,
                         total_ms=1e3 * (trace_s + post_s), threads=max(threads, e.get("threads", 1)),
                         trace_threads_ms=1e3 * trace_threads_s, post_threads_ms=1e3 * post_threads_s,
                         total_threads_ms=1e3 * (trace_threads_s + post_threads_s), l1_error=err(K)))

    for e in es:
        kind = e["kind"]
        if kind in ("image", "pixels"):
            d = load(out_dir, e["file"], 4)
            w, r, g = d[:, 0], d[:, 1], d[:, 2]
            post, K = best_of(lambda: histogram(g, w * g**3 * r ** (-q), edges))
            name = "boundary-fitted + histogram" if kind == "image" else "pixel grid + histogram"
            add(name, f"{e['n_theta']}x{e['n_rho']}", e, post, K)
        elif kind == "ring_gauss":
            setting = f"{e['n_radii']} radii, M={e['m']}"
            for k in ks:
                if k["kind"] == "ring_gauss" and (k["n_radii"], k["m"]) == (e["n_radii"], e["m"]):
                    G = np.fromfile(out_dir / k["file"], dtype="<f8")
                    add("rings, Gauss in log r", setting, e, k["post_s"], np.diff(G),
                        k.get("threads", 1), k.get("post_threads_s"))
            if ks and not numpy_rings:
                continue
            radii_g, wr, g, W = ring_arrays(out_dir, e, q)
            post, G = best_of(lambda: wr @ fr.cumulative(g, W, edges))
            add("rings, Gauss in log r (numpy)", setting, e, post, np.diff(G))
        elif kind == "ring_cheb":
            setting = f"Nc={e['n_radii']}, M={e['m']}"
            for k in ks:
                if k["kind"] == "ring_cheb" and (k["n_radii"], k["m"]) == (e["n_radii"], e["m"]):
                    G = np.fromfile(out_dir / k["file"], dtype="<f8")
                    add("rings, Chebyshev + split panels", f"{setting}, n={k['panel_n']}",
                        e, k["post_s"], np.diff(G), k.get("threads", 1), k.get("post_threads_s"))
            if ks and not numpy_rings:
                continue
            radii_c, _, g, W = ring_arrays(out_dir, e, q)
            src = fr.ChebRings(radii_c, g, W)
            for n in panel_ns:
                post, G = best_of(lambda: fr.kernel_panels(src, edges, n), reps=2)
                add("rings, Chebyshev + split panels (numpy)", f"{setting}, n={n}", e, post, np.diff(G))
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
    threads = max(r["threads"] for r in rows)
    print(f"{'scheme':42s} {'setting':24s} {'rays':>9s} {'trace ms':>10s} {'post ms':>10s} "
          f"{'total ms':>10s} {'threaded trace':>14s} {'threaded post':>14s} {'L1 error':>9s}")
    for r in sorted(rows, key=lambda r: (r["scheme"], r["total_ms"])):
        tt = f"{r['trace_threads_ms']:14.2f}" if threads > 1 else ""
        tp = f"{r['post_threads_ms']:14.2f}" if threads > 1 else ""
        print(f"{r['scheme']:42s} {r['setting']:24s} {r['rays']:9d} {r['trace_ms']:10.2f} "
              f"{r['post_ms']:10.2f} {r['total_ms']:10.2f} {tt:>14s} {tp:>14s} {r['l1_error']:9.1e}")
    if threads > 1:
        print(f"(threaded: {threads} threads; the pixel grid and the histograms stay on one)")


HISTOGRAMS = {
    "pixel grid + histogram": ("#f47230", "s"),
    "boundary-fitted + histogram": ("#257de0", "o"),
}
# Ring schemes: one hue each, shaded light to dark for M = 32, 64, 128.
RINGS = {
    "rings, Gauss in log r": (("#f7cf6e", "#cc8400", "#744a00"), "D"),
    "rings, Chebyshev + split panels": (("#7fd8c2", "#00a585", "#005e4c"), "^"),
    "rings, Gauss in log r (numpy)": (("#d5d8dc", "#9aa0a6", "#5f6368"), "d"),
    "rings, Chebyshev + split panels (numpy)": (("#d5d8dc", "#9aa0a6", "#5f6368"), "v"),
}
INK = "#3c4043"


def sampling(row):
    """The sampling of a row as numbers: (n_theta, n_rho) for the image
    schemes, (n_radii, M) for Gauss rings, (Nc, M, n) for Chebyshev rings."""
    return tuple(int(v) for v in re.findall(r"\d+", row["setting"]))


def shade(ramp, m):
    return ramp[{32: 0, 64: 1, 128: 2}.get(m, 1)]


def finite(y):
    return max(y, 1e-16)


def draw_histograms(ax, rows, key):
    for scheme, (c, mk) in HISTOGRAMS.items():
        rs = sorted((r for r in rows if r["scheme"] == scheme), key=lambda r: r["samples"])
        if rs:
            ax.plot([r[key] for r in rs], [finite(r["l1_error"]) for r in rs], marker=mk, color=c, lw=0.8, ms=5)


def draw_rings(ax, rows, key):
    """Each ring scheme as one line per M through increasing radial
    resolution (Gauss radii, or Nc at the most panel nodes), with the
    Chebyshev rings at fewer panel nodes as small open markers. Returns the
    points to label with Nc: those of the Chebyshev line of the largest M."""
    labels = []
    for scheme, (ramp, mk) in RINGS.items():
        rs = [r for r in rows if r["scheme"] == scheme]
        if not rs:
            continue
        cheb = "Chebyshev" in scheme
        ms = sorted({sampling(r)[1] for r in rs})
        n_top = max(sampling(r)[2] for r in rs) if cheb else None
        for m in ms:
            c = shade(ramp, m)
            line = sorted((r for r in rs if sampling(r)[1] == m and (not cheb or sampling(r)[2] == n_top)),
                          key=lambda r: sampling(r)[0])
            pts = [(r[key], finite(r["l1_error"])) for r in line]
            ax.plot(*zip(*pts), marker=mk, color=c, mec=ramp[2], mew=0.6, lw=0.8, ms=5)
            if not cheb:
                continue
            rest = [r for r in rs if sampling(r)[1] == m and sampling(r)[2] != n_top]
            ax.plot([r[key] for r in rest], [finite(r["l1_error"]) for r in rest], marker=mk,
                    ls="none", mfc="none", mec=c, mew=0.7, ms=3.5)
            if m == ms[-1] and "numpy" not in scheme:
                labels += [(p, f"Nc={sampling(r)[0]}" if k == 0 else str(sampling(r)[0]))
                           for k, (p, r) in enumerate(zip(pts, line))]
    return labels


def place_labels(ax, labels):
    """Write labels right of their points once the axes are final, skipping
    any within 12 px of a label already placed."""
    ax.autoscale_view()
    placed = []
    for (x, y), text in labels:
        here = ax.transData.transform((x, y))
        if any(np.hypot(*(here - q)) < 12 for q in placed):
            continue
        placed.append(here)
        ax.annotate(text, (x, y), xytext=(5, -1), textcoords="offset points", fontsize=6.5, color=INK,
                    va="center")


def span(rows, scheme, fmt):
    ss = sorted({sampling(r) for r in rows if r["scheme"] == scheme})
    return f"{fmt(ss[0])} to {fmt(ss[-1])}" if ss else ""


def legend_handles(all_rows):
    from matplotlib.lines import Line2D
    present = {r["scheme"] for r in all_rows}
    hs = []
    grid = "{0[0]}\u00d7{0[1]}".format
    for scheme, (c, mk) in HISTOGRAMS.items():
        if scheme in present:
            hs.append(Line2D([], [], marker=mk, color=c, lw=0.8, ms=5,
                             label=f"{scheme}, image grid {span(all_rows, scheme, grid)}"))
    for scheme, (ramp, mk) in RINGS.items():
        rs = [r for r in all_rows if r["scheme"] == scheme]
        cheb = "Chebyshev" in scheme
        for m in sorted({sampling(r)[1] for r in rs}):
            radii = sorted({sampling(r)[0] for r in rs if sampling(r)[1] == m})
            what = f"Nc = {radii[0]} to {radii[-1]} radii" if cheb else f"{radii[0]} to {radii[-1]} radii"
            hs.append(Line2D([], [], marker=mk, color=shade(ramp, m), mec=ramp[2], mew=0.6, lw=0.8, ms=5,
                             label=f"{scheme}, M = {m}, {what}"))
    cheb = [r for r in all_rows if r["scheme"] == "rings, Chebyshev + split panels"]
    if cheb:
        ns = sorted({sampling(r)[2] for r in cheb})
        hs.append(Line2D([], [], marker="^", ls="none", mfc="none", mec=INK, mew=0.7, ms=3.5,
                         label=f"Chebyshev rings, n = {', '.join(map(str, ns[:-1]))} nodes per panel "
                               f"(lines: n = {ns[-1]})"))
    return hs


def plot(all_rows, path):
    """Error against time for every scheme and sampling: lines join each
    scheme's samplings from coarse (left) to fine (right), with their range
    in the legend; shades of a ring scheme's colour are the samples per ring
    M, and the top row labels the Chebyshev points with Nc."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    incls = sorted({r["incl"] for r in all_rows})
    threads = max(r["threads"] for r in all_rows)
    panels = [("trace_ms", "ray tracing (Zig) [ms]"), ("total_ms", "tracing + post-processing [ms]")]
    if threads > 1:
        panels.append(("total_threads_ms", f"tracing + post-processing, {threads} threads [ms]"))
    fig, axes = plt.subplots(len(panels), len(incls), figsize=(4.2 * len(incls), 3.4 * len(panels) + 1.0),
                             squeeze=False)
    for col, incl in enumerate(incls):
        rows = [r for r in all_rows if r["incl"] == incl]
        for row, (key, label) in enumerate(panels):
            ax = axes[row, col]
            ax.set_xscale("log")
            ax.set_yscale("log")
            draw_histograms(ax, rows, key)
            labels = draw_rings(ax, rows, key)
            ax.set_xlabel(label)
            ax.grid(True, color="#e5e5e5", lw=0.6)
            ax.text(0.97, 0.97, f"$i={incl:g}^\\circ$", transform=ax.transAxes, ha="right", va="top")
            if col == 0:
                ax.set_ylabel("L1 error of binned line")
            # Nc in the top row; the lines carry it down the column.
            if row == 0:
                top_labels = labels
        # The post-processing rows share an x range, so the threaded gain shows.
        totals = axes[1:, col]
        lo = min(a.get_xlim()[0] for a in totals)
        hi = max(a.get_xlim()[1] for a in totals)
        for a in totals:
            a.set_xlim(lo, hi)
        place_labels(axes[0, col], top_labels)
    handles = legend_handles(all_rows)
    fig.legend(handles=handles, fontsize=7.5, frameon=False, loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_convergence(all_rows, path):
    """L1 error of the Chebyshev rings against the number Nc of radii, per
    inclination: one shade per M, one line style per n."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    scheme = "rings, Chebyshev + split panels"
    rs = [r for r in all_rows if r["scheme"] == scheme]
    if not rs:
        return
    ramp, mk = RINGS[scheme]
    incls = sorted({r["incl"] for r in rs})
    ms = sorted({sampling(r)[1] for r in rs})
    ns = sorted({sampling(r)[2] for r in rs})
    # Solid for the most panel nodes, as in the main plot's lines.
    base = [":", "-.", "--", "-"]
    styles = {n: base[max(0, len(base) - len(ns) + k)] for k, n in enumerate(ns)}
    fig, axes = plt.subplots(1, len(incls), figsize=(4.2 * len(incls), 3.6), squeeze=False)
    for ax, incl in zip(axes[0], incls):
        for m in ms:
            for n in ns:
                line = sorted((r for r in rs if r["incl"] == incl and sampling(r)[1:] == (m, n)),
                              key=lambda r: sampling(r)[0])
                if line:
                    ax.semilogy([sampling(r)[0] for r in line], [max(r["l1_error"], 1e-16) for r in line],
                                ls=styles[n], marker=mk, color=shade(ramp, m), mec=ramp[2], mew=0.6, ms=4, lw=1)
        nc = sorted({sampling(r)[0] for r in rs})
        ax.set_xticks(nc)
        ax.set_xlabel("Chebyshev radii $N_c$")
        ax.grid(True, color="#e5e5e5", lw=0.6)
        ax.text(0.97, 0.97, f"$i={incl:g}^\\circ$", transform=ax.transAxes, ha="right", va="top")
    axes[0, 0].set_ylabel("L1 error of binned line")
    hs = [Line2D([], [], marker=mk, color=shade(ramp, m), mec=ramp[2], mew=0.6, ms=4, label=f"M = {m}")
          for m in ms]
    hs += [Line2D([], [], color=INK, ls=styles[n], lw=1, label=f"n = {n} nodes per panel") for n in ns]
    fig.legend(handles=hs, fontsize=8, frameon=False, loc="lower center", ncol=len(hs))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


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
    plot_convergence(all_rows, args.out_dir / "ring_convergence.png")
    print(f"\nwrote {args.out_dir / 'results.csv'}, {args.out_dir / 'ring_benchmark.png'} and "
          f"{args.out_dir / 'ring_convergence.png'}")


if __name__ == "__main__":
    main()
