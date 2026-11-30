#!/usr/bin/env python3
"""Disc images and spectra resolved by emission radius, from kerrzbb.

Two decompositions of the spectrum by radius:

  * sample partition (used for the figures): the image samples from
    KerrzBB.image_samples, each contributing weight E^2 / (exp(x0 E) - 1),
    grouped by emission radius. They sum exactly to the model spectrum and
    involve no cancellation; annulus edges are blurred by one image cell.
  * contour differencing (cross-check, near each annulus' peak only): the B1
    grid with r_break = R integrates from r_in to the image contour of R, so
    N(<R2) - N(<R1) has sharp edges. The two terms use different image grids,
    so their difference carries the grid-convergence error of the whole disc
    (a few 1e-4 of the total at high spin and inclination), which swamps faint
    annuli where the inner disc dominates.

Figures (no titles), in --out-dir:
  disc_image_<tag>.png     bolometric brightness g^4 ftilde Upsilon, redshift g and
                           observed colour temperature on the image plane, with the
                           annulus edges as contours
  disc_spectra_<tag>.png   annulus spectra E^2 N(E) (with the total, and XSPEC kerrbb
                           when (a, i, eta) is a table node) and the map of
                           E^2 dN / dE d ln r over (r, E)

Usage:
    python validation/disc_by_radius.py --a 0.9043 --incl 60
    python validation/disc_by_radius.py --a 0.99825 --incl 85 --rflag 1 --lflag 1
"""

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "python"))
sys.path.insert(0, str(HERE))
from kerrzbb import KerrzBB  # noqa: E402

R_BREAK, R_OUT = 1e4, 1e6


def isco(a):
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = np.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - np.sign(a) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def cumulative(edges, R, kw, n_theta, n_rho, threads):
    """Spectrum of the disc between r_in and R (photons cm^-2 s^-1 per bin)."""
    if R >= R_OUT:
        opts = dict(r_break=R_BREAK, r_out=R_OUT)
    elif R > R_BREAK:
        opts = dict(r_break=R_BREAK, r_out=R)
    else:
        # vanishing weak-field region: r_out must exceed r_break
        opts = dict(r_break=R, r_out=R * (1 + 1e-9), n_outer=2)
    return KerrzBB(n_theta=n_theta, n_rho=n_rho, n_threads=threads, **opts)(edges, **kw)


def partition(s, edges, rb, n_gl=8, chunk=4000):
    """Binned photon flux (per energy bin) of the samples, grouped by emission
    radius into bins with edges rb: array[len(rb) - 1, len(edges) - 1]."""
    x, w = np.polynomial.legendre.leggauss(n_gl)
    le = np.log(edges)
    half = 0.5 * np.diff(le)
    E = np.exp((0.5 * (le[1:] + le[:-1]))[:, None] + half[:, None] * x).ravel()
    W = E * np.tile(w, edges.size - 1) * np.repeat(half, n_gl)  # dE = E d ln E
    idx = np.digitize(s["r"], rb) - 1
    out = np.zeros((rb.size - 1, E.size))
    for c in range(0, s.size, chunk):
        sc, ic = s[c:c + chunk], idx[c:c + chunk]
        ok = (ic >= 0) & (ic < rb.size - 1)
        sc, ic = sc[ok], ic[ok]
        n = sc["weight"][:, None] * E**2 / np.expm1(np.minimum(sc["x0"][:, None] * E, 700))
        np.add.at(out, ic, n)
    return (out * W).reshape(rb.size - 1, edges.size - 1, n_gl).sum(-1)


def polar_triangles(n_theta, n_rho):
    """Triangles of the strong-field polar grid (theta-major, periodic in theta)."""
    j, i = np.meshgrid(np.arange(n_theta), np.arange(n_rho - 1), indexing="ij")
    j1 = (j + 1) % n_theta
    p00, p01 = j * n_rho + i, j * n_rho + i + 1
    p10, p11 = j1 * n_rho + i, j1 * n_rho + i + 1
    return np.concatenate([np.stack([p00, p10, p11], -1).reshape(-1, 3),
                           np.stack([p00, p11, p01], -1).reshape(-1, 3)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=float, default=0.9042770266532898)
    ap.add_argument("--incl", type=float, default=60.0)
    ap.add_argument("--eta", type=float, default=0.0)
    ap.add_argument("--rflag", type=int, default=0)
    ap.add_argument("--lflag", type=int, default=0)
    ap.add_argument("--mass", type=float, default=10.0)
    ap.add_argument("--mdot", type=float, default=1.0)
    ap.add_argument("--dist", type=float, default=10.0)
    ap.add_argument("--fcol", type=float, default=1.7)
    ap.add_argument("--radii", type=float, nargs="+", default=[1.5, 2, 3, 5, 10, 30, 100, 1000],
                    help="annulus edges in units of r_in (r_in and r_out are added)")
    ap.add_argument("--n-map", type=int, default=96, help="radii for the (r, E) map")
    ap.add_argument("--extent", type=float, default=20.0, help="image half-width in r_g")
    ap.add_argument("--image-grid", type=int, nargs=2, default=[720, 480], help="n_theta n_rho")
    ap.add_argument("--spectrum-grid", type=int, nargs=2, default=[512, 384],
                    help="n_theta n_rho for the sample partition")
    ap.add_argument("--check-grid", type=int, nargs=2, default=[128, 96],
                    help="n_theta n_rho for the contour-differencing cross-check")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--table", default=None, help="kerrbb.fits, to overlay XSPEC kerrbb at table nodes")
    ap.add_argument("--out-dir", default=str(HERE / "disc_by_radius"))
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
    from matplotlib.tri import Triangulation

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"a{args.a:.4g}_i{args.incl:g}_eta{args.eta:g}_r{args.rflag}l{args.lflag}"
    kw = dict(a=args.a, incl=args.incl, eta=args.eta, mass=args.mass, mdot=args.mdot,
              distance=args.dist, fcol=args.fcol, limb_darkening=bool(args.lflag),
              returning_radiation=bool(args.rflag))
    r_in = isco(args.a)
    nt_s, nr_s = args.spectrum_grid

    # ------------------------------------------------------------ annulus spectra
    edges = np.geomspace(0.01, 50, 301)
    emid = np.sqrt(edges[1:] * edges[:-1])
    de = np.diff(edges)
    bounds = np.concatenate([[r_in], r_in * np.array(args.radii), [R_OUT]])
    Rm = np.geomspace(r_in, R_OUT, args.n_map + 1)

    model = KerrzBB(n_theta=nt_s, n_rho=nr_s, n_threads=args.threads)
    total = model(edges, **kw)
    s = model.image_samples(**kw)
    s = s[s["weight"] > 0]
    annuli = partition(s, edges, bounds)
    dmap = partition(s, edges, Rm) / np.diff(np.log(Rm))[:, None] * emid**2 / de
    closure = np.max(np.abs(annuli.sum(0) / total - 1))
    print(f"r_in = {r_in:.4f}; {s.size} samples; sum of annuli vs model: max |rel diff| {closure:.1e}")

    # cross-check against contour differencing, where the annulus is bright
    cum = [np.zeros(edges.size - 1)] + [cumulative(edges, R, kw, args.check_grid[0], args.check_grid[1],
                                                   args.threads) for R in bounds[1:]]
    diff = np.diff(np.array(cum), axis=0)
    for k in range(len(bounds) - 1):
        p = annuli[k] / de * emid**2
        g = p > 0.1 * p.max()
        print(f"  annulus {bounds[k]:9.4g}-{bounds[k + 1]:9.4g} r_g: in-band photon-flux share "
              f"{annuli[k].sum() / total.sum():6.3f}; vs contour differencing near its peak: "
              f"median {np.median(annuli[k][g] / diff[k][g] - 1):+.1e}")

    # XSPEC kerrbb at a table node
    xs = None
    if args.table:
        from xspec_kerrbb import kerrbb_binned, load_table
        eta_g, spin_g, incl_g, _, _ = load_table(args.table)
        if (np.isclose(spin_g, args.a, rtol=0, atol=1e-6).any() and np.isclose(incl_g, args.incl).any()
                and np.isclose(eta_g, args.eta, atol=1e-6).any()):
            xs = kerrbb_binned(edges, eta=args.eta, a=args.a, incl=args.incl, mass=args.mass, mdot=args.mdot,
                               distance=args.dist, fcol=args.fcol, rflag=args.rflag, lflag=args.lflag)
        else:
            print("(a, i, eta) is not a kerrbb table node: no XSPEC overlay")

    cols = plt.cm.plasma_r(np.linspace(0.05, 0.9, len(bounds) - 1))
    fig = plt.figure(figsize=(13, 5.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[3, 1], width_ratios=[1, 1.1])
    ax = fig.add_subplot(gs[0, 0])
    axr = fig.add_subplot(gs[1, 0], sharex=ax)
    ax2 = fig.add_subplot(gs[:, 1])
    ef = emid**2 * total / de
    ax.loglog(emid, ef, "k", lw=2, label="kerrzbb, whole disc")
    if xs is not None:
        ax.loglog(emid, emid**2 * xs / de, c="c", ls="--", lw=1.2, label="XSPEC kerrbb")
        good = ef > 1e-3 * ef.max()
        axr.semilogx(emid[good], total[good] / xs[good] - 1, "k", lw=1)
        axr.axhline(0, c="0.6", lw=0.5)
        axr.set_ylabel("kerrzbb / kerrbb $-$ 1", fontsize=8)
    else:
        axr.set_visible(False)
    for k, c in enumerate(cols):
        lab = f"{bounds[k]:.3g}-{bounds[k + 1]:.3g}"
        ax.loglog(emid, emid**2 * annuli[k] / de, c=c, lw=1.3, label=lab)
    ax.set_ylim(ef.max() * 1e-4, ef.max() * 2)
    ax.set_xlim(edges[0], edges[-1])
    axr.set_xlabel("E (keV)")
    plt.setp(ax.get_xticklabels(), visible=False)
    ax.set_ylabel(r"$E^2 N(E)$ (keV$^2$ cm$^{-2}$ s$^{-1}$ keV$^{-1}$)")
    ax.legend(fontsize=7, title="annulus ($r_g$)", title_fontsize=7, ncol=2, loc="lower left",
              framealpha=0.85)

    im = ax2.pcolormesh(Rm, edges, np.clip(dmap, dmap.max() * 1e-5, None).T,
                        norm=LogNorm(dmap.max() * 1e-4, dmap.max()), cmap="magma", shading="flat")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    for R in bounds[1:-1]:
        ax2.axvline(R, c="w", lw=0.5, alpha=0.5)
    # photon-weighted observed colour temperature per radius; E^2 N of a
    # blackbody (N ~ E^2 / (exp(E/kT) - 1)) peaks at 3.92 kT
    rb = np.digitize(s["r"], Rm) - 1
    kt = np.array([np.average(1 / s["x0"][rb == k], weights=s["weight"][rb == k] / s["x0"][rb == k] ** 3)
                   if np.any(rb == k) else np.nan for k in range(args.n_map)])
    ax2.plot(np.sqrt(Rm[1:] * Rm[:-1]), 3.92 * kt, c="c", lw=1, label=r"3.92 $\langle kT_{\rm obs}\rangle$")
    ax2.set_ylim(edges[0], edges[-1])
    ax2.set_xlabel(r"emission radius $r$ ($r_g$)")
    ax2.set_ylabel("E (keV)")
    ax2.legend(fontsize=8, loc="upper right")
    fig.colorbar(im, ax=ax2, label=r"$E^2\, dN / dE\, d\ln r$")
    fig.savefig(out / f"disc_spectra_{tag}.png", dpi=140)
    plt.close(fig)

    # ------------------------------------------------------------ disc image
    nt, nr = args.image_grid
    # the near side of radius R projects to beta = -R cos i: cover the frame
    r_img = min(max(1.5 * args.extent / np.cos(np.radians(args.incl)), 3 * args.extent), 9e3)
    img = KerrzBB(n_theta=nt, n_rho=nr, n_outer=2, r_break=r_img, r_out=r_img * 1.01,
                  n_threads=args.threads).image_samples(**kw)
    inner = img[: nt * nr]
    tri = Triangulation(inner["alpha"], inner["beta"], polar_triangles(nt, nr))
    ups = 0.5 + 0.75 * inner["cos_em"] if args.lflag else np.ones(inner.size)
    bright = inner["g"] ** 4 * inner["flux"] * ups
    kt_obs = np.where(np.isfinite(inner["x0"]), 1 / inner["x0"], 0.0)
    panels = [
        (bright / bright.max(), LogNorm(1e-3, 1), "inferno", r"$g^4 \tilde f\, \Upsilon$ (normalised)"),
        (inner["g"], TwoSlopeNorm(1.0, min(np.percentile(inner["g"], 0.5), 0.99),
                                  max(np.percentile(inner["g"], 99.5), 1.01)), "RdBu_r",
         r"$g = E_{\rm obs}/E_{\rm em}$"),
        (kt_obs, Normalize(0, kt_obs.max()), "magma", r"$kT_{\rm obs}$ (keV)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.9), constrained_layout=True)
    levels = [R for R in bounds[1:-1] if R < 4 * args.extent]
    for ax, (val, norm, cmap, lab) in zip(axes, panels):
        ax.set_facecolor("k")
        pc = ax.tripcolor(tri, val, norm=norm, cmap=cmap, shading="gouraud", rasterized=True)
        if levels:
            ax.tricontour(tri, inner["r"], levels=levels, colors="w", linewidths=0.5, alpha=0.6)
        ax.set_xlim(-args.extent, args.extent)
        ax.set_ylim(-args.extent, args.extent)
        ax.set_aspect("equal")
        ax.set_xlabel(r"$\alpha$ ($r_g$)")
        fig.colorbar(pc, ax=ax, label=lab, shrink=0.85)
    axes[0].set_ylabel(r"$\beta$ ($r_g$)")
    axes[0].text(0.03, 0.97, f"a = {args.a:.4g}, i = {args.incl:g}°\nη = {args.eta:g}, rflag = {args.rflag}, "
                 f"lflag = {args.lflag}\ncontours: r / r_in = " + ", ".join(f"{v:g}" for v in args.radii
                                                                            if v * r_in < 4 * args.extent),
                 transform=axes[0].transAxes, va="top", color="w", fontsize=8)
    fig.savefig(out / f"disc_image_{tag}.png", dpi=140)
    plt.close(fig)
    print("wrote", out / f"disc_image_{tag}.png", "and", out / f"disc_spectra_{tag}.png")


if __name__ == "__main__":
    main()
