"""Fig. A4 (fig_edge.pdf): moving only the inner edge. a = 0.9, i = 70 deg,
emissivity r^-3 (independent of r_in), r_br = 60, r_in from r_ms to r_ms + 0.3.
Top: I(r_in) = sum w g^4 r^-3 normalised to its value at r_ms, boundary-fitted
(64 x 48) and fixed pixel grid (128 x 192). Bottom: dI/dr_in (normalised the
same way): boundary-fitted by forward-mode automatic differentiation (solid)
and by finite differences of its own values (dashed); pixel grid by finite
differences."""

import argparse

import numpy as np

import kzfig as K

BF_M, BF_N = 64, 48
PX_M, PX_N = 128, 192
SPAN = 0.3
BF_STEPS = 121
PX_STEPS = 12001
H_CHECK = 1e-4      # step of the separate small-step finite-difference check


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="fig_edge.pdf")
    args = ap.parse_args()

    import matplotlib.pyplot as plt

    rms = K.r_ms(K.A_SPIN)
    rb, Ib, dIb = K.edge(BF_M, BF_N, rms, rms + SPAN, BF_STEPS)

    # Finite differences of the boundary-fitted values: central on the plotted
    # grid, and a separate small-step check at the same points.
    fd_grid = np.gradient(Ib, rb, edge_order=2)
    _, Ip, _ = K.edge(BF_M, BF_N, rms + H_CHECK, rms + SPAN + H_CHECK, BF_STEPS)
    _, Im, _ = K.edge(BF_M, BF_N, rms - H_CHECK, rms + SPAN - H_CHECK, BF_STEPS)
    fd_small = (Ip - Im) / (2 * H_CHECK)
    rel_grid = np.max(np.abs(fd_grid[1:-1] / dIb[1:-1] - 1))
    rel_small = np.max(np.abs(fd_small / dIb - 1))
    print(f"boundary-fitted: AD vs central difference on the plotted grid (step {SPAN / (BF_STEPS - 1):g}): "
          f"max relative difference {rel_grid:.1e}; vs step {H_CHECK:g}: {rel_small:.1e}")

    # Pixel grid: one trace, then the domain r_in <= r < r_br for each r_in.
    th, rho, area = K.pixel_centres(PX_M, PX_N)
    T, R = np.meshgrid(th, rho, indexing="ij")
    r, g, _ = K.rays(R * np.cos(T), R * np.sin(T))
    A = np.broadcast_to(area[None, :], r.shape)
    ok = np.isfinite(r) & (r < K.R_BR)
    rr, contrib = r[ok], (A * g**4 * r**-3.0)[ok]
    order = np.argsort(rr)
    rr, contrib = rr[order], contrib[order]
    tail = np.cumsum(contrib[::-1])[::-1]               # sum over r >= rr[k]
    rp = np.linspace(rms, rms + SPAN, PX_STEPS)
    k = np.searchsorted(rr, rp, side="left")
    Ipx = np.where(k < rr.size, tail[np.minimum(k, rr.size - 1)], 0.0)
    dIpx = np.gradient(Ipx, rp)
    jumps = int(np.count_nonzero(np.diff(Ipx)))
    print(f"pixel grid: {jumps} jumps over {PX_STEPS} values of r_in; derivative zero at "
          f"{100 * np.mean(dIpx == 0):.0f}% of them")
    print(f"I(r_ms + {SPAN}) / I(r_ms): boundary-fitted {Ib[-1] / Ib[0]:.5f}, pixel grid {Ipx[-1] / Ipx[0]:.5f}")

    K.style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(K.COLUMNWIDTH, 1.05 * K.COLUMNWIDTH), sharex=True,
                                   constrained_layout=True, gridspec_kw=dict(height_ratios=[1, 1]))
    x_b, x_p = rb - rms, rp - rms
    ax1.plot(x_p, Ipx / Ipx[0], color=K.ORANGE, lw=0.8, drawstyle="steps-post", label="pixel grid")
    ax1.plot(x_b, Ib / Ib[0], color=K.BLUE, lw=1.2, label="boundary-fitted")
    ax1.set_ylabel(r"$I(r_{\rm in})/I(r_{\rm ms})$")


    scale = Ib[0]
    ax2.plot(x_p, dIpx / Ipx[0], color=K.ORANGE, lw=0.6, label="pixel grid, finite difference")
    ax2.plot(x_b, dIb / scale, color=K.BLUE, lw=1.2, label="boundary-fitted, automatic differentiation")
    ax2.plot(x_b, fd_grid / scale, color="k", lw=0.9, ls=(0, (3, 2)), label="boundary-fitted, finite difference")
    ax1.plot([], [], color="k", lw=0.9, ls=(0, (3, 2)), label="boundary-fitted, finite difference\n(lower panel)")
    lo = np.min(dIb / scale)
    ax2.set_ylim(1.6 * lo, -0.12 * lo)
    ax2.axhline(0, color="0.6", lw=0.5)
    ax2.set_xlim(0, SPAN)
    ax2.set_xlabel(r"$r_{\rm in} - r_{\rm ms}$ ($r_g$)")
    ax2.set_ylabel(r"$({\rm d}I/{\rm d}r_{\rm in})/I(r_{\rm ms})$")
    ax1.legend(frameon=False, loc="lower left", fontsize=6.5)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()