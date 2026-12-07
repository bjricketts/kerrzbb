"""Fig. A3 (fig_app_convergence.pdf): relative error of the bolometric
integral I = sum w g^4 h(r) over r_in <= r < r_br (outer region left out)
against the number of rays N = m n (m = n), a = 0.9, i = 70 deg, r_br = 60,
for the boundary-fitted scheme and the fixed polar pixel grid, with
h = ftilde_0 (zero-torque flux) and h = r^-3. Reference: boundary-fitted at
192 x 192. Also prints the numbers quoted in the appendix text."""

import argparse

import numpy as np

import kzfig as K

BF_SIZES = [6, 8, 12, 16, 24, 32, 48, 64, 96, 128]
PX_SIZES = [8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1000]
REF = 192
FLOOR = 1e-16   # errors below this are drawn at the floor


def bf_integrals(m):
    s = K.bf(m, m)
    w, r, g, f0 = s["w"], s["r"], s["g"], s["f0"]
    ok = w > 0
    return (np.sum(w[ok] * g[ok]**4 * f0[ok]), np.sum(w[ok] * g[ok]**4 * r[ok]**-3.0))


def px_integrals(m, r_in):
    th, rho, area = K.pixel_centres(m, m)
    T, R = np.meshgrid(th, rho, indexing="ij")
    r, g, f0 = K.rays(R * np.cos(T), R * np.sin(T))
    keep = np.isfinite(r) & (r >= r_in) & (r < K.R_BR)
    A = np.broadcast_to(area[None, :], r.shape)
    return (np.sum((A * g**4 * f0)[keep]), np.sum((A * g**4 * r**-3.0)[keep]))


def fit_slope(N, err, nmin=1e3):
    sel = (N > nmin) & (err > 0)
    return np.polyfit(np.log(N[sel]), np.log(err[sel]), 1)[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="fig_app_convergence.pdf")
    args = ap.parse_args()

    import matplotlib.pyplot as plt

    r_in = K.r_ms(K.A_SPIN)
    ref = np.array(bf_integrals(REF))
    bf = np.array([bf_integrals(m) for m in BF_SIZES])
    px = np.array([px_integrals(m, r_in) for m in PX_SIZES])
    nb = np.array(BF_SIZES, float) ** 2
    npx = np.array(PX_SIZES, float) ** 2
    eb = np.abs(bf / ref - 1)
    ep = np.abs(px / ref - 1)

    names = ("zero-torque flux", "r^-3 emissivity")
    print(f"reference (boundary-fitted {REF}x{REF}): I = {ref[0]:.15e}, {ref[1]:.15e}")
    for k, nm in enumerate(names):
        print(f"{nm}:")
        for m, e in zip(BF_SIZES, eb[:, k]):
            print(f"  boundary-fitted {m}x{m} (N = {m * m}): {e:.2e}")
        for m, e in zip(PX_SIZES, ep[:, k]):
            print(f"  pixel grid {m}x{m} (N = {m * m}): {e:.2e}")
        print(f"  pixel-grid power-law slope above N = 1e3: {fit_slope(npx, ep[:, k]):.2f}")

    K.style()
    fig, ax = plt.subplots(figsize=(K.COLUMNWIDTH, 0.82 * K.COLUMNWIDTH), constrained_layout=True)
    for k, (c, nm) in enumerate(zip((K.BLUE, K.ORANGE), ("zero-torque", r"$r^{-3}$"))):
        ax.plot(nb, np.maximum(eb[:, k], FLOOR), "-o", color=c, ms=3, mfc=c, mec=c,
                label=f"boundary-fitted, {nm}")
        ax.plot(npx, ep[:, k], "--s", color=c, ms=3, mfc="white", mec=c,
                label=f"pixel grid, {nm}")
    x = np.array([1e3, 1e6])
    for slope, y0, ls, txt in ((-0.5, 6e-5, ":", r"$N^{-1/2}$"), (-1.0, 1e-5, "-.", r"$N^{-1}$")):
        y = y0 * (x / x[0]) ** slope
        ax.plot(x, y, ls, color="0.45", lw=0.8)
        ax.text(x[-1] * 1.15, y[-1], txt, fontsize=7, color="0.35", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(20, 5e6)
    ax.set_ylim(5e-17, 1)
    ax.set_xlabel(r"number of rays $N$")
    ax.set_ylabel("relative error")
    ax.legend(loc="lower left", frameon=False, fontsize=6)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()