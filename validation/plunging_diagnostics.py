"""Diagnostic plots: the plunging region and returning radiation, on and off.

    python validation/plunging_diagnostics.py [--out DIR] [--threads N]

Four configurations per parameter set:

- disc:              kerrbb, no returning radiation
- disc + rflag:      kerrbb with returning radiation
- plunging:          disc continued inside the ISCO (fullkerr)
- plunging + rflag:  both

"disc" uses the torque eta = eta(delta_J) and Mdot_eff = (1 + eta) Mdot of the
plunging model, so outside the ISCO the two modes emit the same intrinsic
flux and every difference comes from the plunging region (checked below).

Writes, per parameter set:
- spectrum_<name>.png: E^2 N(E) of the four configurations, the effect of
  returning radiation in each mode, and of the plunging region with and
  without returning radiation;
- profile_<name>.png: the emitted flux ftilde_out(r) of the four, and the
  ratio with / without returning radiation;
- image_<name>.png: observed bolometric intensity of the four images;
- image_ratio_<name>.png: per-pixel effect of returning radiation (with and
  without the plunging region) and observed colour temperature.

Plots have no titles; each panel is labelled inside.

Needs the library (zig build lib -Doptimize=ReleaseSafe), numpy, matplotlib.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "python"))
from kerrzbb import KerrzBB  # noqa: E402

# name: a, incl [deg], M [M_sun], mdot (true, 1e18 g/s), D [kpc], fcol,
#       delta_J, fcol_isco, xi
CASES = {
    # MAXI J1820+070 Nu29 parameters of Mummery et al. (2024): mdot = 0.86 Mdot_Edd.
    "maxij1820": dict(a=0.2, incl=35.0, mass=8.5, mdot=0.86 * 0.1402 * 8.5, distance=3.0,
                      fcol=1.7, delta_j=0.0385, fcol_isco=1.7, xi=1.7),
    "a0.9": dict(a=0.9, incl=60.0, mass=10.0, mdot=0.3 * 0.1402 * 10.0, distance=5.0,
                 fcol=1.7, delta_j=0.03, fcol_isco=1.7, xi=1.0),
}
PLUNGE_KEYS = ("delta_j", "fcol_isco", "xi")

# Plunging switch by hue (reference palette slots 1-2), returning radiation by
# line style.
BLUE, ORANGE = "#257de0", "#f47230"
# Image regions without emitting gas (inside the ISCO without the plunging
# region, and the shadow).
NO_EMISSION = "#bdbdbd"
CONFIGS = [
    ("disc", False, False, BLUE, "-"),
    ("disc + rflag", False, True, BLUE, "--"),
    ("plunging", True, False, ORANGE, "-"),
    ("plunging + rflag", True, True, ORANGE, "--"),
]


def isco(a):
    z1 = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    z2 = np.sqrt(3 * a * a + z1 * z1)
    return 3 + z2 - np.sign(a) * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def eta_from_delta_j(a, delta_j):
    """disc.etaFromDeltaJ: kerrbb's torque equivalent to fullkerr's delta_J."""
    r = isco(a)
    x = np.sqrt(r)
    psi = np.arccos(a) / 3
    roots = [2 * np.cos(psi - np.pi / 3), 2 * np.cos(psi + np.pi / 3), -2 * np.cos(psi)]
    j0x = x - 1.5 * a * np.log(x)
    for i in range(3):
        xi, xj, xk = roots[i], roots[(i + 1) % 3], roots[(i + 2) % 3]
        j0x -= 0.75 * xi * (xi * xi - 1) ** 2 / ((xi - xj) * (xi - xk)) * np.log(x - xi)
    r32 = r * x
    den = np.sqrt(r32) * np.sqrt(r32 - 3 * x + 2 * a)
    E = (r32 - 2 * x + a) / den
    L = (r * r - 2 * a * x + a * a) / den
    om = 1 / (r32 + a)
    return delta_j * j0x * om / ((1 - E) * (E - om * L))


def model_kwargs(p, plunging, rflag):
    """Keyword arguments for one configuration."""
    if plunging:
        return dict(p, plunging=True, returning_radiation=rflag)
    eta = eta_from_delta_j(p["a"], p["delta_j"])
    kw = {k: v for k, v in p.items() if k not in PLUNGE_KEYS}
    kw.update(eta=eta, mdot=(1 + eta) * p["mdot"], returning_radiation=rflag)
    return kw


def bolometric(s):
    """Observed bolometric energy flux of each sample per unit image area:
    int E N_k dE = weight pi^4 / (15 x0^4)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        f = s["weight"] * np.pi**4 / (15 * s["x0"] ** 4)
        out = np.where((s["area"] > 0) & (s["weight"] > 0), f / s["area"], np.nan)
    return out


def strong_grid(samples, n_theta, n_r):
    """The strong-field samples as (n_theta + 1, n_r) arrays (theta closed)."""
    g = samples[: n_theta * n_r].reshape(n_theta, n_r)
    return np.concatenate([g, g[:1]], axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=REPO / "validation" / "plunging_diagnostics")
    ap.add_argument("--threads", type=int, default=0)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    # Sequential blue ramp and blue <-> gray <-> red diverging (reference palette).
    seq = LinearSegmentedColormap.from_list(
        "blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
    seq.set_bad(NO_EMISSION)
    # Second sequential context: one-hue orange ramp (palette slot 2).
    seq2 = LinearSegmentedColormap.from_list("orange", ["#fde3d5", "#f9b994", "#f47230", "#b8501b", "#7a3210"])
    seq2.set_bad(NO_EMISSION)
    args.out.mkdir(parents=True, exist_ok=True)

    n_theta, n_rho, n_plunge = 256, 96, 64
    model = KerrzBB(n_threads=args.threads)
    imager = KerrzBB(n_threads=args.threads, n_theta=n_theta, n_rho=n_rho, n_plunge=n_plunge)
    edges = np.geomspace(0.1, 50.0, 301)
    e = np.sqrt(edges[1:] * edges[:-1])
    de = np.diff(edges)

    for name, p in CASES.items():
        r_isco = isco(p["a"])
        print(f"{name}: r_isco = {r_isco:.3f}, eta(delta_J) = {eta_from_delta_j(p['a'], p['delta_j']):.4f}")

        # ---- spectra
        spec = {c[0]: model(edges, **model_kwargs(p, c[1], c[2])) / de for c in CONFIGS}
        fig, (ax, rx, px) = plt.subplots(3, 1, figsize=(6.4, 8.2), sharex=True,
                                         gridspec_kw={"height_ratios": [2, 1, 1]})
        peak = max(np.max(e**2 * s) for s in spec.values())
        for label, _, _, colour, ls in CONFIGS:
            ax.loglog(e, e**2 * spec[label], color=colour, ls=ls, lw=1.6, label=label)
        ax.set_ylim(1e-4 * peak, 3 * peak)
        ax.set_ylabel(r"$E^2 N(E)$ [keV$^2$ cm$^{-2}$ s$^{-1}$ keV$^{-1}$]")
        ax.legend(frameon=False)
        ax.text(0.02, 0.03, _caption(p), transform=ax.transAxes, fontsize=7.5)
        good = spec["disc"] > 1e-8 * np.max(spec["disc"])
        # Effect of returning radiation, in each mode.
        for num, den, colour in (("disc + rflag", "disc", BLUE), ("plunging + rflag", "plunging", ORANGE)):
            rx.semilogx(e[good], spec[num][good] / spec[den][good], color=colour, ls="--", lw=1.6,
                        label=f"{num} / {den}")
        rx.set_ylabel("returning\nradiation")
        # Effect of the plunging region, without and with returning radiation.
        for num, den, ls in (("plunging", "disc", "-"), ("plunging + rflag", "disc + rflag", "--")):
            px.semilogx(e[good], spec[num][good] / spec[den][good], color=ORANGE, ls=ls, lw=1.6,
                        label=f"{num} / {den}")
        px.set_yscale("log")
        px.set_ylabel("plunging\nregion")
        px.set_xlabel("E [keV]")
        for a_ in (ax, rx, px):
            a_.grid(alpha=0.25, lw=0.5)
        for a_ in (rx, px):
            a_.axhline(1, color="0.6", lw=0.8)
            a_.legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        fig.savefig(args.out / f"spectrum_{name}.png", dpi=170)
        plt.close(fig)
        for e0 in (1.0, 5.0, 10.0):
            k = np.argmin(abs(e - e0))
            print(f"  {e0:4.0f} keV: " + ", ".join(f"{c[0]} {spec[c[0]][k] / spec['disc'][k]:.3f}"
                                                  for c in CONFIGS[1:]))

        # ---- images (same sample positions in each mode, see strong_grid)
        imgs = {}
        for label, plunging, rflag, _, _ in CONFIGS:
            s = imager.image_samples(**model_kwargs(p, plunging, rflag))
            n_r = n_rho + (n_plunge if plunging else 0)
            imgs[label] = (strong_grid(s, n_theta, n_r), s)

        # The disc samples coincide between modes, and so must their flux
        # outside the ISCO (eta(delta_J) and Mdot_eff reproduce fullkerr's disc).
        g0 = imgs["disc"][0]
        g1 = imgs["plunging"][0][:, n_plunge:]
        assert np.allclose(g0["alpha"], g1["alpha"]) and np.allclose(g0["beta"], g1["beta"])
        ok = g0["weight"] > 0
        dev = np.max(np.abs(g1["flux"][ok] / g0["flux"][ok] - 1))
        print(f"  disc flux, plunging vs disc mode, outside the ISCO: max |ratio - 1| = {dev:.1e}")

        # ---- emitted-flux profiles: one value per radius bin (samples repeat
        # radii across image angles), and the rflag / no-rflag ratio per
        # sample, which shares positions within each mode.
        def binned(r, v):
            bins = np.geomspace(r.min(), r.max() * 1.0001, 140)
            idx = np.digitize(r, bins)
            keep = np.unique(idx)
            return (np.array([np.median(r[idx == k]) for k in keep]),
                    np.array([np.median(v[idx == k]) for k in keep]))

        fig, (ax, rx) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})
        for label, _, _, colour, ls in CONFIGS:
            s_ = imgs[label][1]
            sel = (s_["weight"] > 0) & (s_["r"] < 40 * r_isco)
            rb, fb = binned(s_["r"][sel], s_["flux"][sel])
            ax.loglog(rb / r_isco, fb, color=colour, ls=ls, lw=1.6, label=label)
        for on, off, colour in (("disc + rflag", "disc", BLUE), ("plunging + rflag", "plunging", ORANGE)):
            s_on, s_off = imgs[on][1], imgs[off][1]
            sel = (s_off["weight"] > 0) & (s_off["r"] < 40 * r_isco)
            rb, q = binned(s_off["r"][sel], s_on["flux"][sel] / s_off["flux"][sel])
            rx.semilogx(rb / r_isco, q, color=colour, ls="--", lw=1.6, label=f"{on} / {off}")
        for a_ in (ax, rx):
            a_.axvline(1, color="0.6", lw=0.8)
            a_.grid(alpha=0.25, lw=0.5)
        ax.text(1.03, 0.04, "ISCO", transform=ax.get_xaxis_transform(), fontsize=8, color="0.4")
        ax.set_ylabel(r"emitted flux $\tilde f_\mathrm{out}(r)$ (Li et al. eq. 13)")
        ax.legend(frameon=False)
        rx.axhline(1, color="0.6", lw=0.8)
        rx.set_ylabel("with / without\nreturning radiation")
        rx.set_xlabel(r"$r / r_\mathrm{isco}$")
        rx.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(args.out / f"profile_{name}.png", dpi=170)
        plt.close(fig)

        # ---- intensity images
        lim = max(2.5 * r_isco, 8.0)
        allv = np.concatenate([bolometric(imgs[c[0]][0]).ravel() for c in CONFIGS])
        vmax = np.nanmax(allv)
        norm = LogNorm(vmin=vmax * 1e-3, vmax=vmax)
        fig, axs = plt.subplots(2, 2, figsize=(7.6, 6.6), sharex=True, sharey=True, layout="constrained")
        for ax, (label, *_rest) in zip(axs.ravel(), CONFIGS):
            g = imgs[label][0]
            pc = ax.pcolormesh(g["alpha"], g["beta"], bolometric(g), norm=norm, cmap=seq, shading="gouraud")
            ax.set_aspect("equal")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_facecolor(NO_EMISSION)
            ax.text(0.03, 0.95, label, transform=ax.transAxes, va="top", fontsize=9)
        for ax in axs[1]:
            ax.set_xlabel(r"$\alpha$ [$r_g$]")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"$\beta$ [$r_g$]")
        fig.colorbar(pc, ax=axs, shrink=0.8,
                     label="observed bolometric intensity (relative; grey: no emission)")
        fig.savefig(args.out / f"image_{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)

        # ---- effect of returning radiation per pixel, and colour temperature
        fig, axs = plt.subplots(2, 2, figsize=(7.6, 6.6), sharex=True, sharey=True, layout="constrained")
        gains = {}
        for on, off in (("disc + rflag", "disc"), ("plunging + rflag", "plunging")):
            with np.errstate(divide="ignore", invalid="ignore"):
                gains[on] = 100 * (bolometric(imgs[on][0]) / bolometric(imgs[off][0]) - 1)
        gmax = np.nanmax([np.nanpercentile(g, 99.5) for g in gains.values()])
        gnorm = Normalize(vmin=0.0, vmax=gmax)
        for ax, on in zip(axs[0], gains):
            g = imgs[on][0]
            pc = ax.pcolormesh(g["alpha"], g["beta"], gains[on], norm=gnorm, cmap=seq2,
                               shading="gouraud")
            ax.text(0.03, 0.95, f"{on} vs without", transform=ax.transAxes, va="top", fontsize=9)
        fig.colorbar(pc, ax=axs[0], shrink=0.9, label="intensity increase from\nreturning radiation [%] (grey: no emission)")
        kt = {c[0]: np.where(imgs[c[0]][0]["weight"] > 0, 1 / imgs[c[0]][0]["x0"], np.nan) for c in CONFIGS}
        kmax = max(np.nanmax(v) for v in kt.values())
        knorm = LogNorm(vmin=kmax / 6, vmax=kmax)
        for ax, label in zip(axs[1], ("disc", "plunging + rflag")):
            g = imgs[label][0]
            pk = ax.pcolormesh(g["alpha"], g["beta"], kt[label], norm=knorm, cmap=seq, shading="gouraud")
            ax.text(0.03, 0.95, f"{label}: colour temperature", transform=ax.transAxes, va="top", fontsize=9)
        fig.colorbar(pk, ax=axs[1], shrink=0.9, label=r"observed $kT_\mathrm{col}$ [keV]")
        for ax in axs.ravel():
            ax.set_aspect("equal")
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_facecolor(NO_EMISSION)
        for ax in axs[1]:
            ax.set_xlabel(r"$\alpha$ [$r_g$]")
        for ax in axs[:, 0]:
            ax.set_ylabel(r"$\beta$ [$r_g$]")
        fig.savefig(args.out / f"image_ratio_{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    print(f"wrote plots to {args.out}")


def _caption(p):
    return (f"a = {p['a']}, i = {p['incl']:g}°, M = {p['mass']:g} M☉, Ṁ = {p['mdot']:.3g}e18 g/s\n"
            f"δ_J = {p['delta_j']:g}, f_col = {p['fcol']:g}, f_col,I = {p['fcol_isco']:g}, ξ = {p['xi']:g}")


if __name__ == "__main__":
    main()
