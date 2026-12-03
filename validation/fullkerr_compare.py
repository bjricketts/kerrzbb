"""Compare kerrzbb's plunging mode with fullkerr (Mummery et al. 2024).

    python validation/fullkerr_compare.py --fullkerr ~/path/to/fullkerr [--out DIR]

Needs gfortran and a git checkout of
https://github.com/andymummeryastro/fullkerr. The script takes fullkerr.f90 as
published (commit --released, default 02291e4) from the checkout's history, so
the state of the working tree does not matter, and builds it in --build
(default: validation/fullkerr/build) in six variants:

- "released": fullkerr.f90 as published.
- "fixed": with three corrections (see PLAN.md, plunging-region section):
  the radiation-pressure term of `csI` uses the ISCO radius instead of an
  undeclared, uninitialised `rI`; the straight-line (300 < r < 1000) loop
  uses its own image grid (`alphan`, `dOmegan`) instead of the GR grid's;
  `return_temp` takes relative instead of absolute finite-difference steps
  (only matters at large masses).
- each of these restricted to emission from inside, or from outside, the
  ISCO. Excluded samples go through fullkerr's own g = 0 path (as for rays
  at the horizon), whose NaNs it discards.

If the checkout's working-tree fullkerr.f90 differs from the published one
(for example, with the fixes committed), it is built as well and reported as
"checkout", which checks a local fix against the patched variant.

It runs `zig build fullkerr-reference` for kerrzbb with the same parameters
and r_out = 1000. Both sides are evaluated on fullkerr's internal grid (300
log bins, 0.05-75 keV) as N(E_mid) dE, so neither interpolation nor quadrature
differs. kerrzbb's accretion rate is fullkerr's mdot * 0.1402 * M in 1e18 g/s
(fullkerr's Mdot_Edd = L_Edd / c^2).

Prints ratios kerrzbb / fullkerr at fixed energies for each case and writes
plots (E^2 N and ratios) to --out.
"""

import argparse
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# name: (a, incl, M, mdot [Edd], delta_J, f1, f2, xi, D [kpc])
CASES = {
    "MAXI J1820 Nu29": (0.2, 35.0, 8.5, 0.86, 0.0385, 1.7, 1.7, 1.7, 3.0),
    # kerrzbb needs |a| >= 1e-3 (kerrz's angular integrals), so "a = 0" is 0.001.
    "a=0.001, Fig. 7 (2024)": (0.001, 45.0, 10.0, 1.0, 0.05, 1.7, 1.7, 2.0, 10.0),
    "a=0.001, i=75, M33 X-7-like": (0.001, 75.0, 15.0, 0.1, 0.078, 1.7, 1.7, 0.0, 840.0),
    "a=0.9, i=60": (0.9, 60.0, 10.0, 0.3, 0.03, 1.7, 1.7, 1.0, 5.0),
    "a=-0.5, i=20": (-0.5, 20.0, 10.0, 0.5, 0.05, 1.7, 2.0, 0.5, 5.0),
}
ENERGIES = [0.5, 1.0, 2.0, 5.0, 8.0, 12.0, 20.0]
R_OUT = 1000.0


def _replace(text, old, new, count=1):
    n = text.count(old)
    if n < count:
        raise RuntimeError(f"fullkerr source does not contain the expected text: {old!r}")
    return text.replace(old, new, count)


def make_source(src, fixed, component):
    """fullkerr.f90 without its `program wrapper`, optionally patched."""
    start = src.index("subroutine return_temp")
    start = src.rindex("\n", 0, start) + 1
    text = src[start:]
    gr_start = text.index("! Loop through inner relativistic grid")
    newt_start = text.index("! Loop through outer Newtonian grid")
    head, gr, newt = text[:gr_start], text[gr_start:newt_start], text[newt_start:]

    use_in = ".true." if component in ("total", "inside") else ".false."
    use_out = ".true." if component in ("total", "outside") else ".false."
    gr = _replace(gr, "if( re .gt. ris .and. re .le. rout )then",
                  f"if( {use_out} .and. re .gt. ris .and. re .le. rout )then")
    gr = _replace(gr, "if( re .gt. rho+0.000001 .and. re .le. ris) then",
                  f"if( {use_in} .and. re .gt. rho+0.000001 .and. re .le. ris) then")
    newt = _replace(newt, "if( re .gt. rin .and. re .le. rout )then",
                    f"if( {use_out} .and. re .gt. rin .and. re .le. rout )then")

    if fixed:
        head = _replace(head, "const_B = (rI**3.0", "const_B = (r_isco**3.0")
        head = _replace(head, "      e1 = ef(rgrid(i-1), tgrid(i-1), m, r_isco, s_isco, eps)",
                        "      dx = 1d-7*rgrid(i-1)\n      dt = 1d-6*tgrid(i-1)\n"
                        "      e1 = ef(rgrid(i-1), tgrid(i-1), m, r_isco, s_isco, eps)")
        newt_end = newt.index("! Rebin onto input grid")
        loop, rest = newt[:newt_end], newt[newt_end:]
        loop = _replace(loop, "dlgfac( a,mu0,alpha(i,j),re )", "dlgfac( a,mu0,alphan(i,j),re )")
        loop = _replace(loop, "dOmega(i,j) / dE", "dOmegan(i,j) / dE")
        newt = loop + rest
    return head + gr + newt


def released_source(fullkerr_dir, commit):
    proc = subprocess.run(["git", "-C", str(fullkerr_dir), "show", f"{commit}:fullkerr.f90"],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"could not read fullkerr.f90 at {commit} from {fullkerr_dir} "
                           f"(needs a git checkout of fullkerr):\n{proc.stderr}")
    return proc.stdout


def build(fullkerr_dir, build_dir, commit):
    build_dir.mkdir(parents=True, exist_ok=True)
    src = released_source(fullkerr_dir, commit)
    subprocess.run(["gfortran", "-O2", "-w", "-c", str(fullkerr_dir / "amodules.f90")],
                   cwd=build_dir, check=True)
    exes = {}
    for fixed in (False, True):
        for component in ("total", "inside", "outside"):
            name = f"{'fixed' if fixed else 'released'}_{component}"
            f90 = build_dir / f"fullkerr_{name}.f90"
            f90.write_text(make_source(src, fixed, component))
            exe = build_dir / f"driver_{name}"
            subprocess.run(["gfortran", "-O2", "-w", "-o", str(exe), "amodules.o", str(f90),
                            str(HERE / "fullkerr" / "driver.f90")], cwd=build_dir, check=True)
            exes[name] = exe
    local = (fullkerr_dir / "fullkerr.f90").read_text()
    if local != src:
        # As in make_source, without the program block and with no patches.
        start = local.rindex("\n", 0, local.index("subroutine return_temp")) + 1
        f90 = build_dir / "fullkerr_checkout.f90"
        f90.write_text(local[start:])
        exe = build_dir / "driver_checkout"
        subprocess.run(["gfortran", "-O2", "-w", "-o", str(exe), "amodules.o", str(f90),
                        str(HERE / "fullkerr" / "driver.f90")], cwd=build_dir, check=True)
        exes["checkout"] = exe
    return exes


def run_fullkerr(exe, case):
    out = subprocess.run([str(exe)] + [repr(float(v)) for v in case], capture_output=True,
                         text=True, check=True).stdout
    data = np.loadtxt(out.splitlines())
    return data[:, :2], data[:, 2]


def run_kerrzbb(zig, case):
    a, incl, mass, mdot_edd, dj, f1, f2, xi, dist = case
    mdot = mdot_edd * 0.1402 * mass  # 1e18 g/s
    args = [a, incl, mass, mdot, dj, f1, f2, xi, dist, R_OUT]
    proc = subprocess.run(zig + ["build", "fullkerr-reference", "-Doptimize=ReleaseFast", "--"]
                          + [repr(float(v)) for v in args], cwd=REPO, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"kerrzbb failed for {case}:\n{proc.stderr}")
    out = proc.stdout
    data = np.loadtxt([l for l in out.splitlines() if not l.startswith("#")])
    return data[:, :2], data[:, 2], data[:, 3], data[:, 4]


def at(edges, values, e):
    mid = np.sqrt(edges[:, 0] * edges[:, 1])
    return np.interp(np.log(e), np.log(mid), values)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fullkerr", type=Path, required=True, help="fullkerr checkout")
    ap.add_argument("--build", type=Path, default=HERE / "fullkerr" / "build")
    ap.add_argument("--released", default="02291e4", help="commit of the published fullkerr")
    ap.add_argument("--out", type=Path, default=None, help="directory for plots")
    ap.add_argument("--zig", default="zig", help="zig command (e.g. 'python -m ziglang')")
    args = ap.parse_args()
    zig = args.zig.split()

    exes = build(args.fullkerr.expanduser(), args.build, args.released)
    results = {}
    for name, case in CASES.items():
        edges, total, inside, outside = run_kerrzbb(zig, case)
        fk = {k: run_fullkerr(exe, case)[1] for k, exe in exes.items()}
        fk_edges = run_fullkerr(exes["fixed_total"], case)[0]
        assert np.allclose(edges, fk_edges, rtol=1e-5)
        results[name] = (edges, total, inside, outside, fk)

        print(f"\n{name}: a={case[0]}, i={case[1]}, M={case[2]}, mdot={case[3]} Edd, "
              f"delta_J={case[4]}, f1={case[5]}, f2={case[6]}, xi={case[7]}")
        peak = np.max(total)
        print(f"  {'E [keV]':>8} {'inside/total':>13} {'total':>8} {'(released)':>11} {'inside':>8} "
              f"{'(released)':>11} {'outside':>8} {'(released)':>11}")
        for e in ENERGIES:
            if at(edges, total, e) < 1e-6 * peak:
                continue
            row = [at(edges, inside, e) / at(edges, total, e)]
            for ours, key in ((total, "total"), (inside, "inside"), (outside, "outside")):
                for variant in ("fixed", "released"):
                    ref = at(edges, fk[f"{variant}_{key}"], e)
                    row.append(at(edges, ours, e) / ref if ref > 0 else np.nan)
            print(f"  {e:8.1f} {row[0]:13.3f} " + " ".join(
                f"{r:8.4f} {'(' + format(q, '.4f') + ')':>11}" for r, q in zip(row[1::2], row[2::2])))
        if "checkout" in fk:
            good = fk["fixed_total"] > 1e-6 * np.max(fk["fixed_total"])
            dev = np.max(np.abs(fk["checkout"][good] / fk["fixed_total"][good] - 1))
            print(f"  checkout fullkerr.f90 / fixed variant: max |ratio - 1| = {dev:.1e}")

    if args.out:
        plot(results, args.out)


def plot(results, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    for i, (name, (edges, total, inside, outside, fk)) in enumerate(results.items()):
        e = np.sqrt(edges[:, 0] * edges[:, 1])
        de = edges[:, 1] - edges[:, 0]
        fig, (ax, rx) = plt.subplots(2, 1, figsize=(6.5, 6), sharex=True,
                                     gridspec_kw={"height_ratios": [2, 1]})
        for ours, key, colour in ((total, "total", "k"), (inside, "inside", "C1"),
                                  (outside, "outside", "C2")):
            ax.loglog(e, e**2 * ours / de, color=colour, label=f"kerrzbb, {key}")
            ax.loglog(e, e**2 * fk[f"fixed_{key}"] / de, color=colour, ls="--",
                      label=f"fullkerr (fixed), {key}")
            good = fk[f"fixed_{key}"] > 1e-6 * np.max(fk["fixed_total"])
            rx.semilogx(e[good], ours[good] / fk[f"fixed_{key}"][good], color=colour)
        good = fk["released_total"] > 1e-6 * np.max(fk["released_total"])
        rx.semilogx(e[good], total[good] / fk["released_total"][good], color="0.6", ls=":",
                    label="total / fullkerr (released)")
        peak = np.max(e**2 * total / de)
        ax.set_ylim(1e-4 * peak, 3 * peak)
        ax.set_ylabel(r"$E^2 N(E)$ [keV$^2$ cm$^{-2}$ s$^{-1}$ keV$^{-1}$]")
        ax.legend(fontsize=7, ncol=2)
        ax.text(0.02, 0.04, name, transform=ax.transAxes, fontsize=8)
        rx.axhline(1, color="0.8", lw=0.8)
        rx.set_ylim(0.8, 1.2)
        rx.set_xlabel("E [keV]")
        rx.set_ylabel("kerrzbb / fullkerr")
        rx.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(out / f"fullkerr_compare_{i}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
