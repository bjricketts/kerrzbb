# Validation

How kerrzbb is checked, against what, and the latest results. Equation and
figure numbers refer to Li et al. (2005) unless another paper is named. The
unit tests (`zig build test`) cover the analytic limits, conservation laws and
finite-difference derivatives of each module; this file records the
comparisons with other codes and the numbers worth knowing.

## Commands

    zig build test                                            # unit tests
    zig build validate                                        # escape fraction of disc emission
    zig build returning-fractions                             # fates of emitted photons (Fig. 2)
    python validation/kerrbb_table_extract.py $HEADAS/../spectral/modelData/kerrbb.fits
    zig build compare -- validation/kerrbb_table.json out.json   # against kerrbb's table nodes
    python validation/plot_comparison.py out.json
    python validation/kerrbb_reference.py                     # binned, through PyXspec
    python validation/fullkerr_compare.py --fullkerr /path/to/fullkerr --out validation/fullkerr/plots
    python validation/plunging_diagnostics.py                 # plunging region and rflag on/off
    python validation/benchmark.py                            # timings

## Against XSPEC kerrbb

kerrbb's table (`kerrbb.fits`, read by `runkbb.f` in HEASoft 6.36) holds the
differential spectrum for M = Mdot = D = fcol = 1 on 46 spins (−1 to 0.9999),
18 inclinations (0–85°), η ∈ {0, 0.2, …, 1} and 601 energies (1e-3 to 1e3
keV), with one column per (rflag, lflag). `zig build compare` evaluates
`spectrum.density` at the table nodes themselves, so no interpolation enters.

Without returning radiation (2026-09-25; 216 nodes: a from −0.9 to 0.9999,
i ∈ {5, 30, 60, 85}°, η ∈ {0, 0.6, 1}, lflag 0 and 1):

- **η = 0:** within 0.13 % wherever E·N exceeds 1e-3 of its peak and
  E ≥ 0.002 keV, for every spin, inclination and lflag. A constant offset of
  −0.04 % (all energies and spins) most likely comes from the physical
  constants. At 1e-3 keV (the outer disc for M = 1): −0.6 %.
- **η > 0:** within 0.1 % up to the peak; above it ±2–5 % at 10 % of the peak
  and up to ±13 % deep in the Wien tail. The deviation varies irregularly with
  spin, vanishes for a ≥ 0.998, and is present at i = 5°. kerrzbb is converged
  to ≤ 3e-4 under 4× grid refinement. Working interpretation, not proven:
  kerrbb's table does not resolve the emissivity step at r_in that a finite
  torque produces.

With returning radiation (FLUX3/FLUX4; η = 0, lflag 0 and 1, i = 30/60/85°):
max |deviation| ≤ 0.5 % for a ≤ 0.90, 0.8 % at 0.98, 1.5 % at 0.998 and
2–5 % at 0.9999 (8 % in the Wien tail at 85°). Above a ≈ 0.9 there is a
deficit at low energy (the outer disc), up to −1.6 % at a = 0.9999 at every
inclination, i.e. F_in about 5 % lower than kerrbb's at large radii. kerrzbb's
forward and backward calculations agree with each other and give ι_ret about
5 % (relative) below the paper's 27 % at a = 0.9999, so the difference most
likely lies in Li et al.'s returning-radiation amplitude at high spin; this is
not proven. With η = 1 the deviations are irregular in spin (±4 % at low
energy), as without returning radiation.

Binned, through PyXspec (`validation/kerrbb_reference.py`; 60 cases, M = 10,
Mdot = 1, D = 10, fcol = 1.7, 200 log bins from 0.1 to 50 keV). The difference
splits into three parts:

1. XSPEC's own binning (trapezoid rule on the 0.01-dex table): about +1e-4 at
   the median, up to +0.5 % in the Wien tail, biased high because the tail is
   convex.
2. kerrzbb against the accurately integrated table at the nodes: as above.
3. Off-node spins: XSPEC interpolates linearly between spin nodes. Doing the
   same between kerrzbb's node spectra reproduces XSPEC's deviation (+7.5 %
   against +7.9 % for a = 0.9, i = 85°, η = 0; +2.0 % against +2.5 % at 30°).

## Physical checks

- **Normalisations:** N0 and µ (eqs. 16, 17) derived from cgs constants
  reproduce the paper's 0.07205 and 0.1202.
- **Disc flux:** the Page–Thorne closed form against eq. (D13) by quadrature;
  energy conservation ∫E† f̃ r dr = 2ε_in/3 for η ∈ {0, 1, 10}; the large-r
  asymptotes r^-3 (η = 0) and r^-7/2 (η → ∞).
- **Image:** the projected area of a weakly lensed annulus equals
  π cos i (r_out² − r_in²) to 1e-7. The boundary-fitted image (B1) and the
  pixel grid (B2) agree on the bolometric integral ∫ g⁴ f̃ dΩ̃ to 7e-7 for
  (a, i) = (0.9, 30°), (0.9, 75°), (−0.5, 60°) and (0.998, 65.5°). B1 is
  converged to 1e-12 under refinement (1e-6 at a = 0.998).
- **Escape fraction** (`zig build validate`; primary image, F0 only): 0.9748
  (a = 0.1), 0.9621 (0.5), 0.9157 (0.9), 0.7882 (0.998). The paper gives 0.976
  at a = 0, including returning radiation and all image orders.
- **Returning radiation:**
  - eq. (D12) carries no net energy for an arbitrary stress (1e-4); net power
    equals ε_in Mdot_eff with self-irradiation (4e-4);
  - returned, captured and escaping fractions (ι_ret, ι_BH, ι_esc), forward
    ray tracing (`zig build returning-fractions`): (1.67 %, 0.68 %, 97.66 %)
    at a = 0.001, paper (1.7, 0.66, 97.6); (25.8 %, 4.0 %, 70.2 %) at
    a = 0.9999, paper (27, 4, 69). The backward kernel agrees to 1 %;
  - Fig. 6 (a = 0.999, i = 30°, η = 0): the rflag = 1 spectrum equals the
    rflag = 0 spectrum with Mdot × 1.23 to within 0.3–2 %, as the paper states;
  - convergence at a = 0.998: F_in/F0 at r ≥ 3 r_in is stable to 0.3 % against
    4× finer grids, about 3 % at 1.5 r_in (structure near the photon orbit);
    4 digits at a = 0.5.

## Derivatives

Every parameter's derivative is checked against finite differences in the unit
tests (the full Jacobian, with and without rflag and the plunging region, to
1e-5–1e-4). A scan at i = 60° over 105 spins from −0.9998 to 0.99987, in bins
at 1, 5 and 15 keV, against Richardson-extrapolated finite differences, gave
the results below. Its source (`validation/derivative_scan.zig`, behind the
`derivative-scan` build step) is not in the repository, so the step does not
build:

- below a = 0.99, ∂N/∂a agrees to ≤ 1.2e-4 relative;
- for a ≥ 0.99 the median is 2e-4, with outliers up to 0.85 % whose sign
  changes from point to point (kerrz's noise and the case II/III jump near the
  ISCO contour limit the finite differences, not the duals);
- ∂N/∂i agrees to ≤ 1.3e-3 except where it vanishes;
- (∂N/∂a)/N is smooth across the full range.

With returning radiation the kernel is not exactly smooth in a: finite
differences with h and h/2 already differ by about 1e-3, so the spin derivative
with r_in = r_ms(a) is checked to 5e-3.

## Plunging region

Against fullkerr (Mummery et al. 2024; github.com/andymummeryastro/fullkerr).
`validation/fullkerr_compare.py` builds fullkerr.f90 as published (commit
02291e4) and with the fixes below, each also restricted to emission from inside
or outside the ISCO, and compares N(E_mid) dE on fullkerr's own grid (300 log
bins, 0.05–75 keV) with r_out = 1000.

Results (2026-12-01; five cases: MAXI J1820+070 Nu29 parameters, the Fig. 7
disc of Mummery et al. 2024, an i = 75° M33 X-7-like disc, a = 0.9,
a = −0.5):

- **Against fixed fullkerr:** the total within 0.25 % from 0.5 keV to where the
  spectrum has fallen by 1e6 (≤ 0.07 % for MAXI J1820); inside-ISCO component
  within 0.5 %, outside within 1.2 %. The components differ more than the total
  because the two codes split image pixels at the ISCO differently.
- **Against released fullkerr** (kerrzbb / fullkerr): inside-ISCO component
  1.04–1.10 at 0.5–2 keV, 1.21–1.26 at 5 keV and 1.44–1.81 at 12–20 keV; total
  1.02–1.15 at 5 keV, 1.04–1.37 at 8 keV, 1.08–1.73 at 12–20 keV, the band that
  carries the plunging-region signal. The outer-grid bug adds 0.4–1.2 % at
  0.5 keV.

fullkerr issues (as released, built with gfortran 13; reported upstream):

- `csI` uses an undeclared, uninitialised `rI` in the radiation-pressure term,
  which evaluates as 0. With `r_isco` instead, c_s,I/c goes from 1.07e-3 to
  1.32e-3 and the mid-plunge T_eff by ~3 % (a = 0, M = 8.5, ṁ = 0.1,
  δ_J = 0.05).
- The straight-line loop (300 < r < 1000) uses the GR grid's `alpha` and
  `dOmega` instead of `alphan` and `dOmegan`: −32 % at 0.1 keV, −7 % at
  0.2 keV, nothing above ~0.5 keV.
- `return_temp` takes finite-difference partials with absolute steps
  (1e-5 m, 1e-5 keV). At M = 1e6 M☉ the r step is at round-off and T_R inside
  the ISCO comes out up to 16 % high; harmless at stellar masses.
- `t_r` is a non-SAVE local set only when the geometry is retraced; it works
  because gfortran puts it in static storage.

Other plunging-region checks:

- Outside the ISCO, fullkerr's profile is kerrbb's with η(δ_J) and
  Mdot_eff = (1 + η) Mdot (`disc.etaFromDeltaJ`): equal to fullkerr's `kT_fk`
  to 1e-9; δ_J = 0 reproduces kerrbb with η = 0 to 1e-13.
- Intra-ISCO temperature: the gas-only and radiation-only limits reproduce
  eqs. A34 and A33 of Mummery et al. (2024) to 1e-6; converged to 1e-6 against
  2048 steps; against fullkerr's `return_temp` with the `rI` fix, T_R agrees to
  ≤ 5e-4 at ṁ = 0.1–1, and to 0.3–0.8 % at ṁ = 0.01 and M = 1e6, where
  free-free opacity matters at the ISCO (fullkerr uses electron scattering
  alone there).
- Mummery et al. (2025, eq. 3) write the gas-pressure flux with exponent
  −5/4; eq. A34 of Mummery et al. (2024), and the ODE here, give −1 for the
  flux (−1/4 for T_R).
- Image panel inside the ISCO: converged to ~1e-9 at moderate inclination,
  3e-5 at i = 85°, 1.5e-3 at a = 0.998, i = 65.5° (where the ISCO contour sits
  on kerrz's case III/II jump); B2 agrees to its own resolution (3e-4). The
  part of the plunging region below r₊(1.05), which the panel's inner end at
  r₊(1.02) approaches, carries ≤ 2e-5 of its g⁴-weighted flux (3e-3 at
  a = 0.998, of a region that is 7e-4 of the total).
- Returning radiation with the plunging region: doubling `n_inner` or
  `n_psi_inner` changes F_in by ≤ 1.5e-3 (`n_chi`, shared with the disc kernel,
  dominates at up to 0.8 % for 16 → 32). With no source and no irradiation the
  plunging kernel's disc rows are bitwise the disc kernel's. For a = 0.5,
  δ_J = 0.05, M = 10, Mdot = 1.4e18 g/s the plunging region emits 37 % of the
  disc's power and returns 12 % of it to the disc (4.5 % for the disc's own
  emission), raising the inner disc's F_in by 2.8× at the ISCO, 2.4× at
  2 r_isco and 1.7× at 20 r_isco.

## Cunningham transfer functions

`zig build ctf-compare -Doptimize=ReleaseFast` and
`python validation/plot_ctf_compare.py` compare the image-plane integration
(B1) with kerrz's Cunningham transfer functions (figures
`validation/ctf_{cost,tabulated,spectra,gmax}.png`). Conclusion: no speed or
accuracy case for a transfer-function path. Both cost ~0.6–1 µs per sample
once the geometry is known; tabulating on kerrbb's (a, i) grid costs 1e-4–1e-2
in accuracy and the exact derivatives, and would save only the 2–6 ms of
tracing per new (a, i). B1 at 64 × 48 is converged to ≤ 4e-7 below i ≈ 70°
and could be a faster default there.

`validation/ctf_compare.zig` does not build against the current kerrz API and
needs updating before it is run again.

## Known disagreements and limits

- kerrbb's table for η > 0 above the spectral peak (see above).
- ι_ret at a = 0.9999: 5 % (relative) below Li et al.
- Spins with |a| < 1e-3 are rejected: kerrz cannot locate the disc contours
  there (at a = 1e-6 the values are right but ∂r/∂a is ill-conditioned; at
  a = 0 the angular integrals fail).
- kerrz issues that affect accuracy are listed in the README.
