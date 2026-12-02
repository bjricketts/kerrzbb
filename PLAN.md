# kerrzbb implementation plan

Goal: reimplement KERRBB (Li, Zimmerman, Narayan & McClintock 2005, ApJS 157, 335; `papers/0411583v2.pdf`) in Zig, ray tracing on the fly with kerrz instead of reading a precomputed table, with forward-mode derivatives of the spectrum with respect to the model parameters.

Equation numbers below refer to the paper.

## 0. Decisions (2026-09-25)
- **Observer-plane integration:** implement both methods. B1 (image-plane contours, one per disc radius) is the production path; B2 (image-plane pixel grid) is an independent cross-check.
- **Returning radiation:** deferred to milestone M5. rflag = 0 must be correct and differentiable first.
- **Interfaces:** an XSPEC local model, a Python wrapper and a Julia (SpectralFitting.jl) binding, all through a single C ABI.
- **Scope beyond kerrbb:**
  - free `r_in ≥ r_ms`;
  - any `η ≥ 0`;
  - optional higher-order images: the n = 1, 2 equatorial crossings. On the B2 path these come from `TracingConfig.winding`. On the B1 path they need their own contour solve per winding.
- **Default behaviour** still reproduces kerrbb: `r_in = r_ms`, primary image only.
- **Spin near zero:** spins with |a| < a_min are rejected with an error, where a_min = 1e-3 (the same value as kerrz's C wrapper clamp). The accepted range is −0.9999 ≤ a ≤ −a_min or a_min ≤ a ≤ 0.9999. The Page–Thorne and ISCO code is exact at a = 0 already, so only the ray-tracing stage needs the check.
- **kerrz dependency:** kerrz is a separate dependency, never vendored.
- **Validation:** compare against XSPEC `kerrbb` on its table grid points only. Call it through ndspec with the local HEASoft install, or through xspectrampoline.

## 1. What KERRBB computes

The observed photon spectrum (eq. 15):

    N(E) = N0 (E/keV)^2 ∫ dΩ̃_obs Υ(cos θ_e) / (exp[µ E / (g f̃_out^{1/4})] − 1)

with

- `N0 ∝ fcol^-4 (M/M☉)^2 (D/kpc)^-2` (eq. 16) and `µ ∝ fcol^-1 (Ṁ_eff/1e18 g s^-1)^-1/4 (M/M☉)^1/2` (eq. 17). These carry all of the dependence on M, D, Ṁ_eff and fcol.
- `dΩ̃_obs = (D/r_g)^2 dΩ_obs`, the solid angle on the observer's sky in units of r_g² (eq. 14, C28).
- `g = E_obs/E_em`, the disc-to-observer redshift of each ray (eq. C21: `g = (E† − ΩL†)/(1 − Ωλ)`, with `E† − ΩL† = χ/Γ`).
- `f̃_out(r) = 8π r_g² F_out / (3 Ṁ_eff)`, the dimensionless emitted flux (eq. 13).
- `Υ = 1` for isotropic emission, `Υ = 1/2 + 3/4 cos θ_e` for limb darkening (eq. D20), where θ_e is the emission angle to the disc normal in the comoving frame (eq. C23).

The emitted flux has three contributions: `F_out = F0 + F_in + F_S` (eq. D17).

- `F0` is Novikov–Thorne/Page–Thorne with a torque `g_in` at `r_in` (eq. D11), where `g_in Ω_in = η ε_in Ṁ` and `Ṁ = Ṁ_eff/(1+η)` (eqs. 2, 4).
- `F_in` and `F_S` come from returning radiation (eqs. D12, D16, D19, D21). Both are *linear* functionals of `F_out`.

KERRBB's defaults are `r_in = r_ms` and `r_out = 1e6 M`. It uses the primary image only (each ray is traced to its first crossing of the equatorial plane). The XSPEC parameters are `eta, a, i, Mbh, Mdd (=Ṁ_eff), Dbh, hd (=fcol), rflag, lflag, norm`.

## 2. Structure

The calculation separates into three stages. Each stage depends on fewer parameters than the one after it, so each can be cached on its own:

| Stage | Depends on | Output |
|---|---|---|
| A. Disc emissivity `f̃_out(r)` | a, η, rflag, lflag | f̃ on a radial grid |
| B. Image-plane samples | a, i | a set of samples `{w_k, r_k, g_k, cos θ_k}` |
| C. Spectrum | all (M, Ṁ_eff, D, fcol only through N0 and µ) | photons per energy bin |

The returning-radiation kernel in stage A depends only on a and lflag. It does not depend on i, η, Ṁ, M, D or fcol.

## 3. Components

Every numerical function is generic over a comptime scalar type `T` (`f64` or kerrz's `DualNumber(f64, N)`), following kerrz's own convention (e.g. `geodesic.NullGeodesic(T)`).

### 3.1 `constants.zig`
Constants in cgs units, plus the derived N0 and µ. Compute these from first principles rather than hard-coding 0.07205 and 0.1202; add a unit test that reproduces the paper's values.

### 3.2 `disc/kinematics.zig`: Keplerian orbits in the equatorial plane
`Ω, E†, L†, Γ, χ, ω, A, Δ` and `dΩ/dr` as functions of `(r, a)`, plus `r_ms`.
- **Reuse from kerrz:** `geometry.KerrMetric` (horizon, ISCO), `orbits.Keplerian`, `orbits.circularFourVelocity` and `orbits.lorentzFactorKeplerian`.
- **Write ourselves:** the closed forms that kerrz does not expose (E†, L†, dΩ/dr).

### 3.3 `disc/novikov_thorne.zig`: `f̃_0(r; a, η, r_in)`
- The Page & Thorne (1974) eq. 15n closed form for `f(r)`, written in terms of `x = √(r/M)` and the roots x1, x2, x3. It is valid for any `x0 = √(r_in/M)`, so `r_in > r_ms` comes for free.
- The torque term of eq. D11, normalised to Ṁ_eff.
- Tests:
  - efficiency `1 − E†(r_ms)` at a = 0 and a = 0.998;
  - `4π∫E† F0 r dr = ε_in Ṁ_eff` (eq. 3), in the no-returning-radiation limit;
  - large-r asymptotes `∝ r^-3` for η = 0 and `∝ r^-7/2` for η → ∞.

### 3.4 `disc/returning.zig`: self-irradiation (rflag = 1)
- **Grid:** for each absorbing radius r_a on a radial grid (about 100 points, log-spaced), build a solid-angle grid over the upper hemisphere of the comoving frame. The grid is non-uniform and concentrated toward the black-hole direction (the paper notes this matters most at large r_a).
- **Tracing** (reverse direction `(π−θ, π+φ)`, eq. D16):
  - **Reuse from kerrz:** `krz_frame` with `circularOrbitVelocity` for the comoving frame; `fromSkyAngles` / `geodesic.skyAnglesToVelocityFrame` to launch rays; `traceToAngle(π/2)` for the first equatorial crossing.
  - Classify each ray as returning (r_e ≥ r_in), captured, or escaped.
  - Compute `ĝ` from eq. C22 and `Υ(θ_e)` at the emitting end.
- **Kernel:** the result is a linear operator `K` (N_r × N_r) with `F_in + F_S = K F_out`. The F_S part is the cumulative integral of eq. D12 over S from eq. D19.
- **Solve:** `F_out = (I − K)^-1 F0`, one dense linear solve instead of the paper's five fixed-point iterations. `K` is cached per (a, lflag).
- **Validation for free:** the capture and escape fractions ι_BH, ι_ret and ι_esc (Figs. 2–3). The paper gives 1.7% returning and 0.66% captured at a = 0, and 27% and 4% at a = 0.9999 (η = 0). Energy conservation (eq. 8) is a second check.

### 3.5 `geometry/image.zig`: observer-plane integration (stage B)
Output: weighted samples such that `∫dΩ̃_obs h(r, g, cosθ) ≈ Σ_k w_k h(r_k, g_k, cosθ_k)`. There are two candidate methods (see Q1).

- **(B1) Image-plane contours per disc radius (production path).**
  - Choose radii r_j on a Gauss–Legendre rule in a mapped variable (e.g. `u = (r_in/r)^p`) from r_in to r_break.
  - For each r_j and image angle ϑ′ on a Gauss–Legendre or trapezoid rule, solve for the image radius ρ with `rootsolve.univariateSolveDual`. Use a dual slot for ρ plus slots for (a, i, r), and use kerrz's `NullGeodesic.fromImpactParameters` + `traceToAngle(π/2)` as the target function (the same construction as kerrz's `TargetRadiusContext`, but keeping the dual part).
  - At the root, compute g (eq. C21 or `redshift.keplerianRedshift`) and cos θ_e (`TraceResult.localAngles`), both as duals.
  - kerrz's `tools.TransferFunction` gives the same contours as plain f64, at about 3–6 ms per radius, so it serves as a value cross-check.
  - **Measure:** `dα dβ = ρ |∂ρ/∂r| dr dϑ′`. The factor ∂ρ/∂r is the r-slot of the root solve. Differentiating that factor with respect to (a, i) needs second derivatives: nest the duals, or take ∂ρ/∂r from a second implicit solve.
  - **Preferred variant: a boundary-fitted image grid.** For each ϑ′, solve only for the ISCO contour radius ρ_in(ϑ′; a, i) and the r_break contour radius ρ_out(ϑ′; a, i) with duals. Then place a Gauss–Legendre rule in s ∈ [0, 1] with `ρ = ρ_in + (ρ_out − ρ_in) s` (clustered toward ρ_in), trace every node directly, and integrate `∫dϑ′ ∫ρ dρ`. This needs only first derivatives. The moving ISCO boundary still enters through ρ_in(a, i). It also replaces the per-node root solves with one direct trace each.
  - **Why this one:** the lower limit r_in = r_ms(a) is an explicit integration limit, so the derivative with respect to a automatically includes the moving-boundary term.
- **(B2) Direct image-plane grid, as in the paper.**
  - Use a `(log r′, ϕ′)` grid on the fictitious disc-plane projection (eqs. C26–C28 and footnote 7). Trace every pixel with `fromImpactParameters` + `traceToAngle(π/2)`, at about 6 µs per ray, so 10⁴–10⁵ rays per spectrum.
  - It is simpler, but the step at the ISCO and horizon edges makes the per-ray derivative miss the boundary term, which biases ∂N/∂a.
- **Outer disc (r > r_break ≈ 10³–10⁴ M).** The kerrz transfer-function tool stops converging somewhere between r = 10⁴ (works, r_err ≈ 1.6e-4) and 10⁵ (hangs). Beyond r_break, use the weak-field limit: `dΩ̃ = cos i r dr dφ`, with g from the Keplerian Doppler shift plus the first-order gravitational redshift. Test for continuity at r_break.
- **Scope:** primary image only, to match KERRBB. Higher-order images could be added as an option later.

### 3.6 `spectrum.zig` (stage C)
- Photon flux per energy bin (XSPEC convention), from an n-point Gauss–Legendre rule in energy within each bin.
- Planck term in an overflow-safe form: `1/expm1(x)`, with a cutoff for x > 700 that is also well defined for dual numbers.
- `norm` multiplies the result.

### 3.7 `kerrzbb.zig`: top level
- A `Params(T)` struct and an `eval(T, params, energy_edges, out)` function.
- A cache keyed on (a, i) for stage B and on (a, lflag) for the returning kernel.
- Threading through the kerrz `ThreadPool`, over radii and over absorbing radii.

### 3.8 Autodiff strategy
- Stage B needs duals only in (a, i): `DualNumber(f64, 2)`. The returning kernel needs them only in a.
- M, Ṁ_eff, D and fcol enter only through N0 and µ. Their derivatives are analytic in stage C (`∂/∂µ` of the Planck term), so there is no need to push 7-component duals through the ray tracing. η enters f̃_0 in closed form.
- Output: `N_bin` and the Jacobian `∂N_bin/∂θ` for every free parameter.
- Test: compare against central finite differences on every parameter.

### 3.9 Interfaces (`c_api.zig` and bindings)
Candidates are listed in Q3: a C ABI for an XSPEC local model, a Python ctypes wrapper and a Julia SpectralFitting.jl binding.

### 3.10 Build
- `build.zig` and `build.zig.zon`, with kerrz as a package dependency pinned to a commit.
- Zig 0.15.2, the version kerrz requires. Zig is not currently installed on the Mac.

## 4. Validation targets
1. Disc-flux unit tests (§3.3).
2. a = 0, rflag = lflag = 0: compare against the paper's Fig. 14 (KERRBB vs corrected GRAD) at i = 20°, 60° and 85°.
3. Compare against XSPEC `kerrbb` at its table grid points in (a, i, η), for rflag and lflag each 0 or 1. Run it through ndspec (local HEASoft) or xspectrampoline.
4. Large-radius / low-energy limit: `N ∝ cos i` Newtonian scaling, and ezdiskbb-like behaviour at r ≫ r_in.
5. Returning radiation: ι fractions and spin equilibrium a_eq ≈ 0.9983 (isotropic) and 0.9986 (limb-darkened) (Fig. 4). Fig. 6 check: the rflag = 1 spectrum should match rflag = 0 with Ṁ scaled by about 1.23 (η = 0, a = 0.999).
6. Derivatives vs finite differences; smoothness of ∂N/∂a across the full spin range.

## 5. Milestones
1. **M0:** build skeleton, kerrz dependency, CI with `zig build test`.
2. **M1:** disc kinematics and Novikov–Thorne flux with η.
3. **M2:** image-plane integration (B1, with B2 as a cross-check), plus the outer weak-field region.
4. **M3:** spectrum and energy bins; compare against KERRBB with rflag = lflag = 0.
5. **M4:** derivatives and Jacobian output.
6. **M5:** returning radiation (kernel, linear solve, validation).
7. **M6:** limb darkening, interfaces, caching and threading, performance tuning.

## 6. Notes and issues found so far
- **Reading the kerrz source (commit 4b6d84e) confirmed:**
  - Every numerical routine is generic over `zad.DualNumber(f64, N)`, whose `Algebra` provides add, sub, mult, div, sqrt, cuberoot, pow, powi, exp, log, and the trig and hyperbolic functions.
  - `NullGeodesic(T).fromImpactParameters`, `fromSkyAngles` and `traceToAngle` propagate derivatives, and so do `orbits.circularFourVelocity`, `redshift.keplerianRedshift` and `TraceResult.localAngles`.
  - The `transfer-tables` `Trace` fields are plain `f64`, and `impactOffsetForRadius` discards the dual part. So B1 cannot take derivatives from `CunninghamTransferFunction`, and needs its own contour solver built on `rootsolve.univariateSolveDual`. Because the Newton update carries the extra dual slots, that solver returns the implicit derivatives ∂ρ/∂(a, i, r) when it converges.
  - Direct traces take about 2.6 µs each in a Debug build.
- **Spin near zero:**
  - The `|a| < 1e-3 → 1e-3` clamp lives only in the C wrapper (`wrappers/interface.zig`). The Zig core does not clamp.
  - At a = 0 the geodesic code panics in `Carlson.firstKind` (from `angularCache_normal`). At |a| = 1e-9 it returns wrong radii and NaN derivatives. At a = 1e-6 the values are correct but ∂r/∂a is ill-conditioned (−6.7e4 for one ray, against −7.5e-3 at a = 1e-3).
  - The angular antiderivatives need a small-a expansion. Decision: kerrzbb excludes |a| < 1e-3 (see §0).
- **ISCO derivative:** differentiating kerrz's closed-form `KerrMetric.isco` gives d r_ms/da = 0 at a = 0 (the sign(a)·√ branch). `disc.iscoRadius` takes kerrz's value and recovers the derivative with one Newton step on r² − 6r + 8a√r − 3a² = 0.
- **License:** kerrz stays a separate dependency (a `build.zig.zon` path during development, a pinned URL for releases) and is never vendored. Binaries that link kerrz fall under GPL-3.0; the kerrzbb source stays MIT.

- **M2 findings on kerrz** (to report upstream):
  - **Discontinuity at the case III → case II transition.** Near the critical curve, the equatorial crossing radius jumps where the radial roots change from case III to case II. Example: a = 0.998, i = 65.5°, image angle 3.24, ρ from 1.958 to 1.959 gives r from 1.2340 to 1.2398. Just before the jump, the case III derivative grows.
  - **Spurious escapes near edge-on at small spin.** For |a| ≲ 0.01 near edge-on, rays close to the α axis are wrongly reported as escaping (status `infinity`) at r ≳ 3e3–1e4.
  - **Noise in crossing radii.** Crossing radii carry about 1e-6 relative noise at r ~ 1e4, and about 1e-4 above i ≈ 88°.
  - **Precision loss above r ~ 1e5.** Crossings lose relative accuracy: 3e-4 at 1e6 and 5e-3 at 1e7.
  - **Assertion failure.** For extreme rays, `potentials.determineCase` can fail its assertion `r1.isReal()`. In release builds that assertion is undefined behaviour.
  - **Two root-solver failures (found 2026-09-28, worked around in kerrzbb).** Both abort MCMC runs.
    - **Cancellation in the resolvent cubic.**
      - **Location:** `rootsOfRadialPotential`, in the branch where the discriminant is negative.
      - **Mechanism:** w+ = cbrt(−Q/2 + sqrt(P³/27 + Q²/4)) cancels when Q > 0 and |P|³ ≪ Q². When the sum rounds to 0, all four roots are NaN, and `assert(a2 > 0)` in `radialCache_case_IV` fails.
      - **Example:** a = −0.99978, r_a = 156.7, η = 5.36e-3, λ = −1.117, where P = 2.7e-8.
      - **Proper fix, in kerrz:** take the non-cancelling sign, w+ = cbrt(−Q/2 − sign(Q)·sqrt(…)).
    - **k > 1 at the case III → II transition.**
      - **Mechanism:** where r3 and r4 merge (the critical curve), k = ((A+B)² − r21²)/(4AB) in `radialCache_case_III` tends to 1 and rounds above 1. `Complete.firstKind` then passes 1 − k < 0 to Carlson R_F, which reaches `unreachable`.
      - **Why kerrzbb hits it:** the returning kernel's inner-edge bisection converges onto exactly this boundary.
      - **Example:** a = 0.78593, r_a = 3.0235, η = 26.986, λ = −1.45763.
      - **Proper fix, in kerrz:** clamp k to at most 1 (or treat it as case II) near the double root.
    - **Tangential rays with widely spread roots (found 2026-09-29).**
      - **Mechanism:** a backward ray starting inside the ergosphere with near-zero energy at infinity has huge η and λ, so the roots span ±1e6. If it also starts almost at a turning point, rounding puts r above r3. Then x1² > 1 + √ε, beyond kerrz's clamp, and `assert(|x1| <= 1)` in `radialCache_case_I` fails.
      - **Example:** a = 0.94322, r_a = 1.99651, η = 1.22e10, λ = −1.24e6, x1² − 1 = 3.5e-7.
      - **Proper fix, in kerrz:** a relative tolerance in `clampRoundingErrors`, or treating r beyond a turning point as that turning point.
  - **Workaround in kerrzbb:** `src/trace_guard.zig` provides `unsafe(a, η, λ, r)`.
    - **What it checks:** resolvent cancellation and non-finite roots; the case classification of `determineCase`, without its assertions; and every precondition `radialCache` asserts, each with a margin: |x1| ≤ 1 (I), |x2| ≤ 1 (II), k < 1 and |x3| < 1 (III), a2 > 0 and 0 < g0 < 1 (IV).
    - **How often it triggers:** a few rays in 1.4e5 per kernel at most spins, 1e-3 at a = 0.998. Spectra are unchanged (bitwise) against the previous guard wherever that one did not crash.
    - **What callers do:** flagged rays are moved by a relative 1e-9 … 1e-3 in ψ (returning kernel) or in image radius (image plane). A ray that no nudge clears is dropped.
    - **Tests:** regression tests build the kernel at both failing spins.
    - **Smoothness:** the spectrum is smooth in a across the first failing spin (relative second differences ~3e-11 at h = 1e-6).

## 7. Development setup
- `build.zig.zon` points to `../kerrz` (a path dependency).
- `zig build test` runs the unit tests. Add `-Dtest-filter=<name>` to run a subset.
- `zig build validate` runs the physical validation (the escape fraction).
- Release builds of kerrz take several minutes to compile.
- The kerrz dependencies (zad, rootsolve, zfits, clippy) resolve from the Zig package cache.

## 8. Status
- M0 is done: build skeleton and a kerrz path dependency.
- M1 is done:
  - `constants.zig`: N0 and µ derived from cgs constants; they reproduce 0.07205 and 0.1202.
  - `quadrature.zig`: Gauss–Legendre rules.
  - `disc.zig`: Keplerian orbit quantities, the smooth ISCO derivative, the Page–Thorne `f` in a form that is regular at a = 0, and `f̃_0` with η.
- The M1 tests cover:
  - the closed form against eq. D13 by quadrature, for a in {−0.9, 0, 0.5, 0.998} and r_in in {1, 1.7}·r_ms;
  - energy conservation `∫E† f̃ r dr = 2ε_in/3` for η in {0, 1, 10};
  - the large-r asymptotes;
  - dual derivatives in (a, η) and in r_ms(a) against finite differences.
- M2 is done: `src/image.zig`.
  - **B1 (`traceImage`):** a boundary-fitted polar image grid. Contour radii come from a safeguarded Newton solve plus explicit implicit-function-theorem derivatives. The closed-form g and cos θ_e (eqs. C21, C23) agree with kerrz's `keplerianRedshift` and `localAngles`. Beyond r_break = 1e4 the grid switches to the weak-field projection.
  - **B2 (`tracePixels`):** a fixed pixel grid, used as the cross-check.
  - **Tests:**
    - contour roots and their derivatives against finite differences;
    - redshift and emission angle against kerrz;
    - projected area of a weakly lensed annulus against π cos i (r_out² − r_in²), agreeing to 1e-7;
    - B1 against B2 on the bolometric integral ∫ g⁴ f̃ dΩ̃: agreement to 7e-7 for (a, i) = (0.9, 30°), (0.9, 75°), (−0.5, 60°) and (0.998, 65.5°);
    - convergence of B1 under grid refinement: 1e-12, and 1e-6 at a = 0.998;
    - bolometric derivatives in (a, i) against finite differences, agreeing to 2e-6. The finite differences are limited by kerrz noise.
  - **Speed:** the default grid of 18,432 samples takes 44 ms in f64 and 99 ms with 2 derivative slots, in a Debug build.
  - **Parameter limits:** 1e-3 ≤ |a| ≤ 0.9999 and 0 < i ≤ 89°.
  - **Validation (`zig build validate`):** fraction of the F0 emission escaping in the primary image, integrated over the sphere. Results: 0.9748 (a = 0.1), 0.9621 (0.5), 0.9157 (0.9), 0.7882 (0.998). The paper gives 0.976 at a = 0, including returning radiation and all image orders.
- M3 is done: `src/spectrum.zig`.
  - `Spectrum(T).init(allocator, Params(T), image.Options)` prepares the emitters.
    - `.density(E)` returns the differential N(E) in photons keV⁻¹ cm⁻² s⁻¹.
    - `.binned(edges, out, n)` returns photons cm⁻² s⁻¹ per bin, computed with Gauss–Legendre nodes in energy.
    - `photonFlux(...)` wraps both.
  - The parameters follow kerrbb: eta, a, i, M, Ṁ_eff, D, fcol, norm, lflag, with an optional r_in.
  - Ray tracing runs with a three-slot dual in (a, i, r_in). The chain rule maps that onto the caller's slots, and the Planck-term derivatives are analytic.
  - Unit tests:
    - total photon flux against the analytic Σ W·2ζ(3)/x0³, agreeing to 1e-6;
    - the low-energy slope E^-2/3;
    - the sign of the limb-darkening effect;
    - all 8 parameter derivatives against finite differences, agreeing to 1e-5.
- **Comparison with XSPEC kerrbb (2026-09-25).** runkbb.f in HEASoft 6.36 evaluates N(E) = cc·FLUX0(a, i, η, E/ca), with ca = Mdd^¼ M^-½ fcol and cc = M²/D² fcol⁻⁴ ca². So the table in `kerrbb.fits` holds the differential spectrum for M = Ṁ = D = fcol = 1.
  - **Table layout:** 46 spins from −1 to 0.9999, 18 inclinations from 0° to 85° in steps of 5°, η in {0, 0.2, …, 1}, and 601 log-spaced energies from 1e-3 to 1e3 keV. The four columns are the (rflag, lflag) combinations.
  - **Method:** `validation/kerrbb_table_extract.py` reads the table nodes (it needs only numpy), and `zig build compare` evaluates `density` at the same nodes. There is no XSPEC interpolation anywhere in this comparison.
  - **Cases:** 216 table nodes. a ∈ {−0.9, −0.5, 0.1, 0.5, 0.6995, 0.9043, 0.9828, 0.9983, 0.9999}, i ∈ {5, 30, 60, 85}°, η ∈ {0, 0.6, 1}, lflag ∈ {0, 1}, rflag = 0.
  - **η = 0:** agreement is better than 0.13% wherever E·N exceeds 1e-3 of its peak and E ≥ 0.002 keV, for every spin, inclination and lflag. There is a constant offset of −0.04%, the same across energies and spins, most likely from different physical constants. At the lowest table energy (1e-3 keV, the outer disc for M = 1) the deviation is −0.6%.
  - **η > 0:** agreement is within 0.1% up to the peak. Above the peak the deviations reach ±2–5% at 10% of the peak and up to ±13% deep in the Wien tail.
    - The sign and size of the deviation vary irregularly with spin. They are zero for a ≥ 0.998, and present even at i = 5°.
    - Our spectra are converged to ≤3e-4 under 4× grid refinement.
    - Working interpretation: kerrbb's table does not resolve the step in emissivity at r_in that a finite torque produces. This is not proven.
  - Plots are in `validation/kerrbb_comparison_eta0.png` and `validation/kerrbb_comparison_eta1.png`.
  - **Binned check against XSPEC (PyXspec, `validation/kerrbb_reference.py`).** 60 cases: M = 10, Ṁ = 1, D = 10, fcol = 1.7, 200 log bins from 0.1 to 50 keV. The error splits into three parts:
    1. **XSPEC's own binning** (runkbb's trapezoid rule on the 0.01-dex table, compared against an accurate integral of the same table): about +1e-4 at the median, rising to +0.5% in the Wien tail (bins at 1e-4 of the peak). It is biased high because the tail is convex.
    2. **kerrzbb against the accurately integrated table at grid nodes:** η = 0 agrees to ≤ 0.08% everywhere, including the −0.035% constant offset. η = 1 shows the tail differences described above. Our binning is therefore consistent with the differential comparison.
    3. **Off-node spins** (0.9, 0.99, 0.998 in that run): XSPEC interpolates the spectra linearly between spin nodes. Doing the same linear interpolation between our own node spectra reproduces the XSPEC deviation: +7.5% against +7.9% for a = 0.9, i = 85°, η = 0; +2.0% against +2.5% at 30°; +1.3% against +1.7% for a = 0.998, i = 85°. The remainder is item 1.
  - The script's defaults now use the spin node values.
- M4 is done: `src/kerrzbb.zig`, the top-level interface that the C ABI and bindings will wrap.
  - `evaluate(allocator, Params, FreeSet, edges, flux, ?jacobian, Options)` works in plain f64 parameters in XSPEC units (i in degrees, Ṁ in 1e18 g/s, D in kpc).
    - `FreeSet` is an `EnumSet(Parameter)` over {eta, a, incl, mass, mdot, distance, fcol, norm, r_in}.
    - The Jacobian is row-major, with shape [bin][free parameter in enum order]. The inclination derivative is per degree.
    - The call dispatches at compile time to `DualNumber(f64, N)`, where N is the number of free parameters (0 to 9).
  - Tests:
    - the value-only path is identical to `spectrum.photonFlux`;
    - the full 9-parameter Jacobian (with free r_in) matches finite differences to 2e-5;
    - Jacobian columns are identical (to 1e-12) whether one or all parameters are free;
    - input validation.
  - `zig build derivative-scan`: a spin scan at i = 60° over 105 spins from −0.9998 to 0.99987, comparing dual ∂N/∂a and ∂N/∂i against finite differences (Richardson-extrapolated in a, with a step that scales as (1−a)) in bins at 1, 5 and 15 keV.
    - Below a = 0.99 the agreement is ≤ 1.2e-4 relative.
    - For a ≥ 0.99 the median is 2e-4, with scattered outliers up to 0.85%. Their sign changes from point to point, which is consistent with the kerrz noise and the case II/III jump near the ISCO contour affecting the finite differences.
    - ∂N/∂i agrees to ≤ 1.3e-3, except where ∂N/∂i ≈ 0.
    - (∂N/∂a)/N is smooth across the full range.
  - **Cost (Debug build, 200 bins):** value only 0.50 s; 2 free parameters 0.69 s; 5 free 0.78 s; all 9 free 0.84 s. The energy sum over emitters dominates, and speeding it up is part of M6.
- The interfaces are done (built before M5, at Ben's request).
  - **C ABI:** `src/c_api.zig` and `include/kerrzbb.h`. It provides `kzbb_evaluate` (params, a free-parameter bit mask, edges, flux, and an optional row-major Jacobian), `kzbb_default_options`, `kzbb_status_string` and `kzbb_version`. `zig build lib` builds the shared library and installs the header. `examples/example.c` has been built and run with zig cc.
  - **Python:** `python/kerrzbb` (ctypes and numpy; there is a `pyproject.toml`). `python/tests/test_bindings.py` passes against a Debug build of the library: the 9-parameter Jacobian matches finite differences, column ordering is checked, and errors are mapped to `KerrzBBError`.
  - **Julia:** `julia/KerrzBB` provides a `ccall` wrapper, `kerrzbb_flux`, and `KerrzBBModel`, a SpectralFitting.jl model.
    - The model's `config` field is a closure field, which is non-fitted.
    - `K` is SpectralFitting's normalisation.
    - The ForwardDiff dual output is assembled from kerrzbb's Jacobian for the parameters whose partials are non-zero.
    - This was written against SpectralFitting 0.7.3 (checked from source), but **it has not been run**: Julia is not reachable from the sandbox. Tests are in `julia/KerrzBB/test/runtests.jl`.
  - **XSPEC:** `xspec/lmodel_kerrzbb.dat` and `xspec/kerrzbb_xspec.cxx`.
    - The wrapper loads `KERRZBB_LIBRARY` with dlopen, so `initpackage` and `hmake` need no extra link flags.
    - It has been checked with a small driver against the library. It **has not been built inside XSPEC**.
  - The README now documents building, the parameters, the interfaces and the validation commands.
  - Recommend building the library with `ReleaseSafe`, because kerrz assertions are undefined behaviour in `ReleaseFast`.
- M5 is done: returning radiation (self-irradiation, rflag), in `src/returning.zig`.
  - **Method.** F_in + F_S = K F_out is discretised on 48 radial nodes (r_in to r_max = 1e4, clustered toward r_in). F_out is interpolated as r⁻³ × (piecewise linear in log r). One LU solve gives (I − K_in − D K_S) u = f̃_0, with D the trapezoid form of eq. D12.
    - **Kernel rays.** For each absorbing radius and each azimuth χ around the aberrated black-hole direction, rays are traced backward using the arriving photon's constants (eqs. C14, C15, C17), with theta_sign = −1 and radial_sign = sign(n_r). The radius where they started comes from kerrz `traceToAngle(π/2)` with winding 0.
    - **Energy shift and emission angle:** ĝ = G(r_e)/G(r_a) (eq. C22) and the emission angle from eq. C23, which gives limb darkening when enabled.
    - **Inner edge.** The integrand jumps where backward rays start landing at r_in, because F_out(r_in) = F_in(r_in) > 0. So for each χ the psi grid starts exactly at that edge, psi_in(χ): a coarse scan followed by bisection, with the implicit-function-theorem derivative when the edge is the r_e = r_in contour. The grid is clustered toward psi_in.
    - **Beyond r_max:** F_in ∝ r⁻³, and F_S keeps the form of eq. D12 with the stress integral frozen.
    - **Integration with the spectrum.** The kernel is built with the (a, r_in) geometry slots, lifted to the caller's dual type, and solved with η. It replaces `fluxNoReturn` in the spectrum.
  - **Tests:**
    - eq. D12 carries no net energy for an arbitrary S (1e-4);
    - net power equals ε_in Ṁ_eff with self-irradiation (4e-4);
    - ι_ret is 1.67% at a = 0.001 (paper 1.7%) and 25.6% at a = 0.9999 (paper 27%);
    - the Jacobian of 5 parameters (η, a, i, Ṁ, r_in) with rflag = lflag = 1 matches finite differences to 1e-4;
    - the spin derivative with r_in = r_ms(a) matches to 5e-3. The discretised kernel is not exactly smooth in a: finite differences with h and h/2 already differ by about 1e-3.
  - **Convergence (a = 0.998).**
    - F_in/F0 at r ≥ 3 r_in is stable to 0.3% between the default grid (48 × 48 × 24) and 4× finer grids.
    - It is noisier (about 3%) at 1.5 r_in, from structure near the photon orbit.
    - At a = 0.5 it is converged to 4 digits.
  - **Independent forward check (`zig build returning-fractions`):**
    - Method: rays traced forward from the emission point, with fates weighted by energy at infinity.
    - (ι_ret, ι_BH, ι_esc) results:
      - a = 0.001: (1.67%, 0.68%, 97.66%); the paper has (1.7, 0.66, 97.6).
      - a = 0.9999: (25.8%, 4.0%, 70.2%); the paper has (27, 4, 69).
    - The forward ι_ret agrees with the backward kernel to 1%.
  - **Paper Fig. 6** (a = 0.999, i = 30°, η = 0): the rflag = 1 spectrum equals the rflag = 0 spectrum with Ṁ × 1.23 to within 0.3–2%, as the paper states.
  - **Comparison with the kerrbb table, rflag = 1 (FLUX3/FLUX4), η = 0, lflag 0 and 1, i = 30/60/85°:**
    - a ≤ 0.90: max |dev| ≤ 0.5%.
    - a = 0.98: 0.8%.
    - a = 0.998: 1.5%.
    - a = 0.9999: 2–5%, rising to 8% in the Wien tail at 85°.
    - Above a ≈ 0.9 there is a systematic deficit at low energy (the outer disc), up to −1.6% at a = 0.9999, the same at every inclination. It corresponds to F_in about 5% lower than kerrbb's at large radii. Our forward and backward calculations agree with each other and give ι_ret about 5% (relative) below the paper's 27% at a = 0.9999. The difference therefore most likely lies in Li et al.'s returning-radiation amplitude at high spin, not in kerrzbb, but this is not proven.
    - With η = 1 the deviations are irregular in spin (±4% at low energy), like the rflag = 0, η > 0 case.
  - Timing (Debug build, 200 bins, a = 0.9, no caching yet):
    - value only: 0.95 s with rflag = 1, against 0.52 s without;
    - with (a, i) derivatives: 1.50 s;
    - with 8 free parameters: 1.64 s.
- M6 is done: caching, threading and performance.
  - **Caching.** `spectrum.Cache` holds the image samples, keyed on (a, i, r_in, image options), and the returning-radiation kernel, keyed on (a, r_in, lflag, kernel options). Each is stored in both a plain-f64 and a three-slot-dual variant, and keys ignore the thread count.
    - `kerrzbb.Model` wraps the cache.
    - The C API has `kzbb_model_create`, `kzbb_model_evaluate` and `kzbb_model_destroy`.
    - The Python `KerrzBB` object now holds a model.
    - Julia has `KerrzBBCache`, and `KerrzBBModel` carries one.
    - The XSPEC wrapper keeps one model per process; `KERRZBB_THREADS` sets its thread count.
    - Test: cached results are identical to uncached ones, with the expected hit counts.
  - **Threading.** `src/parallel.zig` (plain threads, chunked ranges, first error propagated) is used over image angles, over kernel rows and over energy bins or grid nodes. `n_threads` is set in `spectrum.Options` (0 means one per CPU) and passed through the C API options. Results are bitwise identical to serial runs.
  - **Energy sums.**
    - When bins × nodes is more than twice the number of grid nodes, N(E) is evaluated on a uniform ln E grid (step 0.02). Bins are then integrated with Gauss–Legendre on four-point Lagrange interpolation of ln N and of d ln N/dθ. This matches the direct quadrature to 1e-7 for values and 1e-6 for derivatives with 3000 bins.
    - Emitter merging (`merge_tolerance`) is available but off by default. At a tolerance of 1e-3 it cuts the emitter count about 4× with a 1e-5 change in values, but derivatives change at first order (8e-4).
  - The C options gained the returning-kernel grids, `n_threads`, `energy_grid` and `grid_step`, and invalid options are rejected.
  - **Timing (ReleaseFast, VM with 4 cores, 1 thread; `validation/benchmark.py`):**
    - New (a, i): 22 ms for the value, 38 ms with d/d(a, i, Ṁ).
    - New a with rflag = 1: 79 ms and 125 ms.
    - Cached: 17 ms and 25 ms.
    - The cost is the same for 200 and 3000 bins.
    - Four threads give about 3×.
    - ReleaseSafe is 10–20% slower than ReleaseFast.
    - The library builds in about 12 s.
- **Julia bindings verified (2026-09-25).** The tests pass on Ben's Mac (Julia 1.13, aarch64): the ccall wrapper, the cache, and ForwardDiff through `KerrzBBModel` matching kerrzbb's Jacobian to 1e-12.
  - Installation needs the University of Bristol AstroRegistry, which holds SpectralFitting and MultiLinearInterpolations.
  - `Libdl` is taken from Base, not declared as a dependency, because the Julia 1.13 resolver rejected the stdlib entry.

## CTF comparison (Fergus's suggestion)

`zig build ctf-compare -Doptimize=ReleaseFast` (~3 min), then `python validation/plot_ctf_compare.py`.
Figures: `validation/ctf_{cost,tabulated,spectra,gmax}.png`. One thread, 200-bin evaluation.
Test points sit mid-cell on kerrbb's grid: (a, i) = (0.55, 32.5), (0.917, 62.5), (0.9985, 32.5), (0.9985, 77.5).
Reference: B1 1024x768 (values); B1 256x192 with duals (derivatives). This measures integration
and interpolation error only; both methods share kerrz and the weak-field region (r > 1e3).

CTF path as it would be used in practice: tables built once per (a, i) node and stored; per radius
S(phi) = both branches of pi f/g on midpoint nodes in phi (g* = (1 - cos phi)/2, spectrally accurate),
resampled from the kerrz traces with 4-point Lagrange; evaluation by Gauss-Legendre in log r with
cubic interpolation between table radii; (a, i) interpolation linear or cubic, node-wise.

kerrz issues found (worked around in validation/ctf_compare.zig, to report upstream):
1. `isPathological` rejects traces with J > 1e6 (absolute) while J ~ r^2: near-extremum traces are
   dropped for r >~ 500, g_min/g_max underestimated, f suppressed near the g* edges; dA/dr 4.6% low
   at r = 1000, i = 30. Workaround: parabolic re-estimate of the extrema.
2. Autodiff d r / d beta is inaccurate near the alpha axis (beta = 0): 38% low at 1e-6 rad, 3% at
   1e-5, 0.16% at 1e-4, < 1e-4 beyond 1e-3 (checked against FD). kerrz's extremum search places traces
   there, so f at the g* edge is wrong. Workaround: skip traces with |sin theta| < 1e-3.
   Effect on B1 checked directly (scratch test, 4th-order FD with h = 1e-4, rho = 3-95,
   a = 0.55/0.998, i = 32.5/75): the derivatives B1 uses (d r/d rho, d r/d a, d r/d i at fixed
   image angle) are affected far less than d r/d beta: |AD - FD|/r <= 7e-5 even at 1e-6 rad
   from the axis, and <= 7e-8 (FD noise level) at B1's nearest node, pi/n_theta >= 3e-3 rad.
   B1 values use traced r and g only, not these derivatives.

Results:
- Per evaluation with geometry stored for the exact (a, i): both cost ~0.6-1 us per sample (the
  energy sum dominates). B1 64x48: 5 ms, <= 4e-7 (1.8e-4 at 77.5 deg). CTF 48 radii: 5 ms,
  4e-5 to 1.6e-3; 64 radii: 9 ms, 1e-5 to 8e-4. B1 traced from scratch: 7 ms (64x48), 25 ms (128x96).
- One-off cost per (a, i): B1 image 0.5-7 ms; CTF table 20-150 ms (kerrz root solves plus
  extremum refinement for ~200 traces per radius).
- Stored on an (a, i) grid: interpolation dominates for either method. At kerrbb spacing, cubic:
  5e-5 to 5e-4, 3-5e-3 at 77.5 deg; linear 4e-3 to 2e-2. Halving the spacing gives ~16x (cubic)
  for B1; CTF plateaus at its own table error. Derivatives of the interpolant: d ln N/da errors
  1e-4 to 1e-2 relative at kerrbb spacing, against ~1e-8 from B1's dual numbers.
- Maximum blueshift: B1 need not sample g_max; its integrand is smooth in (theta, rho), so Gauss-
  Legendre converges spectrally. B1 sample g reach within ~1e-3 of the CTF g_max(r).
- Conclusion: no speed or accuracy case for a CTF path in kerrzbb. Precomputing geometry on an
  (a, i) grid would save only the 2-6 ms of tracing per new (a, i), costs 1e-4 to 1e-2 accuracy
  and exact derivatives, and applies to B1 as much as to CTF. Option: B1 64x48 is converged to
  <= 4e-7 except at high inclination and could be a faster default for i <~ 70 deg.

## Plunging region (branch `plunging-region`, started 2026-12-01)

Goal: emission from inside the ISCO, following fullkerr (Mummery et al. 2024, MNRAS 531, 366; Mummery et al. 2025, arXiv:2505.13119; code at github.com/andymummeryastro/fullkerr).

- **Outside the ISCO nothing new is needed.** fullkerr's profile is Page–Thorne with boundary term (1 − δ_J) j0 x_I / x, which is eq. (D11) with η = δ_J j0 x_I Ω_I / [(1 − E_I)(E_I − Ω_I L_I)] and Ṁ_eff = (1 + η) Ṁ (`disc.etaFromDeltaJ`, checked against fullkerr's `kT_fk` to 1e-9).
- **Kinematics and redshift come from kerrz.** `orbits.plungingFourVelocity` (Mummery & Balbus 2022) and `redshift.keplerianRedshiftAsymptotic`, which switches to it below `metric.isco`. kerrz's `TraceResult.velocity` returns the backward-trace tangent for r and θ, and `keplerianRedshift` compensates by negating the medium's u^r. Checked (outside the repo) against the closed form 1/(u^t − λu^φ − k_r u^r) on ~1e4 plunging rays, including ones that pass a radial turning point: agreement 1e-12. cos θ_e = g√Q/r holds inside the ISCO too (no θ velocity).
- **B1 inner panel** (`image.Options.plunging`, `n_plunge`, `horizon_offset`): a second Gauss–Legendre panel in log ρ between the contour of r_lo = r₊(1 + 0.02) and the r_in contour. kerrz flags every crossing below 1.01 r₊ as captured, so r_lo must stay above that. With a test emissivity r⁻³ (finite at the horizon), the part below r₊(1.05) is ≤ 2e-5 of the plunging-region g⁴-weighted flux except at a = 0.998 (3e-3 of a region that is 7e-4 of the total).
  - Converged to ~1e-9 at moderate inclination, 3e-5 at i = 85° (default grid), 1.5e-3 at a = 0.998, i = 65.5° (ISCO contour on kerrz's case III/II jump). B2 agrees to its own resolution (3e-4 at 1024 × 2048).
  - Spin and inclination derivatives (including the moving horizon and ISCO contours) match finite differences to ~1e-7.
- **Not in fullkerr, deferred:** returning radiation from or onto the plunging region. rflag = 1 together with plunging emission must be rejected until then; so must r_in > r_ms.

- **Spectrum** (`src/plunge.zig`, `spectrum.Params.plunging`). Parameters as in fullkerr: δ_J, f_col,I (f2), ξ, with `mdot` the true accretion rate (still in 1e18 g/s) and Ṁ_eff = (1 + η(δ_J))Ṁ inside kerrzbb; `eta` must be 0, `r_in` null and rflag off. Inside the ISCO each emitter carries its own colour correction f_col,I(r_I/r)^ξ (weight × (f_col/f_loc)⁴, x0 × f_col/f_loc).
  - Tests: δ_J = 0 reproduces kerrbb with η = 0 (1e-13); restricted to samples outside the ISCO, plunging mode equals kerrbb with η(δ_J) and (1 + η)Ṁ (1e-12); all 10 parameter derivatives match finite differences (1e-5).
- **Intra-ISCO thermodynamics** (`plunge.Disc`, Mummery et al. 2024, eqs. A24–A32). Adiabatic plunge, de − (P + e)/ρ dρ = 0, with gas and radiation pressure, H = c_s r²/√(2GMr_I), Σ = Ṁ/(2πr|U^r|), |U^r| = c√(2/3r_I)(r_I/r − 1)^(3/2) + α^(1/2)c_s,I, T_c⁴ = (3κΣ/8)T_R⁴ with κ = κ_es + κ_ff (Kramers). With K = Σ√(2GMr_I)/r², ρ = K/c_s and P = Kc_s, so e and ρ depend on r only through K and the ODE is dT_c/dK in closed form.
  - RK4 in y = √(r_I/r − 1) (removes the √ singularity of U^r at the ISCO), 256 steps on a grid quadratic in y, cubic Hermite interpolation; generic over T, so the profile carries ∂/∂(a, M, Ṁ, δ_J).
  - At the ISCO, c_s,I solves c^(9/4) − Bc^(5/4) − A = 0 (fullkerr's `csI`, including the radiation-pressure B term fullkerr loses), and κ is iterated to self-consistency with κ_ff, so T_R is continuous at the ISCO. fullkerr uses κ_es alone there.
  - `plunge.Options`: α (0.1, fullkerr's hard-coded value), n_steps, end_offset (r₊(1 + 0.005); must be inside the image panel's end).
  - Tests: gas-only and radiation-only limits reproduce eqs. A34 and A33 (1e-6); converged to 1e-6 against 2048 steps over Ṁ = 0.14–14 × 1e18 g/s; derivatives in (a, M, Ṁ, δ_J) match finite differences (1e-5).
  - Against fullkerr's `return_temp` with the `rI` fix (sandbox, not in the repo): T_R agrees to ≤ 5e-4 for (a, M, ṁ, δ_J) = (0, 8.5, 0.1, 0.05) and (0.5, 10, 1, 0.04); 0.3–0.8 % for ṁ = 0.01 and for M = 10⁶, where κ_ff matters at the ISCO (with κ_es-only at the ISCO, as fullkerr, 0.2 %).
  - Mummery et al. (2025) eq. 3 writes the gas-pressure flux with [1 + ε⁻¹(r_I/r − 1)^(3/2)]^(−5/4); eq. A34 of Mummery et al. (2024), and the ODE here, give exponent −1 for the flux (−1/4 for T_R).

- **Top level** (`kerrzbb.zig`). `Params.plunging` (bool) with `delta_j`, `fcol_isco`, `xi`; the `Parameter` enum gains delta_j, fcol_isco, xi after r_in (Jacobian columns and C free-mask bits 0–8 unchanged). `kerrbb_parameters` and `plunging_parameters` are the free sets of each mode; a free parameter outside the mode's set (eta, r_in with plunging; delta_j, fcol_isco, xi without) is `FreeParameterNotUsed` (C status invalid_argument until step 9). Dispatch now covers up to 12 duals: ReleaseSafe library 9.3 → 11.1 MB, cold build 43 → 55 s.
  - Cost (ReleaseFast, 200 bins, a, i, Ṁ free, one thread, this VM): kerrbb mode 55 / 90 / 68 ms (new (a, i) value only / with derivatives / cached geometry), plunging mode 82 / 137 / 97 ms.
  - Tests: plunging evaluate equals the spectrum module (1e-14); the 10-parameter plunging Jacobian matches finite differences and its columns do not depend on which others are free; the cache reuses geometry across delta_J and not across the plunging switch; invalid combinations.

- **Validation against fullkerr** (`validation/fullkerr_compare.py`, `validation/fullkerr/driver.f90`, `zig build fullkerr-reference`). Builds fullkerr as released and with the three fixes above (each also restricted to inside or outside the ISCO), and compares N(E_mid) dE on fullkerr's own energy grid (300 log bins, 0.05–75 keV) with r_out = 1000:

      python validation/fullkerr_compare.py --fullkerr ~/path/to/fullkerr --out validation/fullkerr/plots

  Results (2026-12-01; five cases: MAXI J1820 Nu29 parameters, the Fig. 7 disc of Mummery et al. 2024, an i = 75° M33 X-7-like disc, a = 0.9, a = −0.5; "a = 0" is 0.001):
  - Against fixed fullkerr: total within 0.25 % from 0.5 keV to where the spectrum has fallen by 10⁶ (≤ 0.07 % for the MAXI J1820 case); inside-ISCO component within 0.5 %, outside within 1.2 %. The components differ more than the total because the two codes split image pixels at the ISCO differently.
  - Against released fullkerr (kerrzbb / fullkerr): inside-ISCO component 1.04–1.10 at 0.5–2 keV, 1.21–1.26 at 5 keV and 1.44–1.81 at 12–20 keV (the `rI` bug lowers c_s,I and the intra-ISCO temperature); total 1.02–1.15 at 5 keV, 1.04–1.37 at 8 keV, 1.08–1.73 at 12–20 keV, i.e. in the band that carries the plunging-region signal. The outer-grid bug adds 0.4–1.2 % at 0.5 keV.

- **Interfaces** (step 9). C ABI version 0.1.0 (breaking): `kzbb_Params` gains `plunging`, `delta_j`, `fcol_isco`, `xi` at the end; `kzbb_Options` gains `n_plunge`, `horizon_offset`, `plunge_alpha`, `plunge_steps`; free-mask bits `KZBB_DELTA_J`, `KZBB_FCOL_ISCO`, `KZBB_XI` (9–11); status `KZBB_FREE_PARAMETER_NOT_USED` (11); `kzbb_image_sample_count` now takes the parameters too (the plunging panel adds samples). A test translates `include/kerrzbb.h` with `@cImport` and checks every struct size and field offset, mask bit and status code against the Zig side. Python: `plunging`, `delta_j`, `fcol_isco`, `xi` keywords, `KERRBB_PARAMETERS` / `PLUNGING_PARAMETERS`. Julia: the same keywords in `kerrzbb_flux` and a `KerrzBBPlungingModel` for SpectralFitting; `zig build julia-reference` writes `ZIG_PLUNGING_REFERENCE` as well (not run here: no Julia in the sandbox). XSPEC: a second local model, `kerrzbbpl` (a, i, Mbh, Mdd = true rate, Dbh, hd, deltaJ, hdI, xi, lflag), with its own cached model instance.

- **Returning radiation with the plunging region** (2026-12-02). Backward rays that land between r_lo = r₊(1 + 0.02) and r_isco now count. Inside the ISCO the emitted flux is F_out = F_p + F_in: the intrinsic plunging flux plus the absorbed returning radiation, re-emitted thermally (no albedo, as kerrbb assumes for the disc); no stress term (free fall), and the momentum deposited by the absorbed photons is neglected. F_in inside is solved on `n_inner` = 16 extra unknowns (absorbers in the plunging frame), so the system stays one linear solve and F_out is continuous at the ISCO. Option `irradiate_plunging` (Zig only) switches the irradiation of the plunging gas off.
  - Kernel: a second ψ panel per (row, χ) from the edge of rays landing at r_lo to the r_isco edge (`n_psi_inner` = 24 Gauss–Legendre nodes; the original panel is unchanged); plunging absorbers use a general LNRF boost (`GasFrame`), and plunging emitters the redshift 1/(E (u^t − λu^φ − k_r u^r)) and cos θ_e = √Q/(r E_local).
  - **kerrz bug (for Fergus):** `TraceResult.velocity` sets the radial sign from sign(sn) alone. That matches dr/dτ for radial cases II and III but is reversed for case I (6 of 224 plunging rays in the test, all case I), so kerrzbb takes the sign at the emitter from r(τ) one small Mino-time step back instead. Yesterday's observer-ray check only met cases II and III.
  - Tests: the general frame reproduces the disc launch for a circular orbit (1e-12); the emitter radial sign against finite differences of r(τ) on 224 plunging rays (cases I–III); with no source and no irradiation the plunging kernel's disc rows and profile are bitwise the disc kernel's, and at spectrum level δ_J = 0 without irradiation is kerrbb with rflag (1e-12); continuity at the ISCO; doubling n_inner or n_psi_inner changes F_in by ≤ 1.5e-3 (n_chi, shared with the disc kernel, dominates at up to 0.8 % for 16 → 32); the 10-parameter Jacobian with plunging and rflag against finite differences.
  - Effect (a = 0.5, δ_J = 0.05, M = 10, Ṁ = 1.4e18 g/s): the plunging region's intrinsic power is 37 % of the disc's, and 12 % of it lands on the disc (4.5 % for the disc's own emission), so the inner disc's F_in rises by a factor 2.8 at the ISCO, 2.4 at 2 r_isco and 1.7 at 20 r_isco. Irradiating the plunging gas adds a further 7 % to what the disc absorbs.
  - Cost: the kernel at default resolution takes 0.54 s instead of 0.20 s (a = 0.3, one thread, ReleaseSafe, this VM): 16 more rows, a second ψ panel and a second edge search per (row, χ). It depends only on the spin, so fits that keep a fixed reuse it.
  - Interfaces: C options `n_plunge_radii`, `n_plunge_psi` (appended); XSPEC `kerrzbbpl` gains `rflag` (11 parameters); Python/Julia accept `returning_radiation` with `plunging`; Julia reference gains a plunging + rflag case.

- **Review fixes (2026-12-02).**
  - Plunging emitters in the returning kernel: the radial term of the emitter's local energy and cos θ_e need sign(E) for photons with negative energy at infinity (inside the ergosphere). Latent: every such backward ray ends at the horizon (0 of 6e5 sampled rays reach the gas), so no result changed bitwise. Covered by a test that rebuilds each launched photon's local energy from kerrz's plunging velocity.
  - `plunge.iscoState`: the opacity fixed-point iteration maps κ → ~C/κ when free-free dominates and oscillated (δ_J ≲ 1e-5, where the plunging flux is ≲ 1e-7 of the disc's); now damped and iterated to convergence. Spectra against fullkerr unchanged.
  - Plunging + rflag options must have image `horizon_offset` ≥ returning `horizon_offset` (else samples just above the panel's inner end got F_in = 0).
  - Not changed: `disc.iscoRadius` lies above kerrz's `metric.isco` by ≤ 1e-13 (relative) at a third of spins; a kernel ray landing in that window would trip kerrz's `r ≤ isco` assertion in `plungingFourVelocity`. kerrz's `velocity()` case-I sign bug cannot reach the image: 0 of 1.8e5 plunging-region image rays are case I.

Possible next steps: tuning `n_plunge`; refitting MAXI J1820+070 with `kerrzbbpl`.

fullkerr issues to keep in mind when comparing (as released, built with gfortran 13):
- `csI` uses an undeclared, uninitialised `rI` (implicitly typed) in the radiation-pressure term; it evaluates as 0. Replacing it with `r_isco` changes c_s,I/c from 1.07e-3 to 1.32e-3 and mid-plunge T_eff by ~3% (a = 0, M = 8.5, ṁ = 0.1, δ_J = 0.05).
- The straight-line loop (300 < r < 1000) uses the GR grid's `alpha` and `dOmega` instead of `alphan` and `dOmegan`: −32% at 0.1 keV, −7% at 0.2 keV, nothing above ~0.5 keV for those parameters. r_out = 1000.
- `t_r` is a non-SAVE local that is only set when the geometry is retraced; it works because gfortran puts it in static storage.
- `return_temp` takes its finite-difference partials with absolute steps, dx = 1e-5 m and dt = 1e-5 keV. At M = 10⁶ M☉ (r ~ 10¹⁰ m) the r step is at round-off and T_R inside the ISCO comes out up to 16 % high; with relative steps it agrees with kerrzbb to 0.8 %. Harmless at stellar masses.
