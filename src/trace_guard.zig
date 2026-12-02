//! Guards against numerical failures in kerrz's radial root solver and the
//! radial antiderivatives, which end in an assertion or `unreachable` (a panic
//! in safe builds, undefined behaviour otherwise) inside `traceToAngle`.
//! Callers test `unsafe` before tracing and move the ray slightly.
//!
//! 1. Cancellation in the resolvent cubic (below).
//! 2. Near-double roots in case III. At the case III -> II transition (the
//!    critical curve, where r3 and r4 merge) the elliptic parameter
//!    k = ((A + B)^2 - r21^2) / (4 A B) of `radialCache_case_III` tends to 1,
//!    and rounding can give k > 1, so `Complete.firstKind` passes 1 - k < 0 to
//!    Carlson R_F, which reaches `unreachable`. The returning kernel's
//!    inner-edge bisection converges onto exactly this boundary. Example:
//!    a = 0.78593, r_a = 3.0235, carter = 26.986, lambda = -1.45763.
//!
//! 3. Rays starting at a turning point with widely spread roots. A backward
//!    ray from inside the ergosphere with near-zero energy at infinity has
//!    huge carter and lambda (roots spanning +-1e6), and when it also starts
//!    almost tangentially, rounding puts the start radius above r3, so
//!    x1^2 = (r31/r32)(r - r2)/(r - r1) exceeds 1 by more than kerrz's
//!    sqrt(eps) clamp and `radialCache_case_I` fails `|x1| <= 1`. Example:
//!    a = 0.94322, r_a = 1.99651, carter = 1.22e10, lambda = -1.24e6.
//!    `unsafe` therefore checks every precondition `radialCache` asserts.
//!
//! Cancellation in the resolvent cubic:
//! `kerrz.potentials.rootsOfRadialPotential` solves the resolvent cubic with
//! w+ = cbrt(-Q/2 + sqrt(P^3/27 + Q^2/4)) when the discriminant
//! -4 P^3 - 27 Q^2 is negative. For Q > 0 and |P|^3/27 << Q^2/4 the two terms
//! cancel: w+ loses precision, and when the sum rounds to zero w = -P/(3 w+)
//! is infinite, all four roots are NaN, and `traceToAngle` fails the
//! assertion `a2 > 0` in `radialCache_case_IV` (a panic in safe builds). The
//! roots themselves are well defined there; only the formula is unstable.
//!
//! This happens on a thin band P(carter, lambda) ~ 0 that any ray can cross, e.g.
//! a = -0.99978, carter = 5.36e-3, lambda = -1.117 (P = 2.7e-8). Until kerrz
//! evaluates w+ from the non-cancelling sign, callers test
//! `resolventCancels` before tracing and move the ray slightly off the band.

const std = @import("std");
const kerrz = @import("kerrz");

const D0 = kerrz.DualNumber(f64, 0);

/// Smallest 1 - k accepted for case III rays.
pub const k_margin = 1e-10;

/// Relative size of P^3/27 against Q^2/4 below which the cancellation is
/// treated as unsafe. The relative error of w+ is about eps / ratio, so 1e-8
/// keeps it below ~1e-8.
pub const ratio_tolerance = 1e-8;

/// Relative perturbations tried, in order, to move a ray off the band.
pub const nudges = [_]f64{ 1e-9, -1e-9, 1e-8, -1e-8, 1e-7, -1e-7, 1e-6, -1e-6, 1e-5, -1e-5, 1e-4, -1e-4, 1e-3, -1e-3 };

/// True if kerrz's radial roots for a ray with reduced constants (carter,
/// lambda) around a black hole of spin a (M = 1) are unreliable. Mirrors the
/// resolvent in kerrz potentials.zig (`rootsOfRadialPotential`).
pub fn resolventCancels(a: f64, carter: f64, lambda: f64) bool {
    const A = a * a - carter - lambda * lambda;
    const B = 2.0 * (carter + (lambda - a) * (lambda - a));
    const C = -a * a * carter;
    const P = -A * A / 12.0 - C;
    const Q = -A / 3.0 * ((A / 6.0) * (A / 6.0) - C) - B * B / 8.0;
    const disc = -4.0 * P * P * P - 27.0 * Q * Q;
    if (!(disc < 0) or !(Q > 0)) return false;
    return @abs(P * P * P) / 27.0 < ratio_tolerance * (Q * Q / 4.0);
}

/// Margin kept from the limits that kerrz asserts on the x variables of the
/// radial antiderivatives (|x| <= 1) and on g0 (0 < g0 < 1). kerrz clamps
/// rounding only up to sqrt(eps) ~ 1.5e-8, which is not enough for rays that
/// start near a turning point when the roots span many orders of magnitude.
pub const x_margin = 1e-9;

/// True if kerrz cannot safely trace a ray with reduced constants (carter,
/// lambda), starting at radius r, around spin a (M = 1). Checks, as kerrz
/// computes them:
///   - resolvent cancellation (`resolventCancels`) and non-finite roots;
///   - the case classification of `determineCase`, without its assertions;
///   - the preconditions `radialCache` asserts for that case: |x1| <= 1
///     (case I), |x2| <= 1 (II), k < 1 and |x3| < 1 (III), a2 > 0 and
///     0 < g0 < 1 (IV), each with a margin.
pub fn unsafe(a: f64, carter: f64, lambda: f64, r: f64) bool {
    if (resolventCancels(a, carter, lambda)) return true;
    const metric = kerrz.KerrMetric(D0).init(.one, .promote(a));
    const roots = kerrz.potentials.rootsOfRadialPotential(D0, metric, .promote(carter), .promote(lambda));
    const rs = [_]@TypeOf(roots.r1){ roots.r1, roots.r2, roots.r3, roots.r4 };
    for (rs) |root| {
        if (!std.math.isFinite(root.real().x) or !std.math.isFinite(root.imag().x)) return true;
    }
    const lo = -x_margin;
    const hi = 1.0 - x_margin;

    if (!roots.r2.isReal()) {
        // case IV (G&L B109): a2 = Im r2 > 0 and 0 < g0 < 1.
        const a2 = roots.r2.imag().x;
        if (!(a2 > 0)) return true;
        const Cc = subMultSqrt(roots.r3.sub(roots.r1), roots.r4.sub(roots.r2));
        const Dc = subMultSqrt(roots.r3.sub(roots.r2), roots.r4.sub(roots.r1));
        const f = 4.0 * a2 * a2;
        const g0_sq = (f - (Cc - Dc) * (Cc - Dc)) / ((Cc + Dc) * (Cc + Dc) - f);
        return !(g0_sq > x_margin and g0_sq < hi);
    }
    if (!roots.r1.isReal()) return true;
    const r1 = roots.r1.real().x;
    const r2 = roots.r2.real().x;

    if (!roots.r4.isReal()) {
        // case III (G&L B75): r3, r4 a complex pair; k < 1 and |x3| < 1.
        if (roots.r3.isReal()) return true;
        // As kerrz complexSubMultSqrt: Re sqrt((r3 - r)(r4 - r)).
        const Ak = subMultSqrt(roots.r3.addRe(.promote(-r2)), roots.r4.addRe(.promote(-r2)));
        const Bk = subMultSqrt(roots.r3.addRe(.promote(-r1)), roots.r4.addRe(.promote(-r1)));
        if (!(Ak * Bk > 0)) return true;
        const k = ((Ak + Bk) * (Ak + Bk) - (r2 - r1) * (r2 - r1)) / (4.0 * Ak * Bk);
        if (!(k < 1.0 - k_margin)) return true;
        const common = Bk * (r - r2) / (Ak * (r - r1));
        const x3 = (1.0 - common) / (1.0 + common);
        return !(@abs(x3) < hi);
    }

    if (!roots.r3.isReal()) return true;
    const r3 = roots.r3.real().x;
    const r4 = roots.r4.real().x;
    const tol = @sqrt(std.math.floatEps(f64));
    if (r4 <= r + tol) {
        // case II (G&L B45): |x2| <= 1.
        const x2_sq = (r3 - r1) / (r4 - r1) * ((r - r4) / (r - r3));
        return !(x2_sq > lo and x2_sq < hi);
    }
    // case I (G&L B26): |x1| <= 1.
    const x1_sq = (r3 - r1) / (r3 - r2) * ((r - r2) / (r - r1));
    return !(x1_sq > lo and x1_sq < hi);
}

fn subMultSqrt(x: anytype, y: anytype) f64 {
    return @sqrt(x.mag.x * y.mag.x) * @cos(0.5 * (x.arg.x + y.arg.x));
}

test "unsafe flags the failing rays and not ordinary ones" {
    // resolvent cancellation (case IV with NaN roots)
    try std.testing.expect(unsafe(-0.999780280584246, 5.3634897125661475e-3, -1.1170663198335424, 156.72564560681667));
    // case III with k -> 1
    try std.testing.expect(unsafe(0.7859251380181365, 2.6985981561941067e1, -1.4576264928527443, 3.0235044082542624));
    // case I starting at a turning point, roots spanning +-1.25e6
    try std.testing.expect(unsafe(0.9432202041806631, 1.2239311224967623e10, -1.2447727556940282e6, 1.9965058244394709));
    try std.testing.expect(!unsafe(0.998, 20.0, 3.0, 10.0));
    try std.testing.expect(!unsafe(-0.9, 5.0, -2.0, 10.0));
    try std.testing.expect(!unsafe(0.5, 30.0, -1.0, 8.0));
}

test "resolventCancels flags the failing ray and not ordinary ones" {
    try std.testing.expect(resolventCancels(-0.999780280584246, 5.3634897125661475e-3, -1.1170663198335424));
    try std.testing.expect(!resolventCancels(0.998, 20.0, 3.0));
    try std.testing.expect(!resolventCancels(-0.9, 5.0, -2.0));
}
