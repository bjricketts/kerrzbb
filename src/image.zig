//! The disc image: integration over the observer's sky.
//!
//! Produces weighted samples {w_k, r_k, g_k, cos_k} such that, for any
//! function h of the emission radius, redshift and emission angle,
//!
//!     integral dOmega~_obs h(r, g, cos theta_e)  ~=  sum_k w_k h(r_k, g_k, cos_k),
//!
//! with dOmega~_obs = d alpha d beta in units of r_g^2 (Li et al. 2005, eq. 14).
//! Only the primary image is included, as in KERRBB.
//!
//! With `Options.plunging`, the image of the plunging region between the
//! horizon and r_in is added as a second panel (r_in should then be the ISCO).
//! Inside the ISCO the emitter follows the plunging geodesic (kerrz
//! `orbits.plungingFourVelocity`, Mummery & Balbus 2022) and its redshift comes
//! from kerrz `redshift.keplerianRedshiftAsymptotic`.
//!
//! Two constructions are provided (the validation/ scripts call them B1 and
//! B2):
//!
//! - `traceImage` (production): a boundary-fitted polar grid on the image
//!   plane. For each image angle the radii of the r_in and r_break contours
//!   are root-solved, with their parameter derivatives from the implicit
//!   function theorem, and a Gauss-Legendre rule in log(rho) is placed between
//!   them. Beyond r_break a weak-field approximation is used. All samples carry
//!   derivatives with respect to whatever slots `T` holds.
//! - `tracePixels` (cross-check): a fixed polar pixel grid that keeps rays
//!   landing in [r_in, r_break], plus the same outer region. Values only.

const std = @import("std");
const kerrz = @import("kerrz");
const disc = @import("disc.zig");
const eval = @import("expr.zig").eval;
const quadrature = @import("quadrature.zig");
const parallel = @import("parallel.zig");

const KerrMetric = kerrz.KerrMetric;
const FourVector = kerrz.FourVector;
const NullGeodesic = kerrz.NullGeodesic;
const D0 = kerrz.DualNumber(f64, 0);
const D1 = kerrz.DualNumber(f64, 1);

/// kerrz's geodesic solutions lose accuracy as a -> 0, so smaller spins are
/// rejected.
pub const min_abs_spin: f64 = 1e-3;
/// Largest |a| accepted.
pub const max_abs_spin: f64 = 0.9999;
/// Nearly tangent rays lose precision in kerrz beyond this inclination.
pub const max_inclination: f64 = std.math.degreesToRadians(89.0);

/// Errors of the image construction: parameters outside the supported
/// ranges, an image-plane contour that cannot be found, invalid options.
pub const Error = error{
    SpinOutOfRange,
    InclinationOutOfRange,
    ContourNotBracketed,
    ContourNotConverged,
    InvalidOptions,
} || std.mem.Allocator.Error;

/// One image-plane sample: a patch of the observer's sky, where its ray
/// meets the disc, and the redshift and emission angle there.
pub fn Sample(comptime T: type) type {
    return struct {
        /// Solid-angle weight d alpha d beta, in r_g^2.
        weight: T,
        /// Radius at which the ray crosses the equatorial plane.
        r: T,
        /// Redshift g = E_obs / E_em (eq. E3).
        g: T,
        /// Cosine of the emission angle to the disc normal in the comoving
        /// frame (eq. C23).
        cos_em: T,
        /// Image-plane coordinates in r_g (value only; for visualisation).
        alpha: f64 = 0,
        beta: f64 = 0,
    };
}

/// Resolution of the boundary-fitted image (B1) and the observer.
pub const Options = struct {
    /// Image-plane angles (trapezoid rule, spectrally accurate for periodic
    /// integrands).
    n_theta: usize = 128,
    /// Gauss-Legendre nodes in log(rho) between the r_in and r_break contours.
    n_rho: usize = 96,
    /// Gauss-Legendre nodes in log(r) for the weak-field region.
    n_outer: usize = 48,
    /// Transition to the weak-field approximation. kerrz's equatorial
    /// crossings lose relative accuracy above ~1e5 r_g.
    r_break: f64 = 1e4,
    /// Outer disc radius (KERRBB: 1e6).
    r_out: f64 = 1e6,
    /// Observer radius used to launch rays.
    observer_distance: f64 = 1e12,
    /// Threads for the ray tracing (0: one per CPU).
    n_threads: usize = 1,
    /// A thread pool to run the ray tracing on instead of starting `n_threads` threads
    /// (see `parallel.Pool`); set by `kerrzbb.Model`. Results do not depend
    /// on it.
    pool: ?*parallel.Pool = null,
    /// Include the image of the plunging region, from just outside the horizon
    /// to r_in.
    plunging: bool = false,
    /// Gauss-Legendre nodes in log(rho) between the inner-shadow contour and
    /// the r_in contour (used when `plunging` is set).
    n_plunge: usize = 48,
    /// The plunging panel ends at r_lo = r_+ (1 + horizon_offset). kerrz
    /// reports every crossing below 1.01 r_+ as captured, so this must exceed
    /// 0.01. The emission cut off is redshifted towards nothing (g -> 0 at
    /// the horizon).
    horizon_offset: f64 = 0.02,
};

/// Image-plane radii per image angle inside r_break (both panels).
fn strongCount(opts: Options) usize {
    return opts.n_rho + if (opts.plunging) opts.n_plunge else 0;
}

/// Inner end of the plunging panel.
fn plungeInnerRadius(comptime T: type, metric: KerrMetric(T), opts: Options) T {
    return T.Algebra.mult(metric.horizon_radius, .promote(1 + opts.horizon_offset));
}

/// Check the spin and inclination ranges supported by the ray tracing.
pub fn checkParameters(a: f64, incl: f64) Error!void {
    if (@abs(a) < min_abs_spin or @abs(a) > max_abs_spin) return Error.SpinOutOfRange;
    if (!(incl > 0 and incl <= max_inclination)) return Error.InclinationOutOfRange;
}

fn checkOptions(opts: Options) Error!void {
    if (opts.plunging and !(opts.n_plunge >= 2 and opts.horizon_offset > 0.011)) return Error.InvalidOptions;
}

/// Everything needed to trace rays for one (a, incl).
fn Setup(comptime T: type) type {
    return struct {
        const Self = @This();
        const A = T.Algebra;

        a: T,
        incl: T,
        metric: KerrMetric(T),
        x_obs: FourVector(T),

        fn init(a: T, incl: T, distance: f64) Self {
            return .{
                .a = a,
                .incl = incl,
                .metric = KerrMetric(T).init(.one, a),
                .x_obs = .{ .t = .zero, .r = .promote(distance), .th = incl, .ph = .zero },
            };
        }

        const Hit = struct {
            r: T,
            geod: NullGeodesic(T),
            /// The ray fell into the horizon or escaped without crossing
            /// the equatorial plane.
            captured: bool,
            escaped: bool,
            /// The trace, needed for the redshift of plunging emitters.
            res: kerrz.TraceResult(T),
        };

        /// First equatorial crossing of the ray with impact parameters
        /// (alpha, beta).
        fn cross(self: Self, alpha: T, beta: T) Hit {
            const geod = NullGeodesic(T).fromImpactParameters(self.metric, self.x_obs, alpha, beta);
            const res = geod.traceToAngle(self.metric, .promote(std.math.pi / 2.0), .{});
            // kerrz returns a NaN radius for the rare ray it cannot trace
            // (an elliptic integral outside its domain); count it as captured.
            const traced = std.math.isFinite(res.r.x);
            return .{
                .r = res.r,
                .geod = geod,
                .captured = !traced or res.status == .event_horizon or res.status == .infinity,
                .escaped = res.status == .infinity,
                .res = res,
            };
        }

        /// Redshift and emission angle for the disc emitter at the crossing
        /// of `hit`: Keplerian outside the ISCO (closed form, `emission`),
        /// plunging inside it (kerrz). cos theta_e = g sqrt(Q) / r holds for
        /// both, because neither velocity has a theta component.
        fn emissionAt(self: Self, hit: Hit) struct { g: T, cos_em: T } {
            if (hit.r.x >= self.metric.isco.x) {
                const em = self.emission(hit.r, hit.geod.lambda, hit.geod.eta);
                return .{ .g = em.g, .cos_em = em.cos_em };
            }
            const g = kerrz.redshift.keplerianRedshiftAsymptotic(T, self.metric, hit.geod, hit.res);
            return .{ .g = g, .cos_em = eval("g * sqrt(carter) / r", .{ .g = g, .carter = hit.geod.eta, .r = hit.r }) };
        }

        /// Redshift and emission angle for a Keplerian emitter at `r`, from
        /// the constants of motion (eqs. C21, C23): g = (E - Omega L) /
        /// (1 - Omega lambda), cos theta_e = g sqrt(Q) / r.
        fn emission(self: Self, r: T, lambda: T, carter: T) struct { g: T, cos_em: T } {
            const orb = disc.Orbit(T).init(r, self.a);
            const g = eval("ef / (1 - omega * lambda)", .{ .ef = orb.energyFactor(), .omega = orb.omega, .lambda = lambda });
            const cos_em = eval("g * sqrt(carter) / r", .{ .g = g, .carter = carter, .r = r });
            return .{ .g = g, .cos_em = cos_em };
        }
    };
}

fn toImpact(comptime T: type, rho: T, theta: f64) [2]T {
    const A = T.Algebra;
    return .{ A.mult(rho, .promote(@cos(theta))), A.mult(rho, .promote(@sin(theta))) };
}

/// Radius (value only) on the image plane along angle `theta` whose primary
/// image lands on `r_target`. Safeguarded Newton iteration, derivative from a
/// one-slot dual.
fn contourValue(a: f64, incl: f64, distance: f64, theta: f64, r_target: f64) Error!f64 {
    const S = Setup(D1).init(.promote(a), .promote(incl), distance);

    const Eval = struct {
        fn f(s: Setup(D1), th: f64, rt: f64, rho: f64) struct { y: f64, dy: f64, valid: bool } {
            const ab = toImpact(D1, D1.promote(rho).diff(0), th);
            const hit = s.cross(ab[0], ab[1]);
            // Rays into the horizon lie inside the shadow: treat them as
            // landing at r = 0. Rays escaping to infinity lie outside the
            // disc image: treat them as landing beyond any target.
            if (hit.escaped) return .{ .y = rt, .dy = 0, .valid = false };
            if (hit.captured or !std.math.isFinite(hit.r.x)) return .{ .y = -rt, .dy = 0, .valid = false };
            return .{ .y = hit.r.x - rt, .dy = hit.r.dx[0], .valid = true };
        }
    };

    // Flat-space estimate of the contour: rho = r / sqrt(cos^2 + sin^2 / cos^2 i).
    const ci = @cos(incl);
    const flat = r_target / @sqrt(@cos(theta) * @cos(theta) + @sin(theta) * @sin(theta) / (ci * ci));

    var hi = 1.5 * flat + 10;
    var f_hi = Eval.f(S, theta, r_target, hi);
    var n: usize = 0;
    while (f_hi.y <= 0) : (n += 1) {
        if (n > 40 or hi > 1e3 * r_target) return Error.ContourNotBracketed;
        hi *= 2;
        f_hi = Eval.f(S, theta, r_target, hi);
    }
    var lo = @min(0.5 * flat, 0.5 * hi);
    var f_lo = Eval.f(S, theta, r_target, lo);
    n = 0;
    while (f_lo.y >= 0) : (n += 1) {
        if (n > 40) return Error.ContourNotBracketed;
        lo *= 0.5;
        f_lo = Eval.f(S, theta, r_target, lo);
    }

    var x = if (f_hi.dy > 0) hi - f_hi.y / f_hi.dy else 0.5 * (lo + hi);
    if (!(x > lo and x < hi)) x = 0.5 * (lo + hi);
    for (0..200) |_| {
        const fx = Eval.f(S, theta, r_target, x);
        if (fx.y == 0) return x;
        if (fx.y > 0) hi = x else lo = x;
        var next = if (fx.dy > 0) x - fx.y / fx.dy else 0.5 * (lo + hi);
        if (!(next > lo and next < hi)) next = 0.5 * (lo + hi);
        if (@abs(next - x) <= 1e-13 * x) {
            // Reject convergence onto a jump (e.g. a spurious escape reported
            // by kerrz for nearly edge-on rays at small spin).
            const check = Eval.f(S, theta, r_target, next);
            // Accept kerrz's noise in the crossing radius (~1e-6 relative at
            // r ~ 1e4 for rays near the alpha axis, ~1e-4 near edge-on) and
            // the small discontinuity kerrz shows where the radial roots
            // change from case III to case II (~2e-3 relative, seen on the
            // ISCO contour at a = 0.998). Reject anything larger.
            if (!check.valid or @abs(check.y) > 1e-2 * r_target) return Error.ContourNotConverged;
            return next;
        }
        x = next;
    }
    return Error.ContourNotConverged;
}

/// Contour radius with derivatives with respect to every slot of `T`, from
/// the implicit function theorem: d rho / dp = -(dF/dp) / (dF/d rho) with
/// F(rho, p) = r_cross(rho, p) - r_target(p).
fn contour(comptime T: type, s: Setup(T), theta: f64, r_target: T, distance: f64) Error!T {
    const rho0 = try contourValue(s.a.x, s.incl.x, distance, theta, r_target.x);
    if (T.N == 0) return .promote(rho0);

    const T1 = T.PushSlot();
    const s1 = Setup(T1).init(s.a.pushSlot(), s.incl.pushSlot(), distance);
    const ab = toImpact(T1, T1.promote(rho0).diff(0), theta);
    const hit = s1.cross(ab[0], ab[1]);
    const F = T1.Algebra.sub(hit.r, r_target.pushSlot());

    var out: T = .promote(rho0);
    inline for (0..T.N) |k| {
        out.dx[k] = -F.dx[k + 1] / F.dx[0];
    }
    return out;
}

fn trapezoidAngle(j: usize, n: usize) f64 {
    return 2.0 * std.math.pi * (@as(f64, @floatFromInt(j)) + 0.5) / @as(f64, @floatFromInt(n));
}

/// Weak-field samples for r_break <= r <= r_out. Rays are straight lines, so
/// the image of the disc point (r, phi) is alpha = r cos phi,
/// beta = r sin phi cos i (eq. C26), with lambda = -alpha sin i and
/// Q = (r^2 - a^2) cos^2 i (eq. C27). Relative corrections are O(r_g / r).
fn outerSamples(
    comptime T: type,
    allocator: std.mem.Allocator,
    s: Setup(T),
    out: []Sample(T),
    opts: Options,
) std.mem.Allocator.Error!void {
    const A = T.Algebra;
    const n_r = opts.n_outer;
    const x = try allocator.alloc(f64, n_r);
    defer allocator.free(x);
    const w = try allocator.alloc(f64, n_r);
    defer allocator.free(w);
    quadrature.gaussLegendre(x, w);

    const log_span = @log(opts.r_out / opts.r_break);
    const cos_i = A.cos(s.incl);
    const sin_i = A.sin(s.incl);
    const dphi = 2.0 * std.math.pi / @as(f64, @floatFromInt(opts.n_theta));

    var k: usize = 0;
    for (0..n_r) |ir| {
        const u = 0.5 * (x[ir] + 1);
        const r_val = opts.r_break * @exp(u * log_span);
        const r: T = .promote(r_val);
        const dr = r_val * log_span * 0.5 * w[ir];
        const carter = eval("(r^2 - a^2) * cos_i^2", .{ .r = r, .a = s.a, .cos_i = cos_i });
        for (0..opts.n_theta) |j| {
            const phi = trapezoidAngle(j, opts.n_theta);
            const lambda = eval("-(r * cos(phi) * sin_i)", .{ .r = r, .phi = phi, .sin_i = sin_i });
            const em = s.emission(r, lambda, carter);
            out[k] = .{
                .weight = A.mult(cos_i, .promote(r_val * dr * dphi)),
                .r = r,
                .g = em.g,
                .cos_em = em.cos_em,
                .alpha = r_val * @cos(phi),
                .beta = r_val * @sin(phi) * cos_i.x,
            };
            k += 1;
        }
    }
}

/// Number of samples `traceImage` returns for `opts` (n_theta image angles,
/// each with the strong-field and weak-field samples).
pub fn sampleCount(opts: Options) usize {
    return opts.n_theta * (strongCount(opts) + opts.n_outer);
}

/// Boundary-fitted image-plane samples. Caller owns the returned slice.
///
/// `a`, `incl` (radians) and `r_in` may carry derivative slots; `r_in` is
/// usually `disc.iscoRadius(T, a)`, and must be when `opts.plunging` is set.
///
/// Layout: for each image angle, `n_plunge` plunging-panel samples (only with
/// `opts.plunging`) then `n_rho` disc samples; then the weak-field samples.
pub fn traceImage(
    comptime T: type,
    allocator: std.mem.Allocator,
    a: T,
    incl: T,
    r_in: T,
    opts: Options,
) Error![]Sample(T) {
    const A = T.Algebra;
    try checkParameters(a.x, incl.x);
    try checkOptions(opts);

    const s = Setup(T).init(a, incl, opts.observer_distance);
    const out = try allocator.alloc(Sample(T), sampleCount(opts));
    errdefer allocator.free(out);

    const x = try allocator.alloc(f64, opts.n_rho);
    defer allocator.free(x);
    const w = try allocator.alloc(f64, opts.n_rho);
    defer allocator.free(w);
    quadrature.gaussLegendre(x, w);
    const dtheta = 2.0 * std.math.pi / @as(f64, @floatFromInt(opts.n_theta));

    const xp = try allocator.alloc(f64, if (opts.plunging) opts.n_plunge else 0);
    defer allocator.free(xp);
    const wp = try allocator.alloc(f64, xp.len);
    defer allocator.free(wp);
    if (opts.plunging) quadrature.gaussLegendre(xp, wp);

    const Ctx = struct {
        s: Setup(T),
        r_in: T,
        r_lo: T,
        x: []const f64,
        w: []const f64,
        xp: []const f64,
        wp: []const f64,
        dtheta: f64,
        out: []Sample(T),
        opts: Options,

        /// Samples for image angles [start, end); each angle owns n_rho
        /// consecutive entries of `out`.
        fn run(c: @This(), start: usize, end: usize) Error!void {
            const stride = strongCount(c.opts);
            for (start..end) |j| {
                const theta = trapezoidAngle(j, c.opts.n_theta);
                const rho_in = try contour(T, c.s, theta, c.r_in, c.opts.observer_distance);
                const rho_out = try contour(T, c.s, theta, .promote(c.opts.r_break), c.opts.observer_distance);
                var k = j * stride;
                if (c.opts.plunging) {
                    const rho_lo = try contour(T, c.s, theta, c.r_lo, c.opts.observer_distance);
                    c.panel(theta, rho_lo, rho_in, c.xp, c.wp, c.out[k .. k + c.opts.n_plunge]);
                    k += c.opts.n_plunge;
                }
                c.panel(theta, rho_in, rho_out, c.x, c.w, c.out[k .. k + c.opts.n_rho]);
            }
        }

        /// Gauss-Legendre rule in log(rho) between two contours along one
        /// image angle.
        fn panel(c: @This(), theta: f64, rho_a: T, rho_b: T, nodes: []const f64, weights: []const f64, dest: []Sample(T)) void {
            const log_a = A.log(rho_a);
            const log_span = A.sub(A.log(rho_b), log_a);
            for (dest, nodes, weights) |*o, xi, wi| {
                const u = 0.5 * (xi + 1);
                const rho = eval("exp(log_a + u * log_span)", .{ .log_a = log_a, .u = u, .log_span = log_span });
                // d alpha d beta = rho d rho d theta, with d rho = rho log_span du.
                const weight = eval("rho^2 * log_span * (0.5 * wi * dtheta)", .{ .rho = rho, .log_span = log_span, .wi = wi, .dtheta = c.dtheta });
                const ab = toImpact(T, rho, theta);
                const hit = c.s.cross(ab[0], ab[1]);
                if (hit.captured) {
                    o.* = .{ .weight = .zero, .r = c.r_in, .g = .one, .cos_em = .one, .alpha = ab[0].x, .beta = ab[1].x };
                } else {
                    const em = c.s.emissionAt(hit);
                    o.* = .{ .weight = weight, .r = hit.r, .g = em.g, .cos_em = em.cos_em, .alpha = ab[0].x, .beta = ab[1].x };
                }
            }
        }
    };
    try parallel.forRangeOn(Error, opts.pool, opts.n_threads, opts.n_theta, Ctx{
        .s = s,
        .r_in = r_in,
        .r_lo = plungeInnerRadius(T, s.metric, opts),
        .x = x,
        .w = w,
        .xp = xp,
        .wp = wp,
        .dtheta = dtheta,
        .out = out,
        .opts = opts,
    }, Ctx.run);
    const k = opts.n_theta * strongCount(opts);

    try outerSamples(T, allocator, s, out[k..], opts);
    return out;
}

/// Resolution of the fixed polar pixel grid (B2), the independent check
/// on `traceImage`.
pub const PixelOptions = struct {
    n_theta: usize = 512,
    n_rho: usize = 1024,
    /// Innermost image radius; must lie inside the shadow.
    rho_min: f64 = 0.5,
    base: Options = .{},
};

/// Fixed polar pixel grid (midpoint rule in log(rho) and theta), keeping
/// rays whose first equatorial crossing lies in [r_in, r_break]. Values only.
/// Caller owns the returned slice; unused entries are dropped.
pub fn tracePixels(
    allocator: std.mem.Allocator,
    a: f64,
    incl: f64,
    r_in: f64,
    opts: PixelOptions,
) Error![]Sample(D0) {
    try checkParameters(a, incl);
    try checkOptions(opts.base);
    const base = opts.base;
    const s = Setup(D0).init(.promote(a), .promote(incl), base.observer_distance);

    // Outer edge: a little beyond the widest flat-space image of r_break.
    const rho_max = 1.2 * base.r_break;
    const log_span = @log(rho_max / opts.rho_min);
    const dlog = log_span / @as(f64, @floatFromInt(opts.n_rho));
    const dtheta = 2.0 * std.math.pi / @as(f64, @floatFromInt(opts.n_theta));

    var list: std.ArrayList(Sample(D0)) = .empty;
    errdefer list.deinit(allocator);
    const r_min = if (base.plunging) plungeInnerRadius(D0, s.metric, base).x else r_in;

    for (0..opts.n_theta) |j| {
        const theta = trapezoidAngle(j, opts.n_theta);
        for (0..opts.n_rho) |i| {
            const rho = opts.rho_min * @exp(dlog * (@as(f64, @floatFromInt(i)) + 0.5));
            const ab = toImpact(D0, .promote(rho), theta);
            const hit = s.cross(ab[0], ab[1]);
            if (hit.captured or hit.r.x < r_min or hit.r.x >= base.r_break) continue;
            const em = s.emissionAt(hit);
            try list.append(allocator, .{
                .weight = .promote(rho * rho * dlog * dtheta),
                .r = hit.r,
                .g = em.g,
                .cos_em = em.cos_em,
                .alpha = ab[0].x,
                .beta = ab[1].x,
            });
        }
    }

    const n_outer = base.n_theta * base.n_outer;
    const start = list.items.len;
    try list.resize(allocator, start + n_outer);
    try outerSamples(D0, allocator, s, list.items[start..], base);
    return list.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Single rays and rings (validation/ring_benchmark.zig)

/// Where one ray crosses the disc plane and the emitter's redshift there.
pub fn RaySample(comptime T: type) type {
    return struct { r: T, g: T, captured: bool };
}

/// Traces single rays for one (a, incl), reusing the metric between rays.
pub fn Tracer(comptime T: type) type {
    return struct {
        const Self = @This();
        s: Setup(T),

        pub fn init(a: T, incl: T, distance: f64) Self {
            return .{ .s = Setup(T).init(a, incl, distance) };
        }

        /// First equatorial crossing of the ray with impact parameters
        /// (alpha, beta), with the Keplerian or plunging redshift there.
        pub fn ray(self: Self, alpha: T, beta: T) RaySample(T) {
            const hit = self.s.cross(alpha, beta);
            if (hit.captured) return .{ .r = hit.r, .g = .zero, .captured = true };
            return .{ .r = hit.r, .g = self.s.emissionAt(hit).g, .captured = false };
        }
    };
}

/// One sample of a ring of constant disc radius.
pub const RingSample = struct {
    /// Image radius of the ring at this image angle.
    rho: f64,
    /// Radius of the traced crossing (equals the ring radius to the contour
    /// tolerance).
    r: f64,
    g: f64,
    cos_em: f64,
    /// Jacobian |d alpha d beta / (dr ds)| = (rho / (dr/drho)) dtheta/ds in
    /// the ring's sampling coordinate s (see `traceRing`).
    jac: f64,
};

/// Samples of the ring r = r_target at s_j = 2 pi j / out.len, j = 0, ...,
/// out.len - 1, of the coordinate s with image angle tan(theta) =
/// kappa tan(s), kappa = `ringStretch(incl)`: each from one traced ray at the
/// contour radius. Values only.
///
/// Why s: the image of a ring is close to an ellipse with axis ratio cos i,
/// whose radius is analytic in theta only within artanh(cos i) of the real
/// axis (at the ends of the long axis, theta = 0 and pi), and equally spaced
/// samples converge like exp(-artanh(cos i) M / 2). The map to s moves those
/// singularities out and adds its own at s = pi/2 +- i artanh(kappa);
/// kappa = sqrt(cos i) puts both at artanh(sqrt(cos i)), which at i = 80 deg
/// is 2.5 times further out (samples concentrate towards the ends of the
/// long axis). The line kernels integrate in s, so `jac` includes dtheta/ds.
///
/// The contour radius of each sample starts Newton's method from a
/// prediction made from the samples before it (`predictContour`), which
/// usually lands it in two or three rays; the first sample, and any whose
/// iteration fails, use the bracketed solve `contourValue` instead.
pub fn traceRing(a: f64, incl: f64, r_target: f64, out: []RingSample, distance: f64) Error!void {
    _ = try traceRingCounted(a, incl, r_target, out, distance);
}

/// `traceRing`, returning how many samples after the first fell back to the
/// bracketed solve.
fn traceRingCounted(a: f64, incl: f64, r_target: f64, out: []RingSample, distance: f64) Error!usize {
    try checkParameters(a, incl);
    const s = Setup(D1).init(.promote(a), .promote(incl), distance);
    const kappa = ringStretch(incl);
    var fallbacks: usize = 0;
    for (out, 0..) |*o, j| {
        const theta = ringAngle(j, out.len, kappa);
        const guess = predictContour(out[0..j], out.len, kappa, incl, r_target);
        const newton = if (guess) |x0| ringNewton(s, theta, r_target, x0) else null;
        if (newton) |smp| {
            o.* = smp;
        } else {
            if (j > 0) fallbacks += 1;
            const rho = try contourValue(a, incl, distance, theta, r_target);
            o.* = ringSampleAt(s, theta, rho) orelse return Error.ContourNotConverged;
        }
        o.jac *= ringStretchDerivative(j, out.len, kappa);
    }
    return fallbacks;
}

/// The stretch kappa = sqrt(cos i) of the ring coordinate (see `traceRing`).
pub fn ringStretch(incl: f64) f64 {
    return @sqrt(@cos(incl));
}

/// s_j = 2 pi j / n.
fn ringParameter(j: usize, n: usize) f64 {
    return 2.0 * std.math.pi * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(n));
}

/// The image angle theta_j with tan(theta_j) = kappa tan(s_j), on the branch
/// that follows s_j.
fn ringAngle(j: usize, n: usize, kappa: f64) f64 {
    const s = ringParameter(j, n);
    return std.math.atan2(kappa * @sin(s), @cos(s));
}

/// dtheta/ds = kappa / (cos^2 s + kappa^2 sin^2 s) at s_j.
fn ringStretchDerivative(j: usize, n: usize, kappa: f64) f64 {
    const s = ringParameter(j, n);
    return kappa / (@cos(s) * @cos(s) + kappa * kappa * @sin(s) * @sin(s));
}

/// Flat-space image radius of the ring r at image angle theta:
/// r / sqrt(cos^2 theta + sin^2 theta / cos^2 i).
fn flatContour(incl: f64, theta: f64, r: f64) f64 {
    const ci = @cos(incl);
    return r / @sqrt(@cos(theta) * @cos(theta) + @sin(theta) * @sin(theta) / (ci * ci));
}

/// The contour radius of the next sample of a ring of `n`, from the samples
/// `prev` before it: the ratio q = rho / flatContour is smooth in s, so it is
/// extrapolated from the last three ratios (quadratic), two (linear) or one
/// (constant). Null for the first sample.
fn predictContour(prev: []const RingSample, n: usize, kappa: f64, incl: f64, r: f64) ?f64 {
    const j = prev.len;
    if (j == 0) return null;
    const Q = struct {
        n: usize,
        kappa: f64,
        incl: f64,
        r: f64,
        fn at(c: @This(), p: []const RingSample, k: usize) f64 {
            return p[k].rho / flatContour(c.incl, ringAngle(k, c.n, c.kappa), c.r);
        }
    };
    const c: Q = .{ .n = n, .kappa = kappa, .incl = incl, .r = r };
    const q1 = c.at(prev, j - 1);
    const q_next = if (j == 1)
        q1
    else if (j == 2)
        2 * q1 - c.at(prev, 0)
    else
        3 * q1 - 3 * c.at(prev, j - 2) + c.at(prev, j - 3);
    return q_next * flatContour(incl, ringAngle(j, n, kappa), r);
}

/// The ring sample at contour radius rho, or null if its ray is captured.
fn ringSampleAt(s: Setup(D1), theta: f64, rho: f64) ?RingSample {
    const ab = toImpact(D1, D1.promote(rho).diff(0), theta);
    const hit = s.cross(ab[0], ab[1]);
    if (hit.captured) return null;
    return ringSample(s, hit, rho);
}

fn ringSample(s: Setup(D1), hit: Setup(D1).Hit, rho: f64) RingSample {
    const em = s.emissionAt(hit);
    return .{ .rho = rho, .r = hit.r.x, .g = em.g.x, .cos_em = em.cos_em.x, .jac = rho / hit.r.dx[0] };
}

/// Newton's method for the contour radius from `x0`, keeping the traced ray
/// of the best point so that it is the sample: it stops when |r - r_target|
/// <= 1e-12 r_target, or, once a step gains less than a factor of ten (kerrz's
/// noise in the crossing radius, ~1e-8 relative near the ISCO), at the best
/// point if that is within 1e-7 r_target. Null, for the bracketed solve to
/// take over, if a ray is captured or escapes, dr/drho is not positive, a step
/// moves rho by more than half, or six rays do not get there.
fn ringNewton(s: Setup(D1), theta: f64, r_target: f64, x0: f64) ?RingSample {
    const Best = struct { x: f64, hit: Setup(D1).Hit, err: f64 };
    var best: ?Best = null;
    var x = x0;
    for (0..6) |_| {
        const ab = toImpact(D1, D1.promote(x).diff(0), theta);
        const hit = s.cross(ab[0], ab[1]);
        if (hit.captured or hit.escaped) return null;
        const f = hit.r.x - r_target;
        const dr = hit.r.dx[0];
        if (!(dr > 0)) return null;
        const err = @abs(f);
        const stalled = if (best) |b| err > 0.1 * b.err else false;
        if (best == null or err < best.?.err) best = .{ .x = x, .hit = hit, .err = err };
        if (err <= 1e-12 * r_target) break;
        if (stalled and best.?.err <= 1e-7 * r_target) break;
        const step = f / dr;
        if (!(@abs(step) <= 0.5 * x)) return null;
        x -= step;
    }
    const b = best orelse return null;
    if (!(b.err <= 1e-7 * r_target)) return null;
    return ringSample(s, b.hit, b.x);
}

/// `traceRing` for every radius in `radii`: `out` holds radii.len rings of
/// out.len / radii.len samples, ring k at out[k * m ..][0..m]. Whole rings
/// are handed out to the workers of `pool` (one at a time, see
/// `parallel.Pool.forEach`), so the samples of a ring are traced in order by
/// one thread and the result does not depend on the pool; null traces them
/// on the caller.
pub fn traceRings(pool: ?*parallel.Pool, a: f64, incl: f64, radii: []const f64, out: []RingSample, distance: f64) Error!void {
    try checkParameters(a, incl);
    if (radii.len == 0) return;
    std.debug.assert(out.len % radii.len == 0);
    const m = out.len / radii.len;
    const Rings = struct {
        a: f64,
        incl: f64,
        radii: []const f64,
        out: []RingSample,
        m: usize,
        distance: f64,

        fn one(c: @This(), k: usize, j: usize) Error!void {
            _ = k;
            try traceRing(c.a, c.incl, c.radii[j], c.out[j * c.m ..][0..c.m], c.distance);
        }
    };
    const ctx: Rings = .{ .a = a, .incl = incl, .radii = radii, .out = out, .m = m, .distance = distance };
    if (pool) |p| return p.forEach(Error, radii.len, ctx, Rings.one);
    for (0..radii.len) |j| try Rings.one(ctx, 0, j);
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

fn deg(x: f64) f64 {
    return std.math.degreesToRadians(x);
}

/// Observed bolometric flux proxy: sum w g^4 ftilde_0(r) (isotropic).
fn bolometric(comptime T: type, samples: []const Sample(T), a: T, r_in: T) T {
    var sum: T = .zero;
    for (samples) |smp| {
        if (smp.weight.x == 0) continue;
        const f = disc.fluxNoReturn(T, smp.r, a, r_in, .zero);
        sum = eval("sum + w * (g^4 * f)", .{ .sum = sum, .w = smp.weight, .g = smp.g, .f = f });
    }
    return sum;
}

test "contour lands on target radius, with implicit derivatives" {
    const D2 = kerrz.DualNumber(f64, 2);
    const a_val = 0.7;
    const i_val = deg(40);
    const dist = 1e12;
    for ([_]f64{ 0.3, 1.9, 4.0 }) |theta| {
        const a = D2.promote(a_val).diff(0);
        const incl = D2.promote(i_val).diff(1);
        const r_in = disc.iscoRadius(D2, a);
        const s = Setup(D2).init(a, incl, dist);
        const rho = try contour(D2, s, theta, r_in, dist);

        const s0 = Setup(D0).init(.promote(a_val), .promote(i_val), dist);
        const ab = toImpact(D0, .promote(rho.x), theta);
        try testing.expectApproxEqRel(r_in.x, s0.cross(ab[0], ab[1]).r.x, 1e-9);

        const h = 1e-6;
        const F = struct {
            fn solve(av: f64, iv: f64, th: f64) !f64 {
                const rin = disc.iscoRadius(D0, .promote(av)).x;
                return contourValue(av, iv, 1e12, th, rin);
            }
        };
        const d_a = (try F.solve(a_val + h, i_val, theta) - try F.solve(a_val - h, i_val, theta)) / (2 * h);
        const d_i = (try F.solve(a_val, i_val + h, theta) - try F.solve(a_val, i_val - h, theta)) / (2 * h);
        try testing.expectApproxEqRel(d_a, rho.dx[0], 1e-5);
        try testing.expectApproxEqRel(d_i, rho.dx[1], 1e-5);
    }
}

test "closed-form redshift agrees with kerrz" {
    const s = Setup(D0).init(.promote(0.9), .promote(deg(60)), 1e12);
    for ([_][2]f64{ .{ 4.0, 3.0 }, .{ -7.0, 1.0 }, .{ 2.0, -5.0 }, .{ 20.0, 8.0 } }) |ab| {
        const hit = s.cross(.promote(ab[0]), .promote(ab[1]));
        const res = hit.geod.traceToAngle(s.metric, .promote(std.math.pi / 2.0), .{});
        const em = s.emission(hit.r, hit.geod.lambda, hit.geod.eta);
        const g_kerrz = kerrz.redshift.keplerianRedshiftAsymptotic(D0, s.metric, hit.geod, res);
        const v_disc = kerrz.orbits.circularFourVelocity(D0, s.metric, hit.r);
        const angles = res.localAngles(s.metric, hit.geod, v_disc);
        try testing.expectApproxEqRel(g_kerrz.x, em.g.x, 1e-6);
        // kerrz reports the arriving (time-reversed) direction: theta_e = pi - theta.
        try testing.expectApproxEqRel(-@cos(angles.theta.x), em.cos_em.x, 1e-6);
    }
}

test "weak-lensing projected area" {
    const opts: Options = .{ .n_theta = 64, .n_rho = 32, .n_outer = 32, .r_break = 1e4, .r_out = 1e6 };
    const r_in = 1000.0;
    for ([_]f64{ 20, 75 }) |i_deg| {
        const samples = try traceImage(D0, testing.allocator, .promote(0.5), .promote(deg(i_deg)), .promote(r_in), opts);
        defer testing.allocator.free(samples);
        var area: f64 = 0;
        for (samples) |smp| area += smp.weight.x;
        const flat = std.math.pi * @cos(deg(i_deg)) * (opts.r_out * opts.r_out - r_in * r_in);
        try testing.expectApproxEqRel(flat, area, 1e-3);
    }
}

test "rings land on their radius and integrate to the image area" {
    const r_b = 30.0;
    for ([_][2]f64{ .{ 0.9, 30 }, .{ 0.5, 70 } }) |p| {
        const a = p[0];
        const incl = deg(p[1]);
        const r_in = disc.iscoRadius(D0, .promote(a)).x;

        // Area of the image of r_in <= r <= r_b from the boundary-fitted grid.
        const opts: Options = .{ .n_theta = 128, .n_rho = 64, .n_outer = 2, .r_break = r_b, .r_out = r_b * (1 + 1e-9) };
        const samples = try traceImage(D0, testing.allocator, .promote(a), .promote(incl), .promote(r_in), opts);
        defer testing.allocator.free(samples);
        var area_image: f64 = 0;
        for (samples[0 .. opts.n_theta * opts.n_rho]) |smp| area_image += smp.weight.x;

        // The same area from rings: Gauss-Legendre in log r, trapezoid in theta.
        const n_r = 24;
        const m = 64;
        var x: [n_r]f64 = @splat(0);
        var w: [n_r]f64 = @splat(0);
        quadrature.gaussLegendre(&x, &w);
        var ring: [m]RingSample = @splat(.{ .rho = 0, .r = 0, .g = 0, .cos_em = 0, .jac = 0 });
        const log_span = @log(r_b / r_in);
        var area_rings: f64 = 0;
        for (x, w) |xi, wi| {
            const r = r_in * @exp(0.5 * (xi + 1) * log_span);
            try traceRing(a, incl, r, &ring, 1e12);
            var sum: f64 = 0;
            for (ring) |smp| {
                // contourValue accepts kerrz's noise in the crossing radius
                // (1e-8 relative is seen here); see its comments.
                try testing.expectApproxEqRel(r, smp.r, 1e-6);
                sum += smp.jac;
            }
            area_rings += r * log_span * 0.5 * wi * sum * (2.0 * std.math.pi / @as(f64, m));
        }
        try testing.expectApproxEqRel(area_image, area_rings, 1e-7);
    }
}

test "predicted ring contours agree with the bracketed solve and rarely fall back" {
    for ([_][2]f64{ .{ 0.9, 30 }, .{ 0.9, 80 }, .{ 0.5, 60 }, .{ 0.998, 75 } }) |p| {
        const a = p[0];
        const incl = deg(p[1]);
        const r_in = disc.iscoRadius(D0, .promote(a)).x;
        for ([_]f64{ 1.0, 1.5, 20, 400 }) |scale| {
            const r = r_in * scale;
            for ([_]usize{ 32, 64 }) |m| {
                var ring: [64]RingSample = @splat(.{ .rho = 0, .r = 0, .g = 0, .cos_em = 0, .jac = 0 });
                const fallbacks = try traceRingCounted(a, incl, r, ring[0..m], 1e12);
                try testing.expect(fallbacks <= m / 4);
                for (ring[0..m], 0..) |smp, j| {
                    const rho = try contourValue(a, incl, 1e12, ringAngle(j, m, ringStretch(incl)), r);
                    // Both stop within kerrz's noise in the crossing radius.
                    try testing.expectApproxEqRel(rho, smp.rho, 1e-6);
                    try testing.expectApproxEqRel(r, smp.r, 1e-6);
                }
            }
        }
    }
}

test "stretched rings converge in the samples per ring at high inclination" {
    // The image area per unit radius, sum jac ds, at M = 32 against 128. In
    // image angle the error would be about exp(-artanh(cos i) M) = 4e-3; in
    // the stretched coordinate about exp(-artanh(sqrt(cos i)) M) = 8e-7.
    const a = 0.9;
    const incl = deg(80);
    var fine: [128]RingSample = @splat(.{ .rho = 0, .r = 0, .g = 0, .cos_em = 0, .jac = 0 });
    var coarse: [32]RingSample = @splat(.{ .rho = 0, .r = 0, .g = 0, .cos_em = 0, .jac = 0 });
    for ([_]f64{ 8, 20, 100 }) |r| {
        try traceRing(a, incl, r, &fine, 1e12);
        try traceRing(a, incl, r, &coarse, 1e12);
        var sum_fine: f64 = 0;
        for (fine) |smp| sum_fine += smp.jac;
        var sum_coarse: f64 = 0;
        for (coarse) |smp| sum_coarse += smp.jac;
        try testing.expectApproxEqRel(sum_fine / 128, sum_coarse / 32, 1e-4);
    }
}

test "rings traced on a pool equal rings traced in turn" {
    const a = 0.9;
    const incl = deg(60);
    const r_in = disc.iscoRadius(D0, .promote(a)).x;
    var radii: [7]f64 = @splat(0);
    for (&radii, 0..) |*r, k| r.* = r_in * @exp(0.8 * @as(f64, @floatFromInt(k)));
    const m = 32;
    var serial: [radii.len * m]RingSample = @splat(.{ .rho = 0, .r = 0, .g = 0, .cos_em = 0, .jac = 0 });
    var pooled = serial;
    try traceRings(null, a, incl, &radii, &serial, 1e12);
    const pool = try parallel.Pool.create(testing.allocator, 3);
    defer pool.destroy(testing.allocator);
    for (0..2) |_| {
        try traceRings(pool, a, incl, &radii, &pooled, 1e12);
        for (serial, pooled) |x, y| try testing.expectEqual(x, y);
    }
    for (radii, 0..) |r, k| {
        var one: [m]RingSample = @splat(.{ .rho = 0, .r = 0, .g = 0, .cos_em = 0, .jac = 0 });
        try traceRing(a, incl, r, &one, 1e12);
        for (one, serial[k * m ..][0..m]) |x, y| try testing.expectEqual(x, y);
    }
}

test "boundary-fitted image agrees with the pixel grid and converges" {
    for ([_][2]f64{ .{ 0.9, 30 }, .{ 0.9, 75 }, .{ -0.5, 60 }, .{ 0.998, 65.5 } }) |p| {
        const a: D0 = .promote(p[0]);
        const incl: D0 = .promote(deg(p[1]));
        const r_in = disc.iscoRadius(D0, a);

        const b1 = try traceImage(D0, testing.allocator, a, incl, r_in, .{});
        defer testing.allocator.free(b1);
        const b1_fine = try traceImage(D0, testing.allocator, a, incl, r_in, .{ .n_theta = 256, .n_rho = 192, .n_outer = 96 });
        defer testing.allocator.free(b1_fine);
        const b2 = try tracePixels(testing.allocator, a.x, incl.x, r_in.x, .{});
        defer testing.allocator.free(b2);

        const v1 = bolometric(D0, b1, a, r_in).x;
        const v1f = bolometric(D0, b1_fine, a, r_in).x;
        const v2 = bolometric(D0, b2, a, r_in).x;
        // 1e-12 typically; ~1e-6 at a = 0.998 where the ISCO contour crosses
        // kerrz's case III / case II discontinuity.
        try testing.expectApproxEqRel(v1f, v1, 3e-6);
        try testing.expectApproxEqRel(v2, v1, 1e-5);
    }
}

test "bolometric derivatives match finite differences" {
    const D2 = kerrz.DualNumber(f64, 2);
    const opts: Options = .{ .n_theta = 64, .n_rho = 48, .n_outer = 24 };
    for ([_][2]f64{ .{ 0.6, 45 }, .{ -0.3, 70 } }) |p| {
        const a = D2.promote(p[0]).diff(0);
        const incl = D2.promote(deg(p[1])).diff(1);
        const r_in = disc.iscoRadius(D2, a);
        const smp = try traceImage(D2, testing.allocator, a, incl, r_in, opts);
        defer testing.allocator.free(smp);
        const v = bolometric(D2, smp, a, r_in);

        const F = struct {
            fn eval(av: f64, iv: f64, o: Options) !f64 {
                const aa: D0 = .promote(av);
                const rin = disc.iscoRadius(D0, aa);
                const s = try traceImage(D0, testing.allocator, aa, .promote(iv), rin, o);
                defer testing.allocator.free(s);
                return bolometric(D0, s, aa, rin).x;
            }
        };
        // kerrz's traces carry ~1e-10 relative noise, so the finite
        // difference is noise-limited below h ~ 1e-4.
        const h = 3e-4;
        const d_a = (try F.eval(p[0] + h, deg(p[1]), opts) - try F.eval(p[0] - h, deg(p[1]), opts)) / (2 * h);
        const d_i = (try F.eval(p[0], deg(p[1]) + h, opts) - try F.eval(p[0], deg(p[1]) - h, opts)) / (2 * h);
        try testing.expectApproxEqRel(d_a, v.dx[0], 2e-6);
        try testing.expectApproxEqRel(d_i, v.dx[1], 2e-6);
    }
}

/// Plunging-region proxy: sum w g^4 h(r) over samples inside the ISCO, with
/// a test emissivity h = r^-3 that stays finite down to the horizon.
fn plungeProxy(comptime T: type, samples: []const Sample(T), r_isco: f64) T {
    var sum: T = .zero;
    for (samples) |smp| {
        if (smp.weight.x == 0 or smp.r.x >= r_isco) continue;
        sum = eval("sum + w * (g^4 * (1 / r^3))", .{ .sum = sum, .w = smp.weight, .g = smp.g, .r = smp.r });
    }
    return sum;
}

test "plunging panel converges and agrees with the pixel grid" {
    for ([_][2]f64{ .{ 0.9, 30 }, .{ -0.5, 60 }, .{ 0.1, 85 } }) |p| {
        const a: D0 = .promote(p[0]);
        const incl: D0 = .promote(deg(p[1]));
        const r_in = disc.iscoRadius(D0, a);
        // Default plunging-panel resolution; the near edge-on case needs it.
        const o: Options = .{ .plunging = true, .n_rho = 8, .n_outer = 2 };
        const fine: Options = .{ .plunging = true, .n_theta = 256, .n_plunge = 96, .n_rho = 8, .n_outer = 2 };
        const b1 = try traceImage(D0, testing.allocator, a, incl, r_in, o);
        defer testing.allocator.free(b1);
        const b1f = try traceImage(D0, testing.allocator, a, incl, r_in, fine);
        defer testing.allocator.free(b1f);
        const b2 = try tracePixels(testing.allocator, a.x, incl.x, r_in.x, .{ .base = o, .n_theta = 512, .n_rho = 1024, .rho_min = 1.0 });
        defer testing.allocator.free(b2);

        // Every plunging-panel sample lands between r_lo and r_in.
        const stride = o.n_plunge + o.n_rho;
        const r_lo = (1 + o.horizon_offset) * kerrz.KerrMetric(D0).init(.one, a).horizon_radius.x;
        for (0..o.n_theta) |j| for (b1[j * stride .. j * stride + o.n_plunge]) |smp| {
            try testing.expect(smp.weight.x > 0 and smp.r.x > r_lo and smp.r.x < r_in.x);
        };

        const v1 = plungeProxy(D0, b1, r_in.x).x;
        const v1f = plungeProxy(D0, b1f, r_in.x).x;
        const v2 = plungeProxy(D0, b2, r_in.x).x;
        // Boundary-fitted grid: spectral convergence (1e-9 at moderate
        // inclination, 3e-5 at 85 deg). Pixel grid: first order in the pixel
        // size at the panel edges.
        try testing.expectApproxEqRel(v1f, v1, 1e-4);
        try testing.expectApproxEqRel(v1, v2, 3e-3);
    }
}

test "plunging panel derivatives match finite differences" {
    const D2 = kerrz.DualNumber(f64, 2);
    const opts: Options = .{ .plunging = true, .n_theta = 48, .n_plunge = 32, .n_rho = 4, .n_outer = 2 };
    for ([_][2]f64{ .{ 0.6, 45 }, .{ -0.3, 70 } }) |p| {
        const a = D2.promote(p[0]).diff(0);
        const incl = D2.promote(deg(p[1])).diff(1);
        const r_in = disc.iscoRadius(D2, a);
        const smp = try traceImage(D2, testing.allocator, a, incl, r_in, opts);
        defer testing.allocator.free(smp);
        const v = plungeProxy(D2, smp, r_in.x);

        const F = struct {
            fn eval(av: f64, iv: f64, o: Options) !f64 {
                const aa: D0 = .promote(av);
                const rin = disc.iscoRadius(D0, aa);
                const s = try traceImage(D0, testing.allocator, aa, .promote(iv), rin, o);
                defer testing.allocator.free(s);
                return plungeProxy(D0, s, rin.x).x;
            }
        };
        const h = 3e-4;
        const d_a = (try F.eval(p[0] + h, deg(p[1]), opts) - try F.eval(p[0] - h, deg(p[1]), opts)) / (2 * h);
        const d_i = (try F.eval(p[0], deg(p[1]) + h, opts) - try F.eval(p[0], deg(p[1]) - h, opts)) / (2 * h);
        try testing.expectApproxEqRel(d_a, v.dx[0], 1e-5);
        try testing.expectApproxEqRel(d_i, v.dx[1], 1e-5);
    }
}
