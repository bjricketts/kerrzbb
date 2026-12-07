//! Top-level model interface: the photon spectrum per energy bin and its
//! Jacobian with respect to any subset of the parameters.
//!
//! This is the entry point the C ABI and language bindings wrap. Parameters
//! follow XSPEC kerrbb (inclination in degrees, Mdot_eff in 1e18 g/s, D in
//! kpc), plus an optional inner radius.
//!
//! With `Params.plunging` the model adds emission from inside the ISCO and
//! takes fullkerr's parameterisation (see plunge.zig): the ISCO stress
//! delta_J replaces eta, `mdot` is the true accretion rate (still in
//! 1e18 g/s), and the ISCO colour correction f_col,I and its index xi apply
//! inside the ISCO. r_in must then be null. With returning radiation the
//! plunging region also irradiates the disc and is irradiated itself.

const std = @import("std");
const kerrz = @import("kerrz");
const spectrum = @import("spectrum.zig");
const parallel = @import("parallel.zig");
const image = @import("image.zig");

pub const Options = spectrum.Options;
/// Errors of `evaluate`: those of the spectrum, plus a Jacobian of the
/// wrong size and inconsistent free parameters.
pub const Error = spectrum.Error || error{
    JacobianSizeMismatch,
    FreeInnerRadiusWithoutValue,
    /// A free parameter has no effect in this mode: eta with plunging, or
    /// delta_j, fcol_isco or xi without it.
    FreeParameterNotUsed,
};

/// The model parameters, in the order of the Jacobian columns.
pub const Parameter = enum {
    eta,
    a,
    incl,
    mass,
    mdot,
    distance,
    fcol,
    norm,
    r_in,
    // Plunging region (fullkerr); only with `Params.plunging`.
    delta_j,
    fcol_isco,
    xi,
};

/// A set of free parameters, the columns of the Jacobian.
pub const FreeSet = std.EnumSet(Parameter);

/// The parameters of kerrbb mode (the most that can be free at once).
pub const kerrbb_parameters = FreeSet.initMany(&.{ .eta, .a, .incl, .mass, .mdot, .distance, .fcol, .norm, .r_in });
/// The parameters of plunging mode (the most that can be free at once).
pub const plunging_parameters = FreeSet.initMany(&.{ .a, .incl, .mass, .mdot, .distance, .fcol, .norm, .delta_j, .fcol_isco, .xi });

/// Model parameters in user units (XSPEC kerrbb conventions, plus the
/// plunging region).
pub const Params = struct {
    /// Torque parameter, >= 0.
    eta: f64 = 0,
    /// Signed spin, 1e-3 <= |a| <= 0.9999.
    a: f64,
    /// Inclination in degrees, 0 < i <= 89.
    incl: f64,
    /// Black hole mass in M_sun.
    mass: f64,
    /// Accretion rate in 1e18 g/s: effective (kerrbb's Mdot_eff) without
    /// `plunging`, true (fullkerr's) with it.
    mdot: f64,
    /// Distance in kpc.
    distance: f64,
    /// Spectral hardening factor.
    fcol: f64 = 1.7,
    norm: f64 = 1,
    /// Inner radius in r_g; null means the marginally stable orbit.
    r_in: ?f64 = null,
    limb_darkening: bool = false,
    returning_radiation: bool = false,
    /// Emission from inside the ISCO, fullkerr parameterisation.
    plunging: bool = false,
    /// ISCO stress parameter (plunging only), >= 0.
    delta_j: f64 = 0,
    /// Colour-correction factor at the ISCO (plunging only).
    fcol_isco: f64 = 1.7,
    /// Colour-correction index inside the ISCO (plunging only), >= 0.
    xi: f64 = 0,

    /// The value of parameter `p`.
    pub fn get(self: Params, p: Parameter) f64 {
        return switch (p) {
            .eta => self.eta,
            .a => self.a,
            .incl => self.incl,
            .mass => self.mass,
            .mdot => self.mdot,
            .distance => self.distance,
            .fcol => self.fcol,
            .norm => self.norm,
            .r_in => self.r_in.?,
            .delta_j => self.delta_j,
            .fcol_isco => self.fcol_isco,
            .xi => self.xi,
        };
    }
};

/// Evaluate the photon flux per bin (photons cm^-2 s^-1) for `edges` in keV.
///
/// If `jacobian` is given it must have length `flux.len * free.count()` and
/// receives d flux[b] / d p_k in row-major order (bin b, then free parameter
/// k in `Parameter` order). The inclination derivative is per degree.
pub fn evaluate(
    allocator: std.mem.Allocator,
    params: Params,
    free: FreeSet,
    edges: []const f64,
    flux: []f64,
    jacobian: ?[]f64,
    opts: Options,
) Error!void {
    return evaluateCached(allocator, params, free, edges, flux, jacobian, opts, null);
}

fn evaluateCached(
    allocator: std.mem.Allocator,
    params: Params,
    free: FreeSet,
    edges: []const f64,
    flux: []f64,
    jacobian: ?[]f64,
    opts: Options,
    cache: ?*spectrum.Cache,
) Error!void {
    std.debug.assert(flux.len + 1 == edges.len);
    if (free.contains(.r_in) and params.r_in == null) return Error.FreeInnerRadiusWithoutValue;
    const allowed = if (params.plunging) plunging_parameters else kerrbb_parameters;
    if (!free.differenceWith(allowed).eql(.initEmpty())) return Error.FreeParameterNotUsed;
    const n_free = if (jacobian != null) free.count() else 0;
    if (jacobian) |j| if (j.len != flux.len * n_free) return Error.JacobianSizeMismatch;
    inline for (0..@typeInfo(Parameter).@"enum".fields.len + 1) |n| {
        if (n == n_free) return evaluateN(n, allocator, params, free, edges, flux, jacobian, opts, cache);
    }
    unreachable;
}

/// A model instance that caches the ray tracing between calls. The image
/// samples depend only on (a, i, r_in, plunging) and the returning-radiation
/// kernel only on (a, r_in, lflag, plunging), so fits that vary M, Mdot, D,
/// fcol, eta, norm or the plunging-region parameters reuse them. Not
/// thread-safe: use one instance per thread (each call can itself use
/// `options.n_threads` threads).
///
/// With more than one thread, the model keeps a thread pool for the ray
/// tracing, the returning-radiation kernel and the energy sums, made on the
/// first call and reused, so calls do not start threads; it is remade if
/// `options.n_threads` changes. Results are the same as without it.
pub const Model = struct {
    allocator: std.mem.Allocator,
    options: Options,
    cache: spectrum.Cache,
    pool: ?*parallel.Pool = null,

    pub fn init(allocator: std.mem.Allocator, options: Options) Model {
        return .{ .allocator = allocator, .options = options, .cache = .init(allocator) };
    }

    pub fn deinit(self: *Model) void {
        if (self.pool) |p| p.destroy(self.allocator);
        self.cache.deinit();
    }

    /// As `evaluate`, with this model's options, cache and thread pool.
    pub fn evaluate(
        self: *Model,
        params: Params,
        free: FreeSet,
        edges: []const f64,
        flux: []f64,
        jacobian: ?[]f64,
    ) Error!void {
        var opts = self.options;
        opts.pool = self.threadPool();
        return evaluateCached(self.allocator, params, free, edges, flux, jacobian, opts, &self.cache);
    }

    /// The pool for `options.n_threads`, made or remade as needed; null for
    /// one thread, or if the threads cannot be started (the loops then start
    /// their own, as without a pool).
    fn threadPool(self: *Model) ?*parallel.Pool {
        const want = parallel.resolve(self.options.n_threads);
        if (self.pool) |p| {
            if (p.size() == want) return p;
            p.destroy(self.allocator);
            self.pool = null;
        }
        if (want <= 1) return null;
        self.pool = parallel.Pool.create(self.allocator, want) catch null;
        return self.pool;
    }
};

fn evaluateN(
    comptime N: usize,
    allocator: std.mem.Allocator,
    params: Params,
    free: FreeSet,
    edges: []const f64,
    flux: []f64,
    jacobian: ?[]f64,
    opts: Options,
    cache: ?*spectrum.Cache,
) Error!void {
    const T = kerrz.DualNumber(f64, N);

    // Seed one derivative slot per free parameter, in enum order.
    var values: std.EnumArray(Parameter, T) = .initFill(.zero);
    var slot: usize = 0;
    for (std.enums.values(Parameter)) |p| {
        var v: T = .promote(if (p == .r_in and params.r_in == null) 0 else params.get(p));
        if (N > 0 and free.contains(p)) {
            v.dx[slot] = 1;
            slot += 1;
        }
        values.set(p, v);
    }

    const deg: T = .promote(std.math.pi / 180.0);
    const p: spectrum.Params(T) = .{
        .eta = values.get(.eta),
        .a = values.get(.a),
        .incl = T.Algebra.mult(values.get(.incl), deg),
        .mass = values.get(.mass),
        .mdot = values.get(.mdot),
        .distance = values.get(.distance),
        .fcol = values.get(.fcol),
        .norm = values.get(.norm),
        .r_in = if (params.r_in != null) values.get(.r_in) else null,
        .limb_darkening = params.limb_darkening,
        .returning_radiation = params.returning_radiation,
        .plunging = if (params.plunging) .{
            .delta_j = values.get(.delta_j),
            .fcol_isco = values.get(.fcol_isco),
            .xi = values.get(.xi),
        } else null,
    };

    const out = try allocator.alloc(T, flux.len);
    defer allocator.free(out);
    const spec = try spectrum.Spectrum(T).initCached(allocator, p, opts, cache);
    defer spec.deinit();
    try spec.binned(edges, out, opts.n_energy);

    for (out, 0..) |v, b| {
        flux[b] = v.x;
        if (jacobian) |j| {
            inline for (0..N) |k| j[b * N + k] = v.dx[k];
        }
    }
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;
const test_opts: Options = .{ .image = .{ .n_theta = 64, .n_rho = 48, .n_outer = 24 } };
const test_edges = [_]f64{ 0.2, 0.7, 2.0, 5.0, 12.0 };

fn baseParams() Params {
    return .{ .eta = 0.2, .a = 0.8, .incl = 55, .mass = 8, .mdot = 1.5, .distance = 6, .fcol = 1.6, .norm = 1.1, .r_in = 3.5 };
}

test "value-only evaluation matches the spectrum module" {
    var p = baseParams();
    p.r_in = null;
    var flux: [4]f64 = @splat(0);
    try evaluate(testing.allocator, p, .initEmpty(), &test_edges, &flux, null, test_opts);

    const D0 = kerrz.DualNumber(f64, 0);
    var ref: [4]D0 = @splat(.zero);
    try spectrum.photonFlux(D0, testing.allocator, .{
        .eta = .promote(p.eta),
        .a = .promote(p.a),
        .incl = .promote(std.math.degreesToRadians(p.incl)),
        .mass = .promote(p.mass),
        .mdot = .promote(p.mdot),
        .distance = .promote(p.distance),
        .fcol = .promote(p.fcol),
        .norm = .promote(p.norm),
    }, &test_edges, &ref, test_opts);
    for (flux, ref) |f, r| try testing.expectApproxEqRel(r.x, f, 1e-14);
}

test "full Jacobian matches finite differences" {
    const p = baseParams();
    const free = kerrbb_parameters;
    var flux: [4]f64 = @splat(0);
    var jac: [4 * 9]f64 = @splat(0);
    try evaluate(testing.allocator, p, free, &test_edges, &flux, &jac, test_opts);

    try expectJacobianMatchesFiniteDifferences(p, free, test_opts, &flux, &jac, 2e-5, 1e-3);
}

/// Check the Jacobian `jac` (for `free`, at `p`) against central finite
/// differences, bin by bin, within rel_tol * max(|fd|, floor * flux). kerrz's
/// traces carry ~1e-10 noise, so the geometric parameters (a, incl, r_in)
/// take larger steps.
fn expectJacobianMatchesFiniteDifferences(
    p: Params,
    free: FreeSet,
    opts: Options,
    flux: []const f64,
    jac: []const f64,
    rel_tol: f64,
    floor: f64,
) !void {
    const n_bins = flux.len;
    const n_free = free.count();
    var it = free.iterator();
    var k: usize = 0;
    while (it.next()) |par| : (k += 1) {
        const rel: f64 = switch (par) {
            .a, .incl, .r_in => 3e-4,
            else => 1e-5,
        };
        const h = rel * @max(1.0, @abs(p.get(par)));
        var pp = p;
        var pm = p;
        setParam(&pp, par, p.get(par) + h);
        setParam(&pm, par, p.get(par) - h);
        var fp: [8]f64 = @splat(0);
        var fm: [8]f64 = @splat(0);
        try evaluate(testing.allocator, pp, .initEmpty(), &test_edges, fp[0..n_bins], null, opts);
        try evaluate(testing.allocator, pm, .initEmpty(), &test_edges, fm[0..n_bins], null, opts);
        for (0..n_bins) |b| {
            const fd = (fp[b] - fm[b]) / (2 * h);
            const tol = rel_tol * @max(@abs(fd), floor * flux[b]);
            testing.expectApproxEqAbs(fd, jac[b * n_free + k], tol) catch |err| {
                std.debug.print("parameter {s}, bin {d}: dual {e} fd {e}\n", .{ @tagName(par), b, jac[b * n_free + k], fd });
                return err;
            };
        }
    }
}

fn setParam(p: *Params, par: Parameter, v: f64) void {
    switch (par) {
        .eta => p.eta = v,
        .a => p.a = v,
        .incl => p.incl = v,
        .mass => p.mass = v,
        .mdot => p.mdot = v,
        .distance => p.distance = v,
        .fcol => p.fcol = v,
        .norm => p.norm = v,
        .r_in => p.r_in = v,
        .delta_j => p.delta_j = v,
        .fcol_isco => p.fcol_isco = v,
        .xi => p.xi = v,
    }
}

test "Jacobian with returning radiation matches finite differences" {
    var p = baseParams();
    p.returning_radiation = true;
    p.limb_darkening = true;
    const opts: Options = .{ .image = test_opts.image, .returning = .{ .n_radii = 24, .n_psi = 24, .n_chi = 12 } };
    const free = FreeSet.initMany(&.{ .eta, .a, .incl, .mdot, .r_in });
    var flux: [4]f64 = @splat(0);
    var jac: [4 * 5]f64 = @splat(0);
    try evaluate(testing.allocator, p, free, &test_edges, &flux, &jac, opts);

    // With the returning radiation switched off the flux must be lower.
    var p0 = p;
    p0.returning_radiation = false;
    var flux0: [4]f64 = @splat(0);
    try evaluate(testing.allocator, p0, .initEmpty(), &test_edges, &flux0, null, opts);
    for (flux, flux0) |f, f0| try testing.expect(f > f0);

    try expectJacobianMatchesFiniteDifferences(p, free, opts, &flux, &jac, 1e-4, 1e-2);
}

test "spin derivative with returning radiation and r_in at the ISCO" {
    var p = baseParams();
    p.r_in = null;
    p.a = 0.95;
    p.returning_radiation = true;
    const opts: Options = .{ .image = test_opts.image, .returning = .{ .n_radii = 24, .n_psi = 24, .n_chi = 12 } };
    var flux: [4]f64 = @splat(0);
    var jac: [4]f64 = @splat(0);
    try evaluate(testing.allocator, p, FreeSet.initOne(.a), &test_edges, &flux, &jac, opts);
    const h = 3e-4;
    var pp = p;
    var pm = p;
    pp.a += h;
    pm.a -= h;
    var fp: [4]f64 = @splat(0);
    var fm: [4]f64 = @splat(0);
    try evaluate(testing.allocator, pp, .initEmpty(), &test_edges, &fp, null, opts);
    try evaluate(testing.allocator, pm, .initEmpty(), &test_edges, &fm, null, opts);
    for (0..4) |b| {
        const fd = (fp[b] - fm[b]) / (2 * h);
        // The discretised kernel is not exactly smooth in a: rays switch
        // between landing inside and outside r_in, or being captured, away
        // from the resolved inner edge. Finite differences with h and h/2
        // differ by ~1e-3, which sets the tolerance here.
        testing.expectApproxEqRel(fd, jac[b], 5e-3) catch |err| {
            std.debug.print("bin {d}: dual {e} fd {e}\n", .{ b, jac[b], fd });
            return err;
        };
    }
}

test "Jacobian columns do not depend on which other parameters are free" {
    const p = baseParams();
    var flux: [4]f64 = @splat(0);
    var full: [4 * 9]f64 = @splat(0);
    try evaluate(testing.allocator, p, kerrbb_parameters, &test_edges, &flux, &full, test_opts);
    const subset = FreeSet.initMany(&.{ .a, .fcol, .r_in });
    var part: [4 * 3]f64 = @splat(0);
    try evaluate(testing.allocator, p, subset, &test_edges, &flux, &part, test_opts);
    const cols = [_]usize{ @intFromEnum(Parameter.a), @intFromEnum(Parameter.fcol), @intFromEnum(Parameter.r_in) };
    for (0..4) |b| for (cols, 0..) |c, k| {
        try testing.expectApproxEqRel(full[b * 9 + c], part[b * 3 + k], 1e-12);
    };
}

test "cached model reuses the ray tracing and gives identical results" {
    var p = baseParams();
    p.returning_radiation = true;
    const opts: Options = .{ .image = test_opts.image, .returning = .{ .n_radii = 16, .n_psi = 16, .n_chi = 8 }, .n_threads = 3 };
    var model = Model.init(testing.allocator, opts);
    defer model.deinit();
    const free = FreeSet.initMany(&.{ .a, .mdot });
    var flux: [4]f64 = @splat(0);
    var jac: [8]f64 = @splat(0);
    var ref: [4]f64 = @splat(0);
    var ref_jac: [8]f64 = @splat(0);
    for ([_]f64{ 1.5, 2.0, 2.5 }) |mdot| {
        p.mdot = mdot;
        try model.evaluate(p, free, &test_edges, &flux, &jac);
        var serial = opts;
        serial.n_threads = 1;
        try evaluate(testing.allocator, p, free, &test_edges, &ref, &ref_jac, serial);
        try testing.expectEqualSlices(f64, &ref, &flux);
        try testing.expectEqualSlices(f64, &ref_jac, &jac);
    }
    try testing.expectEqual(@as(usize, 2), model.cache.geometry_hits);
    try testing.expectEqual(@as(usize, 2), model.cache.kernel_hits);
    // One pool of three workers, kept across the calls above.
    const pool = model.pool.?;
    try testing.expectEqual(@as(usize, 3), pool.size());
    // A value-only call uses the plain-number cache entries.
    try model.evaluate(p, .initEmpty(), &test_edges, &flux, null);
    try testing.expectApproxEqRel(ref[0], flux[0], 1e-12);
    p.a = 0.7;
    try model.evaluate(p, free, &test_edges, &flux, &jac);
    try testing.expectEqual(@as(usize, 2), model.cache.geometry_hits);
    try testing.expectEqual(pool, model.pool.?);
    // A new thread count remakes the pool; one thread needs none.
    model.options.n_threads = 2;
    try model.evaluate(p, free, &test_edges, &flux, &jac);
    try testing.expectEqual(@as(usize, 2), model.pool.?.size());
    var serial = opts;
    serial.n_threads = 1;
    try evaluate(testing.allocator, p, free, &test_edges, &ref, &ref_jac, serial);
    try testing.expectEqualSlices(f64, &ref, &flux);
    try testing.expectEqualSlices(f64, &ref_jac, &jac);
    model.options.n_threads = 1;
    try model.evaluate(p, free, &test_edges, &flux, &jac);
    try testing.expect(model.pool == null);
}

test "input validation" {
    var p = baseParams();
    p.r_in = null;
    var flux: [4]f64 = @splat(0);
    var jac: [4]f64 = @splat(0);
    try testing.expectError(Error.FreeInnerRadiusWithoutValue, evaluate(testing.allocator, p, FreeSet.initOne(.r_in), &test_edges, &flux, &jac, test_opts));
    try testing.expectError(Error.JacobianSizeMismatch, evaluate(testing.allocator, p, FreeSet.initMany(&.{ .a, .incl }), &test_edges, &flux, &jac, test_opts));
    p.a = 0.0;
    try testing.expectError(image.Error.SpinOutOfRange, evaluate(testing.allocator, p, .initEmpty(), &test_edges, &flux, null, test_opts));
    p.a = 0.5;
    p.r_in = 1.0;
    try testing.expectError(spectrum.Error.InnerRadiusBelowIsco, evaluate(testing.allocator, p, .initEmpty(), &test_edges, &flux, null, test_opts));
}

fn plungingParams() Params {
    return .{
        .a = 0.3,
        .incl = 55,
        .mass = 8.5,
        .mdot = 1.2,
        .distance = 3,
        .fcol = 1.7,
        .norm = 1.1,
        .plunging = true,
        .delta_j = 0.04,
        .fcol_isco = 1.9,
        .xi = 1.5,
        .limb_darkening = true,
    };
}

test "plunging mode matches the spectrum module" {
    const p = plungingParams();
    var flux: [4]f64 = @splat(0);
    try evaluate(testing.allocator, p, .initEmpty(), &test_edges, &flux, null, test_opts);
    const D0 = kerrz.DualNumber(f64, 0);
    var ref: [4]D0 = @splat(.zero);
    try spectrum.photonFlux(D0, testing.allocator, .{
        .eta = .zero,
        .a = .promote(p.a),
        .incl = .promote(std.math.degreesToRadians(p.incl)),
        .mass = .promote(p.mass),
        .mdot = .promote(p.mdot),
        .distance = .promote(p.distance),
        .fcol = .promote(p.fcol),
        .norm = .promote(p.norm),
        .limb_darkening = true,
        .plunging = .{ .delta_j = .promote(p.delta_j), .fcol_isco = .promote(p.fcol_isco), .xi = .promote(p.xi) },
    }, &test_edges, &ref, test_opts);
    for (flux, ref) |f, r| try testing.expectApproxEqRel(r.x, f, 1e-14);
}

test "plunging Jacobian matches finite differences" {
    const p = plungingParams();
    const free = plunging_parameters;
    const n_free = free.count();
    var flux: [4]f64 = @splat(0);
    var jac: [4 * 10]f64 = @splat(0);
    try evaluate(testing.allocator, p, free, &test_edges, &flux, &jac, test_opts);

    try expectJacobianMatchesFiniteDifferences(p, free, test_opts, &flux, &jac, 2e-5, 1e-3);

    // Columns do not depend on which other parameters are free.
    const subset = FreeSet.initMany(&.{ .a, .delta_j, .xi });
    var part: [4 * 3]f64 = @splat(0);
    try evaluate(testing.allocator, p, subset, &test_edges, &flux, &part, test_opts);
    const cols = [_]usize{ 0, 7, 9 }; // positions of a, delta_j, xi in plunging_parameters
    for (0..4) |b| for (cols, 0..) |c, kk| {
        try testing.expectApproxEqRel(jac[b * n_free + c], part[b * 3 + kk], 1e-12);
    };
}

test "cached model in plunging mode" {
    var model = Model.init(testing.allocator, test_opts);
    defer model.deinit();
    var p = plungingParams();
    var flux: [4]f64 = @splat(0);
    var ref: [4]f64 = @splat(0);
    for ([_]f64{ 0.02, 0.04, 0.08 }) |dj| {
        p.delta_j = dj;
        try model.evaluate(p, .initEmpty(), &test_edges, &flux, null);
        try evaluate(testing.allocator, p, .initEmpty(), &test_edges, &ref, null, test_opts);
        try testing.expectEqualSlices(f64, &ref, &flux);
    }
    try testing.expectEqual(@as(usize, 2), model.cache.geometry_hits);
    // Switching the plunging region off needs different geometry.
    p.plunging = false;
    try model.evaluate(p, .initEmpty(), &test_edges, &flux, null);
    try testing.expectEqual(@as(usize, 2), model.cache.geometry_hits);
}

test "plunging input validation" {
    var flux: [4]f64 = @splat(0);
    var jac: [4]f64 = @splat(0);
    var p = plungingParams();
    // Parameters that do nothing in the chosen mode cannot be free.
    try testing.expectError(Error.FreeParameterNotUsed, evaluate(testing.allocator, p, FreeSet.initOne(.eta), &test_edges, &flux, &jac, test_opts));
    p.r_in = 7;
    try testing.expectError(Error.FreeParameterNotUsed, evaluate(testing.allocator, p, FreeSet.initOne(.r_in), &test_edges, &flux, &jac, test_opts));
    try testing.expectError(spectrum.Error.InvalidParameter, evaluate(testing.allocator, p, .initEmpty(), &test_edges, &flux, null, test_opts));
    p = plungingParams();
    p.eta = 0.1;
    try testing.expectError(spectrum.Error.InvalidParameter, evaluate(testing.allocator, p, .initEmpty(), &test_edges, &flux, null, test_opts));
    p = baseParams();
    try testing.expectError(Error.FreeParameterNotUsed, evaluate(testing.allocator, p, FreeSet.initOne(.delta_j), &test_edges, &flux, &jac, test_opts));
    var jac2: [8]f64 = @splat(0);
    try testing.expectError(Error.FreeParameterNotUsed, evaluate(testing.allocator, p, FreeSet.initMany(&.{ .r_in, .xi }), &test_edges, &flux, &jac2, test_opts));
}

test "plunging Jacobian with returning radiation matches finite differences" {
    var p = plungingParams();
    p.returning_radiation = true;
    const opts: Options = .{ .image = test_opts.image, .returning = .{ .n_radii = 24, .n_psi = 24, .n_chi = 12, .n_inner = 12, .n_psi_inner = 16 } };
    const free = plunging_parameters;
    var flux: [4]f64 = @splat(0);
    var jac: [4 * 10]f64 = @splat(0);
    try evaluate(testing.allocator, p, free, &test_edges, &flux, &jac, opts);

    // Returning radiation can only add flux.
    var p0 = p;
    p0.returning_radiation = false;
    var flux0: [4]f64 = @splat(0);
    try evaluate(testing.allocator, p0, .initEmpty(), &test_edges, &flux0, null, opts);
    for (flux, flux0) |f, f0| try testing.expect(f > f0);

    try expectJacobianMatchesFiniteDifferences(p, free, opts, &flux, &jac, 1e-4, 1e-2);
}
