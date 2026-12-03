//! C ABI for kerrzbb. See include/kerrzbb.h for the documented interface.

const std = @import("std");
const kerrzbb = @import("kerrzbb.zig");
const image = @import("image.zig");
const spectrum = @import("spectrum.zig");
const kerrz = @import("kerrz");

const Parameter = kerrzbb.Parameter;
const n_parameters = @typeInfo(Parameter).@"enum".fields.len;

/// Model parameters, as `kzbb_Params` in include/kerrzbb.h: XSPEC kerrbb
/// conventions plus the plunging region. C ints are booleans (0 or 1).
pub const Params = extern struct {
    eta: f64,
    a: f64,
    incl: f64,
    mass: f64,
    mdot: f64,
    distance: f64,
    fcol: f64,
    norm: f64,
    r_in: f64,
    use_r_in: c_int,
    limb_darkening: c_int,
    returning_radiation: c_int,
    plunging: c_int,
    delta_j: f64,
    fcol_isco: f64,
    xi: f64,
};

/// Numerical options, as `kzbb_Options` in include/kerrzbb.h; obtain the
/// defaults with `kzbb_default_options`.
pub const Options = extern struct {
    n_theta: usize,
    n_rho: usize,
    n_outer: usize,
    n_energy: usize,
    r_break: f64,
    r_out: f64,
    observer_distance: f64,
    n_radii: usize,
    n_psi: usize,
    n_chi: usize,
    r_max: f64,
    n_threads: usize,
    energy_grid: c_int,
    grid_step: f64,
    n_plunge: usize,
    horizon_offset: f64,
    plunge_alpha: f64,
    plunge_steps: usize,
    n_plunge_radii: usize,
    n_plunge_psi: usize,
};

/// Status codes of the C functions, as `KZBB_*` in include/kerrzbb.h.
pub const Status = enum(c_int) {
    success = 0,
    out_of_memory = 1,
    spin_out_of_range = 2,
    inclination_out_of_range = 3,
    inner_radius_below_isco = 4,
    invalid_parameter = 5,
    free_inner_radius_without_value = 6,
    /// Reserved: not used.
    reserved_7 = 7,
    contour_failed = 8,
    invalid_argument = 9,
    singular_system = 10,
    free_parameter_not_used = 11,
};

fn statusFromError(err: kerrzbb.Error) Status {
    return switch (err) {
        error.OutOfMemory => .out_of_memory,
        error.SpinOutOfRange => .spin_out_of_range,
        error.InclinationOutOfRange => .inclination_out_of_range,
        error.InnerRadiusBelowIsco => .inner_radius_below_isco,
        error.InvalidParameter => .invalid_parameter,
        error.FreeInnerRadiusWithoutValue => .free_inner_radius_without_value,
        error.SingularSystem => .singular_system,
        error.ContourNotBracketed, error.ContourNotConverged => .contour_failed,
        // Options are validated before evaluation; InvalidOptions only
        // remains for combinations the C options cannot express.
        error.JacobianSizeMismatch, error.InvalidOptions => .invalid_argument,
        error.FreeParameterNotUsed => .free_parameter_not_used,
    };
}

fn toOptions(o: Options) kerrzbb.Options {
    return .{
        .image = .{
            .n_theta = o.n_theta,
            .n_rho = o.n_rho,
            .n_outer = o.n_outer,
            .r_break = o.r_break,
            .r_out = o.r_out,
            .observer_distance = o.observer_distance,
            .n_plunge = o.n_plunge,
            .horizon_offset = o.horizon_offset,
        },
        .plunge = .{
            .alpha = o.plunge_alpha,
            .n_steps = o.plunge_steps,
        },
        .returning = .{
            .n_radii = o.n_radii,
            .n_psi = o.n_psi,
            .n_chi = o.n_chi,
            .r_max = o.r_max,
            .n_inner = o.n_plunge_radii,
            .n_psi_inner = o.n_plunge_psi,
            .horizon_offset = o.horizon_offset,
        },
        .n_energy = o.n_energy,
        .n_threads = o.n_threads,
        .energy_grid = o.energy_grid != 0,
        .grid_step = o.grid_step,
    };
}

fn validOptions(o: Options) bool {
    return o.n_theta >= 4 and o.n_rho >= 2 and o.n_outer >= 2 and o.n_energy >= 1 and
        o.n_energy <= 32 and o.n_radii >= 3 and o.n_psi >= 2 and o.n_chi >= 1 and
        o.r_break > 0 and o.r_out > o.r_break and o.observer_distance > o.r_out and
        o.r_max > 0 and o.grid_step > 0 and o.n_plunge >= 2 and o.horizon_offset > 0.011 and
        o.plunge_alpha > 0 and o.plunge_steps >= 8 and o.n_plunge_radii >= 3 and o.n_plunge_psi >= 2;
}

export fn kzbb_default_options() Options {
    const d: kerrzbb.Options = .{};
    return .{
        .n_theta = d.image.n_theta,
        .n_rho = d.image.n_rho,
        .n_outer = d.image.n_outer,
        .n_energy = d.n_energy,
        .r_break = d.image.r_break,
        .r_out = d.image.r_out,
        .observer_distance = d.image.observer_distance,
        .n_radii = d.returning.n_radii,
        .n_psi = d.returning.n_psi,
        .n_chi = d.returning.n_chi,
        .r_max = d.returning.r_max,
        .n_threads = d.n_threads,
        .energy_grid = @intFromBool(d.energy_grid),
        .grid_step = d.grid_step,
        .n_plunge = d.image.n_plunge,
        .horizon_offset = d.image.horizon_offset,
        .plunge_alpha = d.plunge.alpha,
        .plunge_steps = d.plunge.n_steps,
        .n_plunge_radii = d.returning.n_inner,
        .n_plunge_psi = d.returning.n_psi_inner,
    };
}

export fn kzbb_free_count(free_mask: u32) c_int {
    return @popCount(free_mask & ((1 << n_parameters) - 1));
}

const Prepared = struct {
    params: kerrzbb.Params,
    free: kerrzbb.FreeSet,
    edges: []const f64,
    flux: []f64,
    jacobian: ?[]f64,
};

fn prepare(
    params: ?*const Params,
    free_mask: u32,
    edges: ?[*]const f64,
    n_bins: usize,
    flux: ?[*]f64,
    jacobian: ?[*]f64,
) ?Prepared {
    const p = params orelse return null;
    const e = edges orelse return null;
    const f = flux orelse return null;
    if (n_bins == 0) return null;
    if (free_mask >> n_parameters != 0) return null;
    var free: kerrzbb.FreeSet = .initEmpty();
    for (std.enums.values(Parameter)) |par| {
        if (free_mask & (@as(u32, 1) << @intCast(@intFromEnum(par))) != 0) free.insert(par);
    }
    const n_free = free.count();
    if (n_free > 0 and jacobian == null) return null;
    return .{
        .params = .{
            .eta = p.eta,
            .a = p.a,
            .incl = p.incl,
            .mass = p.mass,
            .mdot = p.mdot,
            .distance = p.distance,
            .fcol = p.fcol,
            .norm = p.norm,
            .r_in = if (p.use_r_in != 0) p.r_in else null,
            .limb_darkening = p.limb_darkening != 0,
            .returning_radiation = p.returning_radiation != 0,
            .plunging = p.plunging != 0,
            .delta_j = p.delta_j,
            .fcol_isco = p.fcol_isco,
            .xi = p.xi,
        },
        .free = free,
        .edges = e[0 .. n_bins + 1],
        .flux = f[0..n_bins],
        .jacobian = if (n_free > 0) jacobian.?[0 .. n_bins * n_free] else null,
    };
}

export fn kzbb_evaluate(
    params: ?*const Params,
    free_mask: u32,
    edges: ?[*]const f64,
    n_bins: usize,
    flux: ?[*]f64,
    jacobian: ?[*]f64,
    options: ?*const Options,
) c_int {
    const q = prepare(params, free_mask, edges, n_bins, flux, jacobian) orelse
        return @intFromEnum(Status.invalid_argument);
    if (options) |o| if (!validOptions(o.*)) return @intFromEnum(Status.invalid_argument);
    const opts = if (options) |o| toOptions(o.*) else kerrzbb.Options{};
    kerrzbb.evaluate(std.heap.c_allocator, q.params, q.free, q.edges, q.flux, q.jacobian, opts) catch |err|
        return @intFromEnum(statusFromError(err));
    return @intFromEnum(Status.success);
}

/// Opaque model handle with a cache of the ray tracing.
pub const Model = kerrzbb.Model;

export fn kzbb_model_create(options: ?*const Options) ?*Model {
    if (options) |o| if (!validOptions(o.*)) return null;
    const opts = if (options) |o| toOptions(o.*) else kerrzbb.Options{};
    const m = std.heap.c_allocator.create(Model) catch return null;
    m.* = .init(std.heap.c_allocator, opts);
    return m;
}

export fn kzbb_model_destroy(model: ?*Model) void {
    const m = model orelse return;
    m.deinit();
    std.heap.c_allocator.destroy(m);
}

export fn kzbb_model_evaluate(
    model: ?*Model,
    params: ?*const Params,
    free_mask: u32,
    edges: ?[*]const f64,
    n_bins: usize,
    flux: ?[*]f64,
    jacobian: ?[*]f64,
) c_int {
    const m = model orelse return @intFromEnum(Status.invalid_argument);
    const q = prepare(params, free_mask, edges, n_bins, flux, jacobian) orelse
        return @intFromEnum(Status.invalid_argument);
    m.evaluate(q.params, q.free, q.edges, q.flux, q.jacobian) catch |err|
        return @intFromEnum(statusFromError(err));
    return @intFromEnum(Status.success);
}

pub const ImageSample = spectrum.ImageSample;

/// Number of samples kzbb_image_samples writes for these parameters and
/// options (the plunging panel adds n_theta * n_plunge).
export fn kzbb_image_sample_count(params: ?*const Params, options: ?*const Options) usize {
    var o = if (options) |o| toOptions(o.*) else kerrzbb.Options{};
    o.image.plunging = if (params) |p| p.plunging != 0 else false;
    return image.sampleCount(o.image);
}

export fn kzbb_image_samples(
    params: ?*const Params,
    options: ?*const Options,
    out: ?[*]ImageSample,
    capacity: usize,
) c_int {
    const p = params orelse return @intFromEnum(Status.invalid_argument);
    const dst = out orelse return @intFromEnum(Status.invalid_argument);
    if (options) |o| if (!validOptions(o.*)) return @intFromEnum(Status.invalid_argument);
    var opts = if (options) |o| toOptions(o.*) else kerrzbb.Options{};
    opts.image.plunging = p.plunging != 0;
    if (capacity < image.sampleCount(opts.image)) return @intFromEnum(Status.invalid_argument);
    if (!(p.incl > 0 and p.incl <= 89)) return @intFromEnum(Status.inclination_out_of_range);
    const D0 = kerrz.DualNumber(f64, 0);
    const sp: spectrum.Params(D0) = .{
        .eta = .promote(p.eta),
        .a = .promote(p.a),
        .incl = .promote(std.math.degreesToRadians(p.incl)),
        .mass = .promote(p.mass),
        .mdot = .promote(p.mdot),
        .distance = .promote(p.distance),
        .fcol = .promote(p.fcol),
        .norm = .promote(p.norm),
        .r_in = if (p.use_r_in != 0) D0.promote(p.r_in) else null,
        .limb_darkening = p.limb_darkening != 0,
        .returning_radiation = p.returning_radiation != 0,
        .plunging = if (p.plunging != 0) .{
            .delta_j = .promote(p.delta_j),
            .fcol_isco = .promote(p.fcol_isco),
            .xi = .promote(p.xi),
        } else null,
    };
    const samples = spectrum.imageSamples(std.heap.c_allocator, sp, opts) catch |err|
        return @intFromEnum(statusFromError(err));
    defer std.heap.c_allocator.free(samples);
    @memcpy(dst[0..samples.len], samples);
    return @intFromEnum(Status.success);
}

export fn kzbb_status_string(code: c_int) [*:0]const u8 {
    const status = std.meta.intToEnum(Status, code) catch return "unknown status code";
    return switch (status) {
        .success => "success",
        .out_of_memory => "out of memory",
        .spin_out_of_range => "spin outside 1e-3 <= |a| <= 0.9999",
        .inclination_out_of_range => "inclination outside 0 < i <= 89 degrees",
        .inner_radius_below_isco => "r_in is below the marginally stable orbit",
        .invalid_parameter => "invalid parameter (eta < 0, a non-positive mass, accretion rate, distance or fcol, or with plunging: eta != 0, use_r_in, delta_j < 0, xi < 0 or fcol_isco <= 0)",
        .free_inner_radius_without_value => "r_in is free but use_r_in is 0",
        .reserved_7 => "unused status code",
        .contour_failed => "ray tracing failed to locate a disc contour (usually |a| < ~0.01 near edge-on)",
        .invalid_argument => "invalid argument (null pointer, empty energy grid, bad free mask, or invalid options)",
        .singular_system => "the returning-radiation linear system is singular",
        .free_parameter_not_used => "a free parameter has no effect in this mode (eta or r_in with plunging; delta_j, fcol_isco or xi without)",
    };
}

/// The library version, a static string.
pub export fn kzbb_version() [*:0]const u8 {
    return "0.1.0";
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

test "C API evaluates and reports errors" {
    var p: Params = .{
        .eta = 0,
        .a = 0.9,
        .incl = 45,
        .mass = 10,
        .mdot = 1,
        .distance = 10,
        .fcol = 1.7,
        .norm = 1,
        .r_in = 0,
        .use_r_in = 0,
        .limb_darkening = 0,
        .returning_radiation = 0,
        .plunging = 0,
        .delta_j = 0,
        .fcol_isco = 1.7,
        .xi = 0,
    };
    var opts = kzbb_default_options();
    opts.n_theta = 48;
    opts.n_rho = 32;
    opts.n_outer = 16;
    const edges = [_]f64{ 0.5, 1.0, 5.0 };
    var flux: [2]f64 = @splat(0);
    var jac: [4]f64 = @splat(0);
    const mask: u32 = (1 << @intFromEnum(Parameter.a)) | (1 << @intFromEnum(Parameter.fcol));
    try testing.expectEqual(@as(c_int, 2), kzbb_free_count(mask));
    try testing.expectEqual(@as(c_int, 0), kzbb_evaluate(&p, mask, &edges, 2, &flux, &jac, &opts));
    try testing.expect(flux[0] > 0 and flux[1] > 0);

    var ref: [2]f64 = @splat(0);
    var ref_jac: [4]f64 = @splat(0);
    try kerrzbb.evaluate(testing.allocator, .{ .a = 0.9, .incl = 45, .mass = 10, .mdot = 1, .distance = 10 }, kerrzbb.FreeSet.initMany(&.{ .a, .fcol }), &edges, &ref, &ref_jac, toOptions(opts));
    try testing.expectEqualSlices(f64, &ref, &flux);
    try testing.expectEqualSlices(f64, &ref_jac, &jac);

    const model = kzbb_model_create(&opts) orelse return error.ModelCreateFailed;
    defer kzbb_model_destroy(model);
    var flux_m: [2]f64 = @splat(0);
    var jac_m: [4]f64 = @splat(0);
    try testing.expectEqual(@as(c_int, 0), kzbb_model_evaluate(model, &p, mask, &edges, 2, &flux_m, &jac_m));
    try testing.expectEqualSlices(f64, &flux, &flux_m);
    try testing.expectEqualSlices(f64, &jac, &jac_m);

    var bad = opts;
    bad.n_energy = 0;
    try testing.expect(kzbb_model_create(&bad) == null);

    p.a = 0;
    try testing.expectEqual(@intFromEnum(Status.spin_out_of_range), kzbb_evaluate(&p, 0, &edges, 2, &flux, null, &opts));
    try testing.expectEqual(@intFromEnum(Status.invalid_argument), kzbb_evaluate(&p, mask, &edges, 2, &flux, null, &opts));
    try testing.expectEqual(@intFromEnum(Status.invalid_argument), kzbb_evaluate(&p, 1 << 20, &edges, 2, &flux, null, &opts));
}

test "C API plunging mode" {
    var p: Params = .{
        .eta = 0,
        .a = 0.3,
        .incl = 55,
        .mass = 8.5,
        .mdot = 1.2,
        .distance = 3,
        .fcol = 1.7,
        .norm = 1,
        .r_in = 0,
        .use_r_in = 0,
        .limb_darkening = 0,
        .returning_radiation = 0,
        .plunging = 1,
        .delta_j = 0.04,
        .fcol_isco = 1.9,
        .xi = 1.5,
    };
    var opts = kzbb_default_options();
    opts.n_theta = 48;
    opts.n_rho = 32;
    opts.n_outer = 16;
    opts.n_plunge = 24;
    const edges = [_]f64{ 0.5, 2.0, 8.0 };
    var flux: [2]f64 = @splat(0);
    var jac: [6]f64 = @splat(0);
    const bit = struct {
        fn of(par: Parameter) u32 {
            return @as(u32, 1) << @intFromEnum(par);
        }
    }.of;
    const mask = bit(.a) | bit(.delta_j) | bit(.xi);
    try testing.expectEqual(@as(c_int, 0), kzbb_evaluate(&p, mask, &edges, 2, &flux, &jac, &opts));

    var ref: [2]f64 = @splat(0);
    var ref_jac: [6]f64 = @splat(0);
    try kerrzbb.evaluate(testing.allocator, .{
        .a = 0.3,
        .incl = 55,
        .mass = 8.5,
        .mdot = 1.2,
        .distance = 3,
        .plunging = true,
        .delta_j = 0.04,
        .fcol_isco = 1.9,
        .xi = 1.5,
    }, kerrzbb.FreeSet.initMany(&.{ .a, .delta_j, .xi }), &edges, &ref, &ref_jac, toOptions(opts));
    try testing.expectEqualSlices(f64, &ref, &flux);
    try testing.expectEqualSlices(f64, &ref_jac, &jac);

    // Mode checks reach C as their own status codes.
    try testing.expectEqual(@intFromEnum(Status.free_parameter_not_used), kzbb_evaluate(&p, bit(.eta), &edges, 2, &flux, &jac, &opts));
    p.eta = 0.1;
    try testing.expectEqual(@intFromEnum(Status.invalid_parameter), kzbb_evaluate(&p, 0, &edges, 2, &flux, null, &opts));
    p.eta = 0;
    p.plunging = 0;
    try testing.expectEqual(@intFromEnum(Status.free_parameter_not_used), kzbb_evaluate(&p, bit(.xi), &edges, 2, &flux, &jac, &opts));
    p.plunging = 1;
    var bad = opts;
    bad.horizon_offset = 0.01;
    try testing.expectEqual(@intFromEnum(Status.invalid_argument), kzbb_evaluate(&p, 0, &edges, 2, &flux, null, &bad));
    bad = opts;
    bad.plunge_alpha = 0;
    try testing.expect(kzbb_model_create(&bad) == null);

    // Image samples include the plunging panel, and sum to the spectrum.
    const n = kzbb_image_sample_count(&p, &opts);
    try testing.expectEqual(opts.n_theta * (opts.n_plunge + opts.n_rho + opts.n_outer), n);
    try testing.expectEqual(opts.n_theta * (opts.n_rho + opts.n_outer), kzbb_image_sample_count(null, &opts));
    const buf = try testing.allocator.alloc(ImageSample, n);
    defer testing.allocator.free(buf);
    try testing.expectEqual(@as(c_int, 0), kzbb_image_samples(&p, &opts, buf.ptr, n));
    var n_inside: usize = 0;
    for (buf) |smp| {
        if (smp.weight > 0 and smp.r < 5.0) n_inside += 1; // r_isco(0.3) = 4.98
    }
    try testing.expect(n_inside > opts.n_theta * opts.n_plunge / 2);
}

test "C header matches the ABI" {
    const c = @cImport(@cInclude("kerrzbb.h"));
    inline for (.{
        .{ Params, c.kzbb_Params },
        .{ Options, c.kzbb_Options },
        .{ ImageSample, c.kzbb_ImageSample },
    }) |pair| {
        const Z = pair[0];
        const C = pair[1];
        try testing.expectEqual(@sizeOf(C), @sizeOf(Z));
        const fields = @typeInfo(Z).@"struct".fields;
        try testing.expectEqual(@typeInfo(C).@"struct".fields.len, fields.len);
        inline for (fields) |f| {
            try testing.expectEqual(@offsetOf(C, f.name), @offsetOf(Z, f.name));
            try testing.expectEqual(@sizeOf(@FieldType(C, f.name)), @sizeOf(f.type));
        }
    }
    // Free-mask bits follow the Parameter enum.
    inline for (.{
        .{ "eta", c.KZBB_ETA },         .{ "a", c.KZBB_A },                 .{ "incl", c.KZBB_INCL },
        .{ "mass", c.KZBB_MASS },       .{ "mdot", c.KZBB_MDOT },           .{ "distance", c.KZBB_DISTANCE },
        .{ "fcol", c.KZBB_FCOL },       .{ "norm", c.KZBB_NORM },           .{ "r_in", c.KZBB_R_IN },
        .{ "delta_j", c.KZBB_DELTA_J }, .{ "fcol_isco", c.KZBB_FCOL_ISCO }, .{ "xi", c.KZBB_XI },
    }) |pair| {
        try testing.expectEqual(@as(u32, 1) << @intFromEnum(@field(Parameter, pair[0])), @as(u32, @intCast(pair[1])));
    }
    try testing.expectEqual(@as(usize, 12), n_parameters);
    // Status codes.
    inline for (.{
        .{ Status.success, c.KZBB_SUCCESS },
        .{ Status.out_of_memory, c.KZBB_OUT_OF_MEMORY },
        .{ Status.spin_out_of_range, c.KZBB_SPIN_OUT_OF_RANGE },
        .{ Status.inclination_out_of_range, c.KZBB_INCLINATION_OUT_OF_RANGE },
        .{ Status.inner_radius_below_isco, c.KZBB_INNER_RADIUS_BELOW_ISCO },
        .{ Status.invalid_parameter, c.KZBB_INVALID_PARAMETER },
        .{ Status.free_inner_radius_without_value, c.KZBB_FREE_INNER_RADIUS_WITHOUT_VALUE },
        .{ Status.contour_failed, c.KZBB_CONTOUR_FAILED },
        .{ Status.invalid_argument, c.KZBB_INVALID_ARGUMENT },
        .{ Status.singular_system, c.KZBB_SINGULAR_SYSTEM },
        .{ Status.free_parameter_not_used, c.KZBB_FREE_PARAMETER_NOT_USED },
    }) |pair| {
        try testing.expectEqual(@intFromEnum(pair[0]), @as(c_int, @intCast(pair[1])));
    }
}
