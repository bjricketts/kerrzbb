//! Reference spectra and Jacobians from the Zig API, for the Julia binding
//! test (julia/KerrzBB/test/runtests.jl).
//!
//!     zig build julia-reference [-- output.jl]
//!
//! Evaluates `kerrzbb.evaluate` directly (not through the C ABI) and writes a
//! Julia source file with the options, bin edges, parameters, flux and
//! Jacobian of each case: ZIG_REFERENCE for `KerrzBBModel` (columns K, eta, a,
//! incl, mass, mdot, distance, fcol) and ZIG_PLUNGING_REFERENCE for
//! `KerrzBBPlungingModel` (K, a, incl, mass, mdot, distance, fcol, delta_j,
//! fcol_isco, xi), with K = kerrbb's norm and the inclination in degrees. The
//! Julia test compares ForwardDiff derivatives through the SpectralFitting
//! models with these.

const std = @import("std");
const kbb = @import("kerrzbb");
const kerrzbb = kbb.kerrzbb;

const Case = struct {
    name: []const u8,
    params: kerrzbb.Params,
    n_bins: usize,
};

const cases = [_]Case{
    .{ .name = "prograde, isotropic", .n_bins = 16, .params = .{ .eta = 0.1, .a = 0.8, .incl = 50, .mass = 8, .mdot = 1.2, .distance = 7, .fcol = 1.6, .norm = 1.3 } },
    .{ .name = "retrograde, limb-darkened", .n_bins = 16, .params = .{ .eta = 0, .a = -0.5, .incl = 20, .mass = 12, .mdot = 0.7, .distance = 5, .fcol = 1.8, .norm = 0.9, .limb_darkening = true } },
    .{ .name = "high spin, returning radiation, many bins", .n_bins = 300, .params = .{ .eta = 0.5, .a = 0.95, .incl = 70, .mass = 10, .mdot = 2, .distance = 10, .fcol = 1.7, .norm = 1.1, .limb_darkening = true, .returning_radiation = true } },
};

const plunging_cases = [_]Case{
    .{ .name = "plunging, MAXI J1820-like", .n_bins = 24, .params = .{ .a = 0.2, .incl = 35, .mass = 8.5, .mdot = 1.0, .distance = 3, .fcol = 1.7, .norm = 1.2, .plunging = true, .delta_j = 0.04, .fcol_isco = 1.8, .xi = 1.7 } },
    .{ .name = "plunging, retrograde, limb-darkened", .n_bins = 16, .params = .{ .a = -0.5, .incl = 60, .mass = 10, .mdot = 0.6, .distance = 5, .fcol = 1.6, .norm = 0.8, .plunging = true, .delta_j = 0.06, .fcol_isco = 2.0, .xi = 0.5, .limb_darkening = true } },
    .{ .name = "plunging, returning radiation", .n_bins = 16, .params = .{ .a = 0.7, .incl = 45, .mass = 10, .mdot = 0.8, .distance = 5, .fcol = 1.7, .norm = 1.0, .plunging = true, .delta_j = 0.04, .fcol_isco = 1.8, .xi = 1.0, .returning_radiation = true } },
};

/// Coarser than the defaults to keep the Julia test quick; shared by both sides.
const options: kerrzbb.Options = .{
    .image = .{ .n_theta = 48, .n_rho = 32, .n_outer = 16, .n_plunge = 24 },
    .returning = .{ .n_radii = 24, .n_psi = 24, .n_chi = 12, .n_inner = 12, .n_psi_inner = 16 },
};

/// Zig `Parameter` order -> KerrzBBModel order (K first).
const julia_order = [_]kerrzbb.Parameter{ .norm, .eta, .a, .incl, .mass, .mdot, .distance, .fcol };
/// ... and KerrzBBPlungingModel order.
const julia_plunging_order = [_]kerrzbb.Parameter{ .norm, .a, .incl, .mass, .mdot, .distance, .fcol, .delta_j, .fcol_isco, .xi };

fn b(x: bool) []const u8 {
    return if (x) "true" else "false";
}

fn writeCases(
    allocator: std.mem.Allocator,
    w: *std.Io.Writer,
    name: []const u8,
    comptime order: []const kerrzbb.Parameter,
    case_list: []const Case,
) !void {
    const free = kerrzbb.FreeSet.initMany(order);
    const n_free = free.count();
    try w.print("const {s} = (\n    version = \"{s}\",\n", .{ name, std.mem.span(kbb.c_api.kzbb_version()) });
    const o = options;
    try w.print("    options = (n_theta = {d}, n_rho = {d}, n_outer = {d}, n_energy = {d}, r_break = {e}, r_out = {e}, observer_distance = {e}, n_radii = {d}, n_psi = {d}, n_chi = {d}, r_max = {e}, n_threads = {d}, energy_grid = {d}, grid_step = {e}, n_plunge = {d}, n_plunge_radii = {d}, n_plunge_psi = {d}),\n", .{
        o.image.n_theta,             o.image.n_rho,       o.image.n_outer,   o.n_energy,          o.image.r_break,         o.image.r_out,
        o.image.observer_distance,   o.returning.n_radii, o.returning.n_psi, o.returning.n_chi,   o.returning.r_max,       o.n_threads,
        @intFromBool(o.energy_grid), o.grid_step,         o.image.n_plunge,  o.returning.n_inner, o.returning.n_psi_inner,
    });
    try w.writeAll("    parameters = (");
    for (order, 0..) |param, k| {
        const label = if (param == .norm) "K" else @tagName(param);
        try w.print("{s}:{s}", .{ if (k > 0) ", " else "", label });
    }
    try w.writeAll("),\n    cases = [\n");

    for (case_list) |c| {
        const edges = try allocator.alloc(f64, c.n_bins + 1);
        defer allocator.free(edges);
        for (edges, 0..) |*e, k| e.* = 0.1 * std.math.pow(f64, 300, @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(c.n_bins)));
        const flux = try allocator.alloc(f64, c.n_bins);
        defer allocator.free(flux);
        const jac = try allocator.alloc(f64, c.n_bins * n_free);
        defer allocator.free(jac);
        try kerrzbb.evaluate(allocator, c.params, free, edges, flux, jac, options);

        const p = c.params;
        try w.print("        (\n            name = \"{s}\",\n            values = [", .{c.name});
        for (order, 0..) |param, k| try w.print("{s}{e}", .{ if (k > 0) ", " else "", p.get(param) });
        try w.writeAll("],\n");
        try w.print("            limb_darkening = {s},\n            returning_radiation = {s},\n", .{ b(p.limb_darkening), b(p.returning_radiation) });
        try w.writeAll("            edges = [");
        for (edges, 0..) |e, k| try w.print("{s}{e}", .{ if (k > 0) ", " else "", e });
        try w.writeAll("],\n            flux = [");
        for (flux, 0..) |f, k| try w.print("{s}{e}", .{ if (k > 0) ", " else "", f });
        try w.writeAll("],\n            jacobian = [\n");
        for (0..c.n_bins) |bin| {
            try w.writeAll("               ");
            for (order) |param| {
                // Column of `param` among the free parameters (enum order).
                var col: usize = 0;
                var it = free.iterator();
                while (it.next()) |q| : (col += 1) if (q == param) break;
                try w.print(" {e}", .{jac[bin * n_free + col]});
            }
            try w.writeAll(";\n");
        }
        try w.writeAll("            ],\n        ),\n");
        std.debug.print("{s}: {d} bins\n", .{ c.name, c.n_bins });
    }
    try w.writeAll("    ],\n)\n");
}

pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);
    const path = if (args.len > 1) args[1] else "julia/KerrzBB/test/zig_reference.jl";

    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    var buf: [1 << 16]u8 = @splat(0);
    var fw = file.writer(&buf);
    const w = &fw.interface;

    try w.writeAll("# Generated by `zig build julia-reference` (validation/julia_reference.zig). Do not edit.\n");
    try writeCases(allocator, w, "ZIG_REFERENCE", &julia_order, &cases);
    try writeCases(allocator, w, "ZIG_PLUNGING_REFERENCE", &julia_plunging_order, &plunging_cases);
    try w.flush();
    std.debug.print("wrote {s}\n", .{path});
}
