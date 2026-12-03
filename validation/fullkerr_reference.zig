//! kerrzbb spectra in plunging mode, for comparison with fullkerr
//! (validation/fullkerr_compare.py).
//!
//!     zig build fullkerr-reference -- a incl M mdot delta_j fcol fcol_isco xi D r_out
//!
//! a: spin; incl: degrees; M: M_sun; mdot: true accretion rate in 1e18 g/s;
//! delta_j, fcol (fullkerr f1), fcol_isco (f2), xi; D: kpc; r_out: outer disc
//! radius in r_g (fullkerr uses 1000).
//!
//! Writes one line per bin on fullkerr's internal energy grid (300 log bins
//! from 0.05 to 75 keV): E_lo E_hi total inside outside, in photons cm^-2 s^-1
//! per bin. Like fullkerr, each bin is N(E_mid) dE (midpoint rule), so the
//! comparison does not mix in quadrature differences. "inside" and "outside"
//! split the image samples at the ISCO.

const std = @import("std");
const kbb = @import("kerrzbb");

const n_bins = 300;
const e_min = 0.05;
const e_max = 75.0;

pub fn main() !void {
    var gpa: std.heap.GeneralPurposeAllocator(.{}) = .init;
    defer _ = gpa.deinit();
    const allocator = gpa.allocator();

    var args = try std.process.argsWithAllocator(allocator);
    defer args.deinit();
    _ = args.next();
    var v: [10]f64 = @splat(0);
    for (&v, 0..) |*x, i| {
        const s = args.next() orelse {
            std.debug.print("expected 10 arguments: a incl M mdot delta_j fcol fcol_isco xi D r_out (got {d})\n", .{i});
            return error.MissingArgument;
        };
        x.* = try std.fmt.parseFloat(f64, s);
    }

    const D0 = kbb.kerrz.DualNumber(f64, 0);
    const params: kbb.spectrum.Params(D0) = .{
        .eta = .zero,
        .a = .promote(v[0]),
        .incl = .promote(std.math.degreesToRadians(v[1])),
        .mass = .promote(v[2]),
        .mdot = .promote(v[3]),
        .distance = .promote(v[8]),
        .fcol = .promote(v[5]),
        .norm = .one,
        .plunging = .{ .delta_j = .promote(v[4]), .fcol_isco = .promote(v[6]), .xi = .promote(v[7]) },
    };
    var opts: kbb.spectrum.Options = .{};
    opts.image.r_out = v[9];
    // The weak-field region needs r_break < r_out.
    opts.image.r_break = @min(opts.image.r_break, 0.9 * v[9]);
    opts.n_threads = 0;

    const samples = try kbb.spectrum.imageSamples(allocator, params, opts);
    defer allocator.free(samples);
    const r_isco = kbb.disc.iscoRadius(D0, params.a).x;
    const eta = kbb.disc.etaFromDeltaJ(D0, params.a, params.plunging.?.delta_j).x;
    std.debug.print("r_isco = {d:.6}, eta(delta_J) = {d:.6}, samples = {d}\n", .{ r_isco, eta, samples.len });

    var out_buf: [4096]u8 = @splat(0);
    var w = std.fs.File.stdout().writer(&out_buf);
    const out = &w.interface;
    try out.print("# E_lo E_hi total inside outside  (photons cm^-2 s^-1 per bin, N(E_mid) dE)\n", .{});
    for (0..n_bins) |k| {
        const lo = e_min * std.math.pow(f64, e_max / e_min, @as(f64, @floatFromInt(k)) / n_bins);
        const hi = e_min * std.math.pow(f64, e_max / e_min, @as(f64, @floatFromInt(k + 1)) / n_bins);
        const e = 0.5 * (lo + hi);
        var inside: f64 = 0;
        var outside: f64 = 0;
        for (samples) |s| {
            if (s.weight == 0) continue;
            const x = s.x0 * e;
            if (x > 700) continue;
            const n = s.weight * e * e / std.math.expm1(x);
            if (s.r < r_isco) inside += n else outside += n;
        }
        const de = hi - lo;
        try out.print("{e:.8} {e:.8} {e:.8} {e:.8} {e:.8}\n", .{ lo, hi, (inside + outside) * de, inside * de, outside * de });
    }
    try out.flush();
}
