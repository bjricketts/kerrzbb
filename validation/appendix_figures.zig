//! Ray tracing for the figures of the boundary-fitted image-plane quadrature
//! appendix (Fourier-rings paper, Appendix A). The plotting scripts call this
//! program and read its binary output (little-endian float64 rows).
//!
//!     zig build appendix-figures -Doptimize=ReleaseFast -- COMMAND ARGS...
//!
//! Commands (angles in degrees, radii in r_g, OUT and IN are file paths):
//!
//!   rays OUT IN a incl r_in
//!       IN holds (alpha, beta) pairs. Writes rows [r, g, f0] for each ray: the
//!       first equatorial crossing radius (-1 if captured), the redshift, and
//!       the zero-torque Page-Thorne flux ftilde_0(r) (0 below r_in).
//!   contour OUT a incl r n
//!       Image radius rho(theta) of the disc radius r at theta = 2 pi j / n,
//!       j = 0..n-1: one value per angle.
//!   bf OUT a incl r_in r_br m n
//!       Boundary-fitted nodes (`image.traceImage`) between the contours of
//!       r_in and r_br, m image angles by n Gauss-Legendre radii, without the
//!       outer region. Rows [alpha, beta, w, r, g, f0].
//!   edge OUT a incl r_br m n r_in_lo r_in_hi steps
//!       Boundary-fitted integral I(r_in) = sum w g^4 r^-3 (emissivity r^-3,
//!       independent of r_in) and dI/dr_in by forward-mode automatic
//!       differentiation, for `steps` values of r_in evenly spaced from
//!       r_in_lo to r_in_hi inclusive. Rows [r_in, I, dI/dr_in].
//!
//! Everything runs on one thread.

const std = @import("std");
const kbb = @import("kerrzbb");
const kerrz = kbb.kerrz;
const image = kbb.image;
const disc = kbb.disc;
const D0 = kerrz.DualNumber(f64, 0);
const D1 = kerrz.DualNumber(f64, 1);

const distance: f64 = 1e12;

fn deg(x: f64) f64 {
    return std.math.degreesToRadians(x);
}

fn writeF64(path: []const u8, values: []const f64) !void {
    const file = try std.fs.cwd().createFile(path, .{});
    defer file.close();
    try file.writeAll(std.mem.sliceAsBytes(values));
}

fn readF64(allocator: std.mem.Allocator, path: []const u8) ![]f64 {
    const bytes = try std.fs.cwd().readFileAlloc(allocator, path, 1 << 31);
    defer allocator.free(bytes);
    if (bytes.len % 8 != 0) return error.BadInput;
    const out = try allocator.alloc(f64, bytes.len / 8);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

/// Zero-torque flux at r, or 0 below r_in.
fn flux0(r: f64, a: f64, r_in: f64) f64 {
    if (!(r >= r_in)) return 0;
    return disc.fluxNoReturn(D0, .promote(r), .promote(a), .promote(r_in), .zero).x;
}

fn rays(allocator: std.mem.Allocator, out: []const u8, in: []const u8, a: f64, incl: f64, r_in: f64) !void {
    const ab = try readF64(allocator, in);
    defer allocator.free(ab);
    const n = ab.len / 2;
    const rows = try allocator.alloc(f64, 3 * n);
    defer allocator.free(rows);
    const tr = image.Tracer(D0).init(.promote(a), .promote(deg(incl)), distance);
    for (0..n) |k| {
        const s = tr.ray(.promote(ab[2 * k]), .promote(ab[2 * k + 1]));
        rows[3 * k ..][0..3].* = if (s.captured or !std.math.isFinite(s.r.x))
            .{ -1, 0, 0 }
        else
            .{ s.r.x, s.g.x, flux0(s.r.x, a, r_in) };
    }
    try writeF64(out, rows);
}

/// Image radius of disc radius `r` along image angle `theta`: Newton on the
/// traced crossing radius, safeguarded by bisection.
fn contourRadius(tr: image.Tracer(D1), theta: f64, r: f64, incl: f64) !f64 {
    const F = struct {
        fn f(t: image.Tracer(D1), th: f64, rt: f64, rho: f64) struct { y: f64, dy: f64 } {
            const p = D1.promote(rho).diff(0);
            const s = t.ray(D1.Algebra.mult(p, .promote(@cos(th))), D1.Algebra.mult(p, .promote(@sin(th))));
            if (s.captured or !std.math.isFinite(s.r.x)) return .{ .y = -rt, .dy = 0 };
            return .{ .y = s.r.x - rt, .dy = s.r.dx[0] };
        }
    };
    const ci = @cos(deg(incl));
    const flat = r / @sqrt(@cos(theta) * @cos(theta) + @sin(theta) * @sin(theta) / (ci * ci));
    var hi = 1.5 * flat + 10;
    var n: usize = 0;
    while (F.f(tr, theta, r, hi).y <= 0) : (n += 1) {
        if (n > 40) return error.ContourNotBracketed;
        hi *= 2;
    }
    var lo = @min(0.5 * flat, 0.5 * hi);
    n = 0;
    while (F.f(tr, theta, r, lo).y >= 0) : (n += 1) {
        if (n > 40) return error.ContourNotBracketed;
        lo *= 0.5;
    }
    var x = 0.5 * (lo + hi);
    for (0..200) |_| {
        const fx = F.f(tr, theta, r, x);
        if (fx.y == 0) return x;
        if (fx.y > 0) hi = x else lo = x;
        var next = if (fx.dy > 0) x - fx.y / fx.dy else 0.5 * (lo + hi);
        if (!(next > lo and next < hi)) next = 0.5 * (lo + hi);
        if (@abs(next - x) <= 1e-13 * x) return next;
        x = next;
    }
    return error.ContourNotConverged;
}

fn contour(allocator: std.mem.Allocator, out: []const u8, a: f64, incl: f64, r: f64, n: usize) !void {
    const vals = try allocator.alloc(f64, n);
    defer allocator.free(vals);
    const tr = image.Tracer(D1).init(.promote(a), .promote(deg(incl)), distance);
    for (vals, 0..) |*v, j| {
        const theta = 2 * std.math.pi * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(n));
        v.* = try contourRadius(tr, theta, r, incl);
    }
    try writeF64(out, vals);
}

fn options(r_br: f64, m: usize, n: usize) image.Options {
    // The outer region is not used: two radii just beyond r_br.
    return .{ .n_theta = m, .n_rho = n, .n_outer = 2, .r_break = r_br, .r_out = 1.01 * r_br, .observer_distance = distance };
}

fn bf(allocator: std.mem.Allocator, out: []const u8, a: f64, incl: f64, r_in: f64, r_br: f64, m: usize, n: usize) !void {
    const samples = try image.traceImage(D0, allocator, .promote(a), .promote(deg(incl)), .promote(r_in), options(r_br, m, n));
    defer allocator.free(samples);
    const strong = samples[0 .. m * n];
    const rows = try allocator.alloc(f64, 6 * strong.len);
    defer allocator.free(rows);
    for (strong, 0..) |s, k| {
        rows[6 * k ..][0..6].* = .{ s.alpha, s.beta, s.weight.x, s.r.x, s.g.x, if (s.weight.x == 0) 0 else flux0(s.r.x, a, r_in) };
    }
    try writeF64(out, rows);
}

fn edge(allocator: std.mem.Allocator, out: []const u8, a: f64, incl: f64, r_br: f64, m: usize, n: usize, lo: f64, hi: f64, steps: usize) !void {
    const rows = try allocator.alloc(f64, 3 * steps);
    defer allocator.free(rows);
    for (0..steps) |k| {
        const t = if (steps > 1) @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(steps - 1)) else 0;
        const r_in = lo + (hi - lo) * t;
        const samples = try image.traceImage(D1, allocator, .promote(a), .promote(deg(incl)), D1.promote(r_in).diff(0), options(r_br, m, n));
        defer allocator.free(samples);
        var sum: D1 = .zero;
        for (samples[0 .. m * n]) |s| {
            if (s.weight.x == 0) continue;
            // w g^4 r^-3
            const A = D1.Algebra;
            sum = A.add(sum, A.mult(s.weight, A.div(A.powi(s.g, 4), A.powi(s.r, 3))));
        }
        rows[3 * k ..][0..3].* = .{ r_in, sum.x, sum.dx[0] };
    }
    try writeF64(out, rows);
}

fn usage() noreturn {
    std.debug.print("usage: appendix-figures rays OUT IN a incl r_in | contour OUT a incl r n | bf OUT a incl r_in r_br m n | edge OUT a incl r_br m n r_in_lo r_in_hi steps\n", .{});
    std.process.exit(2);
}

pub fn main() !void {
    const allocator = std.heap.smp_allocator;
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);
    if (args.len < 2) usage();
    const cmd = args[1];
    const f = struct {
        fn x(s: []const u8) f64 {
            return std.fmt.parseFloat(f64, s) catch usage();
        }
        fn u(s: []const u8) usize {
            return std.fmt.parseInt(usize, s, 10) catch usage();
        }
    };
    if (std.mem.eql(u8, cmd, "rays")) {
        if (args.len != 7) usage();
        try rays(allocator, args[2], args[3], f.x(args[4]), f.x(args[5]), f.x(args[6]));
    } else if (std.mem.eql(u8, cmd, "contour")) {
        if (args.len != 7) usage();
        try contour(allocator, args[2], f.x(args[3]), f.x(args[4]), f.x(args[5]), f.u(args[6]));
    } else if (std.mem.eql(u8, cmd, "bf")) {
        if (args.len != 9) usage();
        try bf(allocator, args[2], f.x(args[3]), f.x(args[4]), f.x(args[5]), f.x(args[6]), f.u(args[7]), f.u(args[8]));
    } else if (std.mem.eql(u8, cmd, "edge")) {
        if (args.len != 11) usage();
        try edge(allocator, args[2], f.x(args[3]), f.x(args[4]), f.x(args[5]), f.u(args[6]), f.u(args[7]), f.x(args[8]), f.x(args[9]), f.u(args[10]));
    } else usage();
}
