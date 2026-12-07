//! Benchmark of the disc-integration schemes for a line profile, with real
//! kerrz rays. Stage 1 of 2: this program times the ray tracing of each scheme
//! and writes the traced samples; stage 2 (validation/ring_benchmark.py) bins
//! them into a line profile, times that, and measures the accuracy against a
//! converged reference.
//!
//!     zig build ring-benchmark -Doptimize=ReleaseFast -- OUT_DIR [a [incl_deg ...]]
//!     zig build ring-kernel -Doptimize=ReleaseFast -- OUT_DIR
//!     python validation/ring_benchmark.py OUT_DIR
//!
//! Defaults: a = 0.9, incl = 30 60 80 degrees. Give OUT_DIR as an absolute
//! path. The line-emitting disc runs from the ISCO to r_line_out. Everything
//! runs on one thread.
//!
//! Schemes (all sample the same disc):
//! - boundary-fitted image-plane quadrature (`image.traceImage`), whose
//!   samples stage 2 bins into a histogram;
//! - fixed polar pixel grid (`image.tracePixels`), binned likewise;
//! - rings of constant radius (`image.traceRing`) at Gauss-Legendre radii in
//!   log r, which stage 2 integrates with exact binning per ring;
//! - rings at Chebyshev radii in log r, which validation/ring_kernel.zig
//!   (and stage 2, in numpy, with --numpy-rings) interpolates in r and
//!   integrates with panels split at each bin edge's kink radii.
//!
//! Also timed: single forward rays (values only and with two derivative
//! slots), and one ring sample (one contour solve plus one ray).
//!
//! The boundary-fitted images and the ring sets are also traced on a thread
//! pool with one thread per CPU ("threads", "trace_threads_s" in the
//! manifest), and must equal the one-thread result bit for bit; the pixel
//! grid has no threaded version.

const std = @import("std");
const kbb = @import("kerrzbb");
const kerrz = kbb.kerrz;
const image = kbb.image;
const D0 = kerrz.DualNumber(f64, 0);
const D2 = kerrz.DualNumber(f64, 2);

/// Outer radius of the line-emitting disc.
const r_line_out: f64 = 400;
const distance: f64 = 1e12;

const image_grids = [_][2]usize{ .{ 64, 32 }, .{ 128, 64 }, .{ 256, 128 }, .{ 512, 256 }, .{ 1024, 512 } };
const pixel_grids = [_][2]usize{ .{ 128, 256 }, .{ 256, 512 }, .{ 512, 1024 }, .{ 1024, 2048 } };
const ring_m = [_]usize{ 32, 64, 128 };
const cheb_nc = [_]usize{ 8, 12, 16, 24, 32 };
const gauss_nr = [_]usize{ 25, 50, 100, 200, 400 };
/// Reference rings: Chebyshev radii and samples per ring.
const ref_nc: usize = 48;
const ref_m: usize = 256;

/// One spin and inclination, and where its results go.
const Case = struct {
    allocator: std.mem.Allocator,
    dir: std.fs.Dir,
    man: *Manifest,
    a: f64,
    incl_deg: f64,
    incl: f64,
    r_in: f64,
    tag: u32,
    /// The disc between r_in and r_line_out only: no weak-field region.
    base: image.Options,
    /// For the threaded timings.
    pool: *kbb.parallel.Pool,
};

const Manifest = struct {
    w: *std.Io.Writer,
    first: bool = true,

    fn entry(self: *Manifest, comptime fmt: []const u8, args: anytype) !void {
        try self.w.writeAll(if (self.first) "\n  " else ",\n  ");
        self.first = false;
        try self.w.print(fmt, args);
    }
};

fn seconds(ns: u64) f64 {
    return @as(f64, @floatFromInt(ns)) / 1e9;
}

/// Repetitions for a measurement of about `work` rays.
fn repsFor(work: usize) usize {
    return if (work <= 200_000) 3 else 1;
}

fn writeF64(dir: std.fs.Dir, name: []const u8, values: []const f64) !void {
    const file = try dir.createFile(name, .{});
    defer file.close();
    try file.writeAll(std.mem.sliceAsBytes(values));
}

/// Image-plane samples as rows [weight, r, g, cos_em].
fn writeImageRows(c: Case, name: []const u8, samples: []const image.Sample(D0)) !void {
    const rows = try c.allocator.alloc(f64, 4 * samples.len);
    defer c.allocator.free(rows);
    for (samples, 0..) |s, k| {
        rows[4 * k ..][0..4].* = .{ s.weight.x, s.r.x, s.g.x, s.cos_em.x };
    }
    try writeF64(c.dir, name, rows);
}

/// Best of `reps` runs of `traceImage` (pixels: false) or `tracePixels`
/// (pixels: true); the caller owns the samples of the last run.
fn timedImage(c: Case, pixels: bool, n_theta: usize, n_rho: usize, reps: usize, pool: ?*kbb.parallel.Pool) !struct { samples: []image.Sample(D0), t: f64 } {
    var best: f64 = std.math.inf(f64);
    var last: ?[]image.Sample(D0) = null;
    errdefer if (last) |l| c.allocator.free(l);
    var opts = c.base;
    opts.n_theta = n_theta;
    opts.n_rho = n_rho;
    opts.pool = pool;
    for (0..reps) |_| {
        if (last) |l| c.allocator.free(l);
        last = null;
        var timer = try std.time.Timer.start();
        last = if (pixels)
            try image.tracePixels(c.allocator, c.a, c.incl, c.r_in, .{ .n_theta = n_theta, .n_rho = n_rho, .base = c.base })
        else
            try image.traceImage(D0, c.allocator, .promote(c.a), .promote(c.incl), .promote(c.r_in), opts);
        best = @min(best, seconds(timer.read()));
    }
    return .{ .samples = last.?, .t = best };
}

fn benchBoundaryFitted(c: Case) !void {
    for (image_grids) |grid| {
        const n = grid[0] * grid[1];
        const res = try timedImage(c, false, grid[0], grid[1], repsFor(n), null);
        defer c.allocator.free(res.samples);
        const par = try timedImage(c, false, grid[0], grid[1], repsFor(n), c.pool);
        defer c.allocator.free(par.samples);
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(res.samples), std.mem.sliceAsBytes(par.samples))) return error.ThreadedImageDiffers;
        const name = try std.fmt.allocPrint(c.allocator, "i{d}_image_{d}x{d}.f64", .{ c.tag, grid[0], grid[1] });
        defer c.allocator.free(name);
        // The strong-field samples come first; the two weak-field rows are dropped.
        try writeImageRows(c, name, res.samples[0..n]);
        try c.man.entry("{{\"kind\": \"image\", \"incl\": {d}, \"n_theta\": {d}, \"n_rho\": {d}, \"samples\": {d}, \"trace_s\": {e}, \"threads\": {d}, \"trace_threads_s\": {e}, \"file\": \"{s}\"}}", .{ c.incl_deg, grid[0], grid[1], n, res.t, c.pool.size(), par.t, name });
        std.debug.print("boundary-fitted {d:5}x{d:<5} samples {d:8}  trace {d:9.3} ms, {d} threads {d:9.3} ms\n", .{ grid[0], grid[1], n, res.t * 1e3, c.pool.size(), par.t * 1e3 });
    }

    // The default grid with derivatives in (a, i), for the cost of the duals.
    var opts = c.base;
    opts.n_theta = 128;
    opts.n_rho = 96;
    var best: f64 = std.math.inf(f64);
    for (0..3) |_| {
        const a2 = D2.promote(c.a).diff(0);
        const incl2 = D2.promote(c.incl).diff(1);
        var timer = try std.time.Timer.start();
        const s = try image.traceImage(D2, c.allocator, a2, incl2, kbb.disc.iscoRadius(D2, a2), opts);
        best = @min(best, seconds(timer.read()));
        c.allocator.free(s);
    }
    try c.man.entry("{{\"kind\": \"image_d2\", \"incl\": {d}, \"n_theta\": 128, \"n_rho\": 96, \"samples\": {d}, \"trace_s\": {e}}}", .{ c.incl_deg, 128 * 96, best });
    std.debug.print("boundary-fitted   128x96    with d/da, d/di        trace {d:9.3} ms\n", .{best * 1e3});
}

fn benchPixels(c: Case) !void {
    for (pixel_grids) |grid| {
        const n = grid[0] * grid[1];
        const res = try timedImage(c, true, grid[0], grid[1], repsFor(n), null);
        defer c.allocator.free(res.samples);
        // tracePixels appends the weak-field samples (base.n_theta x base.n_outer) last.
        const kept = res.samples.len - c.base.n_theta * c.base.n_outer;
        const name = try std.fmt.allocPrint(c.allocator, "i{d}_pixels_{d}x{d}.f64", .{ c.tag, grid[0], grid[1] });
        defer c.allocator.free(name);
        try writeImageRows(c, name, res.samples[0..kept]);
        try c.man.entry("{{\"kind\": \"pixels\", \"incl\": {d}, \"n_theta\": {d}, \"n_rho\": {d}, \"samples\": {d}, \"rays\": {d}, \"trace_s\": {e}, \"file\": \"{s}\"}}", .{ c.incl_deg, grid[0], grid[1], kept, n, res.t, name });
        std.debug.print("pixel grid      {d:5}x{d:<5} rays    {d:8}  trace {d:9.3} ms  ({d} on the disc)\n", .{ grid[0], grid[1], n, res.t * 1e3, kept });
    }
}

/// Best of `reps` timings of tracing a ring of out.len / radii.len samples
/// per radius into `out`, on `pool` or the caller.
fn timedRings(c: Case, pool: ?*kbb.parallel.Pool, radii: []const f64, out: []image.RingSample, reps: usize) !f64 {
    var best: f64 = std.math.inf(f64);
    for (0..reps) |_| {
        var timer = try std.time.Timer.start();
        try image.traceRings(pool, c.a, c.incl, radii, out, distance);
        best = @min(best, seconds(timer.read()));
    }
    return best;
}

/// Trace one ring of `m` samples per radius, best of `reps` runs, on one
/// thread and on the pool. Writes the radii file (with any extra
/// `radius_rows`, such as quadrature weights) and the samples as rows
/// [g, jac, r, cos_em], ring-major, and a manifest entry.
fn benchRingSet(c: Case, kind: []const u8, radii: []const f64, radius_rows: []const f64, m: usize) !void {
    const rows = try c.allocator.alloc(f64, 4 * radii.len * m);
    defer c.allocator.free(rows);
    const rings = try c.allocator.alloc(image.RingSample, 2 * radii.len * m);
    defer c.allocator.free(rings);
    const serial = rings[0 .. radii.len * m];
    const pooled = rings[radii.len * m ..];
    const reps = repsFor(radii.len * m * 20);
    const best = try timedRings(c, null, radii, serial, reps);
    const par = try timedRings(c, c.pool, radii, pooled, reps);
    if (!std.mem.eql(u8, std.mem.sliceAsBytes(serial), std.mem.sliceAsBytes(pooled))) return error.ThreadedRingsDiffer;
    for (serial, 0..) |s, i| rows[4 * i ..][0..4].* = .{ s.g, s.jac, s.r, s.cos_em };
    const rname = try std.fmt.allocPrint(c.allocator, "i{d}_{s}_{d}x{d}_radii.f64", .{ c.tag, kind, radii.len, m });
    defer c.allocator.free(rname);
    const sname = try std.fmt.allocPrint(c.allocator, "i{d}_{s}_{d}x{d}.f64", .{ c.tag, kind, radii.len, m });
    defer c.allocator.free(sname);
    try writeF64(c.dir, rname, radius_rows);
    try writeF64(c.dir, sname, rows);
    try c.man.entry("{{\"kind\": \"{s}\", \"incl\": {d}, \"n_radii\": {d}, \"m\": {d}, \"samples\": {d}, \"trace_s\": {e}, \"threads\": {d}, \"trace_threads_s\": {e}, \"radii\": \"{s}\", \"file\": \"{s}\"}}", .{ kind, c.incl_deg, radii.len, m, radii.len * m, best, c.pool.size(), par, rname, sname });
    std.debug.print("rings {s:10} radii {d:3} M {d:4} samples {d:8}  trace {d:9.3} ms, {d} threads {d:9.3} ms\n", .{ kind, radii.len, m, radii.len * m, best * 1e3, c.pool.size(), par * 1e3 });
}

/// Chebyshev points of the second kind in log r on [r_in, r_line_out].
fn chebRadii(radii: []f64, r_in: f64) void {
    const xbar = 0.5 * (@log(r_in) + @log(r_line_out));
    const dx = 0.5 * (@log(r_line_out) - @log(r_in));
    const last: f64 = @floatFromInt(radii.len - 1);
    for (radii, 0..) |*r, k| r.* = @exp(xbar + dx * @cos(std.math.pi * @as(f64, @floatFromInt(k)) / last));
}

fn benchChebRings(c: Case) !void {
    const sets = cheb_nc ++ [_]usize{ref_nc};
    for (sets, 0..) |nc, idx| {
        const is_ref = idx == cheb_nc.len;
        const ms: []const usize = if (is_ref) &.{ref_m} else &ring_m;
        const radii = try c.allocator.alloc(f64, nc);
        defer c.allocator.free(radii);
        chebRadii(radii, c.r_in);
        for (ms) |m| try benchRingSet(c, if (is_ref) "ring_ref" else "ring_cheb", radii, radii, m);
    }
}

fn benchGaussRings(c: Case) !void {
    const log_span = @log(r_line_out / c.r_in);
    for (gauss_nr) |nr| {
        const x = try c.allocator.alloc(f64, nr);
        defer c.allocator.free(x);
        const w = try c.allocator.alloc(f64, nr);
        defer c.allocator.free(w);
        kbb.quadrature.gaussLegendre(x, w);
        // The radii, then their weights dr.
        const rw = try c.allocator.alloc(f64, 2 * nr);
        defer c.allocator.free(rw);
        for (0..nr) |k| {
            const r = c.r_in * @exp(0.5 * (x[k] + 1) * log_span);
            rw[k] = r;
            rw[nr + k] = r * log_span * 0.5 * w[k];
        }
        for (ring_m[1..]) |m| try benchRingSet(c, "ring_gauss", rw[0..nr], rw, m);
    }
}

/// Cost of one ray (values only and with d/da, d/di), from retracing the
/// 128x64 boundary-fitted sample positions, and of one ring sample.
fn benchPrimitives(c: Case) !void {
    const res = try timedImage(c, false, 128, 64, 1, null);
    defer c.allocator.free(res.samples);
    const pts = res.samples[0 .. 128 * 64];
    const nf: f64 = @floatFromInt(pts.len);

    var sink: f64 = 0;
    const tr0 = image.Tracer(D0).init(.promote(c.a), .promote(c.incl), distance);
    const tr2 = image.Tracer(D2).init(D2.promote(c.a).diff(0), D2.promote(c.incl).diff(1), distance);
    var best0: f64 = std.math.inf(f64);
    var best2: f64 = std.math.inf(f64);
    for (0..3) |_| {
        var timer = try std.time.Timer.start();
        for (pts) |p| sink += tr0.ray(.promote(p.alpha), .promote(p.beta)).g.x;
        best0 = @min(best0, seconds(timer.lap()));
        for (pts) |p| sink += tr2.ray(.promote(p.alpha), .promote(p.beta)).g.x;
        best2 = @min(best2, seconds(timer.lap()));
    }

    var ring: [64]image.RingSample = @splat(.{ .rho = 0, .r = 0, .g = 0, .cos_em = 0, .jac = 0 });
    var bestr: f64 = std.math.inf(f64);
    for (0..3) |_| {
        var timer = try std.time.Timer.start();
        for (0..10) |_| {
            try image.traceRing(c.a, c.incl, 20, &ring, distance);
            sink += ring[0].g;
        }
        bestr = @min(bestr, seconds(timer.read()));
    }
    const per_ring_sample = bestr / (10.0 * @as(f64, @floatFromInt(ring.len)));
    try c.man.entry("{{\"kind\": \"primitives\", \"incl\": {d}, \"ray_s\": {e}, \"ray_d2_s\": {e}, \"ring_sample_s\": {e}, \"checksum\": {e}}}", .{ c.incl_deg, best0 / nf, best2 / nf, per_ring_sample, sink });
    std.debug.print("one ray {d:.3} us; with d/da, d/di {d:.3} us; one ring sample (contour + ray) {d:.3} us\n", .{ best0 / nf * 1e6, best2 / nf * 1e6, per_ring_sample * 1e6 });
}

fn runCase(allocator: std.mem.Allocator, dir: std.fs.Dir, man: *Manifest, pool: *kbb.parallel.Pool, a: f64, incl_deg: f64) !void {
    const c: Case = .{
        .allocator = allocator,
        .dir = dir,
        .man = man,
        .a = a,
        .incl_deg = incl_deg,
        .incl = std.math.degreesToRadians(incl_deg),
        .r_in = kbb.disc.iscoRadius(D0, .promote(a)).x,
        .tag = @intFromFloat(@round(incl_deg)),
        .base = .{ .r_break = r_line_out, .r_out = r_line_out * (1 + 1e-9), .n_outer = 2, .n_threads = 1, .observer_distance = distance },
        .pool = pool,
    };
    std.debug.print("\n== a = {d}, i = {d} deg, r_in = {d:.4}, r_out = {d}\n", .{ a, incl_deg, c.r_in, r_line_out });
    try benchPrimitives(c);
    try benchBoundaryFitted(c);
    try benchPixels(c);
    try benchChebRings(c);
    try benchGaussRings(c);
}

pub fn main() !void {
    const allocator = std.heap.smp_allocator;
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);

    const out_dir = if (args.len > 1) args[1] else "ring_benchmark_out";
    const a = if (args.len > 2) try std.fmt.parseFloat(f64, args[2]) else 0.9;
    var incls: std.ArrayList(f64) = .empty;
    defer incls.deinit(allocator);
    if (args.len > 3) {
        for (args[3..]) |s| try incls.append(allocator, try std.fmt.parseFloat(f64, s));
    } else {
        try incls.appendSlice(allocator, &.{ 30, 60, 80 });
    }

    try std.fs.cwd().makePath(out_dir);
    var dir = try std.fs.cwd().openDir(out_dir, .{});
    defer dir.close();

    const mfile = try dir.createFile("manifest.json", .{});
    defer mfile.close();
    var buf: [4096]u8 = @splat(0);
    var fw = mfile.writer(&buf);
    const w = &fw.interface;
    try w.print("{{\"a\": {d}, \"r_line_out\": {d}, \"entries\": [", .{ a, r_line_out });
    var man: Manifest = .{ .w = w };
    const pool = try kbb.parallel.Pool.create(allocator, 0);
    defer pool.destroy(allocator);
    for (incls.items) |incl| try runCase(allocator, dir, &man, pool, a, incl);
    try w.writeAll("\n]}\n");
    try w.flush();
    std.debug.print("\nwrote {s}/manifest.json; next: zig build ring-kernel -Doptimize=ReleaseFast -- {s}\n", .{ out_dir, out_dir });
}
