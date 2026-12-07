//! Benchmark of the disc-integration schemes for a line profile: the
//! Fourier-ring line kernel (src/rings.zig) on the Chebyshev rings written by
//! stage 1, in compiled code. Run between the two stages:
//!
//!     zig build ring-benchmark -Doptimize=ReleaseFast -- OUT_DIR
//!     zig build ring-kernel -Doptimize=ReleaseFast -- OUT_DIR
//!     python validation/ring_benchmark.py OUT_DIR
//!
//! For each inclination this builds the bin edges exactly as stage 2 does
//! (log-spaced in g from 0.98 min g to 1.02 max g of the reference rings),
//! then times, best of 3 on one thread, the kernel int G_l(r) dr at every
//! edge from each Chebyshev ring set with 16, 24 and 32 nodes per panel,
//! including building the interpolated rings, and computes the reference
//! kernel (48 nodes per panel) from the reference rings. Writes the edges,
//! the kernels and OUT_DIR/kernel_manifest.json for stage 2. It also bins
//! the rings at Gauss-Legendre radii (sum of weight x G per ring), timed the
//! same way. Options:
//! `--q Q` (emissivity index, default 3) and `--bins N` (default 120), which
//! must match stage 2's, and `--threads N` (default 0, one per CPU): each
//! kernel is also timed on a pool of N threads, made once at the start and
//! reused, and must equal the one-thread kernel bit for bit. `--threads 1`
//! times one thread only.

const std = @import("std");
const rings = @import("rings");

const panel_ns = [_]usize{ 16, 24, 32 };
const ref_panel_n: usize = 48;
const reps: usize = 3;

const Options = struct {
    out_dir: []const u8,
    q: f64 = 3,
    bins: usize = 120,
    threads: usize = 0,
};

fn parseArgs(args: []const []const u8) !Options {
    if (args.len < 2) {
        std.debug.print("usage: ring-kernel OUT_DIR [--q Q] [--bins N] [--threads N]\n", .{});
        return error.Usage;
    }
    var opts: Options = .{ .out_dir = args[1] };
    var i: usize = 2;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--q")) {
            opts.q = try std.fmt.parseFloat(f64, args[i + 1]);
        } else if (std.mem.eql(u8, args[i], "--bins")) {
            opts.bins = try std.fmt.parseInt(usize, args[i + 1], 10);
        } else if (std.mem.eql(u8, args[i], "--threads")) {
            opts.threads = try std.fmt.parseInt(usize, args[i + 1], 10);
        } else return error.Usage;
    }
    return opts;
}

fn number(v: std.json.Value) f64 {
    return switch (v) {
        .integer => |x| @floatFromInt(x),
        .float => |x| x,
        .number_string, .null, .bool, .string, .array, .object => std.math.nan(f64),
    };
}

fn readF64(allocator: std.mem.Allocator, dir: std.fs.Dir, name: []const u8) ![]f64 {
    const file = try dir.openFile(name, .{});
    defer file.close();
    const size = (try file.stat()).size;
    const values = try allocator.alloc(f64, size / @sizeOf(f64));
    errdefer allocator.free(values);
    _ = try file.readAll(std.mem.sliceAsBytes(values));
    return values;
}

fn writeF64(dir: std.fs.Dir, name: []const u8, values: []const f64) !void {
    const file = try dir.createFile(name, .{});
    defer file.close();
    try file.writeAll(std.mem.sliceAsBytes(values));
}

/// A ring set from stage 1: radii, any extra rows of the radii file (the
/// quadrature weights of Gauss rings), and samples of g and W = r^-q g^3 |J|.
const RingSet = struct {
    radii: []f64,
    extra: []f64,
    g: []f64,
    w: []f64,

    fn load(allocator: std.mem.Allocator, dir: std.fs.Dir, entry: std.json.ObjectMap, q: f64) !RingSet {
        const nr: usize = @intFromFloat(number(entry.get("n_radii").?));
        const m: usize = @intFromFloat(number(entry.get("m").?));
        const radii_rows = try readF64(allocator, dir, entry.get("radii").?.string);
        defer allocator.free(radii_rows);
        const rows = try readF64(allocator, dir, entry.get("file").?.string);
        defer allocator.free(rows);
        if (rows.len != 4 * nr * m or radii_rows.len < nr) return error.BadRingFile;
        const radii = try allocator.dupe(f64, radii_rows[0..nr]);
        errdefer allocator.free(radii);
        const extra = try allocator.dupe(f64, radii_rows[nr..]);
        errdefer allocator.free(extra);
        const g = try allocator.alloc(f64, nr * m);
        errdefer allocator.free(g);
        const w = try allocator.alloc(f64, nr * m);
        for (g, w, 0..) |*gi, *wi, s| {
            const row = rows[4 * s ..][0..4];
            gi.* = row[0];
            wi.* = std.math.pow(f64, radii[s / m], -q) * row[0] * row[0] * row[0] * row[1];
        }
        return .{ .radii = radii, .extra = extra, .g = g, .w = w };
    }

    fn deinit(self: *RingSet, allocator: std.mem.Allocator) void {
        allocator.free(self.radii);
        allocator.free(self.extra);
        allocator.free(self.g);
        allocator.free(self.w);
    }
};

/// The kernel at every level from a ring set on `pool`, best of
/// `n_reps` timings: Chebyshev rings (panel_n > 0) built and integrated with
/// panel_n nodes per panel, or rings at quadrature radii (panel_n = 0) summed
/// with their weights. The caller owns the kernel.
fn timedKernel(allocator: std.mem.Allocator, set: RingSet, levels: []const f64, panel_n: usize, pool: *rings.Pool, n_reps: usize) !struct { kernel: []f64, t: f64 } {
    const kernel = try allocator.alloc(f64, levels.len);
    errdefer allocator.free(kernel);
    if (panel_n == 0 and set.extra.len != set.radii.len) return error.BadRingFile;
    var best = std.math.inf(f64);
    for (0..n_reps) |_| {
        var timer = try std.time.Timer.start();
        if (panel_n == 0) {
            try rings.kernelRings(allocator, set.g, set.w, set.extra, levels, pool, kernel);
        } else {
            var cr = try rings.ChebRings.init(allocator, set.radii, set.g, set.w);
            defer cr.deinit(allocator);
            try rings.kernelPanels(allocator, &cr, levels, panel_n, pool, kernel);
        }
        best = @min(best, @as(f64, @floatFromInt(timer.read())) / 1e9);
    }
    return .{ .kernel = kernel, .t = best };
}

/// A pool of one thread, and the pool of `--threads` threads if more.
const Pools = struct {
    one: *rings.Pool,
    many: ?*rings.Pool,

    fn create(allocator: std.mem.Allocator, n_threads: usize) !Pools {
        const one = try rings.Pool.create(allocator, 1);
        errdefer one.destroy(allocator);
        const many = try rings.Pool.create(allocator, n_threads);
        if (many.size() > 1) return .{ .one = one, .many = many };
        many.destroy(allocator);
        return .{ .one = one, .many = null };
    }

    fn destroy(self: Pools, allocator: std.mem.Allocator) void {
        self.one.destroy(allocator);
        if (self.many) |p| p.destroy(allocator);
    }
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

/// Log-spaced edges from 0.98 min g to 1.02 max g of `g`.
fn binEdges(allocator: std.mem.Allocator, g: []const f64, bins: usize) ![]f64 {
    const lo = 0.98 * std.mem.min(f64, g);
    const hi = 1.02 * std.mem.max(f64, g);
    const edges = try allocator.alloc(f64, bins + 1);
    const step = @log(hi / lo) / @as(f64, @floatFromInt(bins));
    for (edges, 0..) |*e, i| e.* = lo * @exp(step * @as(f64, @floatFromInt(i)));
    edges[0] = lo;
    edges[bins] = hi;
    return edges;
}

/// The stem of a stage-1 file name: "i60_ring_cheb_24x64.f64" -> "i60_ring_cheb_24x64".
fn stem(name: []const u8) []const u8 {
    return if (std.mem.endsWith(u8, name, ".f64")) name[0 .. name.len - 4] else name;
}

fn runKernel(allocator: std.mem.Allocator, dir: std.fs.Dir, man: *Manifest, entry: std.json.ObjectMap, edges: []const f64, opts: Options, pools: Pools, n: usize, n_reps: usize) !void {
    var set = try RingSet.load(allocator, dir, entry, opts.q);
    defer set.deinit(allocator);
    const res = try timedKernel(allocator, set, edges, n, pools.one, n_reps);
    defer allocator.free(res.kernel);
    const threads = if (pools.many) |p| p.size() else 1;
    const par = if (pools.many) |p| try timedKernel(allocator, set, edges, n, p, n_reps) else null;
    defer if (par) |p| allocator.free(p.kernel);
    if (par) |p| if (!std.mem.eql(f64, p.kernel, res.kernel)) return error.ThreadedKernelDiffers;
    const par_s = if (par) |p| p.t else res.t;
    const file = entry.get("file").?.string;
    const name = if (n == 0)
        try std.fmt.allocPrint(allocator, "{s}_kernel.f64", .{stem(file)})
    else
        try std.fmt.allocPrint(allocator, "{s}_kernel_n{d}.f64", .{ stem(file), n });
    defer allocator.free(name);
    try writeF64(dir, name, res.kernel);
    const kind = entry.get("kind").?.string;
    const incl = number(entry.get("incl").?);
    const nr = number(entry.get("n_radii").?);
    const m = number(entry.get("m").?);
    try man.entry("{{\"kind\": \"{s}\", \"incl\": {d}, \"n_radii\": {d}, \"m\": {d}, \"panel_n\": {d}, \"post_s\": {e}, \"threads\": {d}, \"post_threads_s\": {e}, \"file\": \"{s}\"}}", .{ kind, incl, nr, m, n, res.t, threads, par_s, name });
    std.debug.print("i {d:4} {s:10} radii {d:3} M {d:4} n {d:3}  kernel {d:9.3} ms, {d} threads {d:9.3} ms\n", .{ incl, kind, nr, m, n, res.t * 1e3, threads, par_s * 1e3 });
}

fn runInclination(allocator: std.mem.Allocator, dir: std.fs.Dir, man: *Manifest, entries: []const std.json.Value, ref: std.json.ObjectMap, opts: Options, pools: Pools) !void {
    const incl = number(ref.get("incl").?);
    var ref_set = try RingSet.load(allocator, dir, ref, opts.q);
    const edges = try binEdges(allocator, ref_set.g, opts.bins);
    ref_set.deinit(allocator);
    defer allocator.free(edges);
    const ref_file = ref.get("file").?.string;
    const tag = ref_file[0 .. std.mem.indexOfScalar(u8, ref_file, '_') orelse ref_file.len];
    const edges_name = try std.fmt.allocPrint(allocator, "{s}_edges.f64", .{tag});
    defer allocator.free(edges_name);
    try writeF64(dir, edges_name, edges);
    try man.entry("{{\"kind\": \"edges\", \"incl\": {d}, \"file\": \"{s}\"}}", .{ incl, edges_name });
    try runKernel(allocator, dir, man, ref, edges, opts, pools, ref_panel_n, 1);
    for (entries) |e| {
        const obj = e.object;
        if (number(obj.get("incl").?) != incl) continue;
        const kind = obj.get("kind").?.string;
        if (std.mem.eql(u8, kind, "ring_gauss")) try runKernel(allocator, dir, man, obj, edges, opts, pools, 0, reps);
        if (!std.mem.eql(u8, kind, "ring_cheb")) continue;
        for (panel_ns) |n| try runKernel(allocator, dir, man, obj, edges, opts, pools, n, reps);
    }
}

pub fn main() !void {
    const allocator = std.heap.smp_allocator;
    const args = try std.process.argsAlloc(allocator);
    defer std.process.argsFree(allocator, args);
    const opts = try parseArgs(args);
    var dir = try std.fs.cwd().openDir(opts.out_dir, .{});
    defer dir.close();
    const text = try dir.readFileAlloc(allocator, "manifest.json", 1 << 24);
    defer allocator.free(text);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, text, .{});
    defer parsed.deinit();
    const entries = parsed.value.object.get("entries").?.array.items;
    const pools = try Pools.create(allocator, opts.threads);
    defer pools.destroy(allocator);

    const file = try dir.createFile("kernel_manifest.json", .{});
    defer file.close();
    var buf: [4096]u8 = @splat(0);
    var fw = file.writer(&buf);
    const w = &fw.interface;
    try w.print("{{\"q\": {d}, \"bins\": {d}, \"entries\": [", .{ opts.q, opts.bins });
    var man: Manifest = .{ .w = w };
    for (entries) |e| {
        if (std.mem.eql(u8, e.object.get("kind").?.string, "ring_ref")) {
            try runInclination(allocator, dir, &man, entries, e.object, opts, pools);
        }
    }
    try w.writeAll("\n]}\n");
    try w.flush();
}
