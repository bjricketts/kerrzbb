//! A minimal parallel-for over an index range, using plain threads.

const std = @import("std");

/// Most threads `forRange` uses.
pub const max_threads = 64;

/// Number of threads to use for `requested` (0 means one per CPU).
pub fn resolve(requested: usize) usize {
    if (requested != 0) return @min(requested, max_threads);
    const n = std.Thread.getCpuCount() catch 1;
    return @max(1, @min(n, max_threads));
}

/// `forRange` on `pool` if there is one, which then takes the place of
/// `n_threads` (a pool's size is `resolve` of its thread count, so a pool
/// made for `n_threads` splits the range into the same chunks).
pub fn forRangeOn(
    comptime E: type,
    pool: ?*Pool,
    n_threads: usize,
    count: usize,
    ctx: anytype,
    comptime func: fn (@TypeOf(ctx), usize, usize) E!void,
) E!void {
    if (pool) |p| return p.forRange(E, count, ctx, func);
    return forRange(E, n_threads, count, ctx, func);
}

/// Call `func(ctx, start, end)` on contiguous chunks of [0, count), on up to
/// `n_threads` threads (0 means one per CPU). The chunks must write disjoint
/// data. Returns the first error from any chunk. If a thread cannot be
/// spawned, its chunk runs on the calling thread.
pub fn forRange(
    comptime E: type,
    n_threads: usize,
    count: usize,
    ctx: anytype,
    comptime func: fn (@TypeOf(ctx), usize, usize) E!void,
) E!void {
    const n = @min(resolve(n_threads), count);
    if (n <= 1) return func(ctx, 0, count);

    const Ctx = @TypeOf(ctx);
    const Worker = struct {
        fn run(c: Ctx, start: usize, end: usize, result: *(E!void)) void {
            result.* = func(c, start, end);
        }
    };

    var results: [max_threads](E!void) = @splat({});
    var threads: [max_threads]?std.Thread = @splat(null);

    for (1..n) |k| {
        const start = count * k / n;
        const end = count * (k + 1) / n;
        threads[k] = std.Thread.spawn(.{}, Worker.run, .{ ctx, start, end, &results[k] }) catch null;
    }
    // Chunk 0, and any chunk whose thread failed to spawn, run here.
    results[0] = func(ctx, 0, count / n);
    for (1..n) |k| {
        if (threads[k] == null) results[k] = func(ctx, count * k / n, count * (k + 1) / n);
    }
    for (1..n) |k| if (threads[k]) |t| t.join();
    for (0..n) |k| try results[k];
}

/// A fixed set of threads kept alive between calls of `run`, so a call costs
/// a wake-up instead of thread creation.
///
/// `run(ctx, func)` calls `func(ctx, k)` once for every worker k in
/// [0, size()): worker 0 on the calling thread, the others on the pool's
/// threads; it returns when all have returned. Everything written before
/// `run` is visible to the workers, and everything they write is visible
/// after it (the hand-over goes through the pool's mutex).
///
/// One `run` at a time uses the threads. A call made while another is in
/// progress (from another thread, or from inside a worker) does not wait: it
/// calls `func` for every worker in turn on its own thread, so it is correct
/// whatever `func` does with k, only not parallel.
pub const Pool = struct {
    threads: []std.Thread,
    /// Held for the whole of a parallel `run`.
    busy: std.Thread.Mutex = .{},
    /// Guards everything below.
    mutex: std.Thread.Mutex = .{},
    work: std.Thread.Condition = .{},
    done: std.Thread.Condition = .{},
    /// Counts runs; a worker runs the job once per new value.
    generation: u64 = 0,
    job: ?Job = null,
    /// Pool threads still working on the current job.
    pending: usize = 0,
    stop: bool = false,

    const Job = struct {
        ctx: *const anyopaque,
        func: *const fn (*const anyopaque, usize) void,
    };

    /// A pool of `resolve(n_threads)` workers (0: one per CPU): the calling
    /// thread and that many minus one threads. The pool lives on the heap,
    /// where its threads find it, until `destroy`.
    pub fn create(allocator: std.mem.Allocator, n_threads: usize) !*Pool {
        const self = try allocator.create(Pool);
        errdefer allocator.destroy(self);
        self.* = .{ .threads = &.{} };
        const threads = try allocator.alloc(std.Thread, resolve(n_threads) - 1);
        errdefer allocator.free(threads);
        var spawned: usize = 0;
        errdefer self.joinAll(threads[0..spawned]);
        for (threads, 1..) |*t, k| {
            t.* = try std.Thread.spawn(.{}, worker, .{ self, k });
            spawned += 1;
        }
        self.threads = threads;
        return self;
    }

    /// Stop and join the threads and free the pool; not while a `run` is in
    /// progress.
    pub fn destroy(self: *Pool, allocator: std.mem.Allocator) void {
        self.joinAll(self.threads);
        allocator.free(self.threads);
        allocator.destroy(self);
    }

    fn joinAll(self: *Pool, threads: []std.Thread) void {
        self.mutex.lock();
        self.stop = true;
        self.work.broadcast();
        self.mutex.unlock();
        for (threads) |t| t.join();
    }

    /// Number of workers: the pool's threads and the caller.
    pub fn size(self: *const Pool) usize {
        return self.threads.len + 1;
    }

    /// Call `func(ctx, k)` for every worker k (see the type's description).
    pub fn run(self: *Pool, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize) void) void {
        const Ctx = @TypeOf(ctx);
        const Erased = struct {
            fn call(p: *const anyopaque, k: usize) void {
                func(@as(*const Ctx, @ptrCast(@alignCast(p))).*, k);
            }
        };
        if (self.threads.len == 0 or !self.busy.tryLock()) {
            for (0..self.size()) |k| func(ctx, k);
            return;
        }
        defer self.busy.unlock();
        self.mutex.lock();
        self.job = .{ .ctx = &ctx, .func = Erased.call };
        self.pending = self.threads.len;
        self.generation += 1;
        self.work.broadcast();
        self.mutex.unlock();

        func(ctx, 0);

        self.mutex.lock();
        while (self.pending != 0) self.done.wait(&self.mutex);
        self.job = null;
        self.mutex.unlock();
    }

    /// As the free function `forRange` with `size()` threads, on this
    /// pool: the same contiguous chunks, chunk k on worker k, and the first
    /// error in chunk order.
    pub fn forRange(
        self: *Pool,
        comptime E: type,
        count: usize,
        ctx: anytype,
        comptime func: fn (@TypeOf(ctx), usize, usize) E!void,
    ) E!void {
        const n = @min(self.size(), count);
        if (n <= 1) return func(ctx, 0, count);
        var results: [max_threads](E!void) = @splat({});
        const Chunks = struct {
            ctx: @TypeOf(ctx),
            count: usize,
            n: usize,
            results: *[max_threads](E!void),

            fn run(c: @This(), k: usize) void {
                if (k >= c.n) return;
                c.results[k] = func(c.ctx, c.count * k / c.n, c.count * (k + 1) / c.n);
            }
        };
        self.run(Chunks{ .ctx = ctx, .count = count, .n = n, .results = &results }, Chunks.run);
        for (results[0..n]) |r| try r;
    }

    /// Call `func(ctx, k, j)` for every item j < count on the pool's workers
    /// k, handing items out one at a time from a shared counter, so uneven
    /// items, or workers on slower cores, still finish together. Every item
    /// runs even if some fail; the error returned is that of the failing
    /// item with the lowest index, whichever worker ran it.
    pub fn forEach(
        self: *Pool,
        comptime E: type,
        count: usize,
        ctx: anytype,
        comptime func: fn (@TypeOf(ctx), usize, usize) E!void,
    ) E!void {
        const Failure = struct { item: usize, err: E };
        var next = std.atomic.Value(usize).init(0);
        var failures: [max_threads]?Failure = @splat(null);
        const Items = struct {
            ctx: @TypeOf(ctx),
            count: usize,
            next: *std.atomic.Value(usize),
            failures: *[max_threads]?Failure,

            fn run(c: @This(), k: usize) void {
                while (true) {
                    const j = c.next.fetchAdd(1, .monotonic);
                    if (j >= c.count) return;
                    func(c.ctx, k, j) catch |e| {
                        // Items reach a worker in increasing order.
                        if (c.failures[k] == null) c.failures[k] = .{ .item = j, .err = e };
                    };
                }
            }
        };
        self.run(Items{ .ctx = ctx, .count = count, .next = &next, .failures = &failures }, Items.run);
        var first: ?Failure = null;
        for (failures[0..self.size()]) |f| {
            const fail = f orelse continue;
            if (first == null or fail.item < first.?.item) first = fail;
        }
        if (first) |f| return f.err;
    }

    fn worker(self: *Pool, k: usize) void {
        var seen: u64 = 0;
        self.mutex.lock();
        defer self.mutex.unlock();
        while (true) {
            while (self.generation == seen and !self.stop) self.work.wait(&self.mutex);
            if (self.stop) return;
            seen = self.generation;
            const job = self.job.?;
            self.mutex.unlock();
            job.func(job.ctx, k);
            self.mutex.lock();
            self.pending -= 1;
            if (self.pending == 0) self.done.signal();
        }
    }
};

// ---------------------------------------------------------------------------
// Tests

test "forRange covers the range once and propagates errors" {
    const Ctx = struct {
        hits: []std.atomic.Value(u32),
        fail_at: usize,
        fn f(self: @This(), start: usize, end: usize) error{Boom}!void {
            for (start..end) |i| {
                if (i == self.fail_at) return error.Boom;
                _ = self.hits[i].fetchAdd(1, .monotonic);
            }
        }
    };
    var hits: [1000]std.atomic.Value(u32) = @splat(.init(0));
    try forRange(error{Boom}, 7, hits.len, Ctx{ .hits = &hits, .fail_at = std.math.maxInt(usize) }, Ctx.f);
    for (hits) |h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
    try std.testing.expectError(error.Boom, forRange(error{Boom}, 4, hits.len, Ctx{ .hits = &hits, .fail_at = 900 }, Ctx.f));
}

test "a pool runs every worker once per run, many times over" {
    const Ctx = struct {
        hits: []std.atomic.Value(u32),
        fn f(self: @This(), k: usize) void {
            _ = self.hits[k].fetchAdd(1, .monotonic);
        }
    };
    const pool = try Pool.create(std.testing.allocator, 6);
    defer pool.destroy(std.testing.allocator);
    try std.testing.expectEqual(@as(usize, 6), pool.size());
    var hits: [6]std.atomic.Value(u32) = @splat(.init(0));
    for (0..2000) |_| pool.run(Ctx{ .hits = &hits }, Ctx.f);
    for (hits) |h| try std.testing.expectEqual(@as(u32, 2000), h.load(.monotonic));
}

test "a pool's results are visible after run, without atomics" {
    const Ctx = struct {
        out: []u64,
        round: u64,
        fn f(self: @This(), k: usize) void {
            self.out[k] = self.round * 100 + k;
        }
    };
    const pool = try Pool.create(std.testing.allocator, 4);
    defer pool.destroy(std.testing.allocator);
    var out: [4]u64 = @splat(0);
    for (1..500) |round| {
        pool.run(Ctx{ .out = &out, .round = round }, Ctx.f);
        for (out, 0..) |v, k| try std.testing.expectEqual(round * 100 + k, v);
    }
}

test "a run inside a run, or from another thread, still covers every worker" {
    const Inner = struct {
        hits: []std.atomic.Value(u32),
        fn f(self: @This(), k: usize) void {
            _ = self.hits[k].fetchAdd(1, .monotonic);
        }
    };
    const Outer = struct {
        pool: *Pool,
        hits: []std.atomic.Value(u32),
        fn f(self: @This(), k: usize) void {
            _ = k;
            self.pool.run(Inner{ .hits = self.hits }, Inner.f);
        }
    };
    const pool = try Pool.create(std.testing.allocator, 3);
    defer pool.destroy(std.testing.allocator);
    var hits: [3]std.atomic.Value(u32) = @splat(.init(0));
    // Every outer worker runs the inner job over all three workers.
    pool.run(Outer{ .pool = pool, .hits = &hits }, Outer.f);
    for (hits) |h| try std.testing.expectEqual(@as(u32, 3), h.load(.monotonic));

    const Caller = struct {
        fn go(p: *Pool, h: []std.atomic.Value(u32)) void {
            for (0..300) |_| p.run(Inner{ .hits = h }, Inner.f);
        }
    };
    var other: [3]std.atomic.Value(u32) = @splat(.init(0));
    const t = try std.Thread.spawn(.{}, Caller.go, .{ pool, @as([]std.atomic.Value(u32), &other) });
    Caller.go(pool, &hits);
    t.join();
    for (hits) |h| try std.testing.expectEqual(@as(u32, 303), h.load(.monotonic));
    for (other) |h| try std.testing.expectEqual(@as(u32, 300), h.load(.monotonic));
}

test "a pool of one runs on the caller" {
    const Ctx = struct {
        out: *usize,
        fn f(self: @This(), k: usize) void {
            self.out.* += k + 1;
        }
    };
    const pool = try Pool.create(std.testing.allocator, 1);
    defer pool.destroy(std.testing.allocator);
    var out: usize = 0;
    pool.run(Ctx{ .out = &out }, Ctx.f);
    try std.testing.expectEqual(@as(usize, 1), out);
}

test "forRange on a pool splits like forRange and propagates errors" {
    const Ctx = struct {
        owner: []std.atomic.Value(u64),
        fail_at: usize,
        fn f(self: @This(), start: usize, end: usize) error{Boom}!void {
            for (start..end) |i| {
                if (i == self.fail_at) return error.Boom;
                // Record the chunk each index fell in.
                _ = self.owner[i].fetchAdd(start + 1, .monotonic);
            }
        }
    };
    const none = std.math.maxInt(usize);
    for ([_]usize{ 1, 2, 3, 7 }) |n_threads| {
        const pool = try Pool.create(std.testing.allocator, n_threads);
        defer pool.destroy(std.testing.allocator);
        for ([_]usize{ 0, 1, 5, 1000 }) |count| {
            var direct: [1000]std.atomic.Value(u64) = @splat(.init(0));
            var pooled: [1000]std.atomic.Value(u64) = @splat(.init(0));
            try forRange(error{Boom}, n_threads, count, Ctx{ .owner = &direct, .fail_at = none }, Ctx.f);
            for (0..3) |_| {
                @memset(&pooled, .init(0));
                try forRangeOn(error{Boom}, pool, n_threads, count, Ctx{ .owner = &pooled, .fail_at = none }, Ctx.f);
                for (direct[0..count], pooled[0..count]) |d, p| {
                    try std.testing.expectEqual(d.load(.monotonic), p.load(.monotonic));
                }
            }
            if (count > 0) try std.testing.expectError(error.Boom, pool.forRange(error{Boom}, count, Ctx{ .owner = &pooled, .fail_at = count - 1 }, Ctx.f));
        }
    }
}

test "forEach runs every item once and reports the lowest failing item" {
    const Ctx = struct {
        hits: []std.atomic.Value(u32),
        fail: [2]usize,
        fn f(self: @This(), k: usize, j: usize) error{ Low, High }!void {
            _ = k;
            _ = self.hits[j].fetchAdd(1, .monotonic);
            if (j == self.fail[0]) return error.Low;
            if (j == self.fail[1]) return error.High;
        }
    };
    const none = std.math.maxInt(usize);
    for ([_]usize{ 1, 2, 5 }) |n_threads| {
        const pool = try Pool.create(std.testing.allocator, n_threads);
        defer pool.destroy(std.testing.allocator);
        for (0..50) |_| {
            var hits: [300]std.atomic.Value(u32) = @splat(.init(0));
            try pool.forEach(error{ Low, High }, hits.len, Ctx{ .hits = &hits, .fail = .{ none, none } }, Ctx.f);
            for (hits) |h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
            @memset(&hits, .init(0));
            try std.testing.expectError(error.Low, pool.forEach(error{ Low, High }, hits.len, Ctx{ .hits = &hits, .fail = .{ 17, 250 } }, Ctx.f));
            for (hits) |h| try std.testing.expectEqual(@as(u32, 1), h.load(.monotonic));
        }
    }
}
