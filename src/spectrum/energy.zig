//! The energy integration of the spectrum: each image sample is a diluted
//! blackbody, N_k(E) = weight_k E^2 / (exp(x0_k E) - 1), and the model sums
//! them per energy bin, with forward derivatives.

const std = @import("std");
const quadrature = @import("../quadrature.zig");
const parallel = @import("../parallel.zig");

/// Per-sample quantities for the energy sums.
pub fn Emitter(comptime T: type) type {
    return struct {
        /// norm N0 w Upsilon.
        weight: T,
        /// mu / (g ftilde^{1/4}) in keV^-1 (value only).
        x0: f64,
        /// d x0 / d theta_j.
        dx0: [T.N]f64,

        pub fn lessThan(_: void, lhs: @This(), rhs: @This()) bool {
            return lhs.x0 < rhs.x0;
        }
    };
}

/// Merge runs of emitters (sorted by x0) whose x0 agree to `tol`, keeping the
/// summed weight and the weight-averaged x0 and d x0. Returns the new length.
pub fn mergeEmitters(comptime T: type, em: []Emitter(T), tol: f64) usize {
    if (tol <= 0 or em.len == 0) return em.len;
    const A = T.Algebra;
    var out: usize = 0;
    var i: usize = 0;
    while (i < em.len) {
        var acc = em[i];
        var w_sum = em[i].weight.x;
        var wx = w_sum * em[i].x0;
        var wd: [T.N]f64 = @splat(0);
        inline for (0..T.N) |k| wd[k] = w_sum * em[i].dx0[k];
        const limit = em[i].x0 * (1 + tol);
        var j = i + 1;
        while (j < em.len and em[j].x0 <= limit) : (j += 1) {
            const w = em[j].weight.x;
            acc.weight = A.add(acc.weight, em[j].weight);
            w_sum += w;
            wx += w * em[j].x0;
            inline for (0..T.N) |k| wd[k] += w * em[j].dx0[k];
        }
        acc.x0 = wx / w_sum;
        inline for (0..T.N) |k| acc.dx0[k] = wd[k] / w_sum;
        em[out] = acc;
        out += 1;
        i = j;
    }
    return out;
}

/// A sorted set of emitters and how to integrate it over energy.
pub fn EmitterSet(comptime T: type) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        /// Sorted by x0 so the Wien tail can be cut off early.
        emitters: []Emitter(T),
        /// Threads for `binned`.
        n_threads: usize = 1,
        /// A pool to run `binned` on instead of starting threads.
        pool: ?*parallel.Pool = null,
        energy_grid: bool = true,
        grid_step: f64 = 0.02,

        /// Differential photon spectrum N(E) in photons keV^-1 cm^-2 s^-1,
        /// with E in keV.
        pub fn density(self: Self, E: f64) T {
            var out: T = .zero;
            for (self.emitters) |e| {
                const x = e.x0 * E;
                if (x > 700) break;
                const em1 = std.math.expm1(x);
                const b = 1 / em1;
                // d b / dx = -e^x / (e^x - 1)^2
                const db = -(em1 + 1) * b * b;
                out.x += e.weight.x * b;
                inline for (0..T.N) |j| {
                    out.dx[j] += e.weight.dx[j] * b + e.weight.x * db * E * e.dx0[j];
                }
            }
            out.x *= E * E;
            inline for (0..T.N) |j| out.dx[j] *= E * E;
            return out;
        }

        /// Photon flux per energy bin (photons cm^-2 s^-1), written to `out`
        /// (length edges.len - 1), with an n-point Gauss-Legendre rule per bin.
        pub fn binned(self: Self, edges: []const f64, out: []T, n_energy: usize) error{OutOfMemory}!void {
            std.debug.assert(out.len + 1 == edges.len);
            std.debug.assert(n_energy <= 32);
            const h = self.grid_step;
            const u_lo = @log(edges[0]) - 2 * h;
            const u_hi = @log(edges[edges.len - 1]) + 2 * h;
            const n_grid: usize = @as(usize, @intFromFloat(@ceil((u_hi - u_lo) / h))) + 1;
            if (self.energy_grid and 2 * n_grid < out.len * n_energy) {
                return self.binnedGrid(edges, out, n_energy, u_lo, n_grid);
            }

            var xg: [32]f64 = @splat(0);
            var wg: [32]f64 = @splat(0);
            quadrature.gaussLegendre(xg[0..n_energy], wg[0..n_energy]);
            const Ctx = struct {
                spec: Self,
                edges: []const f64,
                out: []T,
                xg: []const f64,
                wg: []const f64,
                fn run(c: @This(), start: usize, end: usize) error{}!void {
                    for (start..end) |ib| {
                        const lo = c.edges[ib];
                        const hi = c.edges[ib + 1];
                        var acc: T = .zero;
                        for (c.xg, c.wg) |xm, wm| {
                            const E = 0.5 * (hi - lo) * xm + 0.5 * (hi + lo);
                            const d = c.spec.density(E);
                            const wE = 0.5 * (hi - lo) * wm;
                            acc.x += wE * d.x;
                            inline for (0..T.N) |j| acc.dx[j] += wE * d.dx[j];
                        }
                        c.out[ib] = acc;
                    }
                }
            };
            parallel.forRangeOn(error{}, self.pool, self.n_threads, out.len, Ctx{
                .spec = self,
                .edges = edges,
                .out = out,
                .xg = xg[0..n_energy],
                .wg = wg[0..n_energy],
            }, Ctx.run) catch |err| switch (err) {};
        }

        /// Energy sums on a uniform grid in u = ln E (step `grid_step`),
        /// then per-bin Gauss-Legendre on a cubic interpolation of ln N(u)
        /// and of d ln N / d theta_j. ln N is smooth in u even in the Wien
        /// tail, where it is close to -x0 e^u.
        fn binnedGrid(
            self: Self,
            edges: []const f64,
            out: []T,
            n_energy: usize,
            u_lo: f64,
            n_grid: usize,
        ) error{OutOfMemory}!void {
            const h = self.grid_step;
            const Node = struct { log_n: f64, rel: [T.N]f64 };
            const nodes = try self.allocator.alloc(Node, n_grid);
            defer self.allocator.free(nodes);

            const GridCtx = struct {
                spec: Self,
                nodes: []Node,
                u_lo: f64,
                h: f64,
                fn run(c: @This(), start: usize, end: usize) error{}!void {
                    for (start..end) |k| {
                        const E = @exp(c.u_lo + c.h * @as(f64, @floatFromInt(k)));
                        const d = c.spec.density(E);
                        // d ln n / d theta_j; zero where the density vanishes.
                        var rel: [T.N]f64 = @splat(0);
                        if (d.x > 0) inline for (0..T.N) |j| {
                            rel[j] = d.dx[j] / d.x;
                        };
                        c.nodes[k] = .{ .log_n = @log(@max(d.x, std.math.floatMin(f64))), .rel = rel };
                    }
                }
            };
            parallel.forRangeOn(error{}, self.pool, self.n_threads, n_grid, GridCtx{
                .spec = self,
                .nodes = nodes,
                .u_lo = u_lo,
                .h = h,
            }, GridCtx.run) catch |err| switch (err) {};

            var xg: [32]f64 = @splat(0);
            var wg: [32]f64 = @splat(0);
            quadrature.gaussLegendre(xg[0..n_energy], wg[0..n_energy]);
            for (out, 0..) |*bin, ib| {
                const lo = edges[ib];
                const hi = edges[ib + 1];
                var acc: T = .zero;
                for (xg[0..n_energy], wg[0..n_energy]) |xm, wm| {
                    const E = 0.5 * (hi - lo) * xm + 0.5 * (hi + lo);
                    const t = (@log(E) - u_lo) / h;
                    // Four-point Lagrange stencil k0 .. k0 + 3 around t.
                    const k0: usize = @min(@as(usize, @intFromFloat(@floor(t))) -| 1, n_grid - 4);
                    const s = t - @as(f64, @floatFromInt(k0));
                    const l = [4]f64{
                        -(s - 1) * (s - 2) * (s - 3) / 6,
                        s * (s - 2) * (s - 3) / 2,
                        -s * (s - 1) * (s - 3) / 2,
                        s * (s - 1) * (s - 2) / 6,
                    };
                    var log_n: f64 = 0;
                    var rel: [T.N]f64 = .{0} ** T.N;
                    inline for (0..4) |q| {
                        const node = nodes[k0 + q];
                        log_n += l[q] * node.log_n;
                        inline for (0..T.N) |j| rel[j] += l[q] * node.rel[j];
                    }
                    const n_e = @exp(log_n);
                    const wE = 0.5 * (hi - lo) * wm;
                    acc.x += wE * n_e;
                    inline for (0..T.N) |j| acc.dx[j] += wE * n_e * rel[j];
                }
                bin.* = acc;
            }
        }
    };
}
