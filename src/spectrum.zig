//! Observed photon spectrum (stage C of PLAN.md), Li et al. (2005) eq. (15):
//!
//!     N(E) = norm N0 (E/keV)^2 sum_k w_k Upsilon_k / (exp[mu E / (g_k ftilde_k^{1/4})] - 1)
//!
//! integrated over energy bins with a Gauss-Legendre rule, in
//! photons cm^-2 s^-1 per bin (the XSPEC convention).
//!
//! Derivatives: the ray tracing only depends on (a, i, r_in), so it is run
//! with a three-slot dual and the result is mapped onto the caller's slots by
//! the chain rule. Mass, accretion rate, distance, fcol, eta and norm enter
//! analytically.

const std = @import("std");
const kerrz = @import("kerrz");
const constants = @import("constants.zig");
const disc = @import("disc.zig");
const image = @import("image.zig");
const quadrature = @import("quadrature.zig");
const returning = @import("returning.zig");
const plunge = @import("plunge.zig");
const parallel = @import("parallel.zig");

const D0 = kerrz.DualNumber(f64, 0);
const D3 = kerrz.DualNumber(f64, 3);

/// Model parameters, following XSPEC kerrbb where applicable.
pub fn Params(comptime T: type) type {
    return struct {
        /// Torque parameter eta >= 0 (eq. 2). Must be 0 with `plunging`, where
        /// it follows from delta_J.
        eta: T,
        /// Signed dimensionless spin, 1e-3 <= |a| <= 0.9999.
        a: T,
        /// Inclination in radians.
        incl: T,
        /// Black hole mass in M_sun.
        mass: T,
        /// Accretion rate in 1e18 g/s: kerrbb's effective rate
        /// Mdot_eff = (1 + eta) Mdot, or with `plunging` the true rate Mdot
        /// (as in fullkerr).
        mdot: T,
        /// Distance in kpc.
        distance: T,
        /// Spectral hardening factor f_col (kerrbb `hd`).
        fcol: T,
        /// Normalisation (kerrbb `norm`).
        norm: T,
        /// Inner radius in r_g. `null` means the marginally stable orbit.
        r_in: ?T = null,
        /// Limb-darkened emission (kerrbb `lflag`), eq. (D20).
        limb_darkening: bool = false,
        /// Self-irradiation (kerrbb `rflag`), Appendix D.
        returning_radiation: bool = false,
        /// Emission from inside the ISCO (see plunge.zig). Requires eta = 0
        /// and r_in = null, and changes the meaning of `mdot` to the true
        /// accretion rate. With returning radiation the plunging region also
        /// irradiates the disc and is itself irradiated (returning.zig).
        plunging: ?plunge.Parameters(T) = null,
    };
}

fn checkParams(comptime T: type, params: Params(T)) Error!void {
    if (params.eta.x < 0 or params.mass.x <= 0 or params.mdot.x <= 0 or
        params.distance.x <= 0 or params.fcol.x <= 0)
        return Error.InvalidParameter;
    if (params.plunging) |pp| {
        if (!pp.valid() or params.eta.x != 0 or params.r_in != null)
            return Error.InvalidParameter;
    }
}

/// The plunging panel must end outside the end of the thermodynamic solution.
fn checkPlungeOptions(comptime T: type, params: Params(T), opts: Options) Error!void {
    if (params.plunging == null) return;
    const po = opts.plunge;
    if (!(po.alpha > 0 and po.n_steps >= 8 and po.end_offset > 0 and
        opts.image.horizon_offset > po.end_offset)) return Error.InvalidOptions;
    if (params.returning_radiation) {
        const ro = opts.returning;
        // The image's plunging panel must not start inside the kernel's
        // inner nodes, where the returning flux would read as zero.
        if (!(ro.n_inner >= 3 and ro.n_psi_inner >= 2 and ro.horizon_offset > 0.011 and
            ro.horizon_offset > po.end_offset and opts.image.horizon_offset >= ro.horizon_offset))
            return Error.InvalidOptions;
    }
}

/// The self-irradiated profile; in plunging mode with eta(delta_J) and the
/// intrinsic flux of the plunging region as the source inside the ISCO.
fn solveProfile(
    comptime T: type,
    allocator: std.mem.Allocator,
    params: Params(T),
    kernel: returning.Kernel(T),
    r_in: T,
    plunge_opts: plunge.Options,
) Error!returning.Profile(T) {
    const pp = params.plunging orelse return returning.solve(T, allocator, kernel, params.eta, null);
    const d = try plunge.Disc(T).init(allocator, params.a, r_in, params.mass, params.mdot, pp, plunge_opts);
    defer d.deinit();
    return returning.solve(T, allocator, kernel, d.eta, d);
}

/// Per-sample emission: the local flux ftilde, and the emitter's weight
/// (norm N0 w Upsilon, rescaled by the local colour correction) and
/// x0 = mu / (g ftilde^{1/4}). Null when the sample does not emit.
fn EmissionModel(comptime T: type) type {
    const A = T.Algebra;
    return struct {
        const Self = @This();
        params: Params(T),
        r_in: T,
        profile: ?returning.Profile(T),
        plunging: ?plunge.Disc(T),
        n0: T,
        mu: T,

        fn init(
            allocator: std.mem.Allocator,
            params: Params(T),
            r_in: T,
            profile: ?returning.Profile(T),
            plunge_opts: plunge.Options,
        ) Error!Self {
            const pd: ?plunge.Disc(T) = if (params.plunging) |pp|
                try plunge.Disc(T).init(allocator, params.a, r_in, params.mass, params.mdot, pp, plunge_opts)
            else
                null;
            const mdot_eff = if (pd) |d| d.mdotEff(params.mdot) else params.mdot;
            return .{
                .params = params,
                .r_in = r_in,
                .profile = profile,
                .plunging = pd,
                .n0 = A.mult(params.norm, constants.normalisation(T, params.fcol, params.mass, params.distance)),
                .mu = constants.temperatureScale(T, params.fcol, mdot_eff, params.mass),
            };
        }

        fn deinit(self: Self) void {
            if (self.plunging) |d| d.deinit();
        }

        fn flux(self: Self, r: T) T {
            if (self.plunging) |d| {
                const pr = self.profile orelse return d.flux(r);
                // Inside the ISCO: the exact intrinsic flux plus the
                // re-emitted returning radiation.
                if (d.inside(r)) return A.add(d.flux(r), pr.returningIn(r));
                return pr.flux(r);
            }
            if (self.profile) |pr| return pr.flux(r);
            return disc.fluxNoReturn(T, r, self.params.a, self.r_in, self.params.eta);
        }

        fn emitter(self: Self, area: T, r: T, g: T, cos_em: T) ?struct { f: T, weight: T, x0: T } {
            const f = self.flux(r);
            if (!(f.x > 0)) return null;
            const upsilon: T = if (self.params.limb_darkening)
                A.add(.promote(0.5), A.mult(.promote(0.75), cos_em))
            else
                .one;
            var weight = A.mult(self.n0, A.mult(area, upsilon));
            var x0 = A.div(self.mu, A.mult(g, A.sqrt(A.sqrt(f))));
            if (self.plunging) |d| if (d.fcolInside(r)) |fc| {
                // N0 ~ fcol^-4 and mu ~ fcol^-1 were set with the disc's fcol.
                const ratio = A.div(self.params.fcol, fc);
                weight = A.mult(weight, A.powi(ratio, 4));
                x0 = A.mult(x0, ratio);
            };
            return .{ .f = f, .weight = weight, .x0 = x0 };
        }
    };
}

pub const Options = struct {
    image: image.Options = .{},
    /// Grids for the returning-radiation kernel (used when
    /// `returning_radiation` is set).
    returning: returning.Options = .{},
    /// Intra-ISCO thermodynamics (used when `Params.plunging` is set).
    plunge: plunge.Options = .{},
    /// Threads for the ray tracing, the returning-radiation kernel and the
    /// energy sums (0: one per CPU). Overrides the sub-options' `n_threads`.
    n_threads: usize = 1,
    /// Emitters whose x0 = mu / (g ftilde^{1/4}) agree to this relative
    /// tolerance are merged (weighted-mean x0) before the energy sums. The
    /// value of N(E) changes at second order in the tolerance (1e-5 at 1e-3)
    /// but derivatives at first order (8e-4 at 1e-3), so this is off by
    /// default. It suits value-only evaluations: at 1e-3 the emitter count
    /// drops about 4x.
    merge_tolerance: f64 = 0,
    /// Use an interpolated log-energy grid for the energy sums when it needs
    /// fewer evaluations than the per-bin quadrature (many narrow bins). The
    /// grid spacing is `grid_step` in ln E.
    energy_grid: bool = true,
    grid_step: f64 = 0.02,
    /// Gauss-Legendre nodes per energy bin.
    n_energy: usize = 4,
};

pub const Error = image.Error || returning.Error || error{
    InnerRadiusBelowIsco,
    InvalidParameter,
};

/// Per-sample quantities for the energy sums.
fn Emitter(comptime T: type) type {
    return struct {
        /// norm N0 w Upsilon.
        weight: T,
        /// mu / (g ftilde^{1/4}) in keV^-1 (value only).
        x0: f64,
        /// d x0 / d theta_j.
        dx0: [T.N]f64,

        fn lessThan(_: void, lhs: @This(), rhs: @This()) bool {
            return lhs.x0 < rhs.x0;
        }
    };
}

/// Map a quantity carrying (a, i, r_in) slots onto the caller's slots.
fn lift(comptime T: type, q: anytype, p: Params(T)) T {
    var out: T = .promote(q.x);
    if (T.N == 0) return out;
    inline for (0..T.N) |j| {
        var d = q.dx[0] * p.a.dx[j] + q.dx[1] * p.incl.dx[j];
        if (p.r_in) |r| d += q.dx[2] * r.dx[j];
        out.dx[j] = d;
    }
    return out;
}

/// Cache of the ray-traced geometry (image samples) and the
/// returning-radiation kernel. Neither depends on the mass, accretion rate,
/// distance, fcol, eta or norm, so fits that vary only those skip the ray
/// tracing. Not thread-safe: use one cache per thread.
pub const Cache = struct {
    allocator: std.mem.Allocator,
    plain: Entries(D0) = .{},
    dual: Entries(D3) = .{},
    /// Number of lookups served from the cache (for diagnostics).
    geometry_hits: usize = 0,
    kernel_hits: usize = 0,

    pub fn init(allocator: std.mem.Allocator) Cache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Cache) void {
        self.plain.clear(self.allocator);
        self.dual.clear(self.allocator);
    }

    fn entries(self: *Cache, comptime G: type) *Entries(G) {
        return if (G == D0) &self.plain else &self.dual;
    }
};

const GeometryKey = struct {
    a: f64,
    incl: f64,
    r_in: ?f64,
    opts: image.Options,
};

const KernelKey = struct {
    a: f64,
    r_in: ?f64,
    limb_darkening: bool,
    opts: returning.Options,
};

fn Entries(comptime G: type) type {
    return struct {
        const Self = @This();
        geometry: ?struct { key: GeometryKey, samples: []image.Sample(G) } = null,
        kernel: ?struct { key: KernelKey, kernel: returning.Kernel(G) } = null,

        fn clear(self: *Self, allocator: std.mem.Allocator) void {
            if (self.geometry) |g| allocator.free(g.samples);
            if (self.kernel) |k| k.kernel.deinit();
            self.* = .{};
        }
    };
}

/// Merge runs of emitters (sorted by x0) whose x0 agree to `tol`, keeping the
/// summed weight and the weight-averaged x0 and d x0. Returns the new length.
fn mergeEmitters(comptime T: type, em: []Emitter(T), tol: f64) usize {
    if (tol <= 0 or em.len == 0) return em.len;
    const A = T.Algebra;
    var out: usize = 0;
    var i: usize = 0;
    while (i < em.len) {
        var acc = em[i];
        var w_sum = em[i].weight.x;
        var wx = w_sum * em[i].x0;
        var wd: [T.N]f64 = undefined;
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

/// Prepared emitters for one parameter set. Evaluate the differential
/// spectrum with `density` or bin-integrated fluxes with `binned`.
pub fn Spectrum(comptime T: type) type {
    return struct {
        const Self = @This();

        allocator: std.mem.Allocator,
        /// Sorted by x0 so the Wien tail can be cut off early.
        emitters: []Emitter(T),
        /// Threads for `binned`.
        n_threads: usize = 1,
        energy_grid: bool = true,
        grid_step: f64 = 0.02,

        pub fn init(
            allocator: std.mem.Allocator,
            params: Params(T),
            opts: Options,
        ) Error!Self {
            return initCached(allocator, params, opts, null);
        }

        /// As `init`, reusing (and filling) `cache` for the ray tracing.
        pub fn initCached(
            allocator: std.mem.Allocator,
            params: Params(T),
            opts_in: Options,
            cache: ?*Cache,
        ) Error!Self {
            var opts = opts_in;
            opts.image.n_threads = opts.n_threads;
            opts.returning.n_threads = opts.n_threads;
            try checkParams(T, params);
            try checkPlungeOptions(T, params, opts);
            opts.image.plunging = params.plunging != null;
            opts.returning.plunging = params.plunging != null;

            // Geometry with slots (a, i, r_in), or plain values.
            const G = if (T.N == 0) D0 else D3;
            const a_g: G = if (T.N == 0) .promote(params.a.x) else G.promote(params.a.x).diff(0);
            const i_g: G = if (T.N == 0) .promote(params.incl.x) else G.promote(params.incl.x).diff(1);
            const r_ms_g = disc.iscoRadius(G, a_g);
            const r_in_g: G = if (params.r_in) |r| blk: {
                if (r.x < r_ms_g.x) return Error.InnerRadiusBelowIsco;
                break :blk if (T.N == 0) .promote(r.x) else G.promote(r.x).diff(2);
            } else r_ms_g;

            // Keys ignore the thread count, which does not change results.
            var image_key_opts = opts.image;
            image_key_opts.n_threads = 0;
            var kernel_key_opts = opts.returning;
            kernel_key_opts.n_threads = 0;
            const r_in_key: ?f64 = if (params.r_in) |r| r.x else null;

            const samples: []image.Sample(G) = blk: {
                const key: GeometryKey = .{ .a = params.a.x, .incl = params.incl.x, .r_in = r_in_key, .opts = image_key_opts };
                if (cache) |c| {
                    const e = c.entries(G);
                    if (e.geometry) |g| if (std.meta.eql(g.key, key)) {
                        c.geometry_hits += 1;
                        break :blk g.samples;
                    };
                    const fresh = try image.traceImage(G, c.allocator, a_g, i_g, r_in_g, opts.image);
                    if (e.geometry) |g| c.allocator.free(g.samples);
                    e.geometry = .{ .key = key, .samples = fresh };
                    break :blk fresh;
                }
                break :blk try image.traceImage(G, allocator, a_g, i_g, r_in_g, opts.image);
            };
            defer if (cache == null) allocator.free(samples);

            const r_in = params.r_in orelse lift(T, r_in_g, params);

            // Self-irradiation: the kernel depends on (a, r_in) only, so it is
            // built with the geometry slots and lifted onto T.
            var profile: ?returning.Profile(T) = null;
            defer if (profile) |pr| pr.deinit();
            if (params.returning_radiation) {
                const kernel_g: returning.Kernel(G) = blk: {
                    const key: KernelKey = .{ .a = params.a.x, .r_in = r_in_key, .limb_darkening = params.limb_darkening, .opts = kernel_key_opts };
                    if (cache) |c| {
                        const e = c.entries(G);
                        if (e.kernel) |k| if (std.meta.eql(k.key, key)) {
                            c.kernel_hits += 1;
                            break :blk k.kernel;
                        };
                        const fresh = try returning.buildKernel(G, c.allocator, a_g, r_in_g, params.limb_darkening, opts.returning);
                        if (e.kernel) |k| k.kernel.deinit();
                        e.kernel = .{ .key = key, .kernel = fresh };
                        break :blk fresh;
                    }
                    break :blk try returning.buildKernel(G, allocator, a_g, r_in_g, params.limb_darkening, opts.returning);
                };
                defer if (cache == null) kernel_g.deinit();
                const Lift = struct {
                    p: Params(T),
                    pub fn apply(self: @This(), q: G) T {
                        return lift(T, q, self.p);
                    }
                };
                const kernel = try kernel_g.convert(T, allocator, Lift{ .p = params });
                defer kernel.deinit();
                profile = try solveProfile(T, allocator, params, kernel, r_in, opts.plunge);
            }
            return fromSamples(G, allocator, params, opts, samples, r_in, profile);
        }

        /// Build the emitters from image-plane samples (any construction, e.g.
        /// the Cunningham transfer-function comparison in validation/) and an
        /// optional self-irradiated flux profile. `samples` carry the
        /// geometry slots of `G` (see `lift`).
        pub fn fromSamples(
            comptime G: type,
            allocator: std.mem.Allocator,
            params: Params(T),
            opts: Options,
            samples: []const image.Sample(G),
            r_in: T,
            profile: ?returning.Profile(T),
        ) Error!Self {
            const model = try EmissionModel(T).init(allocator, params, r_in, profile, opts.plunge);
            defer model.deinit();

            const emitters = try allocator.alloc(Emitter(T), samples.len);
            errdefer allocator.free(emitters);
            var n_emit: usize = 0;
            for (samples) |smp| {
                if (smp.weight.x == 0) continue;
                const em = model.emitter(
                    lift(T, smp.weight, params),
                    lift(T, smp.r, params),
                    lift(T, smp.g, params),
                    lift(T, smp.cos_em, params),
                ) orelse continue;
                const x0 = em.x0;
                var e: Emitter(T) = .{
                    .weight = em.weight,
                    .x0 = x0.x,
                    .dx0 = undefined,
                };
                inline for (0..T.N) |j| e.dx0[j] = x0.dx[j];
                emitters[n_emit] = e;
                n_emit += 1;
            }
            std.mem.sort(Emitter(T), emitters[0..n_emit], {}, Emitter(T).lessThan);
            const n_merged = mergeEmitters(T, emitters[0..n_emit], opts.merge_tolerance);
            const em = try allocator.realloc(emitters, n_merged);
            return .{
                .allocator = allocator,
                .emitters = em,
                .n_threads = opts.n_threads,
                .energy_grid = opts.energy_grid,
                .grid_step = opts.grid_step,
            };
        }

        pub fn deinit(self: Self) void {
            self.allocator.free(self.emitters);
        }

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

            var xg: [32]f64 = undefined;
            var wg: [32]f64 = undefined;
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
            parallel.forRange(error{}, self.n_threads, out.len, Ctx{
                .spec = self,
                .edges = edges,
                .out = out,
                .xg = xg[0..n_energy],
                .wg = wg[0..n_energy],
            }, Ctx.run) catch unreachable;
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
                        var node: Node = .{ .log_n = @log(@max(d.x, std.math.floatMin(f64))), .rel = undefined };
                        inline for (0..T.N) |j| node.rel[j] = if (d.x > 0) d.dx[j] / d.x else 0;
                        c.nodes[k] = node;
                    }
                }
            };
            parallel.forRange(error{}, self.n_threads, n_grid, GridCtx{
                .spec = self,
                .nodes = nodes,
                .u_lo = u_lo,
                .h = h,
            }, GridCtx.run) catch unreachable;

            var xg: [32]f64 = undefined;
            var wg: [32]f64 = undefined;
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

/// Photon flux per energy bin, written to `out` (length edges.len - 1),
/// energies in keV.
/// Per-sample description of the disc image, for visualisation and for
/// decomposing the spectrum (e.g. by emission radius). Value only.
pub const ImageSample = extern struct {
    /// Image-plane coordinates in r_g.
    alpha: f64,
    beta: f64,
    /// Solid angle d alpha d beta in r_g^2; 0 for captured rays.
    area: f64,
    /// Emission radius, redshift g = E_obs / E_em, and cosine of the
    /// emission angle in the comoving frame.
    r: f64,
    g: f64,
    cos_em: f64,
    /// Emitted flux ftilde_out(r) (eq. 13), including self-irradiation when
    /// enabled.
    flux: f64,
    /// N_k(E) = weight E^2 / (exp(x0 E) - 1) photons keV^-1 cm^-2 s^-1, so
    /// the model's N(E) is the sum over samples. weight = norm N0 area Upsilon.
    weight: f64,
    /// mu / (g ftilde^{1/4}) in keV^-1: the observed colour temperature of
    /// the sample is kT = 1 / x0 keV. Infinite where nothing is emitted.
    x0: f64,
};

/// The B1 image-plane samples for `params`, with each sample's contribution
/// to N(E). The caller owns the returned slice. Samples are ordered as in
/// `image.traceImage`: n_theta x (n_plunge + n_rho) strong-field samples (no
/// plunging panel unless `params.plunging` is set), then n_outer x n_theta
/// weak-field ones.
pub fn imageSamples(
    allocator: std.mem.Allocator,
    params: Params(D0),
    opts_in: Options,
) Error![]ImageSample {
    var opts = opts_in;
    opts.image.n_threads = opts.n_threads;
    opts.returning.n_threads = opts.n_threads;
    try checkParams(D0, params);
    try checkPlungeOptions(D0, params, opts);
    opts.image.plunging = params.plunging != null;
    opts.returning.plunging = params.plunging != null;

    const r_ms = disc.iscoRadius(D0, params.a);
    const r_in: D0 = if (params.r_in) |r| blk: {
        if (r.x < r_ms.x) return Error.InnerRadiusBelowIsco;
        break :blk r;
    } else r_ms;

    const samples = try image.traceImage(D0, allocator, params.a, params.incl, r_in, opts.image);
    defer allocator.free(samples);

    var profile: ?returning.Profile(D0) = null;
    defer if (profile) |pr| pr.deinit();
    if (params.returning_radiation) {
        const kernel = try returning.buildKernel(D0, allocator, params.a, r_in, params.limb_darkening, opts.returning);
        defer kernel.deinit();
        profile = try solveProfile(D0, allocator, params, kernel, r_in, opts.plunge);
    }

    const model = try EmissionModel(D0).init(allocator, params, r_in, profile, opts.plunge);
    defer model.deinit();

    const out = try allocator.alloc(ImageSample, samples.len);
    for (samples, out) |smp, *o| {
        o.* = .{
            .alpha = smp.alpha,
            .beta = smp.beta,
            .area = smp.weight.x,
            .r = smp.r.x,
            .g = smp.g.x,
            .cos_em = smp.cos_em.x,
            .flux = 0,
            .weight = 0,
            .x0 = std.math.inf(f64),
        };
        if (smp.weight.x == 0) continue;
        o.flux = model.flux(smp.r).x;
        const em = model.emitter(smp.weight, smp.r, smp.g, smp.cos_em) orelse continue;
        o.weight = em.weight.x;
        o.x0 = em.x0.x;
    }
    return out;
}

pub fn photonFlux(
    comptime T: type,
    allocator: std.mem.Allocator,
    params: Params(T),
    edges: []const f64,
    out: []T,
    opts: Options,
) Error!void {
    const spec = try Spectrum(T).init(allocator, params, opts);
    defer spec.deinit();
    try spec.binned(edges, out, opts.n_energy);
}

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

fn logEdges(allocator: std.mem.Allocator, lo: f64, hi: f64, n: usize) ![]f64 {
    const edges = try allocator.alloc(f64, n + 1);
    for (edges, 0..) |*e, i| {
        e.* = lo * std.math.pow(f64, hi / lo, @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n)));
    }
    return edges;
}

fn defaultParams(comptime T: type) Params(T) {
    return .{
        .eta = .promote(0.0),
        .a = .promote(0.7),
        .incl = .promote(std.math.degreesToRadians(60.0)),
        .mass = .promote(10.0),
        .mdot = .promote(1.0),
        .distance = .promote(10.0),
        .fcol = .promote(1.7),
        .norm = .promote(1.0),
    };
}

const test_image: image.Options = .{ .n_theta = 64, .n_rho = 48, .n_outer = 24 };

test "total photon flux matches the analytic Planck integral" {
    const p = defaultParams(D0);
    const edges = try logEdges(testing.allocator, 1e-7, 100, 400);
    defer testing.allocator.free(edges);
    const out = try testing.allocator.alloc(D0, edges.len - 1);
    defer testing.allocator.free(out);
    try photonFlux(D0, testing.allocator, p, edges, out, .{ .image = test_image, .n_energy = 8 });
    var total: f64 = 0;
    for (out) |o| total += o.x;

    // Analytic: sum_k W_k * 2 zeta(3) / x0_k^3.
    const r_in = disc.iscoRadius(D0, p.a);
    const samples = try image.traceImage(D0, testing.allocator, p.a, p.incl, r_in, test_image);
    defer testing.allocator.free(samples);
    const n0 = constants.normalisation(D0, p.fcol, p.mass, p.distance).x;
    const mu = constants.temperatureScale(D0, p.fcol, p.mdot, p.mass).x;
    var expected: f64 = 0;
    for (samples) |s| {
        if (s.weight.x == 0) continue;
        const f = disc.fluxNoReturn(D0, s.r, p.a, r_in, p.eta).x;
        const x0 = mu / (s.g.x * std.math.pow(f64, f, 0.25));
        expected += n0 * s.weight.x * 2 * 1.2020569031595942 / (x0 * x0 * x0);
    }
    try testing.expectApproxEqRel(expected, total, 1e-6);
}

test "multi-temperature slope N ~ E^-2/3 between T_out and T_max" {
    const p = defaultParams(D0);
    const edges = [_]f64{ 1.0e-3, 1.001e-3, 2.0e-3, 2.002e-3 };
    var out: [3]D0 = undefined;
    try photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image });
    const n1 = out[0].x / 1e-6;
    const n2 = out[2].x / 2e-6;
    const slope = @log(n2 / n1) / @log(2.0);
    try testing.expectApproxEqAbs(-2.0 / 3.0, slope, 0.02);
}

test "limb darkening brightens low and dims high inclinations" {
    const edges = [_]f64{ 0.5, 5.0 };
    var iso: [1]D0 = undefined;
    var ld: [1]D0 = undefined;
    inline for (.{ 20.0, 80.0 }, .{ true, false }) |i_deg, brighter| {
        var p = defaultParams(D0);
        p.incl = .promote(std.math.degreesToRadians(i_deg));
        try photonFlux(D0, testing.allocator, p, &edges, &iso, .{ .image = test_image });
        p.limb_darkening = true;
        try photonFlux(D0, testing.allocator, p, &edges, &ld, .{ .image = test_image });
        try testing.expect((ld[0].x > iso[0].x) == brighter);
    }
}

test "spectrum derivatives match finite differences for every parameter" {
    const N = 8;
    const D = kerrz.DualNumber(f64, N);
    const edges = [_]f64{ 0.1, 0.5, 2.0, 6.0, 15.0 };
    const n_bins = edges.len - 1;
    const base = defaultParams(D0);
    const values = [N]f64{ 0.3, base.a.x, base.incl.x, base.mass.x, base.mdot.x, base.distance.x, base.fcol.x, 1.3 };
    const steps = [N]f64{ 1e-4, 3e-4, 3e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4 };

    const Build = struct {
        fn params(comptime T: type, v: [N]f64, seed: bool) Params(T) {
            var s: [N]T = undefined;
            inline for (0..N) |j| {
                s[j] = .promote(v[j]);
                if (T.N > 0 and seed) s[j].dx[j % @max(T.N, 1)] = 1;
            }
            return .{
                .eta = s[0], .a = s[1], .incl = s[2], .mass = s[3],
                .mdot = s[4], .distance = s[5], .fcol = s[6], .norm = s[7],
                .limb_darkening = true,
            };
        }
    };

    var dual_out: [n_bins]D = undefined;
    try photonFlux(D, testing.allocator, Build.params(D, values, true), &edges, &dual_out, .{ .image = test_image });

    for (0..N) |j| {
        var vp = values;
        var vm = values;
        vp[j] += steps[j] * @max(1.0, @abs(values[j]));
        vm[j] -= steps[j] * @max(1.0, @abs(values[j]));
        var op: [n_bins]D0 = undefined;
        var om: [n_bins]D0 = undefined;
        try photonFlux(D0, testing.allocator, Build.params(D0, vp, false), &edges, &op, .{ .image = test_image });
        try photonFlux(D0, testing.allocator, Build.params(D0, vm, false), &edges, &om, .{ .image = test_image });
        for (0..n_bins) |b| {
            const fd = (op[b].x - om[b].x) / (vp[j] - vm[j]);
            const scale = @max(@abs(fd), 1e-6 * dual_out[b].x);
            try testing.expectApproxEqAbs(fd, dual_out[b].dx[j], 1e-5 * scale + 1e-12);
        }
    }
}

test "log-energy grid matches the direct per-bin quadrature" {
    const D = kerrz.DualNumber(f64, 2);
    var p = defaultParams(D);
    p.a = D.promote(0.9).diff(0);
    p.incl = D.promote(1.0).diff(1);
    const edges = try logEdges(testing.allocator, 0.05, 80, 3000);
    defer testing.allocator.free(edges);
    const direct = try testing.allocator.alloc(D, edges.len - 1);
    defer testing.allocator.free(direct);
    const grid = try testing.allocator.alloc(D, edges.len - 1);
    defer testing.allocator.free(grid);
    const spec_direct = try Spectrum(D).init(testing.allocator, p, .{ .image = test_image, .energy_grid = false });
    defer spec_direct.deinit();
    try spec_direct.binned(edges, direct, 4);
    const spec_grid = try Spectrum(D).init(testing.allocator, p, .{ .image = test_image });
    defer spec_grid.deinit();
    try spec_grid.binned(edges, grid, 4);
    var peak: f64 = 0;
    for (direct) |d| peak = @max(peak, d.x);
    for (direct, grid) |d, g| {
        if (d.x < 1e-8 * peak) continue;
        try testing.expectApproxEqRel(d.x, g.x, 1e-7);
        inline for (0..2) |j| try testing.expectApproxEqAbs(d.dx[j], g.dx[j], 1e-6 * @abs(d.dx[j]) + 1e-9 * d.x);
    }
}

test "image samples reproduce the spectrum and carry image-plane coordinates" {
    inline for (.{ false, true }) |rflag| {
        var p = defaultParams(D0);
        p.eta = .promote(0.5);
        p.limb_darkening = true;
        p.returning_radiation = rflag;
        const opts: Options = .{
            .image = test_image,
            .returning = .{ .n_radii = 16, .n_psi = 16, .n_chi = 8 },
        };
        const samples = try imageSamples(testing.allocator, p, opts);
        defer testing.allocator.free(samples);
        try testing.expectEqual(image.sampleCount(test_image), samples.len);

        const spec = try Spectrum(D0).init(testing.allocator, p, opts);
        defer spec.deinit();
        for ([_]f64{ 0.1, 1.0, 3.0, 8.0 }) |E| {
            var sum: f64 = 0;
            for (samples) |s| {
                if (s.weight == 0) continue;
                sum += s.weight * E * E / std.math.expm1(s.x0 * E);
            }
            try testing.expectApproxEqRel(spec.density(E).x, sum, 1e-12);
        }

        // Weak-field samples: alpha = r cos phi, beta = r sin phi cos i.
        const k0 = test_image.n_theta * test_image.n_rho;
        const cos_i = @cos(p.incl.x);
        for (samples[k0..]) |s| {
            const r_proj = @sqrt(s.alpha * s.alpha + (s.beta / cos_i) * (s.beta / cos_i));
            try testing.expectApproxEqRel(s.r, r_proj, 1e-12);
        }
        // Strong-field samples lie inside the r_break image.
        for (samples[0..k0]) |s| {
            try testing.expect(@sqrt(s.alpha * s.alpha + s.beta * s.beta) < 1.01 * test_image.r_break);
        }
    }
}

fn plungingParams(comptime T: type) Params(T) {
    var p = defaultParams(T);
    p.a = .promote(0.3);
    p.plunging = .{
        .delta_j = .promote(0.05),
        .fcol_isco = .promote(2.0),
        .xi = .promote(0.5),
    };
    return p;
}

test "plunging with zero stress reproduces kerrbb with eta = 0" {
    const edges = [_]f64{ 0.05, 0.3, 1.0, 3.0, 8.0, 20.0 };
    var ref: [edges.len - 1]D0 = undefined;
    var out: [edges.len - 1]D0 = undefined;
    var p = plungingParams(D0);
    p.plunging.?.delta_j = .zero;
    try photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image });
    p.plunging = null;
    try photonFlux(D0, testing.allocator, p, &edges, &ref, .{ .image = test_image });
    for (ref, out) |r, o| try testing.expectApproxEqRel(r.x, o.x, 1e-13);
}

test "outside the ISCO, plunging mode is kerrbb with eta(delta_J) and Mdot_eff" {
    const p = plungingParams(D0);
    const r_isco = disc.iscoRadius(D0, p.a);
    var opts: Options = .{ .image = test_image };
    opts.image.plunging = true;
    const all = try image.traceImage(D0, testing.allocator, p.a, p.incl, r_isco, opts.image);
    defer testing.allocator.free(all);
    var outside: std.ArrayList(image.Sample(D0)) = .empty;
    defer outside.deinit(testing.allocator);
    for (all) |s| if (s.r.x >= r_isco.x) try outside.append(testing.allocator, s);
    try testing.expect(outside.items.len < all.len);

    const eta = disc.etaFromDeltaJ(D0, p.a, p.plunging.?.delta_j);
    var kbb = p;
    kbb.plunging = null;
    kbb.eta = eta;
    kbb.mdot = .promote((1 + eta.x) * p.mdot.x);

    const s_pl = try Spectrum(D0).fromSamples(D0, testing.allocator, p, opts, outside.items, r_isco, null);
    defer s_pl.deinit();
    const s_kbb = try Spectrum(D0).fromSamples(D0, testing.allocator, kbb, opts, outside.items, r_isco, null);
    defer s_kbb.deinit();
    const s_all = try Spectrum(D0).fromSamples(D0, testing.allocator, p, opts, all, r_isco, null);
    defer s_all.deinit();
    for ([_]f64{ 0.1, 1.0, 3.0, 10.0 }) |E| {
        try testing.expectApproxEqRel(s_kbb.density(E).x, s_pl.density(E).x, 1e-12);
        // The plunging region adds flux, most of it at high energy.
        try testing.expect(s_all.density(E).x > s_pl.density(E).x);
    }
    const gain_lo = s_all.density(0.1).x / s_pl.density(0.1).x - 1;
    const gain_hi = s_all.density(10.0).x / s_pl.density(10.0).x - 1;
    try testing.expect(gain_hi > 10 * gain_lo);
}

test "plunging spectrum derivatives match finite differences for every parameter" {
    const N = 10;
    const D = kerrz.DualNumber(f64, N);
    const edges = [_]f64{ 0.1, 0.5, 2.0, 6.0, 15.0 };
    const n_bins = edges.len - 1;
    const base = plungingParams(D0);
    const pp = base.plunging.?;
    const values = [N]f64{
        base.a.x,         base.incl.x, base.mass.x, base.mdot.x, base.distance.x, base.fcol.x, 1.3,
        pp.delta_j.x,     pp.fcol_isco.x, pp.xi.x,
    };
    const steps = [N]f64{ 3e-4, 3e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4 };

    const Build = struct {
        fn params(comptime T: type, v: [N]f64, seed: bool) Params(T) {
            var s: [N]T = undefined;
            inline for (0..N) |j| {
                s[j] = .promote(v[j]);
                if (T.N > 0 and seed) s[j].dx[j % @max(T.N, 1)] = 1;
            }
            return .{
                .eta = .zero, .a = s[0], .incl = s[1], .mass = s[2], .mdot = s[3],
                .distance = s[4], .fcol = s[5], .norm = s[6], .limb_darkening = true,
                .plunging = .{ .delta_j = s[7], .fcol_isco = s[8], .xi = s[9] },
            };
        }
    };

    var dual_out: [n_bins]D = undefined;
    try photonFlux(D, testing.allocator, Build.params(D, values, true), &edges, &dual_out, .{ .image = test_image });

    for (0..N) |j| {
        var vp = values;
        var vm = values;
        vp[j] += steps[j] * @max(1.0, @abs(values[j]));
        vm[j] -= steps[j] * @max(1.0, @abs(values[j]));
        var op: [n_bins]D0 = undefined;
        var om: [n_bins]D0 = undefined;
        try photonFlux(D0, testing.allocator, Build.params(D0, vp, false), &edges, &op, .{ .image = test_image });
        try photonFlux(D0, testing.allocator, Build.params(D0, vm, false), &edges, &om, .{ .image = test_image });
        for (0..n_bins) |b| {
            const fd = (op[b].x - om[b].x) / (vp[j] - vm[j]);
            const scale = @max(@abs(fd), 1e-6 * dual_out[b].x);
            testing.expectApproxEqAbs(fd, dual_out[b].dx[j], 1e-5 * scale + 1e-12) catch |e| {
                std.debug.print("parameter {d}, bin {d}: fd {e} dual {e}\n", .{ j, b, fd, dual_out[b].dx[j] });
                return e;
            };
        }
    }
}

test "invalid plunging combinations are rejected" {
    const edges = [_]f64{ 1.0, 2.0 };
    var out: [1]D0 = undefined;
    var p = plungingParams(D0);
    p.eta = .promote(0.1);
    try testing.expectError(Error.InvalidParameter, photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image }));
    p = plungingParams(D0);
    p.r_in = .promote(10.0);
    try testing.expectError(Error.InvalidParameter, photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image }));
    p = plungingParams(D0);
    p.returning_radiation = true;
    // The plunging region's kernel panel must end outside the intra-ISCO solution.
    try testing.expectError(Error.InvalidOptions, photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image, .returning = .{ .horizon_offset = 0.004 } }));
    p = plungingParams(D0);
    p.plunging.?.delta_j = .promote(-0.01);
    try testing.expectError(Error.InvalidParameter, photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image }));
    p = plungingParams(D0);
    try testing.expectError(Error.InvalidOptions, photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image, .plunge = .{ .end_offset = 0.05 } }));
}

test "plunging with zero stress and no irradiation of the plunging gas is kerrbb with rflag" {
    // delta_J = 0: no intrinsic emission inside the ISCO, eta = 0, Mdot_eff =
    // Mdot. Without irradiation of the plunging gas nothing comes from inside
    // the ISCO, so the spectrum is kerrbb's with returning radiation.
    const edges = [_]f64{ 0.1, 0.5, 2.0, 6.0, 15.0 };
    var p = plungingParams(D0);
    p.plunging.?.delta_j = .zero;
    p.returning_radiation = true;
    p.limb_darkening = true;
    const ret: returning.Options = .{ .n_radii = 16, .n_psi = 16, .n_chi = 8, .n_inner = 8, .n_psi_inner = 8, .irradiate_plunging = false };
    var out: [4]D0 = undefined;
    try photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image, .returning = ret });
    var q = p;
    q.plunging = null;
    var ref: [4]D0 = undefined;
    try photonFlux(D0, testing.allocator, q, &edges, &ref, .{ .image = test_image, .returning = ret });
    for (ref, out) |r, o| try testing.expectApproxEqRel(r.x, o.x, 1e-12);

    // With irradiation, the plunging gas re-emits returning radiation even at
    // delta_J = 0, so the spectrum rises.
    var with = ret;
    with.irradiate_plunging = true;
    try photonFlux(D0, testing.allocator, p, &edges, &out, .{ .image = test_image, .returning = with });
    for (ref, out) |r, o| try testing.expect(o.x > r.x);
}
