//! Fourier-ring line kernels: exact energy binning of a line on rings of
//! constant disc radius, in compiled code (validation/fourier_rings.py is the
//! numpy reference for the same mathematics).
//!
//! A ring is sampled at M equispaced values of its periodic coordinate. The
//! samples of the redshift g and the weight W (emissivity x g^3 x |Jacobian|)
//! define trigonometric interpolants
//!
//!     f(phi) = sum_m a_m cos(m phi) + b_m sin(m phi),   m = 0 .. M/2,
//!
//! and G(r; l) = int W H(l - g) dphi is the sum over the monotone arcs of g
//! between its extrema of differences of the termwise antiderivative of W at
//! the crossings g = l.
//!
//! `ChebRings` holds rings traced at Chebyshev points in log r. Because the
//! Fourier coefficients are linear in the ring samples, a ring at any radius
//! is the barycentric combination of the per-node coefficients, with no
//! transform. When every node ring has two extrema, so do the others, found
//! by Newton's method from their interpolated positions; otherwise (or if
//! that fails) by scanning g', whose samples interpolate the same way. The
//! extremal curves g_min(r) and g_max(r) are interpolated too, which locates
//! the radii where G(r; l) has square-root kinks without a scan of rings.
//!
//! `kernelPanels` integrates G(r; l) over radius for each level l on panels
//! split at those kinks, with the map log r = log a + (log b - log a)(1 - cos
//! pi t)/2 on each panel, which makes a square-root kink at either end smooth.
//! `kernelRings` sums G over rings at given radii with given weights (rings
//! at Gauss-Legendre radii).
//!
//! Threads: a `ChebRings` is read-only once built, and every function taking
//! `*const ChebRings` may run on it concurrently; a `Ring` is scratch for one
//! thread. The kernels run on a `Pool` of threads kept alive between calls,
//! split their work over workers that each own a `Ring` and a buffer
//! allocated before the workers start, so no worker allocates;
//! threads take levels or rings one at a time from a shared counter, and
//! each writes only the entries of the result for the items it took. Every level (panels)
//! or ring (rings at given radii) is computed from the same state whichever
//! thread takes it, and sums run in a fixed order, so the kernels are
//! bitwise independent of the number of threads.

const std = @import("std");
const quadrature = @import("quadrature.zig");
const parallel = @import("parallel.zig");

const two_pi = 2.0 * std.math.pi;

/// Samples of g' per ring sample when scanning a ring for its extrema.
pub const scan_factor = 2;

/// Errors from building interpolated rings.
pub const Error = error{
    /// The radii are not Chebyshev points (second kind) in log r.
    BadNodes,
    /// Fewer than two radii or four samples per ring, or mismatched lengths.
    TooFewSamples,
    OutOfMemory,
};

// ---------------------------------------------------------------------------
// Trigonometric series

/// Value and first two derivatives of sum_m a_m cos(m phi) + b_m sin(m phi).
fn evalSeries(a: []const f64, b: []const f64, phi: f64) [3]f64 {
    const c1 = @cos(phi);
    const s1 = @sin(phi);
    var c: f64 = 1;
    var s: f64 = 0;
    var f = a[0];
    var d1: f64 = 0;
    var d2: f64 = 0;
    for (1..a.len) |m| {
        const cn = c * c1 - s * s1;
        s = s * c1 + c * s1;
        c = cn;
        const mf: f64 = @floatFromInt(m);
        const t = a[m] * c + b[m] * s;
        f += t;
        d1 += mf * (b[m] * c - a[m] * s);
        d2 -= mf * mf * t;
    }
    return .{ f, d1, d2 };
}

/// The antiderivative from 0 of the series, valid on the whole real line:
/// a_0 phi + sum_m (a_m sin(m phi) + b_m (1 - cos(m phi))) / m.
fn antiderivative(a: []const f64, b: []const f64, phi: f64) f64 {
    const c1 = @cos(phi);
    const s1 = @sin(phi);
    var c: f64 = 1;
    var s: f64 = 0;
    var acc = a[0] * phi;
    for (1..a.len) |m| {
        const cn = c * c1 - s * s1;
        s = s * c1 + c * s1;
        c = cn;
        const mf: f64 = @floatFromInt(m);
        acc += (a[m] * s + b[m] * (1 - c)) / mf;
    }
    return acc;
}

/// The root in [lo, hi] of the series' value (order 0) or derivative
/// (order 1) minus `target`, given its values f_lo and f_hi of opposite sign
/// at the ends: Newton's method from `guess` (or the secant through the
/// ends), bisecting whenever a step leaves the bracket or fails to halve the
/// step before last.
fn solve(comptime order: u1, a: []const f64, b: []const f64, target: f64, lo0: f64, hi0: f64, f_lo: f64, f_hi: f64, guess: ?f64) f64 {
    if (f_lo == 0) return lo0;
    if (f_hi == 0) return hi0;
    const rising = f_lo < 0;
    var lo = lo0;
    var hi = hi0;
    var x = guess orelse lo - f_lo * (hi - lo) / (f_hi - f_lo);
    if (!(x > lo and x < hi)) x = 0.5 * (lo + hi);
    var step_old = hi - lo;
    var step = step_old;
    for (0..100) |_| {
        const e = evalSeries(a, b, x);
        const f = e[order] - target;
        if (f == 0) return x;
        if ((f < 0) == rising) lo = x else hi = x;
        const dx = f / e[@as(usize, order) + 1];
        const tol = 2 * std.math.floatEps(f64) * @max(1, @abs(x));
        if (newtonError(order, e, a.len, dx) <= tol) return x - dx;
        var xn = x - dx;
        if (!(xn > lo and xn < hi) or @abs(dx) > 0.5 * @abs(step_old)) xn = 0.5 * (lo + hi);
        step_old = step;
        step = xn - x;
        if (hi - lo <= tol) return xn;
        x = xn;
    }
    return x;
}

/// The error left after the Newton step dx, from its quadratic convergence:
/// |f'' / 2 f'| dx^2 (at least dx^2, as f'' can vanish at the current point
/// but not near a simple root), with f'' / f' estimated by the highest
/// frequency of the h-term series when it is not at hand (order 1). Only
/// small steps qualify, so that f'' is effectively taken at the root.
fn newtonError(comptime order: u1, e: [3]f64, h: usize, dx: f64) f64 {
    if (!(@abs(dx) <= 1e-6)) return std.math.inf(f64);
    const curvature = switch (order) {
        0 => @max(1, @abs(e[2] / (2 * e[1]))),
        1 => @as(f64, @floatFromInt(h)),
    };
    return curvature * dx * dx;
}

// ---------------------------------------------------------------------------
// One ring

/// One ring: Fourier coefficients of g and W, the extrema of g and the
/// antiderivative of W at them. Filled by `ChebRings.ring`.
pub const Ring = struct {
    g_cos: []f64,
    g_sin: []f64,
    w_cos: []f64,
    w_sin: []f64,
    /// Samples of g' on the scan grid.
    deriv: []f64,
    /// Barycentric weights of the Chebyshev nodes at this ring's radius.
    beta: []f64,
    /// Positions of the extrema of g in [0, 2 pi), ascending; the first
    /// `n_ext` entries are in use.
    ext: []f64,
    gext: []f64,
    cext: []f64,
    /// The crossing on each arc from the last call of `cumulative` (NaN on
    /// arcs without one), kept across rings to start the next call's Newton
    /// iterations; `n_cross` is the number of arcs then, 0 for none.
    cross: []f64,
    n_cross: usize = 0,
    n_ext: usize = 0,
    gmin: f64 = 0,
    gmax: f64 = 0,
    /// int W dphi over the ring.
    total: f64 = 0,

    /// Buffers for rings of `cr`.
    pub fn init(allocator: std.mem.Allocator, cr: *const ChebRings) Error!Ring {
        return initSized(allocator, cr.nf, cr.scan_len, cr.n);
    }

    /// Buffers for rings of h Fourier coefficients, a scan grid of l points
    /// and interpolation from n nodes.
    fn initSized(allocator: std.mem.Allocator, h: usize, l: usize, n: usize) Error!Ring {
        const buf = try allocator.alloc(f64, 4 * h + 5 * l + n);
        errdefer allocator.free(buf);
        @memset(buf, 0);
        return .{
            .g_cos = buf[0..h],
            .g_sin = buf[h .. 2 * h],
            .w_cos = buf[2 * h .. 3 * h],
            .w_sin = buf[3 * h .. 4 * h],
            .deriv = buf[4 * h .. 4 * h + l],
            .ext = buf[4 * h + l .. 4 * h + 2 * l],
            .gext = buf[4 * h + 2 * l .. 4 * h + 3 * l],
            .cext = buf[4 * h + 3 * l .. 4 * h + 4 * l],
            .cross = buf[4 * h + 4 * l .. 4 * h + 5 * l],
            .beta = buf[4 * h + 5 * l ..],
        };
    }

    pub fn deinit(self: *Ring, allocator: std.mem.Allocator) void {
        const start: [*]f64 = self.g_cos.ptr;
        const len = 4 * self.g_cos.len + 5 * self.deriv.len + self.beta.len;
        allocator.free(start[0..len]);
    }

    /// g at phi.
    pub fn g(self: *const Ring, phi: f64) f64 {
        return evalSeries(self.g_cos, self.g_sin, phi)[0];
    }

    /// Find the extrema of g from the sign changes of g' on the scan grid,
    /// each refined by safeguarded Newton.
    fn findExtrema(self: *Ring) void {
        const l = self.deriv.len;
        const dphi = two_pi / @as(f64, @floatFromInt(l));
        var n: usize = 0;
        for (0..l) |i| {
            const d0 = self.deriv[i];
            const d1 = self.deriv[(i + 1) % l];
            if ((d0 > 0) == (d1 > 0)) continue;
            const lo = dphi * @as(f64, @floatFromInt(i));
            var x = solve(1, self.g_cos, self.g_sin, 0, lo, lo + dphi, d0, d1, null);
            if (x >= two_pi) x -= two_pi;
            self.ext[n] = x;
            n += 1;
        }
        self.n_ext = n;
        std.mem.sort(f64, self.ext[0..n], {}, std.sort.asc(f64));
        if (n == 0) {
            self.gmin = self.g_cos[0];
            self.gmax = self.g_cos[0];
            return;
        }
        self.gmin = std.math.inf(f64);
        self.gmax = -std.math.inf(f64);
        for (self.ext[0..n], self.gext[0..n]) |x, *gx| {
            gx.* = self.g(x);
            self.gmin = @min(self.gmin, gx.*);
            self.gmax = @max(self.gmax, gx.*);
        }
    }

    /// The extremum of g of the given kind by Newton's method on g' from
    /// `x0`, or null if g'' has the wrong sign on the way, the iterations do
    /// not converge, or they wander from x0.
    fn newtonExtremum(self: *const Ring, x0: f64, is_min: bool) ?f64 {
        var x = x0;
        for (0..8) |_| {
            const e = evalSeries(self.g_cos, self.g_sin, x);
            if (!(if (is_min) e[2] > 0 else e[2] < 0)) return null;
            const dx = e[1] / e[2];
            x -= dx;
            if (@abs(x - x0) > 0.5) return null;
            if (newtonError(1, e, self.g_cos.len, dx) <= 2 * std.math.floatEps(f64) * @max(1, @abs(x))) {
                return x - two_pi * @floor(x / two_pi);
            }
        }
        return null;
    }

    /// The two extrema from guesses of their positions; false if Newton's
    /// method fails from either guess, so that the caller scans g' instead.
    fn extremaFrom(self: *Ring, guess_min: f64, guess_max: f64) bool {
        const x_min = self.newtonExtremum(guess_min, true) orelse return false;
        const x_max = self.newtonExtremum(guess_max, false) orelse return false;
        const g_min = self.g(x_min);
        const g_max = self.g(x_max);
        if (!(g_min < g_max)) return false;
        const min_first = x_min < x_max;
        self.ext[0] = if (min_first) x_min else x_max;
        self.ext[1] = if (min_first) x_max else x_min;
        self.gext[0] = if (min_first) g_min else g_max;
        self.gext[1] = if (min_first) g_max else g_min;
        self.gmin = g_min;
        self.gmax = g_max;
        self.n_ext = 2;
        return true;
    }

    /// The antiderivative of W at the extrema; needs the W coefficients.
    fn antiderivativeAtExtrema(self: *Ring) void {
        self.total = two_pi * self.w_cos[0];
        for (self.ext[0..self.n_ext], self.cext[0..self.n_ext]) |x, *cx| {
            cx.* = antiderivative(self.w_cos, self.w_sin, x);
        }
    }

    /// G = int W H(level - g) dphi. The ring must have been built with W.
    /// Each crossing starts from the crossing on the same arc of the ring
    /// last passed to this function, if that had as many arcs: pass rings in
    /// order of radius, and call `forgetCrossings` between unrelated rings.
    pub fn cumulative(self: *Ring, level: f64) f64 {
        const n = self.n_ext;
        if (n == 0) return if (level > self.g_cos[0]) self.total else 0;
        if (level <= self.gmin) return 0;
        if (level >= self.gmax) return self.total;
        var acc: f64 = 0;
        for (0..n) |k| {
            const k1 = (k + 1) % n;
            const wrap = k1 == 0;
            const a = self.ext[k];
            const b = if (wrap) self.ext[0] + two_pi else self.ext[k1];
            const ga = self.gext[k];
            const gb = self.gext[k1];
            const ca = self.cext[k];
            const cb = if (wrap) self.cext[0] + self.total else self.cext[k1];
            const guess: ?f64 = if (self.n_cross == n) self.cross[k] else null;
            self.cross[k] = std.math.nan(f64);
            if (level >= @max(ga, gb)) {
                acc += cb - ca;
            } else if (level > @min(ga, gb)) {
                const x = solve(0, self.g_cos, self.g_sin, level, a, b, ga - level, gb - level, guess);
                self.cross[k] = x;
                const cx = antiderivative(self.w_cos, self.w_sin, x);
                acc += if (gb > ga) cx - ca else cb - cx;
            }
        }
        self.n_cross = n;
        return acc;
    }

    /// Start the next call of `cumulative` without previous crossings.
    pub fn forgetCrossings(self: *Ring) void {
        self.n_cross = 0;
    }
};

// ---------------------------------------------------------------------------
// Transform of ring samples

/// Direct real DFT of M ring samples and samples of the derivative of the
/// series on the scan grid of scan_factor * M points, by tables of cos and
/// sin on the scan grid.
const Transform = struct {
    m: usize,
    /// cos then sin of 2 pi i / L, i < L.
    tab: []f64,

    fn init(allocator: std.mem.Allocator, m: usize) Error!Transform {
        const l = scan_factor * m;
        const tab = try allocator.alloc(f64, 2 * l);
        for (0..l) |i| {
            const phi = two_pi * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(l));
            tab[i] = @cos(phi);
            tab[l + i] = @sin(phi);
        }
        return .{ .m = m, .tab = tab };
    }

    fn deinit(self: *Transform, allocator: std.mem.Allocator) void {
        allocator.free(self.tab);
    }

    /// Folded real coefficients of the samples x: a_m = fac/M sum x_j
    /// cos(2 pi m j / M), b_m likewise with sin, fac = 1 at m = 0 and at the
    /// Nyquist frequency, else 2.
    fn coefficients(self: Transform, x: []const f64, a: []f64, b: []f64) void {
        const m = self.m;
        const l = self.tab.len / 2;
        const mf: f64 = @floatFromInt(m);
        for (a, b, 0..) |*ai, *bi, mm| {
            var sc: f64 = 0;
            var ss: f64 = 0;
            for (x, 0..) |xj, j| {
                const idx = (scan_factor * mm * j) % l;
                sc += xj * self.tab[idx];
                ss += xj * self.tab[l + idx];
            }
            const fac: f64 = if (mm == 0 or 2 * mm == m) 1 else 2;
            ai.* = fac * sc / mf;
            bi.* = fac * ss / mf;
        }
    }

    /// The derivative of the series (a, b) on the scan grid, into d.
    fn derivative(self: Transform, a: []const f64, b: []const f64, d: []f64) void {
        const l = self.tab.len / 2;
        for (d, 0..) |*di, i| {
            var acc: f64 = 0;
            for (1..a.len) |mm| {
                const j = (mm * i) % l;
                acc += @as(f64, @floatFromInt(mm)) * (b[mm] * self.tab[j] - a[mm] * self.tab[l + j]);
            }
            di.* = acc;
        }
    }
};

// ---------------------------------------------------------------------------
// Rings at Chebyshev radii

/// Rings traced at Chebyshev points (second kind) in log r, interpolated to
/// any radius with the barycentric formula applied to their Fourier
/// coefficients.
pub const ChebRings = struct {
    /// Number of radii.
    n: usize,
    /// Samples per ring.
    m: usize,
    /// Number of Fourier coefficients, m/2 + 1.
    h: usize,
    /// Number of Fourier coefficients kept: the trailing ones below 1e-15 of
    /// the largest of their series at every node are dropped.
    nf: usize,
    /// Length of the g' scan grid, scan_factor * m.
    scan_len: usize,
    r_in: f64,
    r_out: f64,
    log_r_in: f64,
    log_span: f64,
    /// Node positions t in [-1, 1] and barycentric weights.
    t: []f64,
    lam: []f64,
    /// Per node: the cos and sin coefficients of g, then of W.
    coef: []f64,
    /// Per node: g' on the scan grid.
    deriv: []f64,
    /// Per node: extremal values of g, and, when every node ring has two
    /// extrema, their positions unwrapped along the nodes.
    gmin: []f64,
    gmax: []f64,
    phi_min: []f64,
    phi_max: []f64,
    /// Every node ring has exactly two extrema: other rings start Newton's
    /// method for their extrema from the interpolated positions instead of
    /// scanning g'.
    two_extrema: bool = false,
    /// The extremal curves on a uniform scan in t, for locating kinks.
    scan_t: []f64,
    scan_min: []f64,
    scan_max: []f64,

    /// Rings from `g` and `w` (row-major, radii.len rows of m samples at
    /// phi_j = 2 pi j / m) at `radii`, which must be Chebyshev points in
    /// log r in either order.
    pub fn init(allocator: std.mem.Allocator, radii: []const f64, g: []const f64, w: []const f64) Error!ChebRings {
        const n = radii.len;
        if (n < 2 or g.len != w.len or g.len % n != 0 or g.len / n < 4) return error.TooFewSamples;
        const m = g.len / n;
        var self = try alloc(allocator, n, m);
        errdefer self.deinit(allocator);
        try self.setNodes(radii);
        try self.setCoefficients(allocator, g, w);
        self.dropNegligibleCoefficients();
        try self.setExtremalCurves(allocator);
        return self;
    }

    fn alloc(allocator: std.mem.Allocator, n: usize, m: usize) Error!ChebRings {
        const h = m / 2 + 1;
        const l = scan_factor * m;
        const s = @max(256, 16 * n);
        const buf = try allocator.alloc(f64, 6 * n + 4 * h * n + l * n + 3 * s);
        @memset(buf, 0);
        var off: usize = 0;
        const take = struct {
            fn f(b: []f64, o: *usize, len: usize) []f64 {
                defer o.* += len;
                return b[o.*..][0..len];
            }
        }.f;
        return .{
            .n = n,
            .m = m,
            .h = h,
            .nf = h,
            .scan_len = l,
            .r_in = 0,
            .r_out = 0,
            .log_r_in = 0,
            .log_span = 0,
            .t = take(buf, &off, n),
            .lam = take(buf, &off, n),
            .gmin = take(buf, &off, n),
            .gmax = take(buf, &off, n),
            .phi_min = take(buf, &off, n),
            .phi_max = take(buf, &off, n),
            .coef = take(buf, &off, 4 * h * n),
            .deriv = take(buf, &off, l * n),
            .scan_t = take(buf, &off, s),
            .scan_min = take(buf, &off, s),
            .scan_max = take(buf, &off, s),
        };
    }

    pub fn deinit(self: *ChebRings, allocator: std.mem.Allocator) void {
        const start: [*]f64 = self.t.ptr;
        const len = 6 * self.n + 4 * self.h * self.n + self.scan_len * self.n + 3 * self.scan_t.len;
        allocator.free(start[0..len]);
    }

    /// The coordinate t in [-1, 1] of radius r.
    pub fn coordinate(self: *const ChebRings, r: f64) f64 {
        return 2 * (@log(r) - self.log_r_in) / self.log_span - 1;
    }

    /// The radius at coordinate t.
    pub fn radius(self: *const ChebRings, t: f64) f64 {
        return @exp(self.log_r_in + 0.5 * (t + 1) * self.log_span);
    }

    fn setNodes(self: *ChebRings, radii: []const f64) Error!void {
        self.r_in = std.mem.min(f64, radii);
        self.r_out = std.mem.max(f64, radii);
        if (!(self.r_in > 0) or !(self.r_out > self.r_in)) return error.BadNodes;
        self.log_r_in = @log(self.r_in);
        self.log_span = @log(self.r_out / self.r_in);
        const last: f64 = @floatFromInt(self.n - 1);
        const sign: f64 = if (radii[0] > radii[self.n - 1]) 1 else -1;
        for (radii, self.t, self.lam, 0..) |r, *t, *lam, k| {
            const kf: f64 = @floatFromInt(k);
            t.* = self.coordinate(r);
            if (@abs(t.* - sign * @cos(std.math.pi * kf / last)) > 1e-9) return error.BadNodes;
            lam.* = if (k % 2 == 0) 1 else -1;
            if (k == 0 or k == self.n - 1) lam.* *= 0.5;
        }
    }

    /// Fourier coefficients of every node by direct DFT, and g' on the scan
    /// grid from them.
    fn setCoefficients(self: *ChebRings, allocator: std.mem.Allocator, g: []const f64, w: []const f64) Error!void {
        const m = self.m;
        const h = self.h;
        const l = self.scan_len;
        var tr = try Transform.init(allocator, m);
        defer tr.deinit(allocator);
        for (0..self.n) |k| {
            const c = self.coef[4 * h * k ..][0 .. 4 * h];
            tr.coefficients(g[m * k ..][0..m], c[0..h], c[h .. 2 * h]);
            tr.coefficients(w[m * k ..][0..m], c[2 * h .. 3 * h], c[3 * h .. 4 * h]);
            tr.derivative(c[0..h], c[h .. 2 * h], self.deriv[l * k ..][0..l]);
        }
    }

    /// Set `nf` and repack the coefficients of every node with that stride.
    fn dropNegligibleCoefficients(self: *ChebRings) void {
        const h = self.h;
        var nf: usize = 1;
        for (0..4) |part| {
            var big: f64 = 0;
            for (0..self.n) |k| {
                for (self.coef[4 * h * k + h * part ..][0..h]) |c| big = @max(big, @abs(c));
            }
            for (0..self.n) |k| {
                const c = self.coef[4 * h * k + h * part ..][0..h];
                for (1..h) |mm| {
                    if (@abs(c[mm]) > 1e-15 * big) nf = @max(nf, mm + 1);
                }
            }
        }
        for (0..self.n) |k| {
            for (0..4) |part| {
                const src = self.coef[4 * h * k + h * part ..][0..nf];
                const dst = self.coef[4 * nf * k + nf * part ..][0..nf];
                std.mem.copyForwards(f64, dst, src);
            }
        }
        self.nf = nf;
    }

    fn setExtremalCurves(self: *ChebRings, allocator: std.mem.Allocator) Error!void {
        var node = try Ring.init(allocator, self);
        defer node.deinit(allocator);
        var two = true;
        for (self.t, self.gmin, self.gmax, 0..) |t, *lo, *hi, k| {
            self.ringAt(t, &node, false);
            lo.* = node.gmin;
            hi.* = node.gmax;
            two = two and node.n_ext == 2;
            if (node.n_ext != 2) continue;
            const i_min: usize = if (node.gext[0] < node.gext[1]) 0 else 1;
            self.phi_min[k] = unwrap(node.ext[i_min], if (k > 0) self.phi_min[k - 1] else null);
            self.phi_max[k] = unwrap(node.ext[1 - i_min], if (k > 0) self.phi_max[k - 1] else null);
        }
        self.two_extrema = two;
        const s: f64 = @floatFromInt(self.scan_t.len - 1);
        for (self.scan_t, self.scan_min, self.scan_max, 0..) |*t, *lo, *hi, i| {
            t.* = -1 + 2 * @as(f64, @floatFromInt(i)) / s;
            lo.* = self.interpolate(t.*, self.gmin);
            hi.* = self.interpolate(t.*, self.gmax);
        }
    }

    /// Barycentric weights at t into `beta`, normalised to sum to one.
    fn weights(self: *const ChebRings, t: f64, beta: []f64) void {
        for (self.t, 0..) |tk, k| {
            if (@abs(t - tk) < 1e-14) {
                @memset(beta, 0);
                beta[k] = 1;
                return;
            }
        }
        var sum: f64 = 0;
        for (self.t, self.lam, beta) |tk, lam, *bk| {
            bk.* = lam / (t - tk);
            sum += bk.*;
        }
        for (beta) |*bk| bk.* /= sum;
    }

    /// The polynomial interpolant through `values` at the nodes, at t.
    pub fn interpolate(self: *const ChebRings, t: f64, values: []const f64) f64 {
        var num: f64 = 0;
        var den: f64 = 0;
        for (self.t, self.lam, values) |tk, lam, v| {
            if (@abs(t - tk) < 1e-14) return v;
            const q = lam / (t - tk);
            num += q * v;
            den += q;
        }
        return num / den;
    }

    /// The ring at radius r into `out`, with the coefficients of W if
    /// `with_w` (needed by `Ring.cumulative`).
    pub fn ring(self: *const ChebRings, r: f64, out: *Ring, with_w: bool) void {
        self.ringAt(self.coordinate(r), out, with_w);
    }

    fn ringAt(self: *const ChebRings, t: f64, out: *Ring, with_w: bool) void {
        const h = self.nf;
        const l = self.scan_len;
        self.weights(t, out.beta);
        const width: usize = if (with_w) 4 * h else 2 * h;
        const dst = out.g_cos.ptr[0..width];
        @memset(dst, 0);
        for (out.beta, 0..) |bk, k| {
            if (bk != 0) axpy(dst, bk, self.coef[4 * h * k ..][0..width]);
        }
        const found = self.two_extrema and
            out.extremaFrom(dot(out.beta, self.phi_min), dot(out.beta, self.phi_max));
        if (!found) {
            @memset(out.deriv, 0);
            for (out.beta, 0..) |bk, k| {
                if (bk != 0) axpy(out.deriv, bk, self.deriv[l * k ..][0..l]);
            }
            out.findExtrema();
        }
        if (with_w) out.antiderivativeAtExtrema();
    }

    /// int W dphi at radius r, interpolated directly.
    pub fn total(self: *const ChebRings, r: f64) f64 {
        const t = self.coordinate(r);
        var num: f64 = 0;
        var den: f64 = 0;
        for (self.t, self.lam, 0..) |tk, lam, k| {
            const w0 = self.coef[4 * self.nf * k + 2 * self.nf];
            if (@abs(t - tk) < 1e-14) return two_pi * w0;
            const q = lam / (t - tk);
            num += q * w0;
            den += q;
        }
        return two_pi * num / den;
    }
};

fn axpy(y: []f64, a: f64, x: []const f64) void {
    for (y, x) |*yi, xi| yi.* += a * xi;
}

fn dot(x: []const f64, y: []const f64) f64 {
    var acc: f64 = 0;
    for (x, y) |xi, yi| acc += xi * yi;
    return acc;
}

/// The angle congruent to phi (mod 2 pi) nearest to `prev`.
fn unwrap(phi: f64, prev: ?f64) f64 {
    const p = prev orelse return phi;
    return phi - two_pi * @round((phi - p) / two_pi);
}

// ---------------------------------------------------------------------------
// Kink radii and the radial integral

/// The most kink radii `kinkRadii` can return for one level.
pub fn maxKinks(cr: *const ChebRings) usize {
    return 2 * (cr.scan_t.len - 1);
}

/// The radii in (r_in, r_out), ascending, where `level` equals g_min or
/// g_max of the interpolated ring, written to the start of `out` (at least
/// `maxKinks(cr)` long): sign changes of the interpolated extremal curves on
/// their scan, a root of the interpolant by regula falsi, then Newton steps
/// on the extremal value of the ring itself with the interpolant's slope.
pub fn kinkRadii(cr: *const ChebRings, ring: *Ring, level: f64, out: []f64) []f64 {
    std.debug.assert(out.len >= maxKinks(cr));
    var n: usize = 0;
    for ([_][]const f64{ cr.scan_min, cr.scan_max }, [_][]const f64{ cr.gmin, cr.gmax }, 0..) |scan, nodes, which| {
        for (0..scan.len - 1) |i| {
            const f0 = scan[i] - level;
            const f1 = scan[i + 1] - level;
            if ((f0 > 0) == (f1 > 0)) continue;
            const t = refineKink(cr, ring, nodes, which == 1, level, cr.scan_t[i], cr.scan_t[i + 1], f0);
            const r = cr.radius(t);
            if (!(r > cr.r_in * (1 + 1e-12) and r < cr.r_out * (1 - 1e-12))) continue;
            out[n] = r;
            n += 1;
        }
    }
    std.mem.sort(f64, out[0..n], {}, std.sort.asc(f64));
    return out[0..n];
}

fn refineKink(cr: *const ChebRings, ring: *Ring, nodes: []const f64, is_max: bool, level: f64, lo0: f64, hi0: f64, f_lo: f64) f64 {
    var t = interpolantRoot(cr, nodes, level, lo0, hi0, f_lo);
    const dt = 1e-6;
    for (0..6) |_| {
        cr.ringAt(t, ring, false);
        const f = (if (is_max) ring.gmax else ring.gmin) - level;
        const slope = (cr.interpolate(t + dt, nodes) - cr.interpolate(t - dt, nodes)) / (2 * dt);
        const tn = t - f / slope;
        if (!(tn >= lo0 and tn <= hi0)) break;
        // The interpolant's slope is within the interpolation error of the
        // true slope, so the step after this one would be ~1e-6 of it.
        const done = @abs(tn - t) < 1e-10;
        t = tn;
        if (done) break;
    }
    return t;
}

/// The root in [a, b] of the interpolant through `nodes` minus `level`, by
/// the Illinois variant of regula falsi.
fn interpolantRoot(cr: *const ChebRings, nodes: []const f64, level: f64, a0: f64, b0: f64, fa0: f64) f64 {
    var a = a0;
    var b = b0;
    var fa = fa0;
    var fb = cr.interpolate(b, nodes) - level;
    var side: i2 = 0;
    var c = a;
    for (0..60) |_| {
        const cn = (a * fb - b * fa) / (fb - fa);
        if (@abs(cn - c) <= 1e-15 or !(fb != fa)) return cn;
        c = cn;
        const fc = cr.interpolate(c, nodes) - level;
        if ((fc > 0) == (fb > 0)) {
            b = c;
            fb = fc;
            if (side == -1) fa *= 0.5;
            side = -1;
        } else {
            a = c;
            fa = fc;
            if (side == 1) fb *= 0.5;
            side = 1;
        }
    }
    return c;
}

/// The radial Gauss-Legendre rule on a panel in the cosine map: nodes u in
/// [0, 1] of log r between the panel ends and weights for dr / (r d log r).
const PanelRule = struct {
    u: []f64,
    wt: []f64,

    fn init(allocator: std.mem.Allocator, n: usize) Error!PanelRule {
        const buf = try allocator.alloc(f64, 2 * n);
        const x = buf[0..n];
        const w = buf[n..];
        quadrature.gaussLegendre(x, w);
        for (x, w) |*xi, *wi| {
            const s = 0.5 * (xi.* + 1);
            xi.* = 0.5 * (1 - @cos(std.math.pi * s));
            wi.* *= 0.25 * std.math.pi * @sin(std.math.pi * s);
        }
        return .{ .u = x, .wt = w };
    }

    fn deinit(self: *PanelRule, allocator: std.mem.Allocator) void {
        allocator.free(self.u.ptr[0 .. 2 * self.u.len]);
    }
};

/// A `Ring` alone on its cache lines, so that threads updating their own
/// rings do not contend for the same line.
const Slot = struct {
    ring: Ring align(std.atomic.cache_line),
};

/// One `Ring` per worker, allocated on the calling thread.
const Slots = struct {
    slots: []Slot,

    fn init(allocator: std.mem.Allocator, count: usize, h: usize, l: usize, n: usize) Error!Slots {
        const slots = try allocator.alloc(Slot, count);
        errdefer allocator.free(slots);
        var made: usize = 0;
        errdefer for (slots[0..made]) |*s| s.ring.deinit(allocator);
        for (slots) |*s| {
            s.* = .{ .ring = try Ring.initSized(allocator, h, l, n) };
            made += 1;
        }
        return .{ .slots = slots };
    }

    fn deinit(self: *Slots, allocator: std.mem.Allocator) void {
        for (self.slots) |*s| s.ring.deinit(allocator);
        allocator.free(self.slots);
    }
};

/// The thread pool the kernels run on (see `parallel.Pool`): create one
/// with `Pool.create` and reuse it across calls; a pool of one thread runs
/// the kernels on the caller.
pub const Pool = parallel.Pool;

/// Workers that get scratch for `count` items on `pool`: no more than there
/// are items.
fn workerCount(pool: *const Pool, count: usize) usize {
    return @max(1, @min(pool.size(), count));
}

/// Run `ctx.item(k, j)` for every item j < count on the pool's workers k <
/// n_workers (the others have no scratch and take nothing). Items are handed
/// out one at a time from a shared counter, so a thread on a slower core, or
/// one that woke late, takes fewer items. The counter only picks which
/// worker does an item; `Pool.run` makes every item's writes visible to the
/// caller.
fn runWorkers(pool: *Pool, n_workers: usize, count: usize, ctx: anytype) void {
    var next = std.atomic.Value(usize).init(0);
    const Shared = struct {
        ctx: @TypeOf(ctx),
        next: *std.atomic.Value(usize),
        count: usize,
        n_workers: usize,

        fn work(c: @This(), k: usize) void {
            if (k >= c.n_workers) return;
            while (true) {
                const j = c.next.fetchAdd(1, .monotonic);
                if (j >= c.count) break;
                c.ctx.item(k, j);
            }
        }
    };
    pool.run(Shared{ .ctx = ctx, .next = &next, .count = count, .n_workers = n_workers }, Shared.work);
}

/// int G_l(r) dr from r_in to r_out for each level l into `out`, on panels
/// split at the level's kink radii with n Gauss nodes per panel, on the
/// threads of `pool`. On a panel where the level is below
/// g_min or above g_max (checked at its middle), G is 0 or int W dphi, which
/// needs no ring.
pub fn kernelPanels(allocator: std.mem.Allocator, cr: *const ChebRings, levels: []const f64, n: usize, pool: *Pool, out: []f64) Error!void {
    std.debug.assert(levels.len == out.len);
    if (levels.len == 0) return;
    var rule = try PanelRule.init(allocator, n);
    defer rule.deinit(allocator);
    const n_workers = workerCount(pool, levels.len);
    var slots = try Slots.init(allocator, n_workers, cr.nf, cr.scan_len, cr.n);
    defer slots.deinit(allocator);
    const stride = maxKinks(cr) + 2;
    const breaks = try allocator.alloc(f64, n_workers * stride);
    defer allocator.free(breaks);
    runWorkers(pool, n_workers, levels.len, PanelWork{ .cr = cr, .rule = rule, .levels = levels, .out = out, .slots = slots.slots, .breaks = breaks, .stride = stride });
}

const PanelWork = struct {
    cr: *const ChebRings,
    rule: PanelRule,
    levels: []const f64,
    out: []f64,
    slots: []Slot,
    breaks: []f64,
    stride: usize,

    /// Level j on worker k's ring and buffer.
    fn item(self: PanelWork, k: usize, j: usize) void {
        const brk = self.breaks[k * self.stride ..][0..self.stride];
        self.out[j] = levelKernel(self.cr, &self.slots[k].ring, self.rule, self.levels[j], brk);
    }
};

/// int G_l(r) dr for one level, with `brk` as room for the panel ends.
fn levelKernel(cr: *const ChebRings, ring: *Ring, rule: PanelRule, level: f64, brk: []f64) f64 {
    brk[0] = cr.r_in;
    const kinks = kinkRadii(cr, ring, level, brk[1 .. brk.len - 1]);
    brk[kinks.len + 1] = cr.r_out;
    const ends = brk[0 .. kinks.len + 2];
    var acc: f64 = 0;
    for (ends[0 .. ends.len - 1], ends[1..]) |a, b| acc += panel(cr, ring, rule, level, a, b);
    return acc;
}

fn panel(cr: *const ChebRings, ring: *Ring, rule: PanelRule, level: f64, a: f64, b: f64) f64 {
    const la = @log(a);
    const span = @log(b) - la;
    cr.ring(@exp(la + 0.5 * span), ring, false);
    if (level <= ring.gmin) return 0;
    const full = level >= ring.gmax;
    ring.forgetCrossings();
    var acc: f64 = 0;
    for (rule.u, rule.wt) |u, wt| {
        const r = @exp(la + span * u);
        const value = if (full) cr.total(r) else blk: {
            cr.ring(r, ring, true);
            break :blk ring.cumulative(level);
        };
        acc += wt * span * r * value;
    }
    return acc;
}

/// sum_k weights_k G(radius_k; l) for each level l into `out`, for rings
/// given directly by their samples (row-major, weights.len rows of M samples
/// of g and of W), such as rings at Gauss-Legendre radii with weights dr, on
/// the threads of `pool`. The threads fill G per ring and level; the sums
/// over rings then run in ring order.
pub fn kernelRings(allocator: std.mem.Allocator, g: []const f64, w: []const f64, weights: []const f64, levels: []const f64, pool: *Pool, out: []f64) Error!void {
    std.debug.assert(levels.len == out.len);
    const n = weights.len;
    if (n == 0 or g.len != w.len or g.len % n != 0 or g.len / n < 4) return error.TooFewSamples;
    const m = g.len / n;
    var tr = try Transform.init(allocator, m);
    defer tr.deinit(allocator);
    const n_workers = workerCount(pool, n);
    var slots = try Slots.init(allocator, n_workers, m / 2 + 1, scan_factor * m, 1);
    defer slots.deinit(allocator);
    const rows = try allocator.alloc(f64, n * levels.len);
    defer allocator.free(rows);
    runWorkers(pool, n_workers, n, RingWork{ .tr = &tr, .g = g, .w = w, .m = m, .levels = levels, .rows = rows, .slots = slots.slots });
    @memset(out, 0);
    for (weights, 0..) |wt, k| {
        for (out, rows[k * levels.len ..][0..levels.len]) |*o, value| o.* += wt * value;
    }
}

const RingWork = struct {
    tr: *const Transform,
    g: []const f64,
    w: []const f64,
    m: usize,
    levels: []const f64,
    rows: []f64,
    slots: []Slot,

    /// G of ring i at every level, on worker k's ring.
    fn item(self: RingWork, k: usize, i: usize) void {
        const ring = &self.slots[k].ring;
        const m = self.m;
        self.tr.coefficients(self.g[m * i ..][0..m], ring.g_cos, ring.g_sin);
        self.tr.coefficients(self.w[m * i ..][0..m], ring.w_cos, ring.w_sin);
        self.tr.derivative(ring.g_cos, ring.g_sin, ring.deriv);
        ring.findExtrema();
        ring.antiderivativeAtExtrema();
        ring.forgetCrossings();
        const row = self.rows[i * self.levels.len ..][0..self.levels.len];
        for (self.levels, row) |level, *v| v.* = ring.cumulative(level);
    }
};

// ---------------------------------------------------------------------------
// Tests

const testing = std.testing;

fn testSamples(allocator: std.mem.Allocator, m: usize, comptime f: fn (f64) f64) ![]f64 {
    const x = try allocator.alloc(f64, m);
    for (x, 0..) |*xi, j| xi.* = f(two_pi * @as(f64, @floatFromInt(j)) / @as(f64, @floatFromInt(m)));
    return x;
}

test "dft and series reproduce a trigonometric polynomial and its antiderivative" {
    const f = struct {
        fn f(p: f64) f64 {
            return 0.7 + 0.3 * @cos(p) - 0.2 * @sin(2 * p) + 0.05 * @cos(5 * p);
        }
    }.f;
    const m = 16;
    const x = try testSamples(testing.allocator, m, f);
    defer testing.allocator.free(x);
    var tr = try Transform.init(testing.allocator, m);
    defer tr.deinit(testing.allocator);
    var a: [m / 2 + 1]f64 = @splat(0);
    var b: [m / 2 + 1]f64 = @splat(0);
    tr.coefficients(x, &a, &b);
    var d: [scan_factor * m]f64 = @splat(0);
    tr.derivative(&a, &b, &d);
    const p3 = two_pi * 3 / @as(f64, scan_factor * m);
    try testing.expectApproxEqAbs(evalSeries(&a, &b, p3)[1], d[3], 1e-13);
    const p = 1.234;
    const e = evalSeries(&a, &b, p);
    try testing.expectApproxEqAbs(f(p), e[0], 1e-14);
    try testing.expectApproxEqAbs(-0.3 * @sin(p) - 0.4 * @cos(2 * p) - 0.25 * @sin(5 * p), e[1], 1e-13);
    const exact = 0.7 * p + 0.3 * @sin(p) + 0.1 * (@cos(2 * p) - 1) + 0.01 * @sin(5 * p);
    try testing.expectApproxEqAbs(exact, antiderivative(&a, &b, p), 1e-14);
}

/// Rings of g = g0(t) / (1 - beta(t) sin phi) and W = 1 at Chebyshev radii,
/// whose sublevel measure is pi + 2 asin((1 - g0/l) / beta).
const Analytic = struct {
    const n = 20;
    const m = 64;
    const r_in = 3.0;
    const r_out = 300.0;

    fn g0(t: f64) f64 {
        return 0.8 + 0.2 * t;
    }

    fn beta(t: f64) f64 {
        return 0.4 + 0.1 * t;
    }

    fn measure(t: f64, level: f64) f64 {
        const s = (1 - g0(t) / level) / beta(t);
        return std.math.pi + 2 * std.math.asin(std.math.clamp(s, -1, 1));
    }

    fn build(allocator: std.mem.Allocator) !ChebRings {
        var radii: [n]f64 = @splat(0);
        var g: [n * m]f64 = @splat(0);
        var w: [n * m]f64 = @splat(1);
        const ls = @log(r_out / r_in);
        for (&radii, 0..) |*r, k| {
            const t = @cos(std.math.pi * @as(f64, @floatFromInt(k)) / (n - 1));
            r.* = r_in * @exp(0.5 * (t + 1) * ls);
            for (0..m) |j| {
                const phi = two_pi * @as(f64, @floatFromInt(j)) / m;
                g[m * k + j] = g0(t) / (1 - beta(t) * @sin(phi));
            }
        }
        return ChebRings.init(allocator, &radii, &g, &w);
    }
};

test "an interpolated ring has the analytic sublevel measure" {
    var cr = try Analytic.build(testing.allocator);
    defer cr.deinit(testing.allocator);
    var ring = try Ring.init(testing.allocator, &cr);
    defer ring.deinit(testing.allocator);
    for ([_]f64{ 5.0, 17.3, 120.0 }) |r| {
        cr.ring(r, &ring, true);
        const t = cr.coordinate(r);
        try testing.expectEqual(@as(usize, 2), ring.n_ext);
        try testing.expectApproxEqAbs(Analytic.g0(t) / (1 + Analytic.beta(t)), ring.gmin, 1e-13);
        try testing.expectApproxEqAbs(two_pi, ring.total, 1e-13);
        for ([_]f64{ 0.6, 0.75, 0.9, 1.1, 1.6 }) |level| {
            try testing.expectApproxEqAbs(Analytic.measure(t, level), ring.cumulative(level), 1e-12);
        }
    }
}

test "rings with four extrema have the analytic sublevel measure" {
    const n = 2;
    const m = 32;
    var g: [n * m]f64 = @splat(0);
    var w: [n * m]f64 = @splat(1);
    for (0..n) |k| {
        for (0..m) |j| g[m * k + j] = 1 + 0.2 * @cos(2 * two_pi * @as(f64, @floatFromInt(j)) / m);
    }
    var cr = try ChebRings.init(testing.allocator, &.{ 10, 1 }, &g, &w);
    defer cr.deinit(testing.allocator);
    var ring = try Ring.init(testing.allocator, &cr);
    defer ring.deinit(testing.allocator);
    cr.ring(3, &ring, true);
    try testing.expectEqual(@as(usize, 4), ring.n_ext);
    for ([_]f64{ 0.85, 0.9, 1.0, 1.15 }) |level| {
        const c = std.math.clamp((level - 1) / 0.2, -1, 1);
        try testing.expectApproxEqAbs(two_pi - 2 * std.math.acos(c), ring.cumulative(level), 1e-12);
    }
}

test "kink radii are where the level meets the extremal curves" {
    var cr = try Analytic.build(testing.allocator);
    defer cr.deinit(testing.allocator);
    var ring = try Ring.init(testing.allocator, &cr);
    defer ring.deinit(testing.allocator);
    const buf = try testing.allocator.alloc(f64, maxKinks(&cr));
    defer testing.allocator.free(buf);
    // g0 / (1 + beta) = l and g0 / (1 - beta) = l are linear in t; at these
    // levels one of them is inside the disc.
    const lo = kinkRadii(&cr, &ring, 0.65, buf);
    try testing.expectEqual(@as(usize, 1), lo.len);
    try testing.expectApproxEqRel(cr.radius((1.4 * 0.65 - 0.8) / (0.2 - 0.1 * 0.65)), lo[0], 1e-12);
    const hi = kinkRadii(&cr, &ring, 1.0, buf);
    try testing.expectEqual(@as(usize, 1), hi.len);
    try testing.expectApproxEqRel(cr.radius((0.6 - 0.8) / (0.2 + 0.1)), hi[0], 1e-12);
}

/// int G dr for the analytic rings, split at the analytic kinks, with
/// 96 Gauss points per panel in the cosine map in t.
fn analyticKernel(cr: *const ChebRings, level: f64) f64 {
    var x: [96]f64 = @splat(0);
    var w: [96]f64 = @splat(0);
    quadrature.gaussLegendre(&x, &w);
    var brk = [_]f64{ -1, (0.6 * level - 0.8) / (0.2 + 0.1 * level), (1.4 * level - 0.8) / (0.2 - 0.1 * level), 1 };
    for (&brk) |*b| b.* = std.math.clamp(b.*, -1, 1);
    std.mem.sort(f64, &brk, {}, std.sort.asc(f64));
    var acc: f64 = 0;
    for (brk[0..3], brk[1..]) |a, b| {
        for (x, w) |xi, wi| {
            const s = 0.5 * (xi + 1);
            const t = a + (b - a) * 0.5 * (1 - @cos(std.math.pi * s));
            const dt = (b - a) * 0.25 * std.math.pi * @sin(std.math.pi * s) * wi;
            const r = cr.radius(t);
            acc += dt * 0.5 * cr.log_span * r * Analytic.measure(t, level);
        }
    }
    return acc;
}

test "the radial kernel matches the analytic kernel" {
    var cr = try Analytic.build(testing.allocator);
    defer cr.deinit(testing.allocator);
    const levels = [_]f64{ 0.45, 0.55, 0.65, 0.8, 0.95, 1.2, 1.5, 1.9 };
    var out: [levels.len]f64 = @splat(0);
    const pool = try Pool.create(testing.allocator, 1);
    defer pool.destroy(testing.allocator);
    try kernelPanels(testing.allocator, &cr, &levels, 32, pool, &out);
    for (levels, out) |level, k| {
        try testing.expectApproxEqRel(analyticKernel(&cr, level), k, 1e-11);
    }
}

test "rings given by their samples bin like interpolated ones at the nodes" {
    var cr = try Analytic.build(testing.allocator);
    defer cr.deinit(testing.allocator);
    var g: [3 * Analytic.m]f64 = @splat(0);
    var w: [3 * Analytic.m]f64 = @splat(1);
    const radii = [_]f64{ cr.radius(cr.t[2]), cr.radius(cr.t[7]), cr.radius(cr.t[15]) };
    const weights = [_]f64{ 0.3, -1.2, 2.5 };
    for (radii, 0..) |r, k| {
        const t = cr.coordinate(r);
        for (0..Analytic.m) |j| {
            const phi = two_pi * @as(f64, @floatFromInt(j)) / Analytic.m;
            g[Analytic.m * k + j] = Analytic.g0(t) / (1 - Analytic.beta(t) * @sin(phi));
        }
    }
    const levels = [_]f64{ 0.5, 0.7, 0.9, 1.3 };
    var out: [levels.len]f64 = @splat(0);
    const pool = try Pool.create(testing.allocator, 1);
    defer pool.destroy(testing.allocator);
    try kernelRings(testing.allocator, &g, &w, &weights, &levels, pool, &out);
    for (levels, out) |level, k| {
        var want: f64 = 0;
        for (radii, weights) |r, wt| want += wt * Analytic.measure(cr.coordinate(r), level);
        try testing.expectApproxEqAbs(want, k, 1e-12);
    }
}

test "the kernels are bitwise independent of the number of threads" {
    var cr = try Analytic.build(testing.allocator);
    defer cr.deinit(testing.allocator);
    var levels: [53]f64 = @splat(0);
    for (&levels, 0..) |*l, j| l.* = 0.4 + 1.6 * @as(f64, @floatFromInt(j)) / @as(f64, levels.len - 1);
    // The node rings, also as rings given by their samples.
    const nodes = Analytic.n * Analytic.m;
    var g: [nodes]f64 = @splat(0);
    var w: [nodes]f64 = @splat(0);
    var weights: [Analytic.n]f64 = @splat(0);
    for (0..Analytic.n) |k| {
        const t = cr.t[k];
        weights[k] = 1 + t * t;
        for (0..Analytic.m) |j| {
            const phi = two_pi * @as(f64, @floatFromInt(j)) / Analytic.m;
            g[Analytic.m * k + j] = Analytic.g0(t) / (1 - Analytic.beta(t) * @sin(phi));
            w[Analytic.m * k + j] = 1 + 0.3 * @cos(phi) * t;
        }
    }
    var panels: [levels.len]f64 = @splat(0);
    var sampled: [levels.len]f64 = @splat(0);
    {
        const one = try Pool.create(testing.allocator, 1);
        defer one.destroy(testing.allocator);
        try kernelPanels(testing.allocator, &cr, &levels, 16, one, &panels);
        try kernelRings(testing.allocator, &g, &w, &weights, &levels, one, &sampled);
    }
    var out: [levels.len]f64 = @splat(0);
    for ([_]usize{ 2, 3, 8, 64 }) |n_threads| {
        const pool = try Pool.create(testing.allocator, n_threads);
        defer pool.destroy(testing.allocator);
        // Several calls on each pool: its threads are reused between them.
        for (0..3) |_| {
            try kernelPanels(testing.allocator, &cr, &levels, 16, pool, &out);
            try testing.expectEqualSlices(f64, &panels, &out);
            try kernelRings(testing.allocator, &g, &w, &weights, &levels, pool, &out);
            try testing.expectEqualSlices(f64, &sampled, &out);
        }
    }
}

test "radii that are not Chebyshev points are rejected" {
    var g: [3 * 8]f64 = @splat(1);
    try testing.expectError(error.BadNodes, ChebRings.init(testing.allocator, &.{ 1, 2, 3 }, &g, &g));
}
