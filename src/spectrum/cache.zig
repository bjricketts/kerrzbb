//! Cache of the ray-traced geometry (image samples) and the
//! returning-radiation kernel, keyed by everything they depend on.

const std = @import("std");
const kerrz = @import("kerrz");
const image = @import("../image.zig");
const returning = @import("../returning.zig");

const D0 = kerrz.DualNumber(f64, 0);
const D3 = kerrz.DualNumber(f64, 3);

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

    /// The entries for geometry type G: value-only, or carrying the
    /// derivatives of the geometry parameters.
    pub fn entries(self: *Cache, comptime G: type) *Entries(G) {
        return if (G == D0) &self.plain else &self.dual;
    }
};

/// What the cached image depends on.
pub const GeometryKey = struct {
    a: f64,
    incl: f64,
    r_in: ?f64,
    opts: image.Options,
};

/// What the cached returning-radiation kernel depends on.
pub const KernelKey = struct {
    a: f64,
    r_in: ?f64,
    limb_darkening: bool,
    opts: returning.Options,
};

/// The cached image and kernel for one geometry type G, each with the
/// key it was computed for.
pub fn Entries(comptime G: type) type {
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
