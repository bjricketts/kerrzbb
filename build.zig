const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const kerrz_dep = b.dependency("kerrz", .{ .target = target, .optimize = optimize });

    const mod = b.addModule("kerrzbb", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "kerrz", .module = kerrz_dep.module("kerrz") },
        },
    });

    const test_filters = b.option(
        []const []const u8,
        "test-filter",
        "Only run tests whose name contains this string",
    ) orelse &.{};
    mod.link_libc = true;
    // For the test that checks include/kerrzbb.h against the extern structs.
    mod.addIncludePath(b.path("include"));

    const tests = b.addTest(.{ .root_module = mod, .filters = test_filters });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run unit tests");
    test_step.dependOn(&run_tests.step);

    // Style linter (tools/lint.zig): `zig build lint [-- FILE|DIR ...]`.
    const lint_mod = b.createModule(.{
        .root_source_file = b.path("tools/lint.zig"),
        .target = b.graph.host,
        .optimize = .Debug,
    });
    const run_lint = b.addRunArtifact(b.addExecutable(.{ .name = "lint", .root_module = lint_mod }));
    run_lint.setCwd(b.path("."));
    run_lint.addArgs(b.args orelse &.{"src"});
    const lint_step = b.step("lint", "Check kerrzbb's style rules (zig build lint -- --help)");
    lint_step.dependOn(&run_lint.step);
    test_step.dependOn(&b.addRunArtifact(b.addTest(.{ .root_module = lint_mod })).step);

    const validate = b.addExecutable(.{
        .name = "escape-fraction",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/escape_fraction.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_validate = b.addRunArtifact(validate);
    const validate_step = b.step("validate", "Run the physical validation checks");
    validate_step.dependOn(&run_validate.step);

    // Shared library with the C ABI (include/kerrzbb.h).
    const lib = b.addLibrary(.{
        .name = "kerrzbb",
        .linkage = .dynamic,
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/c_api.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .pic = true,
            .imports = &.{
                .{ .name = "kerrz", .module = kerrz_dep.module("kerrz") },
            },
        }),
    });
    lib.installHeader(b.path("include/kerrzbb.h"), "kerrzbb.h");
    const lib_install = b.addInstallArtifact(lib, .{});
    const lib_step = b.step("lib", "Build the shared library and install the C header");
    lib_step.dependOn(&lib_install.step);
    lib_step.dependOn(&b.addInstallHeaderFile(b.path("include/kerrzbb.h"), "kerrzbb.h").step);

    const julia_ref = b.addExecutable(.{
        .name = "julia-reference",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/julia_reference.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_julia_ref = b.addRunArtifact(julia_ref);
    if (b.args) |args| run_julia_ref.addArgs(args);
    const julia_ref_step = b.step("julia-reference", "Write Zig reference Jacobians for the Julia binding test");
    julia_ref_step.dependOn(&run_julia_ref.step);

    const fractions = b.addExecutable(.{
        .name = "returning-fractions",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/returning_fractions.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const fractions_step = b.step("returning-fractions", "Fates of emitted photons by forward ray tracing");
    fractions_step.dependOn(&b.addRunArtifact(fractions).step);

    const fullkerr_ref = b.addExecutable(.{
        .name = "fullkerr-reference",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/fullkerr_reference.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_fullkerr_ref = b.addRunArtifact(fullkerr_ref);
    if (b.args) |args| run_fullkerr_ref.addArgs(args);
    const fullkerr_ref_step = b.step("fullkerr-reference", "Plunging-mode spectra on fullkerr's energy grid (see validation/fullkerr_compare.py)");
    fullkerr_ref_step.dependOn(&run_fullkerr_ref.step);

    const escaping = b.addExecutable(.{
        .name = "escaping-flux",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/escaping_flux.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_escaping = b.addRunArtifact(escaping);
    if (b.args) |args| run_escaping.addArgs(args);
    const escaping_step = b.step("escaping-flux", "Local emitted and escaping flux against radius (see validation/escaping_flux.py)");
    escaping_step.dependOn(&run_escaping.step);

    const ring_bench = b.addExecutable(.{
        .name = "ring-benchmark",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/ring_benchmark.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_ring_bench = b.addRunArtifact(ring_bench);
    if (b.args) |args| run_ring_bench.addArgs(args);
    const ring_bench_step = b.step("ring-benchmark", "Time the disc-integration schemes with real rays (see validation/ring_benchmark.py)");
    ring_bench_step.dependOn(&run_ring_bench.step);

    // Ray tracing for the figures of the image-plane integration appendix
    // (installed, so the plotting scripts can call it directly).
    const appendix_figures = b.addExecutable(.{
        .name = "appendix-figures",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/appendix_figures.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const appendix_install = b.addInstallArtifact(appendix_figures, .{});
    const run_appendix = b.addRunArtifact(appendix_figures);
    if (b.args) |args| run_appendix.addArgs(args);
    const appendix_step = b.step("appendix-figures", "Build (and with arguments, run) the ray tracing for the image-plane appendix figures");
    appendix_step.dependOn(&appendix_install.step);
    if (b.args != null) appendix_step.dependOn(&run_appendix.step);

    // Line kernels from the ring benchmark's rings; src/rings.zig alone, no kerrz.
    const ring_kernel = b.addExecutable(.{
        .name = "ring-kernel",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/ring_kernel.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "rings", .module = b.createModule(.{
                .root_source_file = b.path("src/rings.zig"),
                .target = target,
                .optimize = optimize,
            }) }},
        }),
    });
    const run_ring_kernel = b.addRunArtifact(ring_kernel);
    if (b.args) |args| run_ring_kernel.addArgs(args);
    const ring_kernel_step = b.step("ring-kernel", "Time the Fourier-ring line kernel on the ring benchmark's rings (see validation/ring_kernel.zig)");
    ring_kernel_step.dependOn(&run_ring_kernel.step);
}
