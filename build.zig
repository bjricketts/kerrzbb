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

    const compare = b.addExecutable(.{
        .name = "compare-kerrbb",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/compare_kerrbb.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_compare = b.addRunArtifact(compare);
    if (b.args) |args| run_compare.addArgs(args);
    const compare_step = b.step("compare", "Compare with XSPEC kerrbb reference spectra");
    compare_step.dependOn(&run_compare.step);

    const scan = b.addExecutable(.{
        .name = "derivative-scan",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/derivative_scan.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_scan = b.addRunArtifact(scan);
    if (b.args) |args| run_scan.addArgs(args);
    const scan_step = b.step("derivative-scan", "Scan spin and inclination derivatives against finite differences");
    scan_step.dependOn(&run_scan.step);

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

    const ctf_compare = b.addExecutable(.{
        .name = "ctf-compare",
        .root_module = b.createModule(.{
            .root_source_file = b.path("validation/ctf_compare.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "kerrzbb", .module = mod }},
        }),
    });
    const run_ctf = b.addRunArtifact(ctf_compare);
    if (b.args) |args| run_ctf.addArgs(args);
    const ctf_step = b.step("ctf-compare", "Compare the image-plane integration with Cunningham transfer functions");
    ctf_step.dependOn(&run_ctf.step);
}
