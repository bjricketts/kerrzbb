using Test
using KerrzBB
import ForwardDiff
import SpectralFitting

const EDGES = [0.3, 1.0, 3.0, 8.0]
const FAST = KerrzBBOptions(n_theta = 48, n_rho = 32, n_outer = 16)
const BASE = (eta = 0.1, a = 0.8, incl = 50.0, mass = 8.0, mdot = 1.2, distance = 7.0, fcol = 1.6)

@testset "ccall wrapper" begin
    flux = kerrzbb_flux(EDGES; BASE..., options = FAST)
    @test length(flux) == 3 && all(>(0), flux)
    flux2, jac = kerrzbb_flux(EDGES; BASE..., options = FAST, free = (:a, :fcol))
    @test flux2 == flux
    @test size(jac) == (3, 2)
    h = 3e-4
    fd = (kerrzbb_flux(EDGES; BASE..., a = BASE.a + h, options = FAST) .-
          kerrzbb_flux(EDGES; BASE..., a = BASE.a - h, options = FAST)) ./ (2h)
    @test jac[:, 1] ≈ fd rtol = 1e-4
    @test_throws KerrzBB.KerrzBBError kerrzbb_flux(EDGES; BASE..., a = 0.0, options = FAST)
    cache = KerrzBBCache(FAST)
    @test kerrzbb_flux(EDGES; BASE..., cache = cache) == flux
end

@testset "SpectralFitting model and ForwardDiff" begin
    model = KerrzBBModel(options = FAST)
    out = SpectralFitting.invokemodel(EDGES, model)
    @test length(out) == 3 && all(>(0), out)

    f(a) = begin
        # SpectralFitting rebuilds models from a homogeneous parameter vector,
        # so all parameters share the dual type here too.
        params = promote(1.0, BASE.eta, a, BASE.incl, BASE.mass, BASE.mdot, BASE.distance, BASE.fcol)
        m = SpectralFitting.remake_with_parameters(model, params)
        y = zeros(typeof(a), 3, 1)
        SpectralFitting.invoke!(view(y, :, 1), EDGES, m)
        y[:, 1]
    end
    d = ForwardDiff.derivative(f, BASE.a)
    _, jac = kerrzbb_flux(EDGES; BASE..., options = FAST, free = (:a,))
    @test d ≈ jac[:, 1] rtol = 1e-12
end

# ---------------------------------------------------------------------------
# Julia derivatives against the Zig Jacobian.
#
# `zig build julia-reference` (validation/julia_reference.zig) evaluates
# `kerrzbb.evaluate` in Zig, bypassing the C ABI, and writes the flux and the
# full Jacobian for a few cases to test/zig_reference.jl. Here the same
# spectra are differentiated with ForwardDiff through the SpectralFitting
# model (K handled by SpectralFitting, the other parameters through the
# binding's Dual path) and through the ccall wrapper. This checks parameter
# order, units (inclination in degrees), the row-major/column-major
# transposition, the normalisation K and the assembly of the Dual partials,
# including ForwardDiff chunks that cover only some parameters.
#
# The reference file is regenerated here when `zig` is on the PATH, so both
# sides come from the same machine and source. Otherwise the committed file
# is used; results then agree to rounding differences between platforms.

const REPO_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const REFERENCE_FILE = joinpath(@__DIR__, "zig_reference.jl")

if get(ENV, "KERRZBB_SKIP_REGENERATE", "0") != "1" && Sys.which("zig") !== nothing
    cd(REPO_ROOT) do
        run(`zig build julia-reference -Doptimize=ReleaseSafe`)
    end
end
isfile(REFERENCE_FILE) && include(REFERENCE_FILE)

"Largest deviation, scaled column by column by the largest entry of `ref`."
function column_deviation(A::AbstractMatrix, ref::AbstractMatrix)
    scale = maximum(abs, ref; dims = 1)
    maximum(abs.(A .- ref) ./ scale)
end

@testset "Julia derivatives match the Zig Jacobian" begin
    if !@isdefined(ZIG_REFERENCE)
        @warn "test/zig_reference.jl not found: run `zig build julia-reference` in $(REPO_ROOT)"
        @test_skip false
    else
        ref = ZIG_REFERENCE
        @test KerrzBB.version() == ref.version
        @test ref.parameters == SpectralFitting.parameter_names(KerrzBBModel())
        opts = KerrzBBOptions(; ref.options...)
        # Bugs this guards against are O(1); the tolerance allows for rounding
        # differences if the reference came from another platform.
        rtol = 1e-8
        for c in ref.cases
            @testset "$(c.name)" begin
                model = KerrzBBModel(; limb_darkening = c.limb_darkening,
                                     returning_radiation = c.returning_radiation,
                                     options = opts)
                n_bins = length(c.edges) - 1
                spectrum(p) = begin
                    y = zeros(eltype(p), n_bins, 1)
                    SpectralFitting.invokemodel!(y, c.edges, model, p)
                    y[:, 1]
                end

                # Values, through SpectralFitting (K applied there).
                @test maximum(abs.(spectrum(c.values) ./ c.flux .- 1)) < rtol

                # Full Jacobian: all eight parameters in one Dual chunk.
                J = ForwardDiff.jacobian(spectrum, c.values)
                @test size(J) == size(c.jacobian)
                dev = column_deviation(J, c.jacobian)
                @test dev < rtol

                # Chunks of three: each call sees only some parameters as active.
                cfg = ForwardDiff.JacobianConfig(spectrum, c.values, ForwardDiff.Chunk{3}())
                @test column_deviation(ForwardDiff.jacobian(spectrum, c.values, cfg), c.jacobian) < rtol

                # Gradient of a scalar statistic, as a fit would use.
                stat(p) = sum(abs2, log.(spectrum(p)))
                grad_ref = vec(sum(2 .* log.(c.flux) ./ c.flux .* c.jacobian; dims = 1))
                @test maximum(abs.(ForwardDiff.gradient(stat, c.values) .- grad_ref) ./ abs.(grad_ref)) < 1e-6

                # ccall wrapper directly, Jacobian columns in PARAMETERS order.
                p = c.values
                flux, jac = kerrzbb_flux(c.edges; norm = p[1], eta = p[2], a = p[3], incl = p[4],
                                         mass = p[5], mdot = p[6], distance = p[7], fcol = p[8],
                                         limb_darkening = c.limb_darkening,
                                         returning_radiation = c.returning_radiation,
                                         options = opts,
                                         free = (:eta, :a, :incl, :mass, :mdot, :distance, :fcol, :norm))
                @test maximum(abs.(flux ./ c.flux .- 1)) < rtol
                @test column_deviation(jac[:, [8, 1, 2, 3, 4, 5, 6, 7]], c.jacobian) < rtol

                @info "Julia vs Zig" case = c.name max_column_deviation = dev
            end
        end
    end
end

@testset "Plunging region: ccall wrapper" begin
    P = (a = 0.3, incl = 55.0, mass = 8.5, mdot = 1.2, distance = 3.0, fcol = 1.7,
         delta_j = 0.04, fcol_isco = 1.9, xi = 1.5)
    opts = KerrzBBOptions(n_theta = 48, n_rho = 32, n_outer = 16, n_plunge = 24)
    flux = kerrzbb_flux(EDGES; P..., plunging = true, options = opts)
    @test all(>(0), flux)
    flux2, jac = kerrzbb_flux(EDGES; P..., plunging = true, options = opts,
                              free = (:xi, :a, :delta_j))
    @test flux2 == flux
    # Columns in PARAMETERS order: a, delta_j, xi.
    h = 1e-5
    fd = (kerrzbb_flux(EDGES; P..., delta_j = P.delta_j + h, plunging = true, options = opts) .-
          kerrzbb_flux(EDGES; P..., delta_j = P.delta_j - h, plunging = true, options = opts)) ./ (2h)
    @test jac[:, 2] ≈ fd rtol = 1e-5
    # No ISCO stress: plain kerrbb (eta = 0, true = effective accretion rate).
    @test kerrzbb_flux(EDGES; P..., delta_j = 0.0, plunging = true, options = opts) ≈
          kerrzbb_flux(EDGES; a = P.a, incl = P.incl, mass = P.mass, mdot = P.mdot,
                       distance = P.distance, fcol = P.fcol, options = opts) rtol = 1e-12
    # Mode errors.
    @test_throws KerrzBB.KerrzBBError kerrzbb_flux(EDGES; P..., eta = 0.1, plunging = true, options = opts)
    @test_throws KerrzBB.KerrzBBError kerrzbb_flux(EDGES; P..., plunging = true, options = opts, free = (:eta,))
    @test_throws KerrzBB.KerrzBBError kerrzbb_flux(EDGES; P..., options = opts, free = (:xi,))
end

@testset "Plunging model derivatives match the Zig Jacobian" begin
    if !@isdefined(ZIG_PLUNGING_REFERENCE)
        @warn "ZIG_PLUNGING_REFERENCE not found: run `zig build julia-reference` in $(REPO_ROOT)"
        @test_skip false
    else
        ref = ZIG_PLUNGING_REFERENCE
        @test KerrzBB.version() == ref.version
        @test ref.parameters == SpectralFitting.parameter_names(KerrzBBPlungingModel())
        opts = KerrzBBOptions(; ref.options...)
        rtol = 1e-8
        for c in ref.cases
            @testset "$(c.name)" begin
                model = KerrzBBPlungingModel(; limb_darkening = c.limb_darkening,
                                             returning_radiation = c.returning_radiation,
                                             options = opts)
                n_bins = length(c.edges) - 1
                spectrum(p) = begin
                    y = zeros(eltype(p), n_bins, 1)
                    SpectralFitting.invokemodel!(y, c.edges, model, p)
                    y[:, 1]
                end
                @test maximum(abs.(spectrum(c.values) ./ c.flux .- 1)) < rtol
                J = ForwardDiff.jacobian(spectrum, c.values)
                @test size(J) == size(c.jacobian)
                dev = column_deviation(J, c.jacobian)
                @test dev < rtol
                cfg = ForwardDiff.JacobianConfig(spectrum, c.values, ForwardDiff.Chunk{4}())
                @test column_deviation(ForwardDiff.jacobian(spectrum, c.values, cfg), c.jacobian) < rtol
                @info "Julia vs Zig (plunging)" case = c.name max_column_deviation = dev
            end
        end
    end
end
