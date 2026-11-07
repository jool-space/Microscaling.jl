using Microscaling
using Microscaling: elements, scales, block_size, scale_type, element_type
using Einops
using Test

using CUDACore
using cuBLASLt
import cuTile as ct
using Random

using BitPacking
import Adapt

@assert !isnothing(Base.get_extension(BitPacking, :cuTileExt))

dequantize(scales, elements, block) =
    Float32.(elements) .* repeat(Float32.(scales); inner = block)

function block_scaled_gemm_reference(x_data, x_scale, y_data, y_scale, block_size;
                                    x_block_size=block_size, y_block_size=block_size)
    _bs(b) = b isa Tuple ? b : (b, 1)
    dqX = Float32.(x_data) .* Float32.(repeat(x_scale, inner = _bs(x_block_size)))
    dqY = Float32.(y_data) .* Float32.(repeat(y_scale, inner = _bs(y_block_size)))
    return transpose(dqX) * dqY
end

# The Reactant extension tests are opt-in, and run in a separate process from their own
# project, since Reactant and cuTile can't be installed together:
#
#     MICROSCALING_TEST_REACTANT=true julia --project=test test/runtests.jl
const TEST_REACTANT = get(ENV, "MICROSCALING_TEST_REACTANT", "false") == "true"

function run_reactant_tests()
    project = joinpath(@__DIR__, "reactant")
    # only that project, not the environment stack of this test run
    julia(args...) = addenv(
        `$(Base.julia_cmd()) --startup-file=no --project=$project $(collect(args))`,
        "JULIA_LOAD_PATH" => "@:@stdlib",
    )
    run_julia(args...) = success(pipeline(julia(args...); stdout, stderr))
    return run_julia("-e", "using Pkg; Pkg.instantiate()") &&
           run_julia(joinpath(project, "runtests.jl"))
end

@testset "Microscaling.jl" begin
    include("blockscaling.jl")
    include("swizzle.jl")
    TEST_REACTANT && @testset "Reactant" begin
        @test run_reactant_tests()
    end

    if CUDACore.functional()
        # the cuTile gemms lean on Blackwell (narrow-type loads, tcgen05
        # block-scaled MMA); gemm_cublaslt.jl carries its own capability gates
        if CUDACore.capability(CUDACore.device()) >= v"10.0"
            include("cutile_swizzle.jl")
            include("gemm_agnostic.jl")
            include("gemm_mxfp8.jl")
        else
            @info "skipping cuTile gemm testsets (CC ≥ 10.0 required)"
        end
        include("gemm_cublaslt.jl")
        include("gemm_cudnn.jl")
    end
end
