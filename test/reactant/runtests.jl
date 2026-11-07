# Run with `julia --project=test/reactant test/reactant/runtests.jl`, after instantiating
# that project, or through the main tests with MICROSCALING_TEST_REACTANT=true.
using Microscaling
using Microscaling: elements, scales, block_size
using Reactant
using Reactant: Ops
using Random
using Test

@assert !isnothing(Base.get_extension(Microscaling, :ReactantExt))

@testset "Reactant" begin
    Random.seed!(4)

    random_scales(::Type{Float8_E8M0FNU}, dims...) =
        Float8_E8M0FNU.(2.0f0 .^ rand(-3:3, dims...))
    random_scales(::Type{S}, dims...) where {S} = S.(rand(Float32, dims...) .+ 0.5f0)

    # elements of type E with scales of type S over blocks of `block`
    function random_block_scaled(E, S, block, dims...)
        return BlockScaledArray(random_scales(S, (dims .÷ block)...), E.(randn(Float32, dims...)))
    end

    @testset "tracing" begin
        A = random_block_scaled(Float4_E2M1FN, Float8_E8M0FNU, (32, 1), 64, 4)
        A_ra = Reactant.to_rarray(A)
        @test A_ra isa BlockScaledMatrix{Float32}
        @test block_size(A_ra) == (32, 1)
        @test elements(A_ra) isa ConcreteRArray{Reactant.F4E2M1FN,2}
        @test scales(A_ra) isa ConcreteRArray{Reactant.F8E8M0FNU,2}
        @test Array(@jit(copy(A_ra))) == copy(A)
    end

    tn(A, B) = transpose(A) * B
    nn(A, B) = A * B
    nt(A, B) = A * transpose(B)
    adjoint_n(A, B) = A' * B

    @testset "$name" for (name, E, S, k) in (
        ("MXFP8", Float8_E4M3FN, Float8_E8M0FNU, 32),
        ("MXFP4", Float4_E2M1FN, Float8_E8M0FNU, 32),
        ("NVFP4", Float4_E2M1FN, Float8_E4M3FN, 16),
    )
        K, M, N = 128, 8, 4
        # K-major operands, as the cuBLASLt and cuDNN extensions take them
        W = random_block_scaled(E, S, (k, 1), K, M)
        X = random_block_scaled(E, S, (k, 1), K, N)
        W_ra, X_ra = Reactant.to_rarray(W), Reactant.to_rarray(X)

        @test Array(@jit(tn(W_ra, X_ra))) ≈ transpose(copy(W)) * copy(X)
        @test Array(@jit(adjoint_n(W_ra, X_ra))) ≈ copy(W)' * copy(X)
        @test occursin("xla.scaled_dot", repr(@code_hlo(tn(W_ra, X_ra))))

        # M×K left operand, blocked along dimension 2
        A = random_block_scaled(E, S, (1, k), M, K)
        B = random_block_scaled(E, S, (1, k), N, K)
        A_ra, B_ra = Reactant.to_rarray(A), Reactant.to_rarray(B)
        @test Array(@jit(nn(A_ra, X_ra))) ≈ copy(A) * copy(X)
        @test Array(@jit(nt(A_ra, B_ra))) ≈ copy(A) * transpose(copy(B))

        v = random_block_scaled(E, S, (k,), K)
        v_ra = Reactant.to_rarray(v)
        @test Array(@jit(tn(W_ra, v_ra))) ≈ transpose(copy(W)) * copy(v)
        @test Array(@jit(nn(A_ra, v_ra))) ≈ copy(A) * copy(v)

        Wb = random_block_scaled(E, S, (k, 1, 1), K, M, 2)
        Xb = random_block_scaled(E, S, (k, 1, 1), K, N, 2)
        batched(W, X) = Ops.scaled_dot(
            W, X; contracting_dimensions=([1], [1]), batching_dimensions=([3], [3])
        )
        expected = stack((transpose(copy(Wb)[:, :, i]) * copy(Xb)[:, :, i] for i in 1:2); dims=1)
        @test Array(@jit(batched(Reactant.to_rarray(Wb), Reactant.to_rarray(Xb)))) ≈ expected
    end

    @testset "result type" begin
        W = BlockScaledArray{Reactant.BFloat16}(
            random_scales(Float8_E8M0FNU, 2, 4), Float8_E4M3FN.(randn(Float32, 64, 4))
        )
        W_ra = Reactant.to_rarray(W)
        res = @jit(tn(W_ra, W_ra))
        @test eltype(res) == Reactant.BFloat16
        @test Float32.(Array(res)) ≈ transpose(Float32.(copy(W))) * Float32.(copy(W)) rtol = 1e-2
    end

    @testset "argument checks" begin
        W = Reactant.to_rarray(random_block_scaled(Float8_E4M3FN, Float8_E8M0FNU, (32, 1), 64, 4))
        @test_throws DimensionMismatch @jit(nn(W, W))
        # blocked along a dimension that isn't contracted
        W2 = Reactant.to_rarray(random_block_scaled(Float8_E4M3FN, Float8_E8M0FNU, (32, 2), 64, 4))
        @test_throws ArgumentError @jit(tn(W2, W))
    end
end
