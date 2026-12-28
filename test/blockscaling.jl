@testset "BlockScaledArray" begin
    Random.seed!(1)

    @testset "MXFP8 matrix" begin
        elements = Float8_E4M3FN.(randn(Float32, 64, 8))
        scales = Float8_E8M0FNU.(2.0f0 .^ rand(-2:2, 2, 8))
        A = BlockScaledArray(scales, elements)
        reference = dequantize(scales, elements, (32, 1))

        @test A isa BlockScaledMatrix{Float32}
        @test size(A) == (64, 8)
        @test block_size(A) == (32, 1)
        @test block_size(A, 1) == 32
        @test scale_type(A) == Float8_E8M0FNU
        @test element_type(A) == Float8_E4M3FN

        @test A == reference
        @test copy(A) == reference
        @test A .* 2 == reference .* 2
        @test sum(A) ≈ sum(reference)
        @test map(abs, A) == abs.(reference)
        @test similar(A, Float64, (4, 2)) isa Matrix{Float64}
        @test occursin("BlockScaledMatrix", sprint(show, MIME("text/plain"), A))
    end

    @testset "MXFP4 with NarrowArray elements" begin
        data = Float4_E2M1FN.(randn(Float32, 64, 8))
        elements = NarrowArray{Float4_E2M1FN}(data)
        scales = Float8_E8M0FNU.(2.0f0 .^ rand(-1:1, 2, 8))
        A = BlockScaledArray{Float32}(scales, elements, (32, 1))

        @test A == dequantize(scales, data, (32, 1))
        @test copy(A) == dequantize(scales, data, (32, 1))
        @test copy(A) isa Matrix{Float32}

        # blocks along dimension 1 that hold whole chunks, or split them
        for block in ((2, 4), (:, 2), (1, 1), (1, 8))
            s = Float8_E8M0FNU.(2.0f0 .^ rand(-1:1, size(data) .÷ map(k -> k isa Colon ? 64 : k, block)))
            B = BlockScaledArray{Float32}(s, elements, block)
            @test copy(B) == dequantize(s, data, map(k -> k isa Colon ? 64 : k, block))
        end
    end

    @testset "vector" begin
        elements = Float8_E4M3FN.(randn(Float32, 32))
        scales = Float8_E8M0FNU.([0.5f0])
        v = BlockScaledArray(scales, elements)

        @test v isa BlockScaledVector{Float32}
        @test block_size(v) == (32,)
        @test v == 0.5f0 .* Float32.(elements)
    end

    @testset "dimension-wide scales" begin
        elements = Float8_E4M3FN.(randn(Float32, 16, 4))
        scales = Float8_E8M0FNU.(2.0f0 .^ rand(-1:1, 1, 4))
        A = BlockScaledArray{Float32}(scales, elements, (:, 1))

        @test block_size(A) == (16, 1)
        @test spans_dim(A, 1) && !spans_dim(A, 2)
        @test A == dequantize(scales, elements, (16, 1))
        @test copy(A) == dequantize(scales, elements, (16, 1))
    end

    @testset "blocks follow from the sizes" begin
        elements = Float8_E4M3FN.(randn(Float32, 64, 8))
        scale(dims...) = Float8_E8M0FNU.(2.0f0 .^ rand(-1:1, dims...))
        A16 = @inferred BlockScaledArray{Float32}(scale(4, 8), elements)
        A32 = @inferred BlockScaledArray{Float32}(scale(2, 8), elements, (32, 1))
        Awide = @inferred BlockScaledArray{Float32}(scale(1, 8), elements, (:, 1))

        @test typeof(A16) == typeof(A32) == typeof(Awide)
        @test @inferred(block_size(A16)) == (16, 1)
        @test block_size(A32) == (32, 1)
        @test block_size(Awide) == (64, 1)
        @test [@inferred(spans_dim(A, 1)) for A in (A16, A32, Awide)] == [false, false, true]
        @test @inferred(A32[33, 2]) == Float32(elements[33, 2]) * Float32(scales(A32)[2, 2])
        # the row count of a transposed vector is part of its type
        @test BlockScaledArray{Float32}(transpose(vec(scales(Awide))), elements) == Awide

        # one block can both have the block size of a format and span the dimension
        A1 = BlockScaledArray{Float32}(scale(1, 8), elements[1:16, :])
        @test block_size(A1, 1) == 16 && spans_dim(A1, 1)

        # no elements, and so no scales, along a dimension
        Aempty = BlockScaledArray{Float32}(scale(4, 0), elements[:, 1:0], (16, 1))
        @test block_size(Aempty) == (16, 1)

        # packed elements that are kept packed, unpacked first, or in one block
        narrow = NarrowArray{Float4_E2M1FN}(Float4_E2M1FN.(randn(Float32, 64, 8)))
        for dims in ((4, 8), (64, 1), (1, 8))
            @test @inferred(copy(BlockScaledArray{Float32}(scale(dims...), narrow))) isa Matrix{Float32}
        end
    end

    @testset "nested scales" begin
        elements = Float4_E2M1FN.(randn(Float32, 64, 8))
        block_scales = Float8_E4M3FN.(rand(Float32, 4, 8) .+ 0.5f0)
        column_scales = rand(Float32, 1, 8)
        A = BlockScaledArray{Float32}(column_scales, BlockScaledArray{Float32}(block_scales, elements))
        reference = dequantize(block_scales, elements, (16, 1)) .* column_scales
        @test A ≈ reference
        @test copy(A) ≈ reference
        @test spans_dim(A, 1) && !spans_dim(Microscaling.elements(A), 1)
    end

    @testset "resized vectors" begin
        # a vector can grow after construction; indexing must not leave the scales
        elements, scales = rand(Float32, 64), rand(Float32, 2)
        v = BlockScaledArray{Float32}(scales, elements)
        append!(elements, rand(Float32, 64))
        @test v[128] == elements[128] * scales[2]
        empty!(scales)
        @test_throws BoundsError v[1]
    end

    @testset "element type promotion" begin
        elements = randn(Float32, 8)
        @test eltype(BlockScaledArray(Float16.(2.0f0 .^ (-2:1)), elements)) == Float32
        @test eltype(BlockScaledArray{Float16}(Float16.(2.0f0 .^ (-2:1)), elements)) == Float16
        # Microfloat scale/element pairs promote to an abstract type, so the
        # element type falls back to Float32.
        mx = BlockScaledArray(Float8_E8M0FNU.(2.0f0 .^ (-2:1)), Float8_E4M3FN.(elements))
        @test eltype(mx) == Float32
    end

    @testset "shape validation" begin
        elements = Float8_E4M3FN.(randn(Float32, 64, 8))
        @test_throws DimensionMismatch BlockScaledArray{Float32}(rand(Float32, 2, 8), elements, (16, 1))
        @test_throws DimensionMismatch BlockScaledArray{Float32}(rand(Float32, 2, 8), elements, (:, 1))
        @test_throws DimensionMismatch BlockScaledArray{Float32}(rand(Float32, 2, 4), elements, (32, 1))
        # sizes that don't divide, with or without a block size, and past the
        # outer constructor
        @test_throws DimensionMismatch BlockScaledArray{Float32}(rand(Float32, 3, 8), elements)
        A = BlockScaledArray{Float32}(rand(Float32, 2, 8), elements)
        @test_throws DimensionMismatch typeof(A)(rand(Float32, 3, 8), elements)
        @test_throws BoundsError A[65, 1]
        @test_throws BoundsError A[1, 9]
    end

    @testset "adapt" begin
        elements = Float8_E4M3FN.(randn(Float32, 64, 8))
        scales = Float8_E8M0FNU.(2.0f0 .^ rand(-2:2, 2, 8))
        A = BlockScaledArray(scales, elements)
        B = Adapt.adapt(Array, A)

        @test B isa BlockScaledMatrix{Float32}
        @test block_size(B) == block_size(A)
        @test B == A
    end

    @testset "deprecated Blockscaled names" begin
        for (old, new) in ((:BlockscaledArray, BlockScaledArray),
                           (:BlockscaledVector, BlockScaledVector),
                           (:BlockscaledMatrix, BlockScaledMatrix))
            @test Base.isdeprecated(Microscaling, old)
            @test getfield(Microscaling, old) === new
        end
    end
end
