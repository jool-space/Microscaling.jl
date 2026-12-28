function gemm_agnostic(X, Y, Z, TM::Int, TN::Int, TK::Int)
    i, j = ct.bid(1), ct.bid(2)
    num_k = cld(size(X, 2), TK)
    z = zeros(Float32, (TM, TN))
    for k in Int32(1):Int32(num_k)
        x = ct.load(X, (i, k), (TM, TK))
        y = ct.load(Y, (k, j), (TK, TN))
        z = muladd(x, y, z)
    end
    ct.store(Z, (i, j), z)
    return
end

Random.seed!(1)

# (M, N, K) × tile shapes: whole-tile scale requests, then sub-tile ones — a
# 64-row M tile, activation-like N of 16 and 1, a 64-wide K step (2 scale
# columns), and a decoder-sized K
@testset for ((M, N, K), (TM, TN, TK)) in (
                ((128, 128, 128), (128, 128, 128)),
                ((256, 384, 512), (128, 128, 128)),
                ((256, 384, 512), (128, 256, 128)),
                ((64, 128, 256), (64, 128, 128)),
                ((128, 16, 256), (128, 16, 128)),
                ((128, 1, 256), (128, 1, 128))),
             (block_size, Scale, Element) in (
                (32, Float8_E8M0FNU, Float8_E4M3FN),
                (32, Float8_E8M0FNU, Float4_E2M1FN),
                (16, Float8_E4M3FN, Float4_E2M1FN)),
             scale_wrapper in (identity, f8_4x128)

    K_s = K ÷ block_size

    x_data  = Element.(randn(K, M))
    y_data  = Element.(randn(K, N))
    x_scale = Scale.(rand(K_s, M))
    y_scale = Scale.(rand(K_s, N))

    Z_ref = block_scaled_gemm_reference(x_data, x_scale, y_data, y_scale, block_size)

    X_scales = scale_wrapper(CuArray(x_scale))
    Y_scales = scale_wrapper(CuArray(y_scale))

    if Element <: Float4_E2M1FN
        X_elements = Narrow(Element).(CuArray(x_data))
        Y_elements = Narrow(Element).(CuArray(y_data))
    else
        X_elements = CuArray(x_data)
        Y_elements = CuArray(y_data)
    end

    # Storage is K-major for both operands; the kernel sees X as M×K and
    # Y as K×N, with the TN layout carried by the wrapper.
    X = PermutedDimsArray(BlockScaledArray(X_scales, X_elements), (2, 1))
    Y = BlockScaledArray(Y_scales, Y_elements)
    Z = CUDACore.zeros(Float32, M, N)

    CUDACore.@sync @cuda backend=ct blocks=(cld(M, TM), cld(N, TN)) gemm_agnostic(
        X, Y, Z, ct.Constant(TM), ct.Constant(TN), ct.Constant(TK),
    )

    @test isapprox(Array(Z), Z_ref; rtol = 1e-5, atol = 1e-5)
end

function load_tile(A, Z, TK::Int, TN::Int)
    i, j = ct.bid(1), ct.bid(2)
    ct.store(Z, (i, j), convert(ct.Tile{Float32}, ct.load(A, (i, j), (TK, TN))))
    return
end

@testset "tiles hold whole blocks" begin
    Random.seed!(0)
    K, N = 64, 16
    elements = Float8_E4M3FN.(randn(Float32, K, N))
    Z = CUDACore.zeros(Float32, K, N)
    load!(Z, A, TK) = CUDACore.@sync @cuda backend=ct blocks=(K ÷ TK, 1) load_tile(
        A, Z, ct.Constant(TK), ct.Constant(N))

    # blocks of 32, and one block that spans the dimension
    for K_s in (2, 1)
        scales = Float8_E8M0FNU.(2.0f0 .^ rand(-1:1, K_s, N))
        A = BlockScaledArray{Float32}(CuArray(scales), CuArray(elements))
        load!(Z, A, K)
        @test Array(Z) == dequantize(scales, elements, (K ÷ K_s, 1))
        @test_throws "whole blocks" load!(Z, A, K ÷ K_s ÷ 2)
    end
end
