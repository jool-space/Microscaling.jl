module cuBLASLtExt

using Microscaling:
    F8_4x128Array,
    Float8_E4M3FN, Float8_E8M0FNU,
    BlockScaledArray,
    block_size, spans_dim, scale_type, elements, scales

import cuBLASLt

cuBLASLt.ltptr(A::F8_4x128Array) = cuBLASLt.ltptr(parent(A))

cuBLASLt.ltdata(A::BlockScaledArray) = elements(A)
cuBLASLt.ltscale(A::BlockScaledArray) = scales(A)

function cuBLASLt.scale_mode(A::BlockScaledArray{<:Any,N}) where {N}
    2 <= N <= 3 || throw(ArgumentError(
        "cuBLASLt matmul takes matrices or 3-dimensional batches; got $(N)D"))
    mode = _scale_mode(A, scale_type(A))
    check_scale_layout(scales(A), mode)
    return mode
end

blockstr(t::Tuple) = "(" * join(t, ",") * ")"

# Both gemm operands store K in dimension 1 and the outer M/N in dimension 2,
# so the (K, outer) block geometry plus the scale type picks the mode;
# dimension 3, when present, is the batch. The per-matrix modes repeat their
# scale layout each batch entry (batch block 1).
function _scale_mode(A::BlockScaledArray, ::Type{Float8_E8M0FNU})
    matrix_blocks(A) == (32, 1) || throw(ArgumentError(
        "UE8M0 scales expect (32,1) blocks, got $(blockstr(block_size(A)))"))
    return :vec32_ue8m0
end

function _scale_mode(A::BlockScaledArray, ::Type{Float8_E4M3FN})
    matrix_blocks(A) == (16, 1) || throw(ArgumentError(
        "UE4M3 scales expect (16,1) blocks, got $(blockstr(block_size(A)))"))
    return :vec16_ue4m3
end

# Where one array fits several modes, the values are the same in each. One
# scale for a whole matrix is a scalar, the mode most devices support. One for
# each outer element is a block of 128 if K is 128: the other operand has the
# same K, so it reads the same way, and it may be blocked 128×128, which goes
# with 128-element blocks.
function _scale_mode(A::BlockScaledArray, ::Type{Float32})
    if spans_dim(A, 1) && spans_dim(A, 2)
        spans_dim(A, 3) && return :scalar_f32
        block_size(A, 3) == 1 && return :per_batch_scalar_f32
        throw(ArgumentError(
            "scalar scales must span the whole batch or repeat per batch entry; " *
            "got $(blockstr(block_size(A))) blocks"))
    end
    blocks = matrix_blocks(A)
    blocks == (128, 1) && return :vec128_f32
    blocks == (128, 128) && return :blk128x128_f32
    spans_dim(A, 1) && blocks[2] == 1 && return :outer_vec_f32
    throw(ArgumentError(
        "Float32 scales expect (128,1) or (128,128) blocks, one scale per outer " *
        "element, or one per matrix; got $(blockstr(block_size(A))) blocks"))
end

_scale_mode(A::BlockScaledArray, ::Type{S}) where {S} = throw(ArgumentError(
    "no cuBLASLt scale mode for $S scales with $(blockstr(block_size(A))) blocks"))

function matrix_blocks(A::BlockScaledArray)
    k, outer, batch... = block_size(A)
    all(==(1), batch) || throw(ArgumentError(
        "batched block scales must repeat per batch entry (batch block 1); " *
        "got $(blockstr(block_size(A)))"))
    return (k, outer)
end

# cuBLASLt only ever sees a raw scale pointer, so it cannot verify layouts
# itself: mislaid scales are silently misread, or read out of bounds. Each
# mode's memory contract is enforced here instead.
#
# The MX modes read through a swizzled 128×4-entry tiled layout; an F8_4x128Array
# is swizzled and tile-padded by construction. The Hopper f32 modes read plain
# arrays, but with fixed orientations (cuBLAS docs, "Scaling factors
# layouts"): :vec128_f32 scales are OUTER-major — memory shape outer × K÷128,
# the transpose of the (K÷128, outer) block-scale geometry — and
# :blk128x128_f32 scales are K-major with the stride between outer-block
# columns a multiple of 4 (pad K÷128 up to 4). Both coincide with a plain
# column-major scale array only in the degenerate single-column cases, which
# is exactly why a mislaid array cannot be caught by shape alone.
function check_scale_layout(x, mode::Symbol)
    if mode in (:vec32_ue8m0, :vec16_ue4m3)
        x isa F8_4x128Array || throw(ArgumentError(
            "cuBLASLt accesses :$mode scales through a swizzled tiled layout, " *
            "but the scales are a $(nameof(typeof(x))); wrap them with `f8_4x128`"))
    elseif mode === :vec128_f32
        outer_major = (size(x, 2) == 1 || stride(x, 2) == 1) &&
                      (size(x, 1) == 1 || stride(x, 1) == size(x, 2))
        outer_major || throw(ArgumentError(
            "cuBLASLt reads :vec128_f32 scales outer-major (dense outer × K÷128 " *
            "in memory), but this scale array is K-major; store the scales " *
            "transposed, e.g. `transpose(outer_by_kblocks)`"))
    elseif mode === :blk128x128_f32
        padded = stride(x, 1) == 1 && (size(x, 2) == 1 || stride(x, 2) % 4 == 0)
        padded || throw(ArgumentError(
            "cuBLASLt reads :blk128x128_f32 scales K-major with the stride " *
            "between outer-block columns a multiple of 4; pad the K÷128 " *
            "dimension up to a multiple of 4 and pass a view of the padding"))
    end
    return nothing
end

end
