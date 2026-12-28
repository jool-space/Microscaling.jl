using Adapt
using Rewrap: Unsqueeze, Keep, Split, Merge

"""
    BlockScaledArray{T}(scale, element[, block_size])
    BlockScaledArray(scale, element, args...)

An `AbstractArray{T,N}` pairing an `element` array with a `scale` array,
where each scale applies to one block of elements. Indexing returns
`T(element) * T(scale)`.

The sizes of the two arrays determine the blocks: along each dimension, the
elements are split evenly among the scales; see [`block_size`](@ref) and
[`spans_dim`](@ref). Passing `block_size` only checks it against the sizes: a
number is the block's extent along that dimension, and `:` stands for a single
block that spans the dimension. Without `T`, the element type is promoted from
`eltype(scale)` and `eltype(element)` (`Float32` if the promotion is
abstract).
"""
struct BlockScaledArray{
    T<:Number, N, S<:AbstractArray{<:Number,N}, E<:AbstractArray{<:Number,N},
} <: AbstractArray{T,N}
    scale::S
    element::E

    function BlockScaledArray{T,N,S,E}(scale, element) where {T,N,S,E}
        for (i, (n, len)) in enumerate(zip(size(scale), size(element)))
            (iszero(n) ? iszero(len) : iszero(len % n)) || throw(DimensionMismatch(
                "$len elements along dimension $i do not split evenly among $n scales."))
        end
        return new{T,N,S,E}(scale, element)
    end
end

function BlockScaledArray{T}(
    scale::S, element::E,
    block_size::Union{Nothing,Tuple{Vararg{Union{Number,Colon},N}}} = nothing
) where {T, N, S<:AbstractArray{<:Number,N}, E<:AbstractArray{<:Number,N}}
    isnothing(block_size) || check_block_size(block_size, size(scale), size(element))
    return BlockScaledArray{T,N,S,E}(scale, element)
end

function check_block_size(block_size, scale_size, element_size)
    for (i, (k, n, len)) in enumerate(zip(block_size, scale_size, element_size))
        if k isa Colon
            isone(n) || throw(DimensionMismatch(
                "Expected only one dimension-wide scale value along dimension $i, got $n."))
        else
            k * n == len || throw(DimensionMismatch(
                "Expected number of scale values ($n) times block size along dimension $i ($k) to be equal to the number of element values ($len)."))
        end
    end
end

function promote_eltype(scale::AbstractArray, element::AbstractArray)
    T = promote_type(eltype(scale), eltype(element))
    isabstracttype(T) ? Float32 : T
end

function BlockScaledArray(scale::AbstractArray, element::AbstractArray, args...; kws...)
    return BlockScaledArray{promote_eltype(scale, element)}(scale, element, args...; kws...)
end

"""
    elements(arr::BlockScaledArray)

The element array, in which each element belongs to a block sharing one scale.
"""
elements(arr::BlockScaledArray) = arr.element

"""
    scales(arr::BlockScaledArray)

The scale array, holding one scale per block of elements.
"""
scales(arr::BlockScaledArray) = arr.scale

Base.size(arr::BlockScaledArray, args...) = size(elements(arr), args...)

"""
    block_size(arr::BlockScaledArray[, i])

The number of elements that share a scale along each dimension, as a tuple —
or just its `i`-th entry. See also [`spans_dim`](@ref).
"""
block_size(arr::BlockScaledArray) = map(size(elements(arr)), size(scales(arr))) do len, n
    iszero(n) ? 1 : len ÷ n
end
block_size(arr::BlockScaledArray, i::Integer) = block_size(arr)[i]

"""
    spans_dim(arr::BlockScaledArray, i)

Whether one block spans all of dimension `i`, so that its elements all share a
scale along it.
"""
spans_dim(arr::BlockScaledArray, i::Integer) = isone(size(scales(arr), i))

"""
    scale_type(arr::BlockScaledArray)

The element type of the scale array.
"""
scale_type(arr::BlockScaledArray) = eltype(scales(arr))

"""
    element_type(arr::BlockScaledArray)

The element type of the element array.
"""
element_type(arr::BlockScaledArray) = eltype(elements(arr))

Base.IndexStyle(::Type{<:BlockScaledArray}) = IndexCartesian()

function Adapt.adapt_structure(to, arr::BlockScaledArray{T}) where T
    scale = adapt(to, scales(arr))
    element = adapt(to, elements(arr))
    return BlockScaledArray{T}(scale, element)
end

# Allocate plain (dense) output in the SAME storage as the element data, so
# `similar(arr, T, dims)` on a GPU-backed BlockScaledArray yields a GPU array
# rather than Base's default CPU `Array`. Reductions/maps rely on this for the
# destination buffer.
Base.similar(arr::BlockScaledArray, ::Type{T}, dims::Dims) where {T} =
    similar(elements(arr), T, dims)

# The scale of element `i` out of `len`, split evenly among `n` scales:
# (i - 1) ÷ (len ÷ n) + 1, with one division
scale_index(i, len, n) = isone(n) ? 1 : n == len ? i : (i - 1) * n ÷ len + 1

@inline function Base.getindex(arr::BlockScaledArray{T,N}, i::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(arr, i...)
    @inbounds element = elements(arr)[i...]
    scale = scales(arr)[map(scale_index, i, size(elements(arr)), size(scales(arr)))...]
    return T(element) * T(scale)
end

"""
    BlockScaledVector{T}

Alias for [`BlockScaledArray`](@ref)`{T,1}`.
"""
const BlockScaledVector{T} = BlockScaledArray{T,1}

"""
    BlockScaledMatrix{T}

Alias for [`BlockScaledArray`](@ref)`{T,2}`.
"""
const BlockScaledMatrix{T} = BlockScaledArray{T,2}

# A NarrowArray reshapes into blocks while staying packed (and its broadcasts
# read whole chunks) when a block along dimension 1 holds whole chunks; other
# NarrowArrays are unpacked first. Each branch calls `dequantize` with its own
# element type, so the result type is inferred though the block size is a value.
function Base.copy(arr::BlockScaledArray)
    element = elements(arr)
    return splits_chunks(element, block_size(arr, 1)) ?
        dequantize(arr, copy(element)) : dequantize(arr, element)
end

splits_chunks(element, k) = false
splits_chunks(element::NarrowArray{<:Any,<:Any,L}, k) where L = k % L != 0

function dequantize(arr::BlockScaledArray{T,N}, element) where {T,N}
    scale_singleton = reshape(T.(scales(arr)), ntuple(i -> isodd(i) ? Unsqueeze() : Keep(), Val(2N)))
    element_shape = map(k -> Split(1, (k, :)), block_size(arr))
    # The scales are converted once per block above, and the elements inside
    # the broadcast, so the elements are read once, without a converted copy
    element_block = reshape(element, element_shape)
    v = scale_singleton .* T.(element_block)
    return reshape(v, ntuple(Returns(Merge(2)), Val(N)))
end

### Broadcasting

Base.broadcastable(arr::BlockScaledArray) = copy(arr)

Base.print_array(io::IO, arr::BlockScaledArray) = Base.print_array(io, copy(arr))
