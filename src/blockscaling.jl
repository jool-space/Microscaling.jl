using Adapt
using Rewrap: Unsqueeze, Keep, Split, Merge

"""
    BlockScaledArray{T}(scale, element, block_size = size(element) .÷ size(scale))
    BlockScaledArray(scale, element, args...)

An `AbstractArray{T,N}` pairing an `element` array with a `scale` array,
where each scale applies to one block of elements. Indexing returns
`T(element) * T(scale)`.

The sizes of the two arrays determine the block size, so `block_size` is
optional, and an error if it disagrees with them. Along each dimension, a
number `k` means `k` consecutive elements share a scale, and `:` means the
whole dimension shares one. It is kept as given: `:`, or a number that is
known from its type such as Static.jl's `static(16)`, can be dispatched on
and makes indexing faster. Without `T`, the element type is promoted from
`eltype(scale)` and `eltype(element)` (`Float32` if the promotion is
abstract).
"""
struct BlockScaledArray{
    T<:Number, N,
    S<:AbstractArray{<:Number,N}, E<:AbstractArray{<:Number,N},
    B<:Tuple{Vararg{Union{Number,Colon},N}},
} <: AbstractArray{T,N}
    scale::S
    element::E
    block_size::B

    function BlockScaledArray{T,N,S,E,B}(scale, element, block_size) where {T,N,S,E,B}
        validate_block_size(block_size, size(scale), size(element))
        return new{T,N,S,E,B}(scale, element, block_size)
    end
end

function validate_block_size(block_size, scale_size, element_size)
    for (i, (k, xs, ps)) in enumerate(zip(block_size, scale_size, element_size))
        if k isa Colon
            isone(xs) || throw(DimensionMismatch(
                "Expected only one dimension-wide scale value along dimension $i, got $xs."))
        else
            Int(k) * xs == ps || throw(DimensionMismatch(
                "Expected number of scale values ($xs) times block size along dimension $i ($k) to be equal to the number of element values ($ps)."))
        end
    end
end

function BlockScaledArray{T}(
    scale::S, element::E,
    block_size::B = size(element) .÷ size(scale)
) where {
    T, N, S<:AbstractArray{<:Number,N}, E<:AbstractArray{<:Number,N},
    B<:Tuple{Vararg{Union{Number,Colon},N}},
}
    return BlockScaledArray{T,N,S,E,B}(scale, element, block_size)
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

The block extent along each dimension, as a tuple of numbers and `Colon`s —
or just its `i`-th entry.
"""
block_size(arr::BlockScaledArray) = arr.block_size
block_size(arr::BlockScaledArray, i::Integer) = block_size(arr)[i]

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
    return BlockScaledArray{T}(scale, element, block_size(arr))
end

# Allocate plain (dense) output in the SAME storage as the element data, so
# `similar(arr, T, dims)` on a GPU-backed BlockScaledArray yields a GPU array
# rather than Base's default CPU `Array`. Reductions/maps rely on this for the
# destination buffer.
Base.similar(arr::BlockScaledArray, ::Type{T}, dims::Dims) where {T} =
    similar(elements(arr), T, dims)

block_index(i, k::Number) = isone(Int(k)) ? i : fld1(i, Int(k))
block_index(i, ::Colon) = 1

# The constructor has checked that every element has a scale, so an index in
# bounds for the array is in bounds for both of its parts.
@inline function Base.getindex(arr::BlockScaledArray{T,N}, i::Vararg{Int,N}) where {T,N}
    @boundscheck checkbounds(arr, i...)
    @inbounds element = elements(arr)[i...]
    @inbounds scale = scales(arr)[map(block_index, i, block_size(arr))...]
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
splits_chunks(element::NarrowArray, ::Colon) = false
splits_chunks(element::NarrowArray{<:Any,<:Any,L}, k::Number) where L = Int(k) % L != 0

function dequantize(arr::BlockScaledArray{T,N}, element) where {T,N}
    scale_singleton = reshape(T.(scales(arr)), ntuple(i -> isodd(i) ? Unsqueeze() : Keep(), Val(2N)))
    element_shape = map(block_size(arr), size(arr)) do k, n
        Split(1, (k isa Colon ? n : Int(k), :))
    end
    # The scales are converted once per block above, and the elements inside
    # the broadcast, so the elements are read once, without a converted copy
    element_block = reshape(element, element_shape)
    v = scale_singleton .* T.(element_block)
    return reshape(v, ntuple(Returns(Merge(2)), Val(N)))
end

### Broadcasting

Base.broadcastable(arr::BlockScaledArray) = copy(arr)

Base.print_array(io::IO, arr::BlockScaledArray) = Base.print_array(io, copy(arr))
