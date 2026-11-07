module ReactantExt

using LinearAlgebra: Adjoint, Transpose
using Microscaling: BlockScaledArray, block_size, elements, scales
using Reactant: Reactant, Ops, TracedRArray

# A BlockScaledArray holds two arrays and wraps neither.
Reactant._parent_type(T::Type{<:BlockScaledArray}) = T

const TracedBlockScaledArray{T,N} =
    BlockScaledArray{T,N,<:Any,<:TracedRArray{<:Any,N},<:TracedRArray{<:Any,N}}
const TracedBlockScaledVector{T} = TracedBlockScaledArray{T,1}
const TracedBlockScaledMatrix{T} = TracedBlockScaledArray{T,2}
const TracedBlockScaledVecOrMat = Union{TracedBlockScaledVector,TracedBlockScaledMatrix}

"""
    Reactant.Ops.scaled_dot(lhs::BlockScaledArray, rhs::BlockScaledArray; contracting_dimensions, batching_dimensions=([], []), result_type)

`dot_general` of two traced `BlockScaledArray`s, each blocked along its contracting dimension
only. MXFP8, MXFP4 and NVFP4 run as XLA's scaled dot, natively on the GPU; see the method for
`TracedRArray`s. `result_type` defaults to the promotion of the two arrays' element types.
"""
function Ops.scaled_dot(
    lhs::TracedBlockScaledArray,
    rhs::TracedBlockScaledArray;
    contracting_dimensions,
    result_type::Type=promote_type(eltype(lhs), eltype(rhs)),
    kwargs...,
)
    for (x, k) in zip((lhs, rhs), contracting_dimensions)
        check_blocks(x, only(k))
    end
    return Ops.scaled_dot(
        elements(lhs),
        elements(rhs),
        scales(lhs),
        scales(rhs);
        contracting_dimensions,
        result_type,
        kwargs...,
    )
end

function check_blocks(x::BlockScaledArray, k::Integer)
    blk = block_size(x)
    all(d -> d == k || blk[d] === 1, eachindex(blk)) || throw(
        ArgumentError(
            "scaled_dot blocks the contracting dimension only, but dimension $k is " *
            "contracted and the blocks are $(blockstr(blk))",
        ),
    )
    return nothing
end

blockstr(t::Tuple) = "(" * join((b isa Colon ? ":" : b for b in t), ", ") * ")"

# A matrix product contracts dimension 2 of the left operand and dimension 1 of the right,
# so a transposed operand contracts the other dimension of the array it wraps.
const MatrixOperand = Union{
    TracedBlockScaledMatrix,
    Transpose{<:Any,<:TracedBlockScaledMatrix},
    Adjoint{<:Any,<:TracedBlockScaledMatrix},
}

lhs_operand(A::TracedBlockScaledMatrix) = (A, 2)
lhs_operand(A::Union{Transpose,Adjoint}) = (parent(A), 1)
rhs_operand(B::TracedBlockScaledVecOrMat) = (B, 1)
rhs_operand(B::Union{Transpose,Adjoint}) = (parent(B), 2)

function Base.:*(A::MatrixOperand, B::Union{MatrixOperand,TracedBlockScaledVector})
    size(A, 2) == size(B, 1) ||
        throw(DimensionMismatch("A has size $(size(A)), B has size $(size(B))"))
    (lhs, kl), (rhs, kr) = lhs_operand(A), rhs_operand(B)
    return Ops.scaled_dot(lhs, rhs; contracting_dimensions=([kl], [kr]))
end

end
