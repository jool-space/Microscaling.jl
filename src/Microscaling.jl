module Microscaling

using Republic

@reexport using Microfloats:
    Microfloat,
    Float8_E4M3FN, Float8_E5M2,   # MXFP8
    Float6_E2M3FN, Float6_E3M2FN, # MXFP6
    Float4_E2M1FN,                # MXFP4
    Float8_E8M0FNU                # MX scale

@reexport using BitPacking:
    Narrow, bitwidth,
    NarrowArray, NarrowVector, NarrowMatrix

include("blockscaling.jl")
export BlockScaledArray, BlockScaledVector, BlockScaledMatrix
public elements, scales
public block_size, spans_dim, scale_type, element_type

include("swizzle.jl")
export SwizzledArray, swizzle, swizzle!
export F8_4x128Array, f8_4x128
public SWIZZLES, ArrowPattern, padded_size

# deprecated aliases (the layout's former CUTLASS-derived name)
Base.@deprecate_binding Sm1xxArray F8_4x128Array
Base.@deprecate sm1xx(x::AbstractArray) f8_4x128(x)
export Sm1xxArray, sm1xx

# deprecated aliases (block-scaled is two words)
Base.@deprecate_binding BlockscaledArray BlockScaledArray
Base.@deprecate_binding BlockscaledVector BlockScaledVector
Base.@deprecate_binding BlockscaledMatrix BlockScaledMatrix
export BlockscaledArray, BlockscaledVector, BlockscaledMatrix

end
