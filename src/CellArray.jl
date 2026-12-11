using StaticArrays, Adapt


## Constants

const _N        = 3
const B0        = 0
const Cell      = Union{Number, SArray, FieldArray}
const ArrayCell = Union{SArray, FieldArray}


## Types and constructors

"""
    CellArray{T<:Cell,N,B,T_array} <: AbstractArray{T,N} where Cell <: Union{Number, SArray, FieldArray}

`N`-dimensional array with elements of type `T`, where `T` are `Cells` of type Number, SArray or FieldArray. `B` defines the blocklength, which refers to the amount of values of a same `Cell` field that are stored contigously (`B=1` means array of struct like storage; `B=prod(dims)` means array struct of array like storage; `B=0` is an alias for `B=prod(dims)`, enabling better peformance thanks to more specialized dispatch). `T_array` defines the array type used for storage.

--------------------------------------------------------------------------------

    CellArray{T,N,B}(T_arraykind, undef, dims)
    CellArray{T,B}(T_arraykind, undef, dims)
    CellArray{T}(T_arraykind, undef, dims)

Construct an uninitialized `N`-dimensional `CellArray` containing `Cells` of type `T` which are stored in an array of kind `T_arraykind`.

!!! note "Performance note"
    Best performance on GPUs is in general obtained with `B=0` as set by default. `B=1` migth give better performance in certain cases. Other values of `B` do with the current implementation not lead to optimal performance on GPU.

See also: [`CPUCellArray`](@ref), [`CuCellArray`](@ref), [`ROCCellArray`](@ref)
"""
struct CellArray{T<:Cell,N,B,T_array<:AbstractArray{T_elem,_N} where {T_elem}} <: AbstractArray{T,N}
    data::T_array
    dims::NTuple{N,Int}

    function CellArray{T,N,B,T_array}(data::T_array, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_array<:AbstractArray{T_elem,_N}} where {T_elem}
        check_T(T)
        celldims = cellsize(T)
        blocklen = (B == 0) ? prod(dims) : B
        if (eltype(data) != eltype(T))                                               @IncoherentArgumentError("eltype(data) must match eltype(T).") end
        if (ndims(data) != _N)                                                       @ArgumentError("ndims(data) must be $_N.") end
        if (size(data) != (blocklen, prod(celldims), cld(prod(dims), blocklen))) @IncoherentArgumentError("size(data) must match (blocklen, prod(size(T), ceil(prod(dims)/blocklen)).") end
        new{T,N,B,T_array}(data, dims)
    end

    function CellArray{T,N,B}(data::T_array, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_array<:AbstractArray{T_elem,_N}} where {T_elem}
        CellArray{T,N,B,T_array}(data, dims)
    end

    function CellArray{T,N,B,T_array}(::Type{T_array}, ::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_array<:AbstractArray{T_elem,_N}} where {T_elem}
        check_T(T)
        if (T_elem != eltype(T)) @IncoherentArgumentError("T_elem must match eltype(T).") end
        celldims = cellsize(T)
        blocklen = (B == 0) ? prod(dims) : B
        data = T_array(undef, blocklen, prod(celldims), cld(prod(dims), blocklen))
        CellArray{T,N,B,T_array}(data, dims)
    end

    function CellArray{T,N,B,T_array}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_array<:AbstractArray{T_elem,_N}} where {T_elem}
        CellArray{T,N,B,T_array}(T_array, undef, dims)
    end

    function CellArray{T,N,B}(::Type{T_array}, ::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_array<:AbstractArray{T_elem,_N}} where {T_elem}
        CellArray{T,N,B,T_array}(T_array, undef, dims)
    end

    function CellArray{T,B}(::Type{T_array}, ::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_array<:AbstractArray{T_elem,_N}} where {T_elem}
        CellArray{T,N,B}(T_array, undef, dims)
    end

    function CellArray{T,N,B}(::Type{T_arraykind}, ::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_arraykind<:AbstractArray}
        CellArray{T,N,B}(T_arraykind{eltype(T),_N}, undef, dims)
    end

    function CellArray{T,B}(::Type{T_arraykind}, ::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,B,T_arraykind<:AbstractArray}
        CellArray{T,N,B}(T_arraykind, undef, dims)
    end

    function CellArray{T,B}(::Type{T_arraykind}, ::UndefInitializer, dims::Vararg{Int, N}) where {T<:Cell,N,B,T_arraykind<:AbstractArray}
        CellArray{T,B}(T_arraykind, undef, dims)
    end

    function CellArray{T}(::Type{T_arraykind}, ::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,T_arraykind<:AbstractArray}
        CellArray{T,B0}(T_arraykind, undef, dims)
    end

    function CellArray{T}(::Type{T_arraykind}, ::UndefInitializer, dims::Vararg{Int, N}) where {T<:Cell,N,T_arraykind<:AbstractArray}
        CellArray{T}(T_arraykind, undef, dims)
    end
end

Adapt.adapt_structure(to, A::CellArray{T,N,B,T_array}) where {T,N,B,T_array} = CellArray{T,N,B}(adapt(to, getfield(A, :data)), getfield(A, :dims))


"""
    CPUCellArray{T<:Cell,N,B,T_elem} <: AbstractArray{T,N} where Cell <: Union{Number, SArray, FieldArray}

`N`-dimensional CellArray with cells of type `T`, blocklength `B`, and `T_array` being an `Array` of element type `T_elem`: alias for `CellArray{T,N,B,Array{T_elem,CellArrays._N}}`.

--------------------------------------------------------------------------------

    CPUCellArray{T,B}(undef, dims)
    CPUCellArray{T}(undef, dims)

Construct an uninitialized `N`-dimensional `CellArray` containing `Cells` of type `T` which are stored in an array of kind `Array`.

See also: [`CellArray`](@ref), [`CuCellArray`](@ref), [`ROCCellArray`](@ref)
"""
const CPUCellArray{T,N,B,T_elem} = CellArray{T,N,B,Array{T_elem,_N}}

CPUCellArray{T,B}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N,B} = (check_T(T); CPUCellArray{T,N,B,eltype(T)}(undef, dims))
CPUCellArray{T,B}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:Cell,B,N} = CPUCellArray{T,B}(undef, dims)
CPUCellArray{T}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:Cell,N} = CPUCellArray{T,B0}(undef, dims)
CPUCellArray{T}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:Cell,N} = CPUCellArray{T}(undef, dims)

CPUCellArray(A::CellArray{T,N,B,T_array}) where {T,N,B,T_array} = CellArray{T,N,B}(Array(getfield(A, :data)), getfield(A, :dims))

# TODO: to be added for all kinds of CellArrays:
# CPUCellArray(A::AbstractArray{T,N}, B::Integer) where {T<:Cell,N} = ( C=CPUCellArray{T,B}(undef, N); C.=A; C )
# CPUCellArray(A::AbstractArray{T,N}) where {T<:Cell,N} = CPUCellArray(A, B0)


"""
    @define_CuCellArray

Define the following type alias and constructors in the caller module:

********************************************************************************
    CuCellArray{T<:Cell,N,B,T_elem} <: AbstractArray{T,N} where Cell <: Union{Number, SArray, FieldArray}

`N`-dimensional CellArray with cells of type `T`, blocklength `B`, and `T_array` being a `CuArray` of element type `T_elem`: alias for `CellArray{T,N,B,CuArray{T_elem,CellArrays._N,CUDA.DeviceMemory}}`.

--------------------------------------------------------------------------------

    CuCellArray{T,B}(undef, dims)
    CuCellArray{T}(undef, dims)

Construct an uninitialized `N`-dimensional `CellArray` containing `Cells` of type `T` which are stored in an array of kind `CuArray`.

See also: [`CellArray`](@ref), [`CPUCellArray`](@ref), [`ROCCellArray`](@ref)
********************************************************************************

!!! note "Avoiding unneeded dependencies"
    The type aliases and constructors for GPU `CellArray`s are provided via macros to avoid unneeded dependencies on the GPU packages in CellArrays.

See also: [`@define_ROCCellArray`](@ref)
"""
macro define_CuCellArray() esc(define_CuCellArray(__module__)) end

function define_CuCellArray(caller::Module)
    @eval caller import CUDA # NOTE: this is required for CUDA.@cuda to work (at least when running the unit tests), which is needed for the GPUCompiler bug workaround
    quote
        const CuCellArray{T,N,B,T_elem} = CellArrays.CellArray{T,N,B,CUDA.CuArray{T_elem,CellArrays._N,CUDA.DeviceMemory}}

        CuCellArray{T,B}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:CellArrays.Cell,N,B} = ( CellArrays.check_T(T); A = CuCellArray{T,N,B,CellArrays.eltype(T)}(undef, dims); f(A)=(CellArrays.plain_flat(A); CellArrays.plain_arrayflat(A); return); if (B in (0,1)) CUDA.@cuda launch=false f(A) end; A )
        CuCellArray{T,B}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:CellArrays.Cell,N,B} = CuCellArray{T,B}(undef, dims)
        CuCellArray{T}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:CellArrays.Cell,N} = CuCellArray{T,CellArrays.B0}(undef, dims)
        CuCellArray{T}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:CellArrays.Cell,N} = CuCellArray{T}(undef, dims)

        CuCellArray(A::CellArrays.CellArray{T,N,B,T_array}) where {T,N,B,T_array} = (A = CellArrays.CellArray{T,N,B}(CUDA.CuArray(getfield(A, :data)), getfield(A, :dims)); f(A)=(CellArrays.plain_flat(A); CellArrays.plain_arrayflat(A); return); if (B in (0,1)) CUDA.@cuda launch=false f(A) end; A)

        Base.show(io::IO, A::CuCellArray) = Base.show(io, CellArrays.CPUCellArray(A))
        Base.show(io::IO, ::MIME"text/plain", A::CuCellArray{T,N,B}) where {T,N,B} = ( println(io, "$(length(A))-element CuCellArray{$T, $N, $B, $(CellArrays.eltype(T))}:");  Base.print_array(io, CellArrays.CPUCellArray(A)) )

        # Vectorized cell access for B=1 (array of structs): a cell is contiguous in memory, so loading/storing it as one
        # LLVM vector lets the backend emit 16-byte vector memory instructions (e.g. ld.global.v2.f64), which the scalar
        # per-element path never does; measured +18% throughput for 4x4 Float64 cells. Requires a cell size that is a
        # multiple of 16 bytes and a 16-byte aligned storage pointer (CUDA allocations are 256-byte aligned; derived
        # arrays might not be), else the scalar path is taken.
        @inline function Base.getindex(A::CellArrays.CellArray{T,N,1,CUDA.CuDeviceArray{T_el,CellArrays._N,Addr}}, i::Int) where {T<:CellArrays.ArrayCell,N,T_el,Addr}
            @boundscheck checkbounds(A, i)
            data = getfield(A, :data)
            L = CellArrays.celllength(T)
            if (L*sizeof(T_el)) % 16 == 0 && UInt(pointer(data)) % 16 == 0
                v = unsafe_load(reinterpret(Core.LLVMPtr{NTuple{L,VecElement{T_el}},Addr}, pointer(data)) + (i-1)*L*sizeof(T_el), 1, Val(16))
                return T(ntuple(j -> v[j].value, Val(L)))
            else
                return T(@inbounds(data[CellArrays.dataindex(Val(1), data, i, j)]) for j=1:L)
            end
        end
        @inline function Base.setindex!(A::CellArrays.CellArray{T,N,1,CUDA.CuDeviceArray{T_el,CellArrays._N,Addr}}, X::T, i::Int) where {T<:CellArrays.ArrayCell,N,T_el,Addr}
            @boundscheck checkbounds(A, i)
            data = getfield(A, :data)
            L = CellArrays.celllength(T)
            if (L*sizeof(T_el)) % 16 == 0 && UInt(pointer(data)) % 16 == 0
                unsafe_store!(reinterpret(Core.LLVMPtr{NTuple{L,VecElement{T_el}},Addr}, pointer(data)) + (i-1)*L*sizeof(T_el), ntuple(j -> VecElement(X[j]), Val(L)), 1, Val(16))
            else
                @inbounds for j=1:L
                    data[CellArrays.dataindex(Val(1), data, i, j)] = X[j]
                end
            end
            return
        end

        # Field access for device-side CellArrays (see `CellArrays.FieldView`).
        Base.@constprop :aggressive @inline Base.getproperty(A::CellArrays.CellArray{T,N,B,CUDA.CuDeviceArray{T_el,CellArrays._N,Addr}}, fieldname::Symbol) where {T<:CellArrays.FieldArray,N,B,T_el,Addr} = CellArrays.device_getproperty(A, fieldname)
    end
end

"""
    @define_ROCCellArray

Define the following type alias and constructors in the caller module:

********************************************************************************
    ROCCellArray{T<:Cell,N,B,T_elem} <: AbstractArray{T,N} where Cell <: Union{Number, SArray, FieldArray}

`N`-dimensional CellArray with cells of type `T`, blocklength `B`, and `T_array` being a `ROCArray` of element type `T_elem`: alias for `CellArray{T,N,B,ROCArray{T_elem,CellArrays._N}}`.

--------------------------------------------------------------------------------

    ROCCellArray{T,B}(undef, dims)
    ROCCellArray{T}(undef, dims)

Construct an uninitialized `N`-dimensional `CellArray` containing `Cells` of type `T` which are stored in an array of kind `ROCArray`.

See also: [`CellArray`](@ref), [`CPUCellArray`](@ref), [`CuCellArray`](@ref)
********************************************************************************

!!! note "Avoiding unneeded dependencies"
    The type aliases and constructors for GPU `CellArray`s are provided via macros to avoid unneeded dependencies on the GPU packages in CellArrays.

See also: [`@define_CuCellArray`](@ref)
"""
macro define_ROCCellArray() esc(define_ROCCellArray(__module__)) end

function define_ROCCellArray(caller::Module)
    @eval caller import AMDGPU # NOTE: this is required for AMDGPU.@roc to work (at least when running the unit tests), which is needed for the GPUCompiler bug workaround
    quote
        const ROCCellArray{T,N,B,T_elem} = CellArrays.CellArray{T,N,B,AMDGPU.ROCArray{T_elem,CellArrays._N}} # TODO: ,AMDGPU.Runtime.Mem.HIPBuffer should be added here later. The moment it has no impact (and would require adaption of the unit tests).
        const ROCDeviceCellArray{T,N,B,T_elem} = CellArrays.CellArray{T,N,B,AMDGPU.ROCDeviceArray{T_elem,CellArrays._N,AMDGPU.Runtime.Mem.HIPBuffer}}
        
        ROCCellArray{T,B}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:CellArrays.Cell,N,B} = ( CellArrays.check_T(T); A = ROCCellArray{T,N,B,CellArrays.eltype(T)}(undef, dims); A ) # TODO: Once reshape is implemented in AMDGPU, the workaround can be applied as well: f(A)=(CellArrays.plain_flat(A); CellArrays.plain_arrayflat(A); return); if (B in (0,1)) AMDGPU.@roc launch=false f(A) end; A )
        ROCCellArray{T,B}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:CellArrays.Cell,N,B} = ROCCellArray{T,B}(undef, dims)
        ROCCellArray{T}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:CellArrays.Cell,N} = ROCCellArray{T,CellArrays.B0}(undef, dims)
        ROCCellArray{T}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:CellArrays.Cell,N} = ROCCellArray{T}(undef, dims)

        ROCCellArray(A::CellArrays.CellArray{T,N,B,T_array}) where {T,N,B,T_array} = ( A = CellArrays.CellArray{T,N,B}(AMDGPU.ROCArray(getfield(A, :data)), getfield(A, :dims)); A ) # TODO: Once reshape is implemented in AMDGPU, the workaround can be applied as well: f(A)=(CellArrays.plain_flat(A); CellArrays.plain_arrayflat(A); return); if (B in (0,1)) AMDGPU.@roc launch=false f(A) end; A )

        Base.show(io::IO, A::ROCCellArray) = Base.show(io, CellArrays.CPUCellArray(A))
        Base.show(io::IO, ::MIME"text/plain", A::ROCCellArray{T,N,B}) where {T,N,B} = ( println(io, "$(length(A))-element ROCCellArray{$T, $N, $B, $(CellArrays.eltype(T))}:");  Base.print_array(io, CellArrays.CPUCellArray(A)) )

        Base.@constprop :aggressive @inline Base.getproperty(A::ROCDeviceCellArray{T,N,B,T_elem}, fieldname::Symbol) where {T<:CellArrays.FieldArray,N,B,T_elem} = CellArrays.device_getproperty(A, fieldname)
    end
end

"""
    @define_MtlCellArray

Define the following type alias and constructors in the caller module:

********************************************************************************
    MtlCellArray{T<:Cell,N,B,T_elem} <: AbstractArray{T,N} where Cell <: Union{Number, SArray, FieldArray}

`N`-dimensional CellArray with cells of type `T`, blocklength `B`, and `T_array` being a `MtlArray` of element type `T_elem`: alias for `CellArray{T,N,B,MtlArray{T_elem,CellArrays._N}}`.

--------------------------------------------------------------------------------

    MtlCellArray{T,B}(undef, dims)
    MtlCellArray{T}(undef, dims)

Construct an uninitialized `N`-dimensional `CellArray` containing `Cells` of type `T` which are stored in an array of kind `MtlArray`.

See also: [`CellArray`](@ref), [`CPUCellArray`](@ref), [`CuCellArray`](@ref), [`ROCCellArray`](@ref)
********************************************************************************

!!! note "Avoiding unneeded dependencies"
    The type aliases and constructors for GPU `CellArray`s are provided via macros to avoid unneeded dependencies on the GPU packages in CellArrays.

See also: [`@define_CuCellArray`](@ref), [`@define_ROCCellArray`](@ref)
"""
macro define_MtlCellArray() esc(define_MtlCellArray(__module__)) end

function define_MtlCellArray(caller::Module)
    @eval caller import Metal # NOTE: this is required for Metal.@metal to work (at least when running the unit tests), which is needed for the GPUCompiler bug workaround
    quote
        const MtlCellArray{T,N,B,T_elem} = CellArrays.CellArray{T,N,B,Metal.MtlArray{T_elem,CellArrays._N}}
        const MtlDeviceCellArray{T,N,B,T_elem} = CellArrays.CellArray{T,N,B,Metal.MtlDeviceArray{T_elem,CellArrays._N}}

        MtlCellArray{T,B}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:CellArrays.Cell,N,B} = ( CellArrays.check_T(T); A = MtlCellArray{T,N,B,CellArrays.eltype(T)}(undef, dims); A) #workaround: f(A)=(CellArrays.plain_flat(A); CellArrays.plain_arrayflat(A); return); if (B in (0,1)) Metal.@metal launch=false f(A) end; A )
        MtlCellArray{T,B}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:CellArrays.Cell,N,B} = MtlCellArray{T,B}(undef, dims)
        MtlCellArray{T}(::UndefInitializer, dims::NTuple{N,Int}) where {T<:CellArrays.Cell,N} = MtlCellArray{T,CellArrays.B0}(undef, dims)
        MtlCellArray{T}(::UndefInitializer, dims::Vararg{Int, N}) where {T<:CellArrays.Cell,N} = MtlCellArray{T}(undef, dims)

        MtlCellArray(A::CellArrays.CellArray{T,N,B,T_array}) where {T,N,B,T_array} = ( A = CellArrays.CellArray{T,N,B}(Metal.MtlArray(getfield(A, :data)), getfield(A, :dims)); A) #workaround: f(A)=(CellArrays.plain_flat(A); CellArrays.plain_arrayflat(A); return); if (B in (0,1)) Metal.@metal launch=false f(A) end; A )

        Base.show(io::IO, A::MtlCellArray) = Base.show(io, CellArrays.CPUCellArray(A))
        Base.show(io::IO, ::MIME"text/plain", A::MtlCellArray{T,N,B}) where {T,N,B} = ( println(io, "$(length(A))-element MtlCellArray{$T, $N, $B, $(CellArrays.eltype(T))}:");  Base.print_array(io, CellArrays.CPUCellArray(A)) )

        Base.@constprop :aggressive @inline Base.getproperty(A::MtlDeviceCellArray{T,N,B,T_elem}, fieldname::Symbol) where {T<:CellArrays.FieldArray,N,B,T_elem} = CellArrays.device_getproperty(A, fieldname)
    end
end


## AbstractArray methods

@inline Base.IndexStyle(::Type{<:CellArray}) = IndexLinear()
@inline Base.size(A::CellArray)              = getfield(A, :dims)


@inline function Base.similar(A::CellArray{T0,N0,B,T_array0}, ::Type{T}, dims::NTuple{N,Int}) where {T0,N0,B,T_array0,T<:Cell,N}
    check_T(T)
    T_array = typeof(similar(getfield(A, :data), eltype(T), ntuple(i -> 0, _N))) # Note: an alternative would have been in the past (this misses however the CUDA.DeviceMemory argument if T_arraykind is CuArray): T_arraykind = Base.typename(T_array0).wrapper; CellArray{T,N,B}(T_arraykind{eltype(T),_N}, undef, dims)
    CellArray{T,N,B}(T_array, undef, dims)
end


@inline function Base.fill!(A::CellArray{T,N,B,T_array}, x) where {T<:Number,N,B,T_array}
    cell = convert(T, x)
    getfield(A, :data)[:, 1, :] .= cell
    return A
end

@inline function Base.fill!(A::CellArray{T,N,B,T_array}, X) where {T<:ArrayCell,N,B,T_array}
    cell = convert(T, X)
    for j=1:celllength(T)
        getfield(A, :data)[:, j, :] .= cell[j]
    end
    return A
end


# Linear index into the storage `data` (of size `(blocklen, celllength, nblocks)`) of value `j` of cell `i`, for blocklength parameter `B`.
@inline dataindex(::Val{0}, data, i::Int, j::Int)           = Base._to_linear_index(data, i, j, 1)
@inline dataindex(::Val{1}, data, i::Int, j::Int)           = Base._to_linear_index(data, 1, j, i)
@inline dataindex(::Val{B}, data, i::Int, j::Int) where {B} = Base._to_linear_index(data, (i-1)%B+1, j, (i-1)÷B+1)

# NOTE: `getfield` is used instead of `A.data`/`A.dims` throughout the package, because `getproperty` is overloaded for
# FieldArray cells, and routing the internal accesses through it creates an inference cycle that makes `field`,
# `getproperty` and everything they call infer as `Any`.
@inline function Base.getindex(A::CellArray{T,N,B}, i::Int) where {T<:Number,N,B}
    @boundscheck checkbounds(A, i)
    data = getfield(A, :data)
    @inbounds T(data[dataindex(Val(B), data, i, 1)])
end

@inline function Base.setindex!(A::CellArray{T,N,B}, x::Number, i::Int) where {T<:Number,N,B}
    @boundscheck checkbounds(A, i)
    data = getfield(A, :data)
    @inbounds data[dataindex(Val(B), data, i, 1)] = x
    return
end

@inline function Base.getindex(A::CellArray{T,N,B}, i::Int) where {T<:ArrayCell,N,B}
    @boundscheck checkbounds(A, i)
    data = getfield(A, :data)
    T(@inbounds(data[dataindex(Val(B), data, i, j)]) for j=1:celllength(T)) # NOTE: the same fails on GPU if convert is used.
end

@inline function Base.setindex!(A::CellArray{T,N,B}, X::T, i::Int) where {T<:ArrayCell,N,B}
    @boundscheck checkbounds(A, i)
    data = getfield(A, :data)
    @inbounds for j=1:celllength(T)
        data[dataindex(Val(B), data, i, j)] = X[j]
    end
    return
end

@inline function Base.getindex(A::CPUCellArray{T,N,1,T_elem}, i::Int) where {T<:ArrayCell,N,T_elem}
    getindex(reinterpret(reshape, T, view(getfield(A, :data)::Array{T_elem,_N},1,:,:)), i)  # NOTE: reinterpret is not implemented for CUDA device arrays, i.e. for usage in kernels
end

@inline function Base.setindex!(A::CPUCellArray{T,N,1,T_elem}, X::T, i::Int) where {T<:ArrayCell,N,T_elem}
    setindex!(reinterpret(reshape, T, view(getfield(A, :data)::Array{T_elem,_N},1,:,:)), X ,i)   # NOTE: reinterpret is not implemented for CUDA device arrays, i.e. for usage in kernels
    return
end


## Array operation overloading

Base.:(==)(A::CellArray{T1,N1,B1}, B::CellArray{T2,N2,B2}) where {T1,N1,B1,T2,N2,B2} = (size(A) == size(B)) && (blocklength(A) == blocklength(B) ? all(getfield(A, :data) .== getfield(B, :data)) : invoke(==, Tuple{AbstractArray,AbstractArray}, A, B)) # NOTE: for some reason the following does not work robustly: getfield(A, :data) == B.data
# TODO: Comparison "<" does not work for integers:
# Base.:(<)(A::CellArray, B::CellArray)  = all(A.data .< B.data)


## CellArray properties

@inline Base.getproperty(A::CellArray{T,N,B,T_array}, fieldname::Symbol) where {T<:FieldArray,N,B,T_array} = getproperty(A, Val(fieldname))

@inline Base.getproperty(A::CellArray{T,N,B,T_array}, ::Val{:data}) where {T<:FieldArray{N2,T2,D},N,B,T_array} where {N2,T2,D} = getfield(A, :data)
@inline Base.getproperty(A::CellArray{T,N,B,T_array}, ::Val{:dims}) where {T<:FieldArray{N2,T2,D},N,B,T_array} where {N2,T2,D} = getfield(A, :dims)

@inline @generated function Base.getproperty(A::CellArray{T,N,B,T_array}, ::Val{fieldname}) where {T<:FieldArray{N2,T2,D},N,B,T_array,fieldname} where {N2,T2,D}
    names   = SArray{N2}(fieldnames(T))
    indices = Tuple(findfirst(x->x===fieldname, names))
    return :(field(A, $(indices)))
end


## API FUNCTIONS

"""
    cellsize(A)
    cellsize(A, dim)
    cellsize(T)

Return a tuple containing the dimensions of the cells of `A` (or of cell type `T`) or return only a specific dimension, specified by `dim`.
"""
@inline cellsize(::Type{T}) where {T<:Number}    = (1,)
@inline cellsize(::Type{T}) where {T<:ArrayCell} = size(T)
@inline cellsize(A::AbstractArray)               = cellsize(eltype(A))
@inline cellsize(A::AbstractArray, dim::Int)     = cellsize(A)[dim]


"""
    celllength(A)
    celllength(T)

Return the cell length of CellArray `A` (or of cell type `T`).
"""
@inline celllength(::Type{T}) where {T} = prod(cellsize(T))
@inline celllength(A::AbstractArray)    = celllength(eltype(A))


"""
    blocklength(A)

Return the blocklength of CellArray `A`.
"""
@inline blocklength(A::CellArray{T,N,0,T_array}) where {T,N,  T_array} = prod(getfield(A, :dims))
@inline blocklength(A::CellArray{T,N,1,T_array}) where {T,N,  T_array} = 1
@inline blocklength(A::CellArray{T,N,B,T_array}) where {T,N,B,T_array} = B


"""
    field(A, indices)
    field(A, fieldname)

Return an array view of the field of CellArray `A` designated with `indices` or `fieldname` (modifying the view will modify `A`). The view's dimensionality and size are equal to `A`'s. The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.

## Arguments
- `indices::Int|NTuple{N,Int}`: the `indices` that designate the field in accordance with `A`'s cell type (flat indexing is supported for multi dimensional cells).
- `fieldname::Symbol`: the `fieldname` that designates the field in accordance with `A`'s cell type.
"""
@inline field(A::CellArray{T,N,0,T_array}, index::Tuple{Int})                        where {T<:ArrayCell,N,  T_array}   = reshape(view(plain_flat(A),               :,   index...), size(A))
@inline field(A::CellArray{T,N,0,T_array}, indices::NTuple{M,Int})                   where {T<:ArrayCell,N,  T_array,M} = reshape(view(plain_arrayflat(A),          :, indices...), size(A))
@inline field(A::CellArray{T,N,1,T_array}, index::Tuple{Int})                        where {T<:ArrayCell,N,  T_array}   = reshape(view(plain_flat(A),        index...,          :), size(A))
@inline field(A::CellArray{T,N,1,T_array}, indices::NTuple{M,Int})                   where {T<:ArrayCell,N,  T_array,M} = reshape(view(plain_arrayflat(A), indices...,          :), size(A))
@inline field(A::CellArray{T,N,B,T_array}, indices::Union{Tuple{Int},NTuple{M,Int}}) where {T<:ArrayCell,N,B,T_array,M} = @ArgumentError("the operation is not supported if parameter `B` of `A` is neither `0` nor `1`.")
@inline field(A::CellArray{T}, indices::NTuple{M,Int})                               where {T<:Number,M}                = A
@inline field(A::CellArray{T,N,B,T_array}, fieldname::Symbol)                        where {T<:FieldArray,N,B,T_array}  = getproperty(A, fieldname)
@inline field(A::CellArray, indices::Vararg{Int, N})                                 where {N}                          = field(A, indices)


## Device-side field views

# `field`/`getproperty` on the host return `reshape(view(A.data, ...))`, which does not compile inside GPU kernels
# (`view` of a device array falls back to `SubArray`, whose `reshape` calls host-only code). Inside kernels, a field
# is instead accessed through this view, which indexes `A.data` directly with the same layout arithmetic as
# `getindex(::CellArray, i)`, and therefore is correct for any blocklength `B` and any device array type.
struct FieldView{T,N,B,T_array} <: AbstractArray{T,N}
    data::T_array
    dims::NTuple{N,Int}
    k::Int  # flat index of the field within the cell
end

@inline Base.IndexStyle(::Type{<:FieldView}) = IndexLinear()
@inline Base.size(V::FieldView)              = V.dims

@inline Base.getindex(V::FieldView{T,N,B}, i::Int) where {T,N,B}     = (@boundscheck checkbounds(V, i); @inbounds V.data[dataindex(Val(B), V.data, i, V.k)])
@inline Base.setindex!(V::FieldView{T,N,B}, x, i::Int) where {T,N,B} = (@boundscheck checkbounds(V, i); @inbounds V.data[dataindex(Val(B), V.data, i, V.k)] = x; return)

# `fieldname` is a literal at the call site (`A.yxxx`), so with `@constprop :aggressive` the `findfirst` over the
# fixed-length `fieldnames(T)` tuple folds to a constant `k` inside kernels (a `@generated` method via `Val(fieldname)` is
# not reliably folded there and yields a dynamically dispatched return).
Base.@constprop :aggressive @inline function device_getproperty(A::CellArray{T,N,B,T_array}, fieldname::Symbol) where {T<:FieldArray,N,B,T_array}
    (fieldname === :data || fieldname === :dims) && return getfield(A, fieldname)
    k = findfirst(==(fieldname), fieldnames(T))
    return FieldView{eltype(T),N,B,T_array}(getfield(A, :data), getfield(A, :dims), k)
end


## Helper functions

# NOTE: the following function could be provided in public API:
# """
#     plain(A)
#
# Return a plain `N`-dimensional array view of CellArray `A` (modifying the view will modify `A`), where `N` is the sum of the dimensionalities of `A` and the cell type of `A`. The view's dimensions are `(size(A)..., cellsize(A)...)` if parameter `B` of `A` is `0`, and `(cellsize(A)..., size(A)...)` if parameter `B` of `A` is `1`. The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.
#
# """
# @inline plain(A::CellArray{T,N,0,T_array}) where {T,N,  T_array} = reshape(A.data, (size(A)..., cellsize(A)...))
# @inline plain(A::CellArray{T,N,1,T_array}) where {T,N,  T_array} = reshape(A.data, (cellsize(A)..., size(A)...))
# @inline plain(A::CellArray{T,N,B,T_array}) where {T,N,B,T_array} = @ArgumentError("The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.")

# """
#     plain_arrayflat(A)
#
# Return a plain `N`-dimensional array view of CellArray `A` with flat array indexing (modifying the view will modify `A`), where `N` is the sum of the length of `A` and the dimensionalities of the cell type of `A`. The view's dimensions are `(length(A), cellsize(A)...)` if parameter `B` of `A` is `0`, and `(cellsize(A)..., length(A))` if parameter `B` of `A` is `1`. The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.
#
# """
@inline plain_arrayflat(A::CellArray{T,N,0,T_array}) where {T,N,  T_array} = reshape(getfield(A, :data), (length(A), cellsize(A)...))
@inline plain_arrayflat(A::CellArray{T,N,1,T_array}) where {T,N,  T_array} = reshape(getfield(A, :data), (cellsize(A)..., length(A)))
@inline plain_arrayflat(A::CellArray{T,N,B,T_array}) where {T,N,B,T_array} = @ArgumentError("The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.")

# NOTE: the following function could be provided in public API:
# """
#     plain_cellflat(A)
#
# Return a plain `N`-dimensional array view of CellArray `A` with flat cell indexing (modifying the view will modify `A`), where `N` is the sum of the dimensionalities of `A` and the length of the cell type of `A`. The view's dimensions are `(size(A)..., celllength(A))` if parameter `B` of `A` is `0`, and `(celllength(A), size(A)...)` if parameter `B` of `A` is `1`. The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.
#
# """
# @inline plain_cellflat(A::CellArray{T,N,0,T_array}) where {T,N,  T_array} = reshape(A.data, (size(A)..., celllength(A)))
# @inline plain_cellflat(A::CellArray{T,N,1,T_array}) where {T,N,  T_array} = reshape(A.data, (celllength(A), size(A)...))
# @inline plain_cellflat(A::CellArray{T,N,B,T_array}) where {T,N,B,T_array} = @ArgumentError("The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.")

# """
#     plain_flat(A)
#
# Return a plain `N`-dimensional array view of CellArray `A` with flat array and cell indexing (modifying the view will modify `A`), where `N` is the sum of the length of `A` and the length of the cell type of `A`. The view's dimensions are `(length(A), celllength(A))` if parameter `B` of `A` is `0`, and `(celllength(A), length(A))` if parameter `B` of `A` is `1`. The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.
#
# """
@inline plain_flat(A::CellArray{T,N,0,T_array}) where {T,N,  T_array} = reshape(getfield(A, :data), (length(A), celllength(A)))
@inline plain_flat(A::CellArray{T,N,1,T_array}) where {T,N,  T_array} = reshape(getfield(A, :data), (celllength(A), length(A)))
@inline plain_flat(A::CellArray{T,N,B,T_array}) where {T,N,B,T_array} = @ArgumentError("The operation is not supported if parameter `B` of `A` is neither `0` nor `1`.")


function check_T(::Type{T}) where {T}
    if !isbitstype(T) @ArgumentError("the celltype, `T`, must be a bitstype.") end # Note: This test is required as FieldArray can be mutable and thus not bitstype (and ismutable() is for values not types...). The following tests would currently not be required as the current definition of the Cell type implies the tests to succeed.
    if !hasmethod(size, Tuple{Type{T}}) @ArgumentError("for the celltype, `T`, the following method must be defined: `@inline Base.size(T::Type{<:T}, args...)`") end
    if !hasmethod(eltype, Tuple{Type{T}}) @ArgumentError("for the celltype, `T`, the following method must be defined: `@inline Base.eltype(T::Type{<:T})`") end
    if !hasmethod(getindex, Tuple{Type{T}}) @ArgumentError("for the celltype, `T`, the following method must be defined: `@inline Base.getindex(X::T, i::Int)`") end
end

check_T(::Type{T}) where {T<:Number} = return
