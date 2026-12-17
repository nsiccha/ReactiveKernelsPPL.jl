# Whether an AD backend can run a generated program.
#
# A generated program takes its packed point, and computes its parameters, as
# `Float64` (`unconstrained::AbstractVector{Float64}`), and ReactiveKernels
# checks a declared argument type at every call. A backend that differentiates
# by calling the program with numbers of its own, such as dual or tracked
# numbers, therefore cannot run one: preparation would succeed and the first
# gradient call would throw a `MethodError` of that internal check. A
# preparation asks beforehand, by differentiating a function that takes only
# such a point. The backend itself shows which numbers it calls with, so no
# list of backends is kept here.
_float64_point_sum(u::AbstractVector{Float64}) = sum(u)

# The type of the numbers `backend` calls a function with where that is not
# `Float64`, else `nothing`. Any other error is the backend's own, such as a
# package that is not loaded; the preparation that follows reports it.
_backend_number_type(::ReactiveKernels.DifferentiationInterface.AutoEnzyme) = nothing
function _backend_number_type(backend)
    try
        Base.invokelatest(ReactiveKernels.DifferentiationInterface.gradient,
            _float64_point_sum, backend, [1.0])
    catch err
        err isa InterruptException && rethrow()
        if err isa MethodError && err.f === _float64_point_sum
            T = eltype(first(err.args))
            return T isa Union ? T : Base.typename(T).wrapper
        end
    end
    return nothing
end

# Refuse a backend that cannot run a generated program, in the name of the
# function the caller used. A second-order backend runs both of its parts.
_check_gradient_backend(caller::Symbol, backend) = nothing
function _check_gradient_backend(caller::Symbol,
        backend::ReactiveKernels.DifferentiationInterface.SecondOrder)
    _check_gradient_backend(caller, ReactiveKernels.DifferentiationInterface.outer(backend))
    _check_gradient_backend(caller, ReactiveKernels.DifferentiationInterface.inner(backend))
end
function _check_gradient_backend(caller::Symbol,
        backend::ReactiveKernels.DifferentiationInterface.AbstractADType)
    T = _backend_number_type(backend)
    T === nothing && return nothing
    throw(ArgumentError("$caller: `$(repr(backend))` differentiates by calling the " *
        "program with numbers of its own ($T), and a generated program takes a packed " *
        "point of Float64 values only. Pass `AutoEnzyme(; mode = Enzyme.Reverse)`. To " *
        "check its gradient independently, prepare a second one with " *
        "`AutoEnzyme(; mode = Enzyme.Forward)`, or compare with finite differences of " *
        "the density."))
end
