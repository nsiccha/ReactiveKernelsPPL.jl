module LoweringWorkload
using ReactiveKernels, ReactiveKernelsPPL

# A builder retains its own definitions separately from the lowering cache.
const DEFINITIONS = Core.eval(@__MODULE__, Expr(:module, true, gensym(:FittedModel), Expr(:block)))
Core.eval(DEFINITIONS, :(using ReactiveKernels, ReactiveKernelsPPL))
Core.eval(DEFINITIONS, :(ReactiveKernels.@kernel fitmean(v) = sum(v) / length(v)))
Core.eval(DEFINITIONS, :(ReactiveKernelsPPL.@rkppl regression(X, n) = begin
    beta[1:n] .~ Normal.(0, 1)
    return X * beta
end))
const SOURCE = quote
    center = fitmean(x_fit)
    z = x .- center
    X = hcat(ones(length(x)), z)
    mu ~ regression(X, 2)
    y .~ Normal.(mu, 1)
end
const CACHE = LoweringCache()
const IN_IMAGE = ccall(:jl_generating_output, Cint, ()) != 0

function fitted(xs)
    training = (; x_fit=xs, x=xs, y=zeros(length(xs)))
    plan = lower_rkppl(SOURCE, training; mod=DEFINITIONS, conditioned=(:y,))
    return frozen_values(bind_data(plan, training), :center)
end
lower(design, frozen; cache=CACHE) =
    lower_rkppl(SOURCE, design; mod=DEFINITIONS, conditioned=(:y,), frozen, cache)

# A builder can also emit a plain helper into its module and call it.
Core.eval(DEFINITIONS, :(offset_of(scale) = 2scale))
const HELPER_SOURCE = quote
    c = offset_of(scale)
    a ~ Normal(0, 1)
    mu = a .+ (x .- c)
    y .~ Normal.(mu, 1)
end
const HELPER_CACHE = LoweringCache()
const HELPER_BUILDS = KernelBuildCache()
lower_helper(design; cache=HELPER_CACHE) =
    lower_rkppl(HELPER_SOURCE, design; mod=DEFINITIONS, conditioned=(:y,), cache)

@kernel clipped(x::Float64) = begin
    z::Float64 = x + 1
    return z
end
const CHILD_REVISION = kernel_revision(clipped)
adjust(x) = 2x
center(xs) = sum(xs) / length(xs)
const BUILDS = KernelBuildCache()
const CAPTURED_BUILDS = KernelBuildCache()
const SUBMODEL_BUILDS = KernelBuildCache()
const INTERVAL_BUILDS = KernelBuildCache()
function interval_plan(data)
    source = quote
        p ~ Uniform(lo, hi)
        sums = cumsum(vcat(p, p))
        @plate for i in eachindex(group)
            mu[i] = clipped(sums[group[i]])
        end
        y .~ Normal.(mu, 1)
    end
    bind_data(lower_rkppl(source, data; mod=@__MODULE__, conditioned=(:y,)), data)
end
const CHILD_MODEL = quote
    avg = center(x_fit)
    a ~ Normal(avg, 1)
    s ~ Exponential(1)
    offset = clipped(a)
    shift = adjust(offset)
    mu = shift .+ x
    y .~ Normal.(mu, s)
end

function child_plan(xs, design)
    train = (; x=xs, x_fit=xs, y=copy(xs))
    lower(d; kwargs...) = lower_rkppl(CHILD_MODEL, d; mod=@__MODULE__, conditioned=(:y,), kwargs...)
    fit = frozen_values(bind_data(lower(train), train), :avg)
    bind_data(lower(design; frozen=fit), design)
end

# A helper the package builds once. Its type holds its argument names, its
# default's flag and a hash of its source.
const SCALED = compile_helper(:(scaled(v; by=half) = by * v); mod=@__MODULE__, bindings=(; half=0.5))

# Neither the data-only call nor the parameter calls need a global name. The
# plate's cell calls its child inside an expression.
function captured_plan(data)
    shift = KernelSpec(:(wrapped(a) = inner(a)); mod=@__MODULE__, bindings=(; inner=clipped))
    model = RKPPLModel(quote
        avg = fitted_mean(x)
        a ~ Normal(0, 1)
        offset = shift(a)
        @plate for i in eachindex(x)
            mu[i] = scaled(offset + shift(a)) + (x[i] - avg)
        end
        y .~ Normal.(mu, 1)
    end; mod=@__MODULE__, bindings=(; fitted_mean=DEFINITIONS.fitmean, scaled=SCALED, shift))
    bind_data(lower_rkppl(model, data; conditioned=(:y,)), data)
end

# Only the cache and program definitions survive the workload.
if IN_IMAGE
    let design = (; x=[1., 0.], y=zeros(2))
        helper = (; x=[1., 0.], scale=1.0, y=zeros(2))
        build_kernel(bind_data(lower_helper(helper), helper); cache=HELPER_BUILDS)
        submodel = bind_data(lower(design, fitted([0., 1., 2.])), design)
        build_kernel(submodel; cache=SUBMODEL_BUILDS)
        build_kernel(child_plan([0., 1., 2.], design); cache=BUILDS)
        build_kernel(captured_plan(design); cache=CAPTURED_BUILDS)
        data = (; lo=0., hi=1., group=[1, 2], y=[0.1, 0.2])
        build_kernel(interval_plan(data); cache=INTERVAL_BUILDS)
    end
end
end
