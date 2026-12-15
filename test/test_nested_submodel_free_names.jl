module NestedSubmodelFreeNameTests
using ReactiveKernelsPPL, Distributions, Test

# §12: a free name in a submodel body resolves in its caller. For a nested
# call that is the enclosing call's arguments and locals first, then outward
# through every enclosing call to the model, as a Julia closure reads the
# scopes around it. Each free-read model here must lower to the same
# coordinates and density as its twin that passes the value as an argument.

@rkppl inner_free(n) = begin
    rho = exp(w)
    b[1:n] .~ Normal.(0, rho)
    return sum(b)
end
@rkppl outer_free(n) = begin
    w ~ Normal(0, 1)
    v ~ inner_free(n)
    return v
end
@rkppl inner_arg(n, w) = begin
    rho = exp(w)
    b[1:n] .~ Normal.(0, rho)
    return sum(b)
end
@rkppl outer_arg(n) = begin
    w ~ Normal(0, 1)
    v ~ inner_arg(n, w)
    return v
end

@rkppl inner_free_scalar() = begin
    rho = exp(w)
    b ~ Normal(0, rho)
    return b
end
@rkppl outer_free_scalar() = begin
    w ~ Normal(0, 1)
    v ~ inner_free_scalar()
    return v
end
@rkppl inner_arg_scalar(w) = begin
    rho = exp(w)
    b ~ Normal(0, rho)
    return b
end
@rkppl outer_arg_scalar() = begin
    w ~ Normal(0, 1)
    v ~ inner_arg_scalar(w)
    return v
end

# An enclosing argument is read the same way as an enclosing local.
@rkppl inner_scale(n) = begin
    b[1:n] .~ Normal.(0, s)
    return sum(b)
end
@rkppl outer_scale(n, s) = begin
    v ~ inner_scale(n)
    return v
end
@rkppl inner_scale_arg(n, s) = begin
    b[1:n] .~ Normal.(0, s)
    return sum(b)
end
@rkppl outer_scale_arg(n, s) = begin
    v ~ inner_scale_arg(n, s)
    return v
end

# Through a call that binds nothing of that name, two levels out.
@rkppl middle_free(n) = begin
    m ~ inner_free(n)
    return m
end
@rkppl top_free(n) = begin
    w ~ Normal(0, 1)
    u ~ middle_free(n)
    return u
end
@rkppl middle_arg(n, w) = begin
    m ~ inner_arg(n, w)
    return m
end
@rkppl top_arg(n) = begin
    w ~ Normal(0, 1)
    u ~ middle_arg(n, w)
    return u
end

# A variant's replacement reads its caller's names as the body does.
const inner_free_twice = merge(inner_free, :(rho = exp(2w)))
const inner_arg_twice = merge(inner_arg, :(rho = exp(2w)))
@rkppl outer_free_twice(n) = begin
    w ~ Normal(0, 1)
    v ~ inner_free_twice(n)
    return v
end
@rkppl outer_arg_twice(n) = begin
    w ~ Normal(0, 1)
    v ~ inner_arg_twice(n, w)
    return v
end

# Each model below observes `seen` under a law that reads the call's value (in
# each cell, for a call in a `@plate`) and every model-level site, so every
# sampled site reaches a likelihood term and is a parameter.
lowered(ast, data) = bind_data(lower_rkppl(ast, data; mod = @__MODULE__,
    conditioned = (:seen,)), data)

function same_model(free, twin)
    built = map(build_kernel, (free, twin))
    names = map(b -> coordinate_names(b.layout), built)
    @test first(names) == last(names)
    total = first(built).layout.total
    @test total == last(built).layout.total
    u = 0.3 .* sin.(1.0:total)
    values = map((b, p) -> prepare_query(b, p, :sampler)(u), built, (free, twin))
    @test isfinite(first(values))
    @test first(values) == last(values)
    return total
end

@testset "a nested submodel reads its caller's locals" begin
    plate(sm, data) = lowered(quote
        @plate for i in eachindex(ns)
            c[i] ~ $sm(ns[i])
            seen[i] ~ Normal(c[i], 1)
        end
    end, data)
    data = (; ns = [3, 4], seen = zeros(2))
    @test same_model(plate(:outer_free, data), plate(:outer_arg, data)) == 9
    single(sm, data) = lowered(quote
        c ~ $sm(n)
        seen ~ Normal(c, 1)
    end, data)
    @test same_model(single(:outer_free, (; n = 3, seen = 0.5)),
        single(:outer_arg, (; n = 3, seen = 0.5))) == 4
    scalar(sm, data) = lowered(quote
        @plate for i in eachindex(ns)
            c[i] ~ $sm()
            seen[i] ~ Normal(c[i], 1)
        end
    end, data)
    @test same_model(scalar(:outer_free_scalar, data), scalar(:outer_arg_scalar, data)) == 4
end

@testset "the innermost caller's name hides the model's" begin
    # The model's own `w` is a different coordinate: the free read must take
    # the enclosing call's `c.w`, not the model-level `w`.
    shadowed(sm, data) = lowered(quote
        w ~ Normal(0, 1)
        c ~ $sm(n)
        seen ~ Normal(w + c, 1)
    end, data)
    @test same_model(shadowed(:outer_free, (; n = 3, seen = 0.5)),
        shadowed(:outer_arg, (; n = 3, seen = 0.5))) == 5
end

@testset "enclosing arguments, deeper nesting and variants" begin
    scaled(sm, data) = lowered(quote
        t ~ Normal(0, 1)
        @plate for i in eachindex(ns)
            c[i] ~ $sm(ns[i], exp(t))
            seen[i] ~ Normal(c[i], 1)
        end
    end, data)
    data = (; ns = [3, 4], seen = zeros(2))
    @test same_model(scaled(:outer_scale, data), scaled(:outer_scale_arg, data)) == 8
    deep(sm, data) = lowered(quote
        c ~ $sm(n)
        seen ~ Normal(c, 1)
    end, data)
    @test same_model(deep(:top_free, (; n = 3, seen = 0.5)),
        deep(:top_arg, (; n = 3, seen = 0.5))) == 4
    variant(sm, data) = lowered(quote
        @plate for i in eachindex(ns)
            c[i] ~ $sm(ns[i])
            seen[i] ~ Normal(c[i], 1)
        end
    end, data)
    @test same_model(variant(:outer_free_twice, data), variant(:outer_arg_twice, data)) == 9
end

@testset "a binder inside the callee keeps its own name" begin
    # A lambda, generator or `let` name in a callee hides an enclosing local
    # of the same spelling, as in Julia, and a value that would land under
    # such a binder is refused rather than captured.
    subst(ex) = Base.remove_linenums!(ReactiveKernelsPPL._hsubst(ex,
        Dict{Symbol,Any}(:k => :(var"c.k"[i]), :w => :(var"c.w"[i])); shadow = true))
    plain(ex) = Base.remove_linenums!(ex)
    @test subst(:(k -> k * w)) == plain(:(k -> k * var"c.w"[i]))
    @test subst(:(sum(k * w for k in 1:n))) == plain(:(sum(k * var"c.w"[i] for k in 1:n)))
    @test subst(:(let k = w; k + w end)) == plain(:(let k = var"c.w"[i]; k + var"c.w"[i] end))
    @test subst(:(sum(w for k in 1:k))) == plain(:(sum(var"c.w"[i] for k in 1:var"c.k"[i])))
    @test_throws ArgumentError subst(:(sum(w for i in 1:3)))
    @test_throws ArgumentError subst(:(i -> w))
end
end
