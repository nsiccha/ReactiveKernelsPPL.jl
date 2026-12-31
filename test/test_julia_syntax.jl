module JuliaSyntaxTests
# Julia syntax in a model means what it means in Julia, and nothing else
# (user decision `BayesianRegressionModels:snag.rkbrmi-data-matr-1e10eb6b/
# decisions/2026-12-11T14-15-43-216-0qvzfus`, "Do it now", with "And for RK as
# well"; RKPPL todo `0hjhtt8`). Each form below is compared with plain Julia on
# the same values: a definition's value, or the log density of a law that
# reads it. A form Julia accepts has Julia's value; one Julia rejects is
# refused at lowering or binding, never at evaluation, with a message that
# names what to write. The forms are those of the ReactiveKernels audit
# (`benchmark/julia_syntax_audit/` at ReactiveKernels `0ac749c89`), and the
# comparison follows its harness.
using Test, Distributions, LinearAlgebra, Statistics, ReactiveKernelsPPL
import DifferentiationInterface as DI
import Enzyme
const LogExpFunctions = ReactiveKernelsPPL.LogExpFunctions
using .LogExpFunctions: logistic

const DECISION = "0qvzfus"

const DATA = (;
    a = 1.5, b = -0.7, n = 3, k = 2,
    v = [0.5, 1.5, 2.5], w = [1.0, -2.0, 0.25],
    M = [2.0 0.5 0.0; 0.5 3.0 1.0; 0.0 1.0 4.0],
    X = [1.0 2.0; 3.0 4.0; 5.0 6.0], c2 = [0.3, -0.4],
    iv = [1, 2, 3], bv = [true, false, true],
    y = [0.1, 0.4, -0.3], s = 0.8, seen = 0.5,
)

const SAMPLED = (
    t = :(t ~ Normal(0, 1)),
    z = :(z[1:3] .~ Normal.(0, 1)),
    B = :(B[1:3, 1:3] .~ Normal.(0, 1)),
)

mentions(ex, name::Symbol) = ex === name ||
    (ex isa Expr && any(a -> mentions(a, name), ex.args))

# The sampled sites a position's model has, with the form that sums each.
function sampled(ex, position::Symbol)
    sites = Pair{Symbol,Any}[:t => :t]
    mentions(ex, :z) && push!(sites, :z => :(sum(z)))
    mentions(ex, :B) && push!(sites, :B => :(sum(B)))
    position === :scalar_prior && push!(sites, :q => :q)
    position === :array_prior && push!(sites, :q => :(sum(q)))
    return sites
end

# A position places the form where a model reads it. The observation `seen`
# reads every sampled site, so each is a parameter whatever the form reads.
function model(ex, position::Symbol)
    statements = Any[SAMPLED.t]
    mentions(ex, :z) && push!(statements, SAMPLED.z)
    mentions(ex, :B) && push!(statements, SAMPLED.B)
    position === :definition && push!(statements, :(out = $ex))
    position === :observation && push!(statements, :(y .~ Normal.($ex, s)))
    position === :scalar_prior && push!(statements, :(q ~ Normal($ex, 1)))
    position === :array_prior && push!(statements, :(q[1:3] .~ Normal.($ex, 1)))
    total = foldl((a, b) -> :($a + $b), last.(sampled(ex, position)))
    push!(statements, :(seen ~ Normal($total, 1.0)))
    return Expr(:block, statements...)
end

coordinates(n) = [0.4 + 0.3 * i + 0.05 * i^2 for i in 1:n]
nl(x, m, s) = -0.5 * log(2π) - log(s) - 0.5 * ((x - m) / s)^2

# RKPPL's outcome: `(; ok, value, env, stage, error)`.
function rkppl_outcome(ex, position::Symbol; mod = @__MODULE__)
    stage = :lower
    names = first.(sampled(ex, position))
    try
        plan = lower_rkppl(model(ex, position), DATA;
            conditioned = position === :observation ? (:y, :seen) : (:seen,), mod)
        stage = :bind
        bound = bind_data(plan, DATA)
        stage = :build
        built = build_kernel(bound)
        u = coordinates(built.layout.total)
        stage = :query
        env = NamedTuple{Tuple(names)}(Tuple(
            deepcopy(prepare_query(built, bound, (name,))(u)) for name in names))
        stage = :eval
        value = position === :definition ? deepcopy(prepare_query(built, bound, (:out,))(u)) :
            prepare_query(built, bound, position === :observation ? :likelihood : :prior)(u)
        return (; ok = true, value, env, stage, error = nothing)
    catch e
        return (; ok = false, value = nothing, env = nothing, stage, error = e)
    end
end

function julia_value(ex, env::NamedTuple)
    m = Module()
    Core.eval(m, :(using LinearAlgebra, Statistics))
    Core.eval(m, :(const logistic = $logistic))
    for (name, value) in pairs(env)
        Core.eval(m, :(const $name = $(QuoteNode(value))))
    end
    try
        return (; ok = true, value = Core.eval(m, ex))
    catch e
        return (; ok = false, value = e isa LoadError ? e.error : e)
    end
end

# Julia's meaning of the form in its position, on RKPPL's sampled values:
# `(:value, x)` or `(:refuse, why)`.
function julia_meaning(ex, position::Symbol, env)
    jl = julia_value(ex, merge(DATA, env))
    jl.ok || return (:refuse, jl.value)
    e = jl.value
    position === :definition && return (:value, e)
    standard = sum(name -> sum(x -> nl(x, 0, 1), env[name]), filter(!=(:q), keys(env)); init = 0.0)
    if position === :observation
        e isa Real || e isa AbstractVector{<:Real} && length(e) == 3 ||
            return (:refuse, "Normal.($(summary(e)), s) does not broadcast to y")
        return (:value, sum(nl.(DATA.y, e, DATA.s)) +
            nl(DATA.seen, sum(sum, values(env)), 1.0))
    elseif position === :scalar_prior
        e isa Real || return (:refuse, "Normal($(summary(e)), 1) has no method")
        return (:value, standard + nl(env.q, e, 1))
    else
        e isa Real || e isa AbstractVector{<:Real} && length(e) == 3 ||
            return (:refuse, "Normal.($(summary(e)), 1) does not broadcast to q")
        return (:value, standard + sum(nl.(env.q, e, 1)))
    end
end

same(x::Number, y::Number) = isequal(x, y) || isapprox(x, y; rtol = 1e-10, atol = 1e-12)
same(x::AbstractArray, y::AbstractArray) = size(x) == size(y) &&
    isapprox(collect(x), collect(y); rtol = 1e-10, atol = 1e-12, nans = true)
same(x, y) = isequal(x, y)

# A refusal is RKPPL's own, at lowering or binding.
clean_refusal(rk) = !rk.ok && rk.stage in (:lower, :bind) &&
    rk.error isa Union{SurfaceLoweringError, ContractValidationError}

"""
    julia_class(ex, position)

`:same` (Julia's value), `:refused` (Julia rejects the form and RKPPL refuses it
cleanly), `:unsupported` (Julia has a value, RKPPL refuses it cleanly), or the
departure the decision forbids: `:DIFFERENT`, `:ACCEPTS`, or `:late` (a
refusal that is not RKPPL's own, or comes after binding).
"""
function julia_class(ex, position::Symbol)
    rk = rkppl_outcome(ex, position)
    env = rk.ok ? rk.env : (; t = 0.75, z = [1.2, 1.75, 2.4],
        B = [0.75 2.4 4.95; 1.2 3.15 6.0; 1.75 4.0 7.15],
        q = position === :array_prior ? [0.3, -0.2, 0.9] : 0.3)
    kind, want = julia_meaning(ex, position, env)
    if rk.ok
        kind === :refuse && return :ACCEPTS
        return same(rk.value, want) ? :same : :DIFFERENT
    end
    clean_refusal(rk) || return :late
    return kind === :refuse ? :refused : :unsupported
end

function refusal_message(ex, position::Symbol; mod = @__MODULE__)
    rk = rkppl_outcome(ex, position; mod)
    rk.ok && return nothing
    return sprint(showerror, rk.error)
end

# ── Item 1: the model module's own function under a standard name ─────
module OwnExp
exp(x::Real) = 7.0 + x
end

module OwnMinus
-(a, b) = a + 100.0b
end

@testset "a module's own function under a standard name is that function" begin
    data = (; a = 0.3, y = [0.1, 0.4], mu = 0.2)
    for (ex, julia) in (
            (:(exp(a)), x -> 7.0 + 0.3),
            (:(exp(x)), x -> 7.0 + x),
            (:(sum(exp.(x .+ mu))), x -> 7.0 + x + 0.2))
        ast = quote
            x ~ Normal(0, 1)
            out = $ex
            y .~ Normal.(x, 1)
        end
        for plan in (lower_rkppl(ast, data; conditioned = (:y,), mod = OwnExp),
                lower_rkppl(RKPPLModel(ast, OwnExp), data; conditioned = (:y,)))
            bound = bind_data(plan, data)
            built = build_kernel(bound)
            u = [0.25]
            x = prepare_query(built, bound, (:x,))(u)
            # Julia's `exp` in `OwnExp` is `OwnExp.exp` (0qvzfus).
            @test prepare_query(built, bound, (:out,))(u) ≈ julia(x)
        end
    end
end

# ── Item 2: a scan's loop bound is a name the program supplies ────────
const SCAN = quote
    phi_raw ~ Normal(0, 1)
    sigma ~ Exponential(1)
    phi = tanh(phi_raw)
    @scan begin
        u[1] ~ Normal(0, 1)
        for t in 2:T
            eps ~ Normal(0, 1)
            u[t] = phi * u[t - 1] + eps
        end
    end
    y .~ Normal.(u, sigma)
end

@testset "a scan's unsupplied loop bound is refused" begin
    data = (; y = [0.3, -0.1, 0.5, 0.2])
    # refused: nothing supplies `T`, which Julia reads as `UndefVarError`;
    # it is not the observed series' length (0qvzfus, todo 0hjhtt8 item 2).
    err = try
        lower_rkppl(SCAN, data; conditioned = (:y,), mod = @__MODULE__)
        nothing
    catch e
        e
    end
    @test err isa SurfaceLoweringError
    @test occursin("nothing supplies `T`", err.message)
    @test occursin("T = length(y)", err.message)
    # The model and its marginalized form have the same authored bound
    # (0qvzfus). Integrating out u cannot supply a missing name.
    m = RKPPLModel(SCAN, @__MODULE__)
    @test_throws SurfaceLoweringError (m() | data)
    @test_throws SurfaceLoweringError (marginalize(m(), :u) | data)

    # Supplied as data, or defined from the series: the same density.
    defined = Expr(:block, :(T = length(y)), SCAN.args...)
    values = map(((defined, data), (SCAN, merge(data, (; T = 4))))) do (ast, d)
        bound = bind_data(lower_rkppl(ast, d; conditioned = (:y,), mod = @__MODULE__), d)
        built = build_kernel(bound)
        prepare_query(built, bound, :likelihood)(coordinates(built.layout.total))
    end
    @test values[1] ≈ values[2]

    # In a `@plate` cell too.
    cell = quote
        phi ~ Normal(0, 0.7)
        @plate for g in eachindex(y)
            @scan begin
                h[1] ~ Normal(phi, 1)
                for t in 2:T
                    h[t] ~ Normal(phi * h[t - 1], 1)
                end
            end
            y[g] .~ Normal.(h, 1)
        end
    end
    groups = (; y = [[0.1, 0.2, 0.3], [0.4, 0.5]])
    # refused: as at model level (0qvzfus).
    @test_throws SurfaceLoweringError lower_rkppl(cell, groups;
        conditioned = (:y,), mod = @__MODULE__)
end

@testset "a scan can prove which entries a generator reads" begin
    history(range) = quote
        w ~ Normal(0, 1)
        @scan begin
            y[1] ~ Normal(0, 1)
            for t in 2:T
                y[t] ~ Normal(w * sum(y[k] for k in $range), 1)
            end
        end
    end
    for y in ([0.2, -0.5], [0.2, -0.5, 0.1, 0.7])
        data = (; y, T = length(y))
        model = RKPPLModel(history(:(1:(t - 1))), @__MODULE__)
        bound = model(; T = data.T) | (; y)
        likelihood = prepare_query(build_kernel(bound), bound, :likelihood)
        w = 0.3
        expected = nl(y[1], 0, 1) +
            sum(nl(y[t], w * sum(y[1:t-1]), 1) for t in 2:data.T)
        @test Base.invokelatest(likelihood, [w]) ≈ expected
        # Neither an unwritten entry nor index zero is in the history.
        for invalid in (:(1:t), :(0:(t - 1)))
            @test_throws SurfaceLoweringError lower_rkppl(history(invalid), data;
                conditioned = (:y,), mod = @__MODULE__)
        end
    end
end

# ── Items 3 to 10: forms Julia accepts get Julia's value ───────────────
# Each has Julia's value in every position that reads it, or RKPPL's own
# refusal at lowering or binding; none is DIFFERENT, ACCEPTS or late.
const ACCEPTED = Dict(
    # 3: postfix `'`
    :adjoint => (:definition => [:(v' * w), :(z' * w), :(X' * X), :(v .+ w'), :(v'),
                     :(z' * z), :(w' * M * v), :(M'), :(B' * z)],
                 :observation => [:(v' * w .+ z), :(X' * X * c2 .+ 0.0)]),
    # 4: matrix functions of a square matrix
    :matrix_functions => (:definition => [:(exp(M)), :(log(M)), :(sqrt(M)), :(M ^ 2),
                              :(exp(B)), :(tanh(B)), :(B ^ 2)],
                          :observation => [:(exp(M) * v), :(sqrt(M) * v)]),
    # 5: Julia's literal integer power
    :literal_power => (:definition => [:(n ^ -1), :(n ^ -2), :(2 ^ -1), :(iv .^ -1)],
                       :observation => [:(n ^ -1), :(k ^ -1 .+ v)],
                       :scalar_prior => [:(n ^ -1)]),
    # 6: an array prior's argument reads what a definition reads
    :array_prior => (:array_prior => [:(norm(v)), :(det(B)), :(cross(v, w)), :(median(z)),
                         :π, :ℯ, :(sum(abs, M)), :(floor(Int, a)), :(broadcast(exp, v)),
                         :(logistic(a)), :(logistic.(z)), :(v .+ a), :(z .* w),
                         :(map(x -> x ^ 2, v)), :([x ^ 2 for x in v]), :(sum(x ^ 2 for x in v)),
                         :(dot(v, w)), :(dot(z, w)), :(begin a; b end), :(begin t; b end)],),
    # 7: linear indexing and Bool masks of a declared array
    :indexing => (:definition => [:(B[:]), :(z[bv]), :(sum(B[:])), :(z[iv]), :(z[findall(bv)])],
                  :observation => [:(z[bv][1] .+ v)]),
    # 8: a data vector reads by its shape, not by its length
    :data_vectors => (:definition => [:([z w]), :(z .* w'), :(sum(z .* w'))],),
    # 9: chained comparisons, dotted forms, comprehensions, blocks, `@.`
    :spellings => (:definition => [:(a < b < 2), :(b < a < 2), :(t < a < 2),
                       :(z .< 2 .< w), :(iv .÷ 2), :(.!bv), :(ifelse.(z .> 1, 1.0, 0.0)),
                       :([x ^ 2 for x in z]), :(sum(x ^ 2 for x in z)),
                       :(let c = 2a; c + 1 end), :((x -> 2x)(t)), :(@. v + w * 2),
                       :(@. z * w + 1), :([M v]), :([a b]), :((x -> x ^ 2).(z)),
                       :(z / z), :(v / w)],
                   :observation => [:(@. z * w + 1), :(ifelse.(z .> 1, 1.0, 0.0))]),
)

@testset "forms Julia accepts: $item" for (item, positions) in ACCEPTED
    for (position, forms) in positions, ex in forms
        class = julia_class(ex, position)
        # A departure from Julia's meaning (0qvzfus).
        @test class in (:same, :refused, :unsupported)
        class in (:same, :refused, :unsupported) ||
            @info "Julia-syntax departure" item position ex class
    end
end

# These had an internal error or a wrong refusal and now have Julia's value.
@testset "Julia's value: $ex" for (ex, position) in (
        (:(v' * w), :definition), (:(z' * w), :definition), (:(X' * X), :definition),
        (:(v .+ w'), :definition), (:(n ^ -1), :observation), (:(n ^ -1), :scalar_prior),
        (:(ifelse.(z .> 1, 1.0, 0.0)), :definition), (:(a < b < 2), :definition),
        (:(@. v + w * 2), :definition), (:(z .< 2 .< w), :definition),
        (:(z .< 2 .< w), :observation), (:(iv .÷ 2), :definition), (:(.!bv), :definition),
        (:([x ^ 2 for x in z]), :definition), (:(sum(x ^ 2 for x in z)), :definition),
        (:(let c = 2a; c + 1 end), :definition), (:((x -> 2x)(t)), :definition),
        (:((x -> x ^ 2).(z)), :definition), (:(B[:]), :definition), (:(sum(B[:])), :observation),
        (:(z[length(z)]), :definition), (:(z[2:length(z)]), :definition),
        (:(B[2:length(B)]), :definition),
        (:([z w]), :definition), (:(z .* w'), :definition), (:(z / z), :definition),
        (:(exp(M)), :definition), (:(logistic(a)), :array_prior),
        (:(dot(v, w)), :definition), (:(dot(z, w)), :definition),
        (:(map(x -> x ^ 2, v)), :array_prior), (:([x ^ 2 for x in v]), :array_prior),
        (:(sum(x ^ 2 for x in v)), :array_prior),
        # A typed or many-range comprehension, assigned as written, also one of
        # data alone (snag `rkppl-surface-pa-2c5cf441`).
        (:(Float64[x ^ 2 for x in z]), :definition), (:([x * y for x in z, y in w]), :definition),
        (:(Float64[x ^ 2 for x in v]), :array_prior), (:([x * y for x in v, y in w]), :definition),
        (:(begin a; b end), :array_prior),
        (:(begin t; b end), :array_prior), (:(z' * w), :scalar_prior),
        (:(v' * w), :scalar_prior))
    @test julia_class(ex, position) === :same
end

@testset "an operator broadcast in function form is its dotted operator" begin
    # Julia lowers `(-).(x)` and `.-x` to the same code, and `(+).(a, b)` and
    # `a .+ b` (0qvzfus; snag `write-an-operato-04f862b3`). A law over a
    # predictor refused the first spelling unless a definition named it.
    @test ReactiveKernelsPPL._julia_surface_forms(:((-).(x))) == :(.-x)
    @test ReactiveKernelsPPL._julia_surface_forms(:(@. -x)) == :(.-x)
    for (form, dotted) in (
            (:(w .* exp.((-).(eta))), :(w .* exp.(.-eta))),
            (:(exp.(-sin.(eta))), :(exp.(.-sin.(eta)))),
            (:((-).(expm1.((-).(exp.(eta))))), :(.-expm1.(.-exp.(eta)))),
            (:((+).(exp.(eta), v, z)), :(exp.(eta) .+ v .+ z)),
            (:((/).(eta, (+).(1.0, exp.(eta)))), :(eta ./ (1.0 .+ exp.(eta)))),
            (:((^).(eta, 2)), :(eta .^ 2)),
            (:(ifelse.((<).(eta, 0.1), v, eta)), :(ifelse.(eta .< 0.1, v, eta))))
        # The log density and its gradient, the form written in the law or named.
        function outcome(ex, named)
            ast = Expr(:block, SAMPLED.t, SAMPLED.z, :(eta = t .+ v .* z),
                (named ? (:(loc = $ex), :(y .~ Normal.(loc, s))) :
                    (:(y .~ Normal.($ex, s)),))...)
            bound = bind_data(lower_rkppl(ast, DATA; conditioned = (:y,), mod = @__MODULE__), DATA)
            built = build_kernel(bound)
            u = coordinates(built.layout.total)
            sampler = prepare_sampler(built, bound, u;
                backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
            value, gradient = sampler_value_and_gradient!(sampler, zeros(length(u)), u)
            return (; value, gradient = copy(gradient))
        end
        function reference(u)
            eta = u[1] .+ DATA.v .* u[2:4]
            location = julia_value(form, merge(DATA, (; eta, z = u[2:4]))).value
            return sum(nl.(u, 0, 1)) + sum(nl.(DATA.y, location, DATA.s))
        end
        u = coordinates(4)
        h = cbrt(eps(Float64))
        differences = [(reference(u .+ h .* (1:4 .== i)) - reference(u .- h .* (1:4 .== i))) / 2h
            for i in 1:4]
        expected = outcome(dotted, false)
        @test expected.value ≈ reference(u)
        @test expected.gradient ≈ differences rtol = 1e-6
        for named in (false, true)
            got = outcome(form, named)
            @test got.value ≈ expected.value
            @test got.gradient ≈ expected.gradient
        end
    end
    # A module's own operator is still that function (item 1 above).
    data = (; y = [0.1, 0.4])
    bound = bind_data(lower_rkppl(quote
        x ~ Normal(0, 1)
        out = (-).(x, 1.0)
        y .~ Normal.(out, 1)
    end, data; conditioned = (:y,), mod = OwnMinus), data)
    @test prepare_query(build_kernel(bound), bound, (:out,))([0.25]) ≈ 0.25 + 100.0
    # No operands, keywords and a splat have no dotted operator to read.
    for ex in (:((-).()), :((-).(x; k = 1)), :((+).(xs...)))
        @test ReactiveKernelsPPL._julia_surface_forms(ex) == ex
    end
end

@testset "a negation written `(-).(x)` fuses with the calls around it" begin
    # `exp(-exp(x))` is one entry's value, whose derivative is finite where
    # `exp(x)` overflows. Computed as an array of its own, the negation left
    # Inf * 0 = NaN there (BRM snag `saturated-expone-1cd0597f`).
    data = (; n = 2, idx = [1, 2], baseline = [-10.0, 0.0], y = [0.0, 0.4], noise = [0.05, 0.2])
    for negated in (:((-).(exp.(shift .+ baseline .+ field[idx]))),
                    :(.-exp.(shift .+ baseline .+ field[idx])),
                    :(-exp.(shift .+ baseline .+ field[idx]))), named in (false, true)
        ast = Expr(:block, :(shift ~ Normal(0, 1)), :(field[1:n] .~ Normal.(0, 1)),
            (named ? (:(prediction = exp.($negated)), :(y .~ Normal.(prediction, noise))) :
                (:(y .~ Normal.(exp.($negated), noise)),))...)
        bound = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
        u = [1000.0, 0.3, -0.2]
        sampler = prepare_sampler(build_kernel(bound), bound, u;
            backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, zeros(3), u)
        @test value ≈ sum(nl.(u, 0, 1)) + sum(nl.(data.y, 0.0, data.noise))
        @test gradient == [-1000.0, -0.3, 0.2]
    end
end

@testset "anonymous calls and let preserve caller scope and evaluate once" begin
    # Decisions 0qvzfus and 05g605p. Observe evaluation only in the Julia
    # expressions, keeping the model and its generated code pure.
    for ex in (:(((a,b) -> b-a)(tick(1), tick(2))),
               :(((a,b) -> a)(tick(1), tick(2))), :((a -> a+a)(tick(1))),
               :(let a=tick(1), b=tick(a+1); a+b+a end),
               :(let a=tick(1); let a=tick(a+1); a end end),
               :(let unused=tick(1); 2 end),
               :(false ? (x -> x)(tick(1)) : 3))
        calls = Int[]
        tick = i -> (push!(calls, i); i)
        native = julia_value(ex, (; tick))
        expected = copy(calls)
        empty!(calls)
        lowered = julia_value(ReactiveKernelsPPL._julia_surface_forms(ex), (; tick))
        @test native.ok && lowered.ok && native.value == lowered.value
        @test calls == expected
    end
    # A name used only in an argument or a bare lambda body is still a read.
    for ex in (:(((x,z) -> x)(1, later)), :((x -> later)(1)))
        @test_throws "reads `later` before" lower_rkppl(quote
            mu = $ex
            later ~ Normal(0, 1)
            y .~ Normal.(mu, 1)
        end, (:y,); conditioned = (:y,))
    end
    for ex in (:(((x, z) -> x)(t, log(-t))), :(let z=log(-t); t end))
        native = julia_value(ex, (; t=1.0))
        @test !native.ok && native.value isa DomainError
        lowered = julia_value(ReactiveKernelsPPL._julia_surface_forms(ex), (; t=1.0))
        @test !lowered.ok && lowered.value isa DomainError
    end
    # The argument matters only when the call runs (0qvzfus). Use two
    # values in the same prepared program to distinguish the two cases.
    for ex in (:(((x,z) -> x)(t, log(t - 1))), :(let z=log(t - 1); t end))
        for guarded in (false, true)
            rhs = guarded ? :(t > 1 ? $ex : t) : ex
            m = RKPPLModel(quote
                t ~ Exponential(1)
                mu = $rhs
                y .~ Normal.(mu, 1)
            end, @__MODULE__)
            bound = m() | (; y = [1.0])
            mu = prepare_query(build_kernel(bound), bound, (:mu,))
            @test Base.invokelatest(mu, [log(2.0)]) ≈ 2.0
            if guarded
                @test Base.invokelatest(mu, [log(0.5)]) ≈ 0.5
            else
                @test_throws DomainError Base.invokelatest(mu, [log(0.5)])
            end
        end
    end
end

@testset "anonymous calls in the sampler use Julia's bindings" begin
    # Decision 05g605p. The second parameter may have the caller's name.
    y = [1.0, 2.0]
    for (ex, location) in ((:(((x,t) -> x+t)(t, 2t)), t -> 3t),
                           (:(((x,z) -> x+z)(t, 2t)), t -> 3t),
                           (:((x -> let t=2.0; x+t end)(t)), t -> t+2))
        m = RKPPLModel(quote
            t ~ Exponential(1)
            mu = $ex
            y .~ Normal.(mu, 1)
        end, @__MODULE__)
        bound = m() | (; y)
        built = build_kernel(bound)
        mu = prepare_query(built, bound, (:mu,))
        density = prepare_query(built, bound, :sampler)
        sampler = prepare_sampler(built, bound, [0.0];
            backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
        reference(u) = -exp(u) + u + sum(nl.(y, location(exp(u)), 1))
        for t in (1.0, 0.5)
            u = log(t)
            native = julia_value(ex, (; t))
            @test native.ok && native.value == location(t)
            @test Base.invokelatest(mu, [u]) ≈ native.value
            @test Base.invokelatest(density, [u]) ≈ reference(u)
            value, grad = sampler_value_and_gradient!(sampler, zeros(1), [u])
            @test value ≈ reference(u)
            h = cbrt(eps(Float64))
            @test only(grad) ≈ (reference(u+h)-reference(u-h))/(2h) rtol=2e-6 atol=2e-7
        end
    end
end

@testset "chained comparisons share operands and keep scalar guards" begin
    # 0qvzfus. Count calls on the expression before and after the surface
    # rewrite. The counter is only an observer of Julia's evaluation rules.
    for ex in (:(0 < counted(a) < 2), :(v .< counted(a) < 2),
               :(0 < counted(a) .< v), :(v .< counted(a) .< w))
        calls = Ref(0)
        counted = x -> begin
            calls[] += 1
            x
        end
        env = (; DATA..., counted)
        native = julia_value(ex, env)
        @test native.ok && calls[] == 1
        calls[] = 0
        normalized = julia_value(ReactiveKernelsPPL._julia_surface_forms(ex), env)
        @test normalized.ok && calls[] == 1
        @test same(normalized.value, native.value)
    end
    # A dotted link combines whole scalar runs. Julia never reads v[999]
    # or computes log(b) in these false runs, even with dots on both sides.
    for ex in (:(v .< 2 < 1 < v[999]), :(v .< 2 < 1 < log(b) < 1 .< w),
               :(0 < t + 1 < 3), :(v .< t + 1 < 3))
        @test julia_class(ex, :definition) === :same
    end
end

@testset "real-valued positions remain invalid beside a length read ($DECISION)" begin
    for ex in (:(z[t]), :(z[t:length(z)]), :(z[length(z) + t]))
        @test !julia_value(ex, (; t = 0.5, z = [1., 2., 3.])).ok
        @test clean_refusal(rkppl_outcome(ex, :definition))
    end
end

@testset "one entry of data in a response's named definition" begin
    for read in (:(M[2, 3]), :(M[end, end]), :(M[end - 1, 1]), :(v[n]), :(v[n - 1]))
        ast = Expr(:block, SAMPLED.t, :(loc = $read), :(y .~ Normal.(loc, s)))
        bound = bind_data(lower_rkppl(ast, DATA; conditioned = (:y,), mod = @__MODULE__), DATA)
        built = build_kernel(bound)
        u = coordinates(built.layout.total)
        julia = sum(nl.(DATA.y, julia_value(read, DATA).value, DATA.s))
        @test prepare_query(built, bound, :likelihood)(u) ≈ julia
    end
end

@testset "one entry of data at a bound number's position, in a law" begin
    # Written in the law, or named and then read beside a sampled value: the
    # entry is Julia's value either way, also with an endpoint beside `n`.
    for read in (:(v[n]), :(v[n - 1]), :(v[end - n + 2]), :(v[begin + n - 2]))
        entry = julia_value(read, DATA).value
        for (ast, shifted) in (
                (Expr(:block, SAMPLED.t, :(y .~ Normal.($read, s))), false),
                (Expr(:block, SAMPLED.t, :(y .~ Normal.($read .+ t, s))), true),
                (Expr(:block, SAMPLED.t, :(loc = $read), :(y .~ Normal.(loc, s))), false),
                (Expr(:block, SAMPLED.t, :(loc = $read), :(y .~ Normal.(loc .+ t, s))), true))
            bound = bind_data(lower_rkppl(ast, DATA; conditioned = (:y,), mod = @__MODULE__), DATA)
            built = build_kernel(bound)
            u = coordinates(built.layout.total)
            location = entry + (shifted ? only(u) : 0.0)
            @test prepare_query(built, bound, :likelihood)(u) ≈ sum(nl.(DATA.y, location, DATA.s))
        end
    end
end

@testset "a floating-point literal cannot index a Julia Array ($DECISION)" begin
    @test_throws ArgumentError DATA.v[1.0]
    for position in (:definition, :array_prior, :observation)
        bad = rkppl_outcome(:(v[1.0]), position)
        @test clean_refusal(bad)
        @test occursin("v[1]", sprint(showerror, bad.error))
        @test julia_class(:(v[1]), position) === :same
    end
end

# ── Item 10: definitions that are not numbers ─────────────────────────
@testset "a definition that is not a number is refused: $(repr(ex))" for ex in
        (:im, 'c', QuoteNode(:sym), :nothing, :missing, "s")
    rk = rkppl_outcome(ex, :definition)
    # refused: valid Julia, but no model statement reads it as a number (0qvzfus).
    @test clean_refusal(rk)
    @test rk.stage === :lower
    @test occursin("not a number", sprint(showerror, rk.error))
end

@testset "law arguments reject non-real literals and vector-valued maps early" begin
    # Decision 0qvzfus. A Normal location must be real. A scalar Normal
    # requires one location even when a map's body returns a scalar.
    for ex in (:im, 'c', "s", QuoteNode(:sym))
        @test julia_class(ex, :observation) === :refused
    end
    for ex in (:(map(x -> x^2, z)), :([x^2 for x in z]))
        @test julia_class(ex, :scalar_prior) === :refused
    end
end

@testset "a NamedTuple in a law argument" begin
    # refused: Julia's broadcast refuses a NamedTuple, and `Normal` takes
    # numbers (0qvzfus).
    @test julia_class(:((; x = a)), :observation) === :refused
    @test julia_class(:((; x = a)), :scalar_prior) === :refused
    @test julia_class(:((; x = a).x), :observation) === :same
end

@testset "comma-separated generator ranges read the outer scope" begin
    # BRM supplies the comprehension as an explicit Base.collect call.
    # In both spellings the second range reads the input i (0qvzfus).
    for expr in (:([i + j + a for i in 1:2, j in 1:i]),
                 Expr(:call, GlobalRef(Base, :collect), :((i + j + a for i in 1:2, j in 1:i))),
                 Expr(:call, GlobalRef(Base, :collect), :((k + j + a for k in 1:2, j in 1:i))))
        ast = quote
            a ~ Normal(0, 1)
            M = $expr
            y .~ Normal.(vec(M), 1)
        end
        plan = lower_rkppl(ast, Set([:i, :y]); conditioned = (:y,), mod = @__MODULE__)
        for i in (3, 1)
            y = collect(1:(2i)) ./ 3
            bound = bind_data(plan, (; i, y))
            built = build_kernel(bound)
            matrix = prepare_query(built, bound, (:M,))
            likelihood = prepare_query(built, bound, :likelihood)
            for a in (-0.4, 0.7)
                expected = [k + j + a for k in 1:2, j in 1:i]
                @test matrix([a]) == expected
                @test likelihood([a]) ≈ sum(nl.(y, vec(expected), 1))
            end
        end
    end
    @test julia_class(:([x * y for x in z, y in w]), :definition) === :same
    # The range cannot use a later definition of i (1c6l3c5).
    forward = quote
        a ~ Normal(0, 1)
        M = [i + j + a for i in 1:2, j in 1:i]
        i = n + 1
    end
    @test_throws "reads `i` before line" lower_rkppl(forward, (; n = 2); mod = @__MODULE__)
end

@testset "filters and nested for clauses keep Julia's scope and evaluation order" begin
    @test julia_class(:([x for x in z if x > 1]), :definition) === :same
    @test julia_class(:([z[i] for i in 0:n if i > 0]), :definition) === :same
    @test julia_class(:([z[i] * z[j] for i in 1:n for j in 1:i if i-j < k]),
        :definition) === :same
    @test julia_class(:([i + j for i in 1:n, j in 1:k if j < i]), :definition) === :same
    @test julia_class(:(sum(z[i] for i in 1:n if z[i] > t)), :definition) === :same
    @test julia_class(:(sum(z[j] for i in 1:n for j in 1:i)), :definition) === :same
    # Data-only generators run at binding. An empty result still has the
    # element type Julia needs for sum, and a filter can skip an invalid read.
    @test julia_class(:(sum([v[i] for i in 1:n if i > n])), :definition) === :same
    @test julia_class(:([v[j] for i in 1:n for j in 0:i if j > 0]), :definition) === :same
    @test julia_class(:([logistic(x - mean(v)) for x in v if x > 0]), :definition) === :same
    @test julia_class(:(first(v[n-i] for i in 1:n)), :definition) === :same
    # A caller that stops early never reads z[0], even in an inner range.
    for ex in (:(first(z[n-i] for i in 1:n)),
               :(first(z[n-i] for i in 1:n if i > 0)),
               :(first(z[n-j] for i in 1:n for j in 1:i)))
        @test julia_class(ex, :definition) === :same
    end
end

@testset "filtered and triangular comprehensions in the sampler" begin
    # BayesianRegressionModels emits Base.collect(generator) explicitly.
    filtered = Expr(:call, GlobalRef(Base, :collect), :((dg[i] for i in 1:n if i > cutoff)))
    nested = Expr(:call, GlobalRef(Base, :collect), :((dg[i] * dg[j] for i in 1:n for j in 1:i)))
    ast = quote
        dg[1:n] .~ Normal.(0.0, 1.0)
        t = sum($filtered)
        s = sum($nested)
        y ~ Normal(t + s, 1.0)
    end
    plan = lower_rkppl(ast, Set([:n, :cutoff, :y]); conditioned = (:y,), mod = @__MODULE__)
    bodies = Expr[]
    for (n, cutoff) in ((3, 1), (8, 8))
        y = 0.5
        bound = bind_data(plan, (; n, cutoff, y))
        built = build_kernel(bound)
        u = sin.(1:n) ./ 3
        t = sum([u[i] for i in 1:n if i > cutoff])
        s = sum([u[i] * u[j] for i in 1:n for j in 1:i])
        @test prepare_query(built, bound, (:t,))(u) ≈ t
        @test prepare_query(built, bound, (:s,))(u) ≈ s
        sampler = prepare_sampler(built, bound, u;
            backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
        value, gradient = sampler_value_and_gradient!(sampler, zeros(n), u)
        @test value ≈ sum(nl.(u, 0, 1)) + nl(y, t + s, 1)
        # Each coordinate occurs in the triangular sum with every other
        # coordinate once and in its own square.
        @test gradient ≈ -u .+ (y-t-s) .* (sum(u) .+ u .+ (1:n .> cutoff))
        push!(bodies, Base.remove_linenums!(deepcopy(kernel_expr(bound, built.layout))))
    end
    @test bodies[1] == bodies[2]
end

@testset "an authored comprehension reaches ReactiveKernels as written" begin
    # Snag `rkppl-surface-pa-2c5cf441`: the kernel holds `[…]` as written, as it
    # holds `T[…]`, never `map(x -> …, itr)` or `Base.collect(generator)`.
    # Then ReactiveKernels' `prepare_nonallocating` fills one reused buffer
    # for it, so its gradient allocates no more than the typed spelling's.
    for ex in (:([1 - h[c] for c in 1:n]), :([h[c] * j for c in 1:n, j in 1:k]),
               :([h[c] for c in 1:n if c > k]), :([h[c] * h[j] for c in 1:n for j in 1:c]))
        @test ReactiveKernelsPPL._julia_surface_forms(:(m = $ex)) == :(m = $ex)
    end
    function gradient_bytes(definition, n)
        ast = quote
            h[1:n] .~ Beta.(2.0, 5.0)
            $definition
            y ~ Normal(sum(U), 1.0)
        end
        data = (; n, D = 4, y = 3.0)
        bound = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(bound)
        source = string(kernel_expr(bound, built.layout))
        u = collect(range(-0.4, 0.3; length = n))
        sampler = prepare_sampler(built, bound, u;
            backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
        g = zeros(n)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        bytes = minimum(@allocated(sampler_value_and_gradient!(sampler, g, u)) for _ in 1:3)
        return (; source, value, g, bytes)
    end
    grid = :([1 - h[min(c + j - 1, n)] for c in 1:n, j in 1:(D - 1)])
    column = :([1 - h[c] for c in 1:n])
    for (comprehension, definition) in ((grid, v -> :(U = cumprod($v; dims = 2))),
                                        (grid, v -> :(U = $v)),
                                        (column, v -> :(U = cumsum($v))),
                                        (column, v -> :(U = $v)))
        typed = Expr(:typed_comprehension, :Float64, comprehension.args...)
        n = 12
        as_written = gradient_bytes(definition(comprehension), n)
        reference = gradient_bytes(definition(typed), n)
        @test !occursin("map(", as_written.source) && !occursin("collect", as_written.source)
        @test as_written.value ≈ reference.value
        @test as_written.g ≈ reference.g
        @test as_written.bytes <= reference.bytes
    end
end

@testset "a comprehension in a law argument is the value its definition names" begin
    # Co-report `6090bf76` on snag `rkppl-surface-pa-2c5cf441` (a statement
    # BRM emits as authored): written inline in a law, a comprehension is
    # read as its named definition is, as a module call's result is.
    data = (; n3 = 3, w = [0.5, -1.0, 2.0], y = [0.1, 0.2, -0.3])
    density(d) = (v = data.w .* d .+ sum(exp, d);
        sum(logpdf.(Normal(), d)) + sum(logpdf.(Normal.(v .- d ./ 2, 1.0), data.y)))
    u = [0.3, -0.2, 0.5]
    function lowered(statements...)
        ast = Expr(:block, :(dg[1:n3] .~ Normal.(0.0, 1.0)),
            :(s = sum(exp(dg[k]) for k in 1:n3)), statements...)
        bound = bind_data(lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__), data)
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, u;
            backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
        g = zeros(3)
        value, _ = sampler_value_and_gradient!(sampler, g, u)
        return (; source = string(kernel_expr(bound, built.layout)), value, g)
    end
    named = lowered(:(v = Float64[w[k] * dg[k] + s for k in 1:n3]),
        :(mu = [v[i] - dg[i] / 2 for i in 1:n3]), :(y .~ Normal.(mu, 1.0)))
    h = 1e-6
    @test named.value ≈ density(u)
    @test named.g ≈ [(density(u .+ h .* (1:3 .== i)) - density(u .- h .* (1:3 .== i))) / 2h
        for i in 1:3] rtol = 1e-6
    for statements in (
            (:(v = Float64[w[k] * dg[k] + s for k in 1:n3]),
                :(y .~ Normal.([v[i] - dg[i] / 2 for i in 1:n3], 1.0))),
            (:(v = [w[k] * dg[k] + s for k in 1:n3]),
                :(y .~ Normal.([v[i] - dg[i] / 2 for i in 1:n3], 1.0))),
            (:(v = [w[k] * dg[k] + s for k in 1:n3]),
                :(y .~ Normal.(Float64[v[i] - dg[i] / 2 for i in 1:n3], 1.0))),
            (:(v = [w[k] * dg[k] + s for k in 1:n3]),
                :(y .~ Normal.([v[i] for i in 1:n3] .- dg ./ 2, 1.0))))
        inline = lowered(statements...)
        @test inline.value ≈ named.value
        @test inline.g ≈ named.g
        @test !occursin("map(", inline.source) && !occursin("collect", inline.source)
    end
end

# Valid Julia that RKPPL does not compute: a refusal that is true of Julia
# and names what to write (0qvzfus).
@testset "a refusal names Julia's spelling: $ex" for (ex, needles) in (
        (:(z[bv]), ["mask", "z[findall(bv)]"]),
        (:(exp(B)), ["matrix function", "exp.(B)", "rk_expm(collect(B))"]),
        (:(tanh(B)), ["matrix function", "tanh.(B)"]),
        (:(let c = 2a; d = c; c + d end), ["define its names as definitions"]),
        (:((x -> begin y = 2x; y + 1 end)(t)), ["anonymous function"]),
        (:(big(1)), ["arbitrary-precision", "Float64(1)"]),
        (:(v[bv]), ["mask", "v[findall(bv)]"]))
    message = refusal_message(ex, :definition)
    @test message !== nothing
    for needle in needles
        @test message !== nothing && occursin(needle, message)
    end
end

# A mask's length is not its selection's: Julia's `y[y .> 1]` holds the entries
# where it is `true`. A parameter sized by one had the mask's length.
@testset "a parameter is not sized by a mask's own length" begin
    data = Dict{Symbol,Any}(:x => [0.1, 0.2, 0.3, 0.4], :w => [0.5, 1.5, 0.5, 2.5],
        :y => [0.0, 1.0, 2.0, 3.0])
    bound(selection) = bind_data(lower_rkppl(quote
        kept = $selection
        b[axes(kept, 1)] .~ Normal.(0, 1)
        y .~ Normal.(x .+ sum(b) .+ sum(kept), 1)
    end, data; conditioned = (:y,), mod = @__MODULE__), data)
    message = try
        bound(:(w[w .> 1]))
        ""
    catch e
        sprint(showerror, e)
    end
    @test occursin("mask", message) && occursin("findall", message)
    @test ReactiveKernelsPPL.assign_layout(bound(:(w[findall(w .> 1)]))).total ==
        length(data[:w][data[:w] .> 1])
end

@testset "ranges, matrix slices and loop bounds in a law" begin
    refusal(ast) = try
        bind_data(lower_rkppl(ast, DATA; conditioned = (:y,), mod = @__MODULE__), DATA)
        nothing
    catch e
        sprint(showerror, e)
    end
    for (ast, loc) in (
            (quote y .~ Normal.(1:3, s) end, 1:3),
            (quote loc = M[1, :]; y .~ Normal.(loc, s) end, DATA.M[1, :]),
            (quote y .~ Normal.(M[1, :], s) end, DATA.M[1, :]))
        bound = bind_data(lower_rkppl(ast, DATA; conditioned = (:y,), mod = @__MODULE__), DATA)
        built = build_kernel(bound)
        @test prepare_query(built, bound, :likelihood)(Float64[]) ≈
            sum(nl.(DATA.y, loc, DATA.s))
    end
    # A top-level scan's bound expression is Julia's value of it before the
    # loop, as a named length is (test_scan_bound_expressions.jl).
    message = refusal(quote
        @scan begin
            h[1] ~ Normal(0, 1)
            for t in 2:length(y)
                h[t] ~ Normal(h[t - 1], 1)
            end
        end
        y .~ Normal.(h, s)
    end)
    @test message === nothing
end

@testset "rk_expm(collect(B)) is Julia's exp(B)" begin
    rk = rkppl_outcome(:(rk_expm(collect(B))), :definition)
    @test rk.ok
    @test rk.ok && rk.value ≈ exp(rk.env.B)
end

# ── Item 11: forms Julia rejects, on sampled operands ─────────────────
# Each is refused when the model is bound, naming the explicit spelling,
# rather than at its first evaluation as a `MethodError` or
# `DimensionMismatch` on internal array types.
const REJECTED = (
    :definition => [:(z * w), :(z * z), :(z ^ 2), :(exp(z)), :(log(z)), :(sqrt(z)),
        :(z + 1), :(t + z), :(z - a), :(B * w'), :(B + z), :(z + c2),
        :(B * c2), :(tanh(z)), :(vec(t)), :(diff(t)), :(sort(t)), :(reverse(t)),
        :(diag(t)), :(cumsum(B)), :(diff(B)), :(sort(B)), :(B \ c2), :(floor(z)),
        :(round(B)), :(z ÷ a), :(z < b), :(B \ b), :(div(z, w)), :(diag(z)), :(tr(z))],
    :observation => [:(z * w), :(exp(z)), :(z + 1), :(z ^ 2), :(B + z), :(vec(t)),
        :(B \ c2), :(cumsum(B)), :(inv(B)), :(B / B), :(B \ M), :(t ^ B), :(B ^ -1),
        :(a \ B)],
    :scalar_prior => [:(z * w), :(exp(z)), :(z + 1), :(sum(z) + w), :(B / B), :(inv(B)),
        :(B' * w), :(z' * B),
        :(t ^ B), :(B \ c2), :(B \ z)],
    :array_prior => [:(z * w), :(exp(z)), :(z + 1), :(B * w'), :(cumsum(B)), :(vec(t)),
        :(B \ c2)],
)

@testset "forms Julia rejects, $position" for (position, forms) in REJECTED
    for ex in forms
        rk = rkppl_outcome(ex, position)
        # refused at lowering or binding, not at evaluation (0qvzfus, item 11).
        @test clean_refusal(rk)
        clean_refusal(rk) || @info "late refusal" position ex rk.stage rk.error
    end
end

@testset "a binding refusal names the dotted spelling" begin
    message = refusal_message(:(exp(z)), :definition)
    @test occursin("exp.(", message)
    # As authored: Julia reaches `floor(z)` as `round(z, RoundDown)`.
    message = refusal_message(:(floor(z)), :definition)
    @test occursin("floor(::Vector{Float64})", message) && occursin("floor.(", message)
    message = refusal_message(:(z ÷ a), :definition)
    @test occursin("div(::Vector{Float64}, ::Float64)", message) && occursin("div.(", message)
    message = refusal_message(:(z * w), :definition)
    @test occursin(".*", message)
end

@testset "indexed definitions in ragged cells use Julia's operators" begin
    data = (; N = 3, s = 0.8, mm = [[1.0, 2.0], [3.0], [4.0, 5.0, 6.0]],
        yy = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]])
    model(rhs) = quote
        x ~ Normal(0, 1)
        @plate for i in 1:N
            r[i] = $rhs
            yy[i] .~ Normal.(r[i], s)
        end
    end
    bind_cell(rhs, d) = bind_data(lower_rkppl(model(rhs), d;
        conditioned = (:yy,), mod = @__MODULE__), d)
    x = 0.25
    for (rhs, native, hint) in (
            (:(exp(mm[i]) .* x), v -> exp(v) .* x, "exp.("),
            (:(mm[i] + x), v -> v + x, ".+"),
            (:(mm[i] * mm[i] .+ x), v -> v * v .+ x, ".*"))
        @test_throws MethodError native(first(data.mm))
        # Decision 0qvzfus applies to an indexed definition just as to a
        # bare name. No kernel has to be built or called to get the error.
        err = try
            bind_cell(rhs, data)
            nothing
        catch e
            e
        end
        @test err isa ContractValidationError
        message = sprint(showerror, err)
        @test occursin("r[i]", message) && occursin(hint, message)
    end
    rhs = :(mm[i] .* mm[i] .+ x)
    bound = bind_cell(rhs, data)
    q = prepare_query(build_kernel(bound), bound, :likelihood)
    expected = sum(sum(nl.(y, m .* m .+ x, data.s)) for (y, m) in zip(data.yy, data.mm))
    @test Base.invokelatest(q, [x]) ≈ expected
    # Only the middle cell is wider than its destination (0ydpxx9).
    wider = merge(data, (; mm = [data.mm[1], [3.0, 3.5], data.mm[3]]))
    @test_throws DimensionMismatch similar(data.yy[2]) .= wider.mm[2] .* wider.mm[2] .+ x
    @test_throws ContractValidationError bind_cell(rhs, wider)
end

# ── `.~` broadcasts to its left side's shape ──────────────────────────
# User decision `ReactiveKernels:julia-syntax/decisions/
# 2026-12-11T16-24-31-780-0ydpxx9`, "Refuse it": a right side whose broadcast
# is larger than the left side is refused; scalars and singleton axes expand.
@testset "`.~` right side wider than its left side" begin
    data = (; y = [0.1, 0.4, -0.3], Y = [0.1 0.2; 0.3 0.4; 0.5 0.6], c2 = [0.3, -0.4],
        s = 0.8, v = [0.5, 1.5, 2.5])
    lowered(ast) = lower_rkppl(ast, data; conditioned = (:y, :Y), mod = @__MODULE__)
    wide = [
        quote m ~ Normal(); y .~ Normal.(v' .+ m, s) end,
        quote z[1:4] .~ Normal.(v', 1); y .~ Normal.(sum(z), s) end,
        quote m[1:3] .~ Normal.(0, 1); y .~ Normal.(m', s) end,
        # s is supplied even if only the generated kernel needs it.
        # Dividing a sampled matrix by a scalar preserves both axes.
        quote B[1:3, 1:3] .~ Normal.(0, 1); mu = s \ B; y .~ Normal.(mu, 1) end,
        quote m ~ Normal(); mu = [m s]; y .~ Normal.(mu, 1) end,
    ]
    for ast in wide
        err = try
            bind_data(lowered(ast), data)
            nothing
        catch e
            e
        end
        # refused: four coordinates would carry sixteen terms (0ydpxx9).
        @test err isa ContractValidationError
        @test err !== nothing && occursin("larger than its left side", sprint(showerror, err))
    end
    # Scalars and singleton axes expand to the left side, as in Julia.
    m = 0.2
    for (ast, julia) in (
            (quote m ~ Normal(); C = repeat(c2', size(Y, 1)); Y .~ Normal.(C .+ m, s) end,
                sum(nl.(data.Y, data.c2' .+ m, data.s))),
            (quote m ~ Normal(); y .~ Normal.(m, s) end, sum(nl.(data.y, m, data.s))),
            (quote m ~ Normal(); Y .~ Normal.(v .+ m, s) end, sum(nl.(data.Y, data.v .+ m, data.s))))
        bound = bind_data(lowered(ast), data)
        built = build_kernel(bound)
        @test prepare_query(built, bound, :likelihood)(fill(m, built.layout.total)) ≈ julia
    end
end

@testset "a mixture takes its observation axes from component arguments" begin
    ast = quote
        m ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Normal.(m, 1), Normal.(2.0, 1)), Ref([0.3, 0.7]))
    end
    m = -0.5
    for n in (1, 4)
        y = [0.2i - 0.7 for i in 1:n]
        data = (; y)
        plan = lower_rkppl(ast, data; conditioned = (:y,), mod = @__MODULE__)
        bound = bind_data(plan, data)
        q = prepare_query(build_kernel(bound), bound, :likelihood)
        law = MixtureModel([Normal(m, 1), Normal(2.0, 1)], [0.3, 0.7])
        @test Base.invokelatest(q, [m]) ≈ sum(logpdf.(Ref(law), y))
    end

    # Refused under 0ydpxx9. The first component supplies a distinct mean
    # per observation, so its three rows cannot fit a one-entry target.
    wide = quote
        m ~ Normal(0, 1)
        y .~ MixtureModel.(vcat.(Normal.(x .+ m, 1), Normal.(2.0, 1)), Ref([0.3, 0.7]))
    end
    data = (; y = [0.2], x = [0.1, 0.4, 0.6])
    @test_throws DimensionMismatch similar(data.y) .= data.x .+ m
    plan = lower_rkppl(wide, data; conditioned = (:y,), mod = @__MODULE__)
    @test_throws "larger than its left side" bind_data(plan, data)
end

@testset "an adjoint supplies a row of laws to a matrix response" begin
    # Decision 0ydpxx9. The singleton row expands across the response.
    # A square input can hide an incorrect alignment, so vary both axes.
    bodies = Expr[]
    for (n, k) in ((0, 2), (1, 2), (2, 2), (3, 2), (7, 4))
        c = [0.2j - 0.6 for j in 1:k]
        Y = [sin(0.7i + j) for i in 1:n, j in 1:k]
        data = (; Y, c, s=0.8)
        function fit(ast)
            plan = lower_rkppl(ast, data; conditioned=(:Y,), mod=@__MODULE__)
            bound = bind_data(plan, data)
            @test bound.n_obs == n*k
            return bound, build_kernel(bound)
        end
        b, built = fit(quote Y .~ Normal.(c', s) end)
        q = prepare_query(built, b, :likelihood)
        @test Base.invokelatest(q, Float64[]) ≈ sum(nl.(Y, c', data.s))

        b, built = fit(quote m ~ Normal(); Y .~ Normal.(c' .+ m, s) end)
        q = prepare_query(built, b, :sampler)
        reference(m) = nl(m, 0, 1) + sum(nl.(Y, c' .+ m, data.s))
        for m in (-0.3, 0.2)
            @test Base.invokelatest(q, [m]) ≈ reference(m)
        end
        if n in (0, 3, 7)
            push!(bodies, Base.remove_linenums!(deepcopy(kernel_expr(b, built.layout))))
            m = -0.3
            sampler = prepare_sampler(built, b, [m];
                backend = DI.AutoEnzyme(; mode = Enzyme.Reverse))
            value, grad = sampler_value_and_gradient!(sampler, zeros(1), [m])
            @test value ≈ reference(m)
            h = cbrt(eps(Float64))
            @test only(grad) ≈ (reference(m+h)-reference(m-h))/(2h) rtol=2e-6 atol=2e-7
        end
        if n == k
            b, built = fit(quote Y .~ Normal.(c .+ c', s) end)
            q = prepare_query(built, b, :likelihood)
            @test Base.invokelatest(q, Float64[]) ≈ sum(nl.(Y, c .+ c', data.s))
        end
    end
    @test bodies[2] == bodies[3]
end

# ── Definition before use ─────────────────────────────────────────────
# User decision `ReactiveKernels:julia-syntax/decisions/
# 2026-12-11T16-24-21-679-1c6l3c5`, "Require definition before use".
@rkppl forward_call(x) = begin
    mu = x .+ shift
    shift ~ Normal(0, 1)
    return mu
end

@testset "a statement reads only names defined above it" begin
    data = (; x = [0.1, 0.2, 0.3], y = [0.0, 0.5, 1.0])
    forward = quote
        y .~ Normal.(mu, s)
        mu = x .+ m
        m ~ Normal(0, 1)
        s ~ Exponential(1)
    end
    err = try
        lower_rkppl(forward, data; conditioned = (:y,), mod = @__MODULE__)
        nothing
    catch e
        e
    end
    # refused: Julia's `UndefVarError` (1c6l3c5).
    @test err isa SurfaceLoweringError
    @test occursin("reads `mu` before line", err.message)
    @test occursin("UndefVarError", err.message)
    # The public model call checks the same statement order (1c6l3c5).
    m = RKPPLModel(forward, @__MODULE__)
    @test_throws SurfaceLoweringError (m(; x = data.x) | (; y = data.y))
    # refused: neither a submodel call nor a `begin` defines a later
    # binding at the point where Julia reads it (1c6l3c5).
    called = quote
        mu ~ forward_call(x)
        y .~ Normal.(mu, 1)
    end
    @test_throws "reads `shift` before line" lower_rkppl(called, data;
        conditioned = (:y,), mod = @__MODULE__)
    nested = quote
        y .~ Normal.(mu, 1)
        begin
            mu = x .+ 1
        end
    end
    @test_throws "reads `mu` before line" lower_rkppl(nested, data;
        conditioned = (:y,), mod = @__MODULE__)
    # Its own statement.
    own = quote
        s ~ Exponential(1)
        mu = mu + 1
        y .~ Normal.(mu, s)
    end
    # refused: `mu = mu + 1` reads `mu` before it exists (1c6l3c5).
    @test_throws SurfaceLoweringError lower_rkppl(own, data; conditioned = (:y,),
        mod = @__MODULE__)
    # In a `@plate` cell.
    cell = quote
        s ~ Exponential(1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(r, s)
            r = x[i] * 2
        end
    end
    # refused: as at model level (1c6l3c5).
    @test_throws SurfaceLoweringError lower_rkppl(cell, data; conditioned = (:y,),
        mod = @__MODULE__)
    # In order, the same program lowers.
    ordered = quote
        m ~ Normal(0, 1)
        s ~ Exponential(1)
        mu = x .+ m
        y .~ Normal.(mu, s)
    end
    @test lower_rkppl(ordered, data; conditioned = (:y,), mod = @__MODULE__) isa Any
end

@testset "a `@plate` cell assigns each of its names once" begin
    # User decision `1c6l3c5` (feedback 3): RKPPL allows no reassignment. The
    # refusal shows both statements as the author wrote them (snag
    # `refusal-of-a-sec-47b80d79`: it showed a generated column name).
    data = (; g = [1, 2, 3, 1], hx = [0.1, 0.2, 0.3, 0.4], y = [0.0, 0.5, 1.0, 1.5])
    refusal(model) = try
        lower_rkppl(model, data; conditioned = (:y,), mod = @__MODULE__)
        ""
    catch e
        e isa SurfaceLoweringError || rethrow()
        e.message
    end
    for (first, second) in (
            :(k = 1) => :(k = 2),                           # reads nothing
            :(k = g[i]) => :(k = g[i] + 1),                 # reads data
            :(k = b) => :(k = b + 2),                       # reads a parameter
            :(k = 1) => :(k = k + 1),                       # reads its first value
            :((k, j) = (1, 3)) => :((l, k) = (4, 2)))       # destructures
        observed = Expr(:block, LineNumberNode(4), first, LineNumberNode(5), :(a = hx[1] * k),
            LineNumberNode(6), second, LineNumberNode(7), :(y[i] ~ Normal(a + k + b, 1)))
        column = Expr(:block, LineNumberNode(4), first, LineNumberNode(5), :(a = hx[1] * k),
            LineNumberNode(6), second, LineNumberNode(7), :(loc[i] = a + k + b))
        for model in (
                quote
                    b ~ Normal(0, 1)
                    @plate for i in eachindex(y)
                        $observed
                    end
                end,
                quote
                    b ~ Normal(0, 1)
                    @plate for i in eachindex(y)
                        $column
                    end
                    y .~ Normal.(loc, 1)
                end)
            # refused: single assignment (1c6l3c5).
            message = refusal(model)
            @test occursin("in a `@plate` cell, `k` is assigned twice, as " *
                "`$(string(first))` (line 4) and then as `$(string(second))` (line 6)", message)
            @test !occursin("_rkppl", message) && !occursin("_ppl_", message)
        end
    end
    cell(statements) = quote
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            $statements
        end
    end
    # refused: also where nothing reads the second value, as at model level (1c6l3c5).
    @test occursin("`k` is assigned twice", refusal(cell(quote
        (u, k) = (hx[i], 1)
        (v, k) = (2u, 2)
        y[i] ~ Normal(u + v + b, 1)
    end)))
    # refused: the loop has already given `i` its value (1c6l3c5).
    message = refusal(cell(Expr(:block, LineNumberNode(4), :(a = hx[i]),
        LineNumberNode(5), :(i = 2), LineNumberNode(6), :(y[i] ~ Normal(a + b, 1)))))
    @test occursin("in a `@plate` cell, `i = 2` (line 5) assigns the loop variable `i`", message)
    # Julia keeps no value of `_`, so it can stand in several statements.
    unnamed = quote
        b ~ Normal(0, 1)
        @plate for i in eachindex(y)
            (_, u) = (g[i], hx[i])
            (_, v) = (u, 2u)
            y[i] ~ Normal(u + v + b, 1)
        end
    end
    bound = bind_data(lower_rkppl(unnamed, data; conditioned = (:y,), mod = @__MODULE__), data)
    @test prepare_query(build_kernel(bound), bound, :likelihood)([0.3]) ≈
        sum(nl(data.y[i], 3 * data.hx[i] + 0.3, 1) for i in eachindex(data.y))
end

# ── Plate shape-check scaling and soundness ───────────────────────────
_plate_val_shaped(x) = x > 0 ? [1.0, 2.0] : [1.0]
const _plate_row_calls = Ref(0)
_plate_rows(x) = (_plate_row_calls[] += 1; fill(x, 3))

function _plate_schedule_mode(bound)
    src = bound.draw_source
    standins = ReactiveKernelsPPL._shape_stand_ins(bound)
    env = Dict{Symbol,Any}(pairs(standins))
    names = ReactiveKernelsPPL._collect_binders!(union(src.inputs, keys(env)), src.model)
    outer = ReactiveKernelsPPL._ShapeLookup(env, bound)
    line = nothing
    for st in src.model.args
        st isa LineNumberNode && (line = st; continue)
        loop = ReactiveKernelsPPL._plate_loop(st)
        if loop !== nothing
            index, domain = loop.args[1].args
            cells = ReactiveKernelsPPL._shape_value(
                ReactiveKernelsPPL._draw_axis_expr(domain), loop, line, outer, src.mod, names)
            source = loop.args[2]
            cols = ReactiveKernelsPPL._shape_plate_columns(source, index)
            body = isempty(cols) ? source : ReactiveKernelsPPL._draw_cell_refs(source, index, cols)
            cellnames = union(names, (index,), values(cols))
            prepared = ReactiveKernelsPPL._shape_prepare_stmts(
                body.args, source.args, src.mod, cellnames, index)
            mode, _ = ReactiveKernelsPPL._shape_plate_schedule(
                prepared, index, cells, outer, src.mod, cellnames)
            return mode
        end
        ReactiveKernelsPPL._shape_statement!(env, st, st, line, outer, src.mod, names)
    end
    error("no @plate in bound plan")
end

@testset "plate shape check stays O(1) for dense plates and catches interior ragged mismatches" begin
    # 1. Dense scalar plate: uniform schedule, agrees with broadcast control, O(1) in n.
    loop_model = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in eachindex(x)
            y[i] ~ Normal(a + b * x[i], 1.0)
        end
    end
    small_x = sin.(1.0:10); small_y = cos.(1.0:10)
    small_plan = loop_model(; x = small_x) | (; y = small_y)
    @test _plate_schedule_mode(small_plan) === :uniform
    built_small = build_kernel(small_plan)
    @test Base.invokelatest(prepare_query(built_small, small_plan, :likelihood), [0.3, -0.2]) ≈
        sum(nl.(small_y, 0.3 .- 0.2 .* small_x, 1.0))

    big_n = 20_000
    big_x = sin.(1.0:big_n); big_y = cos.(1.0:big_n)
    big_plan = loop_model(; x = big_x) | (; y = big_y)
    @test _plate_schedule_mode(big_plan) === :uniform
    @test ReactiveKernelsPPL._check_julia_shapes(big_plan) === nothing

    # 2. Dense matrix column slice (`Categorical(P[:, i])` shape, as in Wren MNIST).
    cat_model = @rkppl begin
        W[1:3, 1:4] .~ Normal.(0, 1)
        logits = vcat(zeros(1, size(X, 1)), W * X')
        P = LogExpFunctions.softmax(logits; dims = 1)
        @plate for i in 1:size(X, 1)
            y[i] ~ Categorical(P[:, i])
        end
    end
    X_cat = reshape(sin.(1.0:(200 * 4)), 200, 4)
    y_cat = [mod1(i, 4) for i in 1:200]
    cat_plan = cat_model(; X = X_cat) | (; y = y_cat)
    @test _plate_schedule_mode(cat_plan) === :uniform

    # Passing a whole matrix or a 2D slice of a 3D array is still refused at binding.
    bad_cat_whole = @rkppl begin
        @plate for i in eachindex(y)
            y[i] ~ Categorical(P)
        end
    end
    @test_throws ContractValidationError (bad_cat_whole(; P = fill(0.25, 2, 2)) | (; y = [1, 2]))
    bad_cat_3d = @rkppl begin
        @plate for i in eachindex(y)
            y[i] ~ Categorical(P[:, :, i])
        end
    end
    @test_throws ContractValidationError (bad_cat_3d(; P = fill(0.25, 2, 2, 3)) | (; y = [1, 2, 1]))

    # 3. Indirect dense gather and loop-invariant branch condition stay `:uniform`.
    gather_model = @rkppl begin
        a ~ Normal(0, 1)
        z[1:4, 1:2] .~ Normal.(0, 1)
        @plate for i in eachindex(y)
            mu = a > 0 ? z[group[i], 1] : z[group[i], 2]
            y[i] ~ Normal(mu, 1.0)
        end
    end
    g_plan = gather_model(; group = [mod1(i, 4) for i in 1:500]) | (; y = zeros(500))
    @test _plate_schedule_mode(g_plan) === :uniform

    # 4. Dense nested `@plate` stays `:uniform`.
    nested_dense = @rkppl begin
        a ~ Normal(0, 1)
        b ~ Normal(0, 1)
        @plate for i in 1:N
            @plate for j in 1:M
                y[i][j] ~ Normal(a + b * X[i, j], 1.0)
            end
        end
    end
    nd_plan = nested_dense(; N = 40, M = 30, X = reshape(sin.(1.0:1200), 40, 30)) |
        (; y = [collect(cos.(1.0:30)) for _ in 1:40])
    @test _plate_schedule_mode(nd_plan) === :uniform

    # 5. Large ragged plate: `:keyed` catches an interior mismatch at row 2_500 of 5_000.
    ragged_model = @rkppl begin
        x ~ Normal(0, 1)
        @plate for i in eachindex(mm)
            r[i] = mm[i] .* mm[i] .+ x
            yy[i] .~ Normal.(r[i], 0.8)
        end
    end
    n_rag = 5_000
    lens = (2, 1, 3)
    mm_ok = [collect(range(1.0; length = lens[mod1(i, 3)])) for i in 1:n_rag]
    yy_ok = [collect(range(0.1; length = lens[mod1(i, 3)])) for i in 1:n_rag]
    rag_plan = ragged_model(; mm = mm_ok) | (; yy = yy_ok)
    @test _plate_schedule_mode(rag_plan) === :keyed

    mm_bad = copy(mm_ok)
    mm_bad[2_500] = [1.0, 2.0, 3.0, 4.0]
    @test_throws "do not broadcast with its left side" (ragged_model(; mm = mm_bad) | (; yy = yy_ok))
    mm_bad_wide = copy(mm_ok)
    mm_bad_wide[2_501] = [1.0, 2.0, 3.0]
    @test_throws "larger than its left side" (ragged_model(; mm = mm_bad_wide) | (; yy = yy_ok))

    # 6. Indirect ragged gather (`mm[group[i]]`) catches interior mismatch.
    ind_rag_model = @rkppl begin
        x ~ Normal(0, 1)
        @plate for i in eachindex(group)
            r[i] = mm[group[i]] .+ x
            yy[i] .~ Normal.(r[i], 0.8)
        end
    end
    ind_mm = [[1.0, 2.0], [3.0, 4.0, 5.0]]
    ind_yy = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
    ind_plan = ind_rag_model(; mm = ind_mm, group = [1, 1, 1]) | (; yy = ind_yy)
    @test _plate_schedule_mode(ind_plan) === :keyed
    @test_throws "do not broadcast with its left side" (
        ind_rag_model(; mm = ind_mm, group = [1, 2, 1]) | (; yy = ind_yy))

    # 7. Ragged slice of a flat dense vector (`x[starts[i]:ends[i]]`) catches interior mismatch.
    slice_model = @rkppl begin
        b ~ Normal(0, 1)
        @plate for i in eachindex(starts)
            r[i] = x[starts[i]:ends[i]] .* b
            yy[i] .~ Normal.(r[i], 1.0)
        end
    end
    slice_ok = (; x = collect(1.0:6.0), starts = [1, 3, 4], ends = [2, 3, 6])
    slice_yy = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]]
    slice_plan = slice_model(; slice_ok...) | (; yy = slice_yy)
    @test _plate_schedule_mode(slice_plan) === :keyed
    slice_bad = merge(slice_ok, (; ends = [2, 4, 6]))
    @test_throws "larger than its left side" (slice_model(; slice_bad...) | (; yy = slice_yy))

    # 8. Integer-vector gather (`z[left[i]]`) catches interior mismatch.
    iv_gather_model = @rkppl begin
        z[1:4] .~ Normal.(0, 1)
        @plate for i in eachindex(left)
            yy[i] .~ Normal.(z[left[i]], 1.0)
        end
    end
    iv_ok = (; left = [[1, 2], [3], [2, 3, 4]])
    iv_yy = [[0.1, 0.2], [0.3], [0.4, 0.5, 0.6]]
    iv_plan = iv_gather_model(; iv_ok...) | (; yy = iv_yy)
    @test _plate_schedule_mode(iv_plan) === :keyed
    @test_throws "larger than its left side" (
        iv_gather_model(; left = [[1, 2], [1, 3], [2, 3, 4]]) | (; yy = iv_yy))

    # 9. Heterogeneous `Vector{Any}` (scalar on row 1, vector/matrix on interior row) refused.
    het_scalar = @rkppl begin
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            y[i] ~ Normal(a + x[i], 1.0)
        end
    end
    @test_throws ContractValidationError (
        het_scalar(; x = Any[1.0, [1.0, 2.0], 3.0]) | (; y = [0.1, 0.2, 0.3]))

    het_cat = @rkppl begin
        @plate for i in eachindex(y)
            y[i] ~ Categorical(ps[i])
        end
    end
    @test_throws ContractValidationError (
        het_cat(; ps = Any[[0.5, 0.5], [0.5 0.5; 0.5 0.5], [0.5, 0.5]]) | (; y = [1, 1, 2]))

    # 10. Vector of NamedTuples with interior field-length mismatch refused.
    recs_ok = [(; x = [1.0, 2.0]), (; x = [3.0])]
    nt_plan = lower_rkppl(quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(recs)
            yy[i] .~ Normal.(recs[i].x .+ a, 1.0)
        end
    end, (; recs = recs_ok, yy = [[0.1, 0.2], [0.3]]); conditioned = (:yy,), mod = @__MODULE__)
    nt_bound = bind_data(nt_plan, (; recs = recs_ok, yy = [[0.1, 0.2], [0.3]]))
    @test _plate_schedule_mode(nt_bound) === :keyed
    recs_bad = [(; x = [1.0, 2.0]), (; x = [3.0, 4.0])]
    @test_throws "larger than its left side" bind_data(
        nt_plan, (; recs = recs_bad, yy = [[0.1, 0.2], [0.3]]))
end

@testset "plate shape check stays sound on value-dependent bodies and early-cell runtime errors" begin
    # 1. Index-varying branch condition (`flag[i] ? ... : ...`) falls back to `:full` and refuses interior arm.
    branch_ast = quote
        a ~ Normal(0, 1)
        z[1:3] .~ Normal.(0, 1)
        @plate for i in eachindex(y)
            mu = flag[i] ? a + x[i] : exp(z)
            y[i] ~ Normal(mu, 1.0)
        end
    end
    d_br_ok = (; flag = [true, true, true], x = [0.1, 0.2, 0.3], y = [0.0, 0.1, 0.2])
    p_br = lower_rkppl(branch_ast, d_br_ok; conditioned = (:y,), mod = @__MODULE__)
    b_br = bind_data(p_br, d_br_ok)
    @test _plate_schedule_mode(b_br) === :full
    err_br = try
        bind_data(p_br, merge(d_br_ok, (; flag = [true, false, true])))
        nothing
    catch e
        e
    end
    @test err_br isa ContractValidationError
    @test err_br !== nothing && occursin("exp.(", sprint(showerror, err_br))

    # Scheduling an invariant branch cannot run a helper in the unused arm.
    lazy_ast = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(y)
            mu = use_x ? x[clamp(i, 1, 3)] : _plate_rows(a)[i]
            y[i] ~ Normal(a + mu, 1.0)
        end
    end
    d_lazy = (; use_x = true, x = [0.1, 0.2, 0.3], y = [0.0, 0.1, 0.2])
    p_lazy = lower_rkppl(lazy_ast, d_lazy; conditioned = (:y,), mod = @__MODULE__)
    _plate_row_calls[] = 0
    @test _plate_schedule_mode(bind_data(p_lazy, d_lazy)) === :full
    @test _plate_row_calls[] == 0

    # 2. Value-dependent `ifelse(flag[i], scalar, vector)` falls back to `:full` and refuses interior row.
    ifelse_ast = quote
        a ~ Normal(0, 1)
        z[1:3] .~ Normal.(0, 1)
        @plate for i in eachindex(y)
            mu = ifelse(flag[i], a, z)
            y[i] ~ Normal(mu, 1.0)
        end
    end
    p_if = lower_rkppl(ifelse_ast, d_br_ok; conditioned = (:y,), mod = @__MODULE__)
    @test _plate_schedule_mode(bind_data(p_if, d_br_ok)) === :full
    @test_throws ContractValidationError bind_data(p_if, merge(d_br_ok, (; flag = [true, false, true])))

    # 3. The law must fit its left side at every row (decision 0ydpxx9).
    # Only the middle value changes. The types and axes of all inputs stay the same.
    @testset "value-dependent size in $expr" for (expr, v, good, bad) in (
            (:(zeros(k[i])), nothing, 1, 3),
            (:(first(v, k[i])), [1., 2.], 1, 2),
            (:(last(v, k[i])), [1., 2.], 1, 2),
            (:(diag(v, k[i])), [1. 2.; 3. 4.], 1, 0),
            (:(vec(sum(permutedims(v, k[i]); dims = 1))), ones(2, 1), [1, 2], [2, 1]),
            (:(min(v, k[i])), [1., 2.], [0.], [3.]))
        ast = quote
            a ~ Normal(0, 1)
            @plate for i in eachindex(k)
                r[i] = $expr .+ a
                yy[i] .~ Normal.(r[i], 1.0)
            end
        end
        data = (; k = fill(good, 3), yy = [[0.1], [0.2], [0.3]])
        v === nothing || (data = merge(data, (; v)))
        plan = lower_rkppl(ast, data; conditioned = (:yy,), mod = @__MODULE__)
        @test _plate_schedule_mode(bind_data(plan, data)) === :full
        @test_throws "larger than its left side" bind_data(plan, merge(data, (; k = [good, bad, good])))
    end

    # 4. Module function whose output shape depends on value falls back to `:full` and catches interior mismatch.
    modfn_ast = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            r[i] = _plate_val_shaped(x[i]) .+ a
            yy[i] .~ Normal.(r[i], 1.0)
        end
    end
    d_mf_ok = (; x = [-1.0, -2.0, -3.0], yy = [[0.1], [0.2], [0.3]])
    p_mf = lower_rkppl(modfn_ast, d_mf_ok; conditioned = (:yy,), mod = @__MODULE__)
    @test _plate_schedule_mode(bind_data(p_mf, d_mf_ok)) === :full
    @test_throws "larger than its left side" bind_data(p_mf, merge(d_mf_ok, (; x = [-1.0, 2.0, -3.0])))

    # 5. Early-cell DomainError does not certify a uniform plate; cell 2 still refuses.
    dom_ast = quote
        a ~ Normal(0, 1)
        @plate for i in eachindex(x)
            u = log(x[i])
            y[i] ~ Normal(u + v, 1.0)
        end
    end
    d_dom = (; x = [-1.0, 2.0, 3.0], v = [1.0, 2.0], y = [0.1, 0.2, 0.3])
    @test_throws ContractValidationError bind_data(
        lower_rkppl(dom_ast, d_dom; conditioned = (:y,), mod = @__MODULE__), d_dom)

    # 6. Early-cell BoundsError does not certify a uniform plate; cell 2 still refuses.
    oob_ast = quote
        z[1:2] .~ Normal.(0, 1)
        @plate for i in eachindex(group)
            u = z[group[i]]
            y[i] ~ Normal(u + v, 1.0)
        end
    end
    d_oob = (; group = [99, 1, 2], v = [1.0, 2.0], y = [0.1, 0.2, 0.3])
    @test_throws ContractValidationError bind_data(
        lower_rkppl(oob_ast, d_oob; conditioned = (:y,), mod = @__MODULE__), d_oob)
end

end
