# A `@plate` cell reads one entry of a matrix at the loop index (`M[i, 2]`,
# `M[idx[i], 2]`, `M[2, i]`) as the Julia loop does: in a definition, a prior
# or an observation cell, inline or through a cell local. Unless something else
# in the plate kept its cells, such a read was refused at lowering with
# "one-dimensional cell refs only (`v[i]`)" (snag plate-cell-entry-0ee25c6b).
module CellMatrixEntryTests
using ReactiveKernels, ReactiveKernelsPPL, DifferentiationInterface, Enzyme, Test
import Distributions as D

const BACKEND = AutoEnzyme(; mode=Enzyme.Reverse)

plate(range, cells...) = Expr(:macrocall, Symbol("@plate"), LineNumberNode(0),
    Expr(:for, :(i = $range), Expr(:block, cells...)))

function differences(f, p)
    h = cbrt(eps(Float64))
    out = similar(p)
    for j in eachindex(p)
        up, down = copy(p), copy(p)
        up[j] += h
        down[j] -= h
        out[j] = (f(up) - f(down)) / (2h)
    end
    return out
end

# `M` is a model-scope matrix value computed from a declared vector, the
# program BayesianRegressionModels emits for `M = reshape(exp.(z), n, 3)`.
function program(site, read)
    cells = site === :observation ? (:(y[i] ~ Normal(c[i] * log($read), 1.0)),) :
        site === :definition ? (:(r[i] = c[i] * log($read)),) :
        site === :local ? (:(e = $read), :(r[i] = c[i] * log(e))) :
        (:(w[i] ~ Normal(log($read), 1.0)),)
    tail = site === :observation ? () : site === :prior ? (:(y .~ Normal.(w, 1.0)),) :
        (:(y .~ Normal.(r, 1.0)),)
    return Expr(:block, :(z[1:nz] .~ Normal.(0.0, 1.0)),
        :(M = reshape(exp.(z), n, 3)), plate(:(eachindex(y)), cells...), tail...)
end

function fixture(ast, data; values)
    plan = lower_rkppl(ast, values ? data : Tuple(keys(data));
        mod=@__MODULE__, conditioned=(:y,))
    bound = bind_data(plan, data)
    built = build_kernel(bound)
    p = [0.1sin(j) + 0.05j for j in 1:built.layout.total]
    sampler = prepare_sampler(built, bound, p; backend=BACKEND)
    return (; built, p, sampler)
end

function check(fx, data, oracle)
    (; built, p, sampler) = fx
    saved = deepcopy(data)
    target(v) = oracle(constrain(built.layout, v)) + logjac(built.layout, v)
    for shift in (0.0, 0.35)
        v = p .+ shift
        original = copy(v)
        @test sampler(v) ≈ target(v) rtol=1e-12
        value, grad = sampler_value_and_gradient!(sampler, similar(v), v)
        @test value ≈ target(v) rtol=1e-12
        @test grad ≈ differences(target, v) rtol=1e-5 atol=1e-7
        @test v == original
    end
    @test data == saved
end

structure(built) = [(e.kind, e.depth) for e in recipe_inventory(built.spec)
    if e.kind !== :ordinary]

entry(read, M, data, i) = read === :row ? M[i, 2] : read === :gather ? M[data.idx[i], 2] :
    M[i, end]

@testset "a plate cell reads a matrix entry at the loop index" begin
    reads = (row = :(M[i, 2]), gather = :(M[idx[i], 2]), last = :(M[i, end]))
    for site in (:observation, :definition, :local, :prior), (name, read) in pairs(reads),
            values in (false, true)
        structures = Any[]
        for n in (0, 2, 5)
            data = (; y=[0.4cos(j) for j in 1:n], c=[0.5 + 0.25j for j in 1:n],
                idx=collect(n:-1:1), n, nz=3n)
            function oracle(q)
                M = reshape(exp.(q.z), n, 3)
                lp = sum(D.logpdf.(D.Normal(), q.z); init=0.0)
                m = [entry(name, M, data, i) for i in 1:n]
                if site === :prior
                    lp += sum(D.logpdf.(D.Normal.(log.(m), 1.0), q.w); init=0.0)
                    return lp + sum(D.logpdf.(D.Normal.(q.w, 1.0), data.y); init=0.0)
                end
                return lp + sum(D.logpdf.(D.Normal.(data.c .* log.(m), 1.0), data.y); init=0.0)
            end
            fx = fixture(program(site, read), data; values)
            check(fx, data, oracle)
            n > 0 && push!(structures, structure(fx.built))
        end
        # Retained iteration: the cell body is one RK plate whatever `n` is.
        @test structures[1] == structures[2]
        @test any(s -> s[1] === :plate, first(structures))
    end
end

@testset "a plate over the columns reads M[2, i]" begin
    for values in (false, true), k in (1, 4)
        data = (; y=[0.3, -0.1], n=3, nz=3k, k)
        ast = quote
            z[1:nz] .~ Normal.(0.0, 1.0)
            M = reshape(exp.(z), n, k)
            @plate for i in 1:k
                r[i] = log(M[2, i])
            end
            y .~ Normal.(sum(r), 1.0)
        end
        function oracle(q)
            M = reshape(exp.(q.z), 3, k)
            s = sum(log(M[2, i]) for i in 1:k)
            sum(D.logpdf.(D.Normal(), q.z)) + sum(D.logpdf.(D.Normal(s, 1.0), data.y))
        end
        check(fixture(ast, data; values), data, oracle)
    end
end

# ReactiveKernels todo 0n4xok5: a scalar cell reads two-axis arrays declared
# over `levels(…)` at a label and a literal column, the same model as the
# array-cell spelling `b[i, 1:1] = tau[s[i], :] .* z[g[i], :]`.
@testset "a scalar cell reads level arrays at a label and a column" begin
    scalar = quote
        tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
        z[levels(g), 1:1] .~ Normal.(0, 1)
        @plate for i in eachindex(g)
            m[i] = tau[s[i], 1] * z[g[i], 1]
        end
        y .~ Normal.(m, 1.0)
    end
    array = quote
        tau[levels(s), 1:1] .~ restricted.(Normal(0, 1), 0.0, Inf)
        z[levels(g), 1:1] .~ Normal.(0, 1)
        @plate for i in eachindex(g)
            b[i, 1:1] = tau[s[i], :] .* z[g[i], :]
        end
        m = b[:, 1]
        y .~ Normal.(m, 1.0)
    end
    for (g, s) in (([3, 1, 3, 2, 1], [7, 7, 9, 9, 7]),
            (["b", "a", "b", "c", "a"], ["x", "x", "y", "y", "x"])), values in (false, true)
        data = (; g, s, y=[0.3, -0.2, 0.5, 0.1, 0.0])
        fx = fixture(scalar, data; values)
        control = fixture(array, data; values)
        @test coordinate_names(fx.built.layout) == coordinate_names(control.built.layout)
        for shift in (0.0, 0.35)
            v = fx.p .+ shift
            expected = sampler_value_and_gradient!(control.sampler, similar(v), v)
            actual = sampler_value_and_gradient!(fx.sampler, similar(v), v)
            @test actual[1] ≈ expected[1] rtol=1e-12
            @test actual[2] ≈ expected[2] rtol=1e-10
            @test actual[2] ≈ differences(fx.sampler, v) rtol=1e-5 atol=1e-7
        end
    end
end

@testset "a definition cell reads an entry of a data matrix" begin
    for values in (false, true), n in (0, 3)
        data = (; X=[j + 0.5k for j in 1:n, k in 1:2], y=[0.1j for j in 1:n])
        ast = quote
            b ~ Normal(0, 1)
            @plate for i in eachindex(y)
                r[i] = b * X[i, 2]
            end
            y .~ Normal.(r, 1.0)
        end
        oracle(q) = D.logpdf(D.Normal(), q.b) +
            sum(D.logpdf.(D.Normal.(q.b .* data.X[:, 2], 1.0), data.y); init=0.0)
        check(fixture(ast, data; values), data, oracle)
    end
end
end
