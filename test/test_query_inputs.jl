module QueryInputsTests
using ReactiveKernels, ReactiveKernelsPPL, Test
import Distributions

# Runtime inputs (snag rkppl-prepare-qu-753cb7c9; design decision 0jt3vu3,
# option 1): `prepare_query(built, plan, want; inputs = (:x,))` prepares once
# and is called as `q(u, xx)`, giving what a binding with `x = xx` gives.
# Everything a binding computes from `x` is evaluated again per call; what a
# call cannot check or reproduce is refused, naming why.

_rebound(built, plan, want, u) = prepare_query(built, plan, want)(u)

# A design: the model's inputs are bound and its response `y` is conditioned
# on without a value, so the sites `y` reads are parameters, as in a fit. A
# model call that omits `y` observes nothing and has no coordinates.
function _design(model; inputs...)
    data = (; inputs...)
    return bind_data(lower_rkppl(model, data; conditioned = (:y,)), data)
end

_refused(f, needle) = try
    f()
    false
catch e
    e isa ContractValidationError && occursin(needle, sprint(showerror, e))
end
_mismatch(f, needle) = try
    f()
    false
catch e
    e isa ArgumentError && occursin(needle, sprint(showerror, e))
end

dbl(v) = 2 .* v
nbig(v) = count(>(0.5), v)

# The reporter's toy: a recursion over data `x`, the response absent.
const QI_SCAN = @rkppl begin
    rho ~ LogNormal(0.0, 1.0)
    level ~ Normal(0.0, 1.0)
    @scan begin
        state[1] = x[1]
        for t in 2:n
            state[t] = exp(-rho) * state[t - 1] + x[t]
        end
    end
    background = level .+ state
    m = background .+ 0.0
    y .~ Normal.(m, 1.0)
end

@testset "a scan over runtime data matches rebinding, bit for bit" begin
    n = 40
    design = _design(QI_SCAN; n, x = rand(n))
    built = build_kernel(design)
    u = randn(built.layout.total)
    q = prepare_query(built, design, (:background,); inputs = (:x,))
    both = prepare_query(built, design, (:background, :state); inputs = :x)
    for _ in 1:5
        xx = rand(n)
        expected = _rebound(built, _design(QI_SCAN; n, x = xx), (:background,), u)
        @test q(u, xx) == expected
        @test both(u, xx) ==
            _rebound(built, _design(QI_SCAN; n, x = xx), (:background, :state), u)
    end
    @test occursin("q(u, x)", sprint(show, q))
end

const QI_DEFINED = @rkppl begin
    level ~ Normal(0.0, 1.0)
    w = dbl(x)
    background = level .+ w
    y .~ Normal.(background, 1.0)
end

const QI_INLINE = @rkppl begin
    level ~ Normal(0.0, 1.0)
    background = level .+ dbl(x)
    y .~ Normal.(background, 1.0)
end

@testset "what binding computes from an input follows the call" begin
    x0, x1 = collect(1.0:5.0), collect(10.0:14.0)
    for model in (QI_DEFINED, QI_INLINE)
        design = _design(model; x = x0)
        built = build_kernel(design)
        u = [0.25]
        q = prepare_query(built, design, (:background,); inputs = (:x,))
        @test q(u, x1) == _rebound(built, _design(model; x = x1), (:background,), u)
        @test q(u, x1) == 0.25 .+ 2 .* x1
        # The binding's own values reproduce the bound query.
        @test q(u, x0) == _rebound(built, design, (:background,), u)
    end
end

const QI_SCALAR = @rkppl begin
    level ~ Normal(0.0, 1.0)
    background = level .+ s .* x
    y .~ Normal.(background, 1.0)
end

@testset "a bound number is named as authored" begin
    x0, x1 = collect(1.0:5.0), collect(10.0:14.0)
    design = _design(QI_SCALAR; x = x0, s = 2.0)
    built = build_kernel(design)
    u = [-0.5]
    q = prepare_query(built, design, (:background,); inputs = (:s, :x))
    @test q(u, 3.0, x1) ==
        _rebound(built, _design(QI_SCALAR; x = x1, s = 3.0), (:background,), u)
    qs = prepare_query(built, design, (:background,); inputs = (:s,))
    @test qs(u, 3.0) == -0.5 .+ 3.0 .* x0
end

@testset "presets take runtime inputs; observations stay bound" begin
    x0, x1 = collect(1.0:5.0), collect(10.0:14.0)
    yv = collect(21.0:25.0)
    design = QI_DEFINED(; x = x0) | (; y = yv)
    built = build_kernel(design)
    u = [0.75]
    observed(xx) = QI_DEFINED(; x = xx) | (; y = yv)
    for preset in (:likelihood, :pointwise, :observations, :sampler)
        q = prepare_query(built, design, preset; inputs = (:x,))
        @test q(u, x1) == _rebound(built, observed(x1), preset, u)
    end
    # The likelihood observes the bound `y` at the call's `x`.
    q = prepare_query(built, design, :likelihood; inputs = (:x,))
    @test q(u, x1) ≈
        sum(Distributions.logpdf.(Distributions.Normal.(0.75 .+ 2 .* x1, 1.0), yv))
    # Exemplars of the parameter vector cover the inputs from the binding.
    q = prepare_query(built, design, :likelihood; inputs = (:x,), exemplars = (u,))
    @test q(u, x1) == _rebound(built, observed(x1), :likelihood, u)
end

const QI_MATRIX = @rkppl begin
    X = hcat(ones(length(x)), x)
    b[axes(X, 2)] .~ Normal.(0, 2)
    mu = X * b
    y .~ Normal.(mu, 1.0)
end

@testset "a value matrix over an input follows the call" begin
    x0, x1 = [-1.0, 0.5, 2.0], [3.0, -2.0, 0.25]
    design = _design(QI_MATRIX; x = x0)
    built = build_kernel(design)
    u = [0.2, -0.3]
    q = prepare_query(built, design, (:mu,); inputs = (:x,))
    @test q(u, x1) == _rebound(built, _design(QI_MATRIX; x = x1), (:mu,), u)
    @test q(u, x1) ≈ 0.2 .- 0.3 .* x1
end

const QI_COUNTED = @rkppl begin
    level ~ Normal(0.0, 1.0)
    k = nbig(x)
    background = level .+ k .* x
    y .~ Normal.(background, 1.0)
end

@testset "per-call checks" begin
    x0 = [0.1, 0.9, 0.2]
    design = _design(QI_COUNTED; x = x0)
    built = build_kernel(design)
    u = [0.0]
    q = prepare_query(built, design, (:background,); inputs = (:x,))
    # Floating-point values may change ...
    @test q(u, [0.2, 0.8, 0.3]) == 1 .* [0.2, 0.8, 0.3]
    # ... but an integer binding computes from them may not: it may index,
    # count or size the program the preparation holds.
    @test _mismatch(() -> q(u, [0.9, 0.8, 0.3]), "`k`")
    # The program and its extents are the binding's: type and size stay.
    @test _mismatch(() -> q(u, [0.1, 0.2]), "size")
    @test _mismatch(() -> q(u, Float32[0.1, 0.2, 0.3]), "type")
    @test _mismatch(() -> q(u), "1 runtime input")
end

const QI_FACTOR = @rkppl begin
    c[levels(g)] .~ Normal.(0, 2)
    mu = c[g] .+ x
    y .~ Normal.(mu, 1.0)
end

const QI_DERIVED_OBSERVATION = @rkppl begin
    level ~ Normal(0.0, 1.0)
    z = dbl(x)
    z .~ Normal.(level, 1.0)
end

# `QI_DEFINED` with a second observation, `seen`, which reads `level`: with
# `y` pinned in the call, `seen` is what makes `level` a parameter.
const QI_PINNED = @rkppl begin
    level ~ Normal(0.0, 1.0)
    w = dbl(x)
    background = level .+ w
    y .~ Normal.(background, 1.0)
    seen ~ Normal(level, 1.0)
end

@testset "refused inputs name why" begin
    x0 = collect(1.0:5.0)
    design = QI_DEFINED(; x = x0) | (; y = rand(5))
    built = build_kernel(design)
    # Only data values the binding was given can be supplied.
    @test _refused(() -> prepare_query(built, design, :likelihood; inputs = (:z,)),
        "has no data value `z`")
    @test _refused(() -> prepare_query(built, design, :likelihood; inputs = (:w,)),
        "computed by binding")
    @test _refused(() -> prepare_query(built, design, :likelihood; inputs = (:x, :x)),
        "twice")
    # Binding checks observations (support, missing entries); a call would
    # not. That covers an observation binding computes from the input.
    @test _refused(() -> prepare_query(built, design, :likelihood; inputs = (:y,)),
        "as an observation")
    derived = QI_DERIVED_OBSERVATION(; x = x0)
    @test _refused(() -> prepare_query(build_kernel(derived), derived, :likelihood;
        inputs = (:x,)), "computes `z`")
    # A value pinned in the call is data, not an observation.
    pinned = QI_PINNED(; x = x0, y = rand(5)) | (; seen = 0.5)
    qp = prepare_query(build_kernel(pinned), pinned, (:background,); inputs = (:y,))
    @test qp([0.0], rand(5)) == 2 .* x0
    # Integer data index, count and size the program; binding checks them.
    scan = _design(QI_SCAN; n = 4, x = rand(4))
    @test _refused(() -> prepare_query(build_kernel(scan), scan, (:background,);
        inputs = (:n,)), "floating-point")
    # Factor labels map to level codes at binding.
    factor = _design(QI_FACTOR; g = [2.0, 1.0, 2.0], x = [0.1, 0.2, 0.3])
    @test _refused(() -> prepare_query(build_kernel(factor), factor, (:mu,);
        inputs = (:g,)), "level codes")
    q = prepare_query(build_kernel(factor), factor, (:mu,); inputs = (:x,))
    @test length(q(zeros(2), [1.0, 2.0, 3.0])) == 3
end

# A new method installed after binding must not leak into the running
# caller's check of the binding, or into the per-call evaluation of w.
function _changed_input_helper()
    x = [0.1, 0.2]
    plan = _design(QI_DEFINED; x)
    built = build_kernel(plan)
    @eval dbl(v::Vector{Float64}) = 3 .* v
    q = prepare_query(built, plan, (:background,); inputs = (:x,))
    xx = reverse(x)
    @test q([0.25], xx) == 0.25 .+ 2 .* xx
    @test Base.invokelatest(dbl, xx) == 3 .* xx
end

@testset "runtime inputs use the preparing caller's methods" begin
    _changed_input_helper()
end

# Plate columns over data alone: binding interprets their cells row by row, and
# a query runs a program of each (17844fc).
half(v) = v > 0 ? v / 2 : 0.0
const QI_PLATE_BRANCH = @rkppl begin
    level ~ Normal(0.0, 1.0)
    @plate for i in eachindex(x)
        z[i] = x[i] > 0 ? half(x[i]) : exp(x[i]) - 1.0
    end
    w = cumsum(z)
    background = level .+ w
    y .~ Normal.(background, 1.0)
end
const QI_PLATE_SCAN = @rkppl begin
    level ~ Normal(0.0, 1.0)
    @plate for i in eachindex(x)
        @scan begin
            s[1] = x[i]
            for t in 2:3
                s[t] = 0.5 * s[t - 1] + x[i]
            end
        end
        z[i] = s[3]
    end
    w = cumsum(z)
    background = level .+ w
    y .~ Normal.(background, 1.0)
end
const QI_PLATE_INDEX = @rkppl begin
    level ~ Normal(0.0, 1.0)
    @plate for i in eachindex(x)
        k = trunc(Int, x[i])
        z[i] = x[i] > 0 ? table[k] : 0.0
    end
    w = cumsum(z)
    background = level .+ w
    y .~ Normal.(background, 1.0)
end
const QI_PLATE_MIXED = @rkppl begin
    level ~ Normal(0.0, 1.0)
    @plate for i in eachindex(x)
        z[i] = x[i] > 0 ? 1 : x[i]
    end
    w = cumsum(z)
    background = level .+ w
    y .~ Normal.(background, 1.0)
end
const QI_PLATE_ACCURACY = @rkppl begin
    level ~ Normal(0.0, 1.0)
    @plate for i in eachindex(x)
        z[i] = x[i] > 0 ? log(1 + exp(x[i])) - sum(x) : log(1 - exp(x[i]))
    end
    w = cumsum(z)
    background = level .+ w
    y .~ Normal.(background, 1.0)
end

@testset "a query runs a program of a data-only plate column" begin
    n = 200
    x0, x1 = randn(n), randn(n)
    for model in (QI_PLATE_BRANCH, QI_PLATE_ACCURACY, QI_PLATE_SCAN)
        design = _design(model; x = x0)
        built = build_kernel(design)
        q = prepare_query(built, design, (:background,); inputs = (:x,))
        @test :z in keys(q.derived.plates)
        programs = copy(q.derived.plates)
        values = [q([0.25], x) for x in (x1, x0)]
        @test values[1] == _rebound(built, _design(model; x = x1), (:background,), [0.25])
        @test values[2] == _rebound(built, design, (:background,), [0.25])
        # The interpreter allocates for every operation of every row.
        compiled = @allocated q([0.25], x1)
        empty!(q.derived.plates)
        @test [q([0.25], x) for x in (x1, x0)] == values
        @test compiled < (@allocated q([0.25], x1)) / 10
        merge!(q.derived.plates, programs)
        # One query on several tasks: a program holds no state of a call.
        tasks = [Threads.@spawn(q([0.25], isodd(k) ? x1 : x0)) for k in 1:8]
        @test all(k -> fetch(tasks[k]) == values[isodd(k) ? 1 : 2], 1:8)
    end
    # A row that fails names its cause, as at binding.
    table = randn(5)
    design = _design(QI_PLATE_INDEX; x = [1.0, 5.0, 2.0], table)
    q = prepare_query(build_kernel(design), design, (:background,); inputs = (:x,))
    @test :z in keys(q.derived.plates)
    @test q([0.0], [2.0, -1.0, 5.0]) == cumsum([table[2], 0.0, table[5]])
    @test _refused(() -> q([0.0], [1.0, 9.0, 2.0]), "BoundsError")
    # A column whose rows have several types keeps the type its values have,
    # which a call may not change.
    design = _design(QI_PLATE_MIXED; x = [-1.0, -2.0])
    q = prepare_query(build_kernel(design), design, (:background,); inputs = (:x,))
    @test isempty(q.derived.plates)
    @test q([0.0], [-3.0, -4.0]) == [-3.0, -7.0]
    @test _mismatch(() -> q([0.0], [3.0, -4.0]), "Vector{Real}")
end

@testset "a long data-only plate column is compiled at binding" begin
    n = ReactiveKernelsPPL._COMPILED_PLATE_ROWS
    interpreted(f, x) = cumsum([f(v) for v in x])
    x = randn(n)
    bound(model, x; kw...) = _design(model; x, kw...).columns[:w]
    @test bound(QI_PLATE_BRANCH, x) ==
        interpreted(v -> v > 0 ? half(v) : exp(v) - 1.0, x)
    @test bound(QI_PLATE_SCAN, x) == interpreted(v -> 0.5 * (0.5 * v + v) + v, x)
    mixed = bound(QI_PLATE_MIXED, x)
    @test mixed isa Vector{Real} && mixed == interpreted(v -> v > 0 ? 1 : v, x)
    x[end] = 9.0
    @test _refused(() -> bound(QI_PLATE_INDEX, x; table = ones(8)), "BoundsError")
    # The two evaluations of one column, digit for digit: a preparation would
    # write these cells in more accurate forms (`expm1`, `log1p`, `log1pexp`).
    x = x[1:50]
    lookup(nm) = nm === :x ? x : error("unexpected read of $nm")
    for model in (QI_PLATE_BRANCH, QI_PLATE_ACCURACY)
        column = ReactiveKernelsPPL._definition_exprs(_design(model; x))[1][:z]
        compiled = ReactiveKernelsPPL._compiled_plate_column(column, lookup)
        @test compiled isa Vector{Float64}
        @test compiled == ReactiveKernelsPPL._eval_plate_column(column, lookup, :z)
    end
end

# The program of a cell calls the methods of the caller that prepared it.
function _changed_cell_helper()
    x = [0.5, -0.5]
    plan = _design(QI_PLATE_BRANCH; x)
    built = build_kernel(plan)
    @eval half(v::Float64) = 100.0
    q = prepare_query(built, plan, (:background,); inputs = (:x,))
    @test :z in keys(q.derived.plates)
    @test q([0.0], [0.25, 1.0]) == cumsum([0.125, 0.5])
    @test Base.invokelatest(half, 0.25) == 100.0
end

@testset "a plate column's program uses the preparing caller's methods" begin
    _changed_cell_helper()
end

end # module
