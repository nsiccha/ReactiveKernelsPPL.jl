using DifferentiationInterface, Distributions, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test

# A `@plate` output whose cells are vectors is one vector per cell at model
# scope, as the Julia loop leaves it (snag `summing-a-plate-eba2648d`, BRM
# decision `09e0gc5`): `sum(cells)` adds the cells elementwise, `cells[g]` is
# cell `g`'s vector and `cells[k]` the cells `k`. That holds whether the cell
# reads one array per index (`A[i]`) or builds its vector from scalar reads
# (`[b * a1[i], b * a2[i]]`), and a value computed from such reads is a
# location like any other vector.

const _VPO_A = [[1.0, 2.0], [3.0, -1.0], [0.5, 0.25], [-2.0, 7.0]]
const _VPO_A1 = first.(_VPO_A)
const _VPO_A2 = last.(_VPO_A)
const _VPO_K = [4, 1]
const _VPO_OBS = [4.0, 1.5]

_vpo_flatten(c) = eltype(c) <: Number ? c :
    isempty(c) ? eltype(eltype(c))[] : reduce(vcat, c)
_vpo_cells(b) = [b .* x for x in _VPO_A]
_vpo_query(built, bound, name, u) = Base.invokelatest(ReactiveKernels.prepare(built.spec;
    have = built.spec.have_names, want = (name,),
    bound = NamedTuple(k => v for (k, v) in bound.columns)), u)

# The density, its native Enzyme Reverse gradient and the named values, at
# two points, against the Julia loop's cells. Every location is `b` times a
# data vector, so its derivative is the location at `b = 1`.
function _vpo_check(bound, location; values = ())
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, [0.3];
        backend = AutoEnzyme(; mode = Enzyme.Reverse))
    for b in (0.3, -1.2)
        n = location(_vpo_cells(b))
        dn = location(_vpo_cells(1.0))
        expected = logpdf(Normal(), b) + sum(logpdf.(Normal.(n, 1.0), _VPO_OBS))
        @test sampler([b]) ≈ expected rtol = 1e-12
        g = zeros(1)
        value, _ = sampler_value_and_gradient!(sampler, g, [b])
        @test value ≈ expected rtol = 1e-12
        @test g[1] ≈ -b + sum((_VPO_OBS .- n) .* dn) rtol = 1e-10
        for (name, f) in values
            @test _vpo_query(built, bound, name, [b]) ≈ f(_vpo_cells(b))
        end
    end
end

const _VPO_EMITTED = @rkppl begin
    b ~ Normal(0.0, 1.0)
    @plate for i = eachindex(A)
        cnt_cells[i] = [b * A[i][1], b * A[i][2]]
    end
    cnt = _vpo_flatten(cnt_cells)
    n = sum(cnt_cells)
    obs .~ Normal.(n, 1.0)
end

const _VPO_POSITIONS = @rkppl begin
    b ~ Normal(0.0, 1.0)
    @plate for i = eachindex(A)
        cnt_cells[i] = b .* A[i]
    end
    n = .+(cnt_cells[1], cnt_cells[2], cnt_cells[4])
    obs .~ Normal.(n, 1.0)
end

const _VPO_LITERAL = @rkppl begin
    b ~ Normal(0.0, 1.0)
    @plate for i = eachindex(a1)
        cnt_cells[i] = [b * a1[i], b * a2[i]]
    end
    n = sum(cnt_cells)
    obs .~ Normal.(n, 1.0)
end

const _VPO_SELECTED = @rkppl begin
    b ~ Normal(0.0, 1.0)
    @plate for i = eachindex(a1)
        cnt_cells[i] = [b * a1[i], b * a2[i]]
    end
    picked = sum(cnt_cells[k])
    third = cnt_cells[3]
    obs .~ Normal.(picked .+ third, 1.0)
end

@testset "a vector-valued @plate output read at model scope" begin
    # The program BRM emits for `cnt[s] = [b * A[s][1], b * A[s][2]]`, then
    # `n = sum(cnt)` (its retained plate's fused total).
    _vpo_check(_VPO_EMITTED(; A = _VPO_A) | (; obs = _VPO_OBS), sum;
        values = (:cnt_cells => identity, :n => sum, :cnt => c -> reduce(vcat, c)))
    # Positions read whole cells, never entries of the flat value.
    _vpo_check(_VPO_POSITIONS(; A = _VPO_A) | (; obs = _VPO_OBS),
        c -> c[1] .+ c[2] .+ c[4]; values = (:n => c -> c[1] .+ c[2] .+ c[4],))
    # A vector literal over scalar reads is one vector per cell, also from a
    # plan lowered from data names alone.
    data = (; a1 = _VPO_A1, a2 = _VPO_A2)
    _vpo_check(_VPO_LITERAL(; data...) | (; obs = _VPO_OBS), sum;
        values = (:cnt_cells => identity, :n => sum))
    names_only = lower_rkppl(_VPO_LITERAL.ast, (:a1, :a2, :obs);
        conditioned = (:obs,), mod = @__MODULE__)
    _vpo_check(bind_data(names_only, (; data..., obs = _VPO_OBS)), sum)
    # A data index selects cells, checked against the cells (4), not against
    # each cell's length (2), as the inline location the reporter wrote.
    _vpo_check(_VPO_SELECTED(; data..., k = _VPO_K) | (; obs = _VPO_OBS),
        c -> sum(c[_VPO_K]) .+ c[3];
        values = (:picked => c -> sum(c[_VPO_K]), :third => c -> c[3]))
    # refused: as Julia's indexing, a position outside the cells.
    outside = _VPO_SELECTED(; data..., k = [5, 1]) | (; obs = _VPO_OBS)
    @test_throws BoundsError Base.invokelatest(
        prepare_query(build_kernel(outside), outside, :sampler), [0.3])
    # refused: as `sum(Vector{Float64}[])`, a sum of no vectors has no zero.
    empty = _VPO_LITERAL(; a1 = Float64[], a2 = Float64[]) | (; obs = _VPO_OBS)
    @test_throws "zero(::Type{Vector{Float64}})" Base.invokelatest(
        prepare_query(build_kernel(empty), empty, :sampler), [0.3])
end

@testset "array literals in a @plate cell keep one array per index" begin
    # Each literal spelling builds the same two-entry vector per cell.
    for cell in (:([b * a1[i], b * a2[i]]), :([b * a1[i]; b * a2[i]]),
                 :([b * x for x in (a1[i], a2[i])]),
                 :(Base.vect(b * a1[i], b * a2[i])))
        ast = quote
            b ~ Normal(0.0, 1.0)
            @plate for i = eachindex(a1)
                cnt_cells[i] = $cell
            end
            n = sum(cnt_cells)
            obs .~ Normal.(n, 1.0)
        end
        data = (; a1 = _VPO_A1, a2 = _VPO_A2, obs = _VPO_OBS)
        bound = bind_data(lower_rkppl(ast, data; conditioned = (:obs,),
            mod = @__MODULE__), data)
        _vpo_check(bound, sum; values = (:cnt_cells => identity,))
    end
end

@rkppl _vpo_one_column_cells(a1, b) = begin
    @plate for i in eachindex(a1)
        p[i] = [b * a1[i], 2.0 * b * a1[i]]
    end
    return p
end

# `q = (-).(r)` counts as another name for `r`, so one entry `q[2]` was read out
# of the unnamed `.-r` and refused as a per-observation column, while an entry of
# `-1.0 .* r` lowered (snag `rkppl-refuses-a-fda811b8`). It happened for vector
# cells that read one column (a cell over several columns checks their lengths,
# which already kept `q` named), and for a plain column in a law with a term per
# observation.
@testset "one entry of a negated column" begin
    cells = :(@plate for i in eachindex(a1)
        r[i] = [b * a1[i], 2.0 * b * a1[i]]
    end)
    composed = :(r ~ _vpo_one_column_cells(a1, b))
    bound(statements, data) = bind_data(lower_rkppl(
        Expr(:block, :(b ~ Normal(0.0, 1.0)), statements...), data;
        conditioned = (:obs,), mod = @__MODULE__), data)
    data = (; a1 = _VPO_A1, obs = _VPO_OBS)
    # `_vpo_cells(b)[i][1]` is `b * a1[i]`.
    cell(c, i) = c[i][1] .* [1.0, 2.0]
    for (statements, location) in (
            ([cells, :(q = (-).(r)), :(obs .~ Normal.(q[2], 1.0))], c -> -cell(c, 2)),
            ([cells, :(q = (-).((-).(r))), :(obs .~ Normal.(q[end], 1.0))],
                c -> cell(c, lastindex(c))),
            ([cells, :(q = (+).(r)), :(obs .~ Normal.(q[1], 1.0))], c -> cell(c, 1)),
            ([cells, :(obs .~ Normal.((-).(r)[2], 1.0))], c -> -cell(c, 2)),
            ([composed, :(q = (-).(r)), :(obs .~ Normal.(q[2], 1.0))], c -> -cell(c, 2)))
        _vpo_check(bound(statements, data), location)
    end
    # No plate: `k` is `b .* v`, whose second entry is `b * v[2]`.
    column = [:(k = b .* v), :(q = (-).(k)), :(obs .~ Normal.(q[2] .+ k, 1.0))]
    v = [0.5, -2.0]
    # The first cell is `b .* [1, 2]`, so its first entry is `b`.
    _vpo_check(bound(column, (; v, obs = _VPO_OBS)), c -> c[1][1] .* (v .- v[2]))
    # The program is the same for more cells or rows, and Julia checks the bounds
    # when it runs.
    source(statements, data) = (m = bound(statements, data);
        string(ReactiveKernelsPPL.kernel_expr(m, build_kernel(m).layout)))
    negated = [cells, :(q = (-).(r)), :(obs .~ Normal.(q[2], 1.0))]
    twice(d) = map(x -> repeat(x, 2), d)
    @test source(negated, data) == source(negated, merge(data, twice((; data.a1))))
    @test source(column, (; v, obs = _VPO_OBS)) == source(column, twice((; v, obs = _VPO_OBS)))
    for a in (_VPO_A1[1:1], Float64[])
        short = bound(negated, (; a1 = a, obs = _VPO_OBS))
        query = prepare_query(build_kernel(short), short, :sampler)
        @test_throws BoundsError Base.invokelatest(query, [0.3])
    end
end

@testset "a comprehension over a tuple is a vector" begin
    # As in Julia, where `map` over the same tuple is a tuple.
    X = [1.0 2.0; 0.5 -1.0]
    lowered(v) = lower_rkppl(quote
        b ~ Normal(0.0, 1.0)
        t = (2.0, -3.0)
        v = $v
        m = X * v
        obs .~ Normal.(m, 1.0)
    end, (; X, c = [2.0, -3.0], obs = _VPO_OBS); conditioned = (:obs,))
    for v in (:([b * x for x in (2.0, -3.0)]), :([b * x for x in t]),
              :([b * x for x in c]), :([b * (5.0k - 2.0) for k in (0.8, -0.2)]))
        bound = bind_data(lowered(v), (; X, c = [2.0, -3.0], obs = _VPO_OBS))
        built = build_kernel(bound)
        sampler = prepare_sampler(built, bound, [0.3];
            backend = AutoEnzyme(; mode = Enzyme.Reverse))
        for b in (0.3, -1.2)
            location(b) = X * [b * x for x in (2.0, -3.0)]
            expected = logpdf(Normal(), b) + sum(logpdf.(Normal.(location(b), 1.0), _VPO_OBS))
            g = zeros(1)
            value, _ = sampler_value_and_gradient!(sampler, g, [b])
            @test value ≈ expected rtol = 1e-12
            @test g[1] ≈ -b + sum((_VPO_OBS .- location(b)) .* location(1.0)) rtol = 1e-10
            @test _vpo_query(built, bound, :v, [b]) ≈ b .* [2.0, -3.0]
        end
    end
    # The kernel holds the comprehension as written, over a tuple as over an
    # array: no `map` or `collect` respells it (snag `rkppl-surface-pa-2c5cf441`).
    source(v) = (bound = bind_data(lowered(v), (; X, c = [2.0, -3.0], obs = _VPO_OBS));
        string(ReactiveKernelsPPL.kernel_expr(bound, build_kernel(bound).layout)))
    for v in (:([b * x for x in t]), :([b * x for x in c]))
        s = source(v)
        @test occursin(r"\[b \* x for x (=|in) ", s)
        @test !occursin("map(", s) && !occursin("collect", s)
    end
    # refused: as in Julia, a matrix times the tuple `map` returns is not defined.
    @test_throws ReactiveKernelsPPL.ContractValidationError bind_data(
        lowered(:(map(x -> b * x, (2.0, -3.0)))), (; X, c = [2.0, -3.0], obs = _VPO_OBS))
end
