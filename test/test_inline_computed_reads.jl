module InlineComputedReadTests
using ReactiveKernels, ReactiveKernelsPPL, Distributions, DifferentiationInterface, Enzyme, Test

# A read by position of a value the model computes (`k[2]`, `k[g]`,
# `num[[1, 3]]` of a plate's output) inside a dotted expression means what the
# same read means under a name of its own (`r = k[2]`): naming a subexpression
# never changes legality or the density (rkppl-use §2). It was refused as a
# "composition node" when the array it reads is itself a predictor's value
# (snag `rkppl-compositio-42350d3d`).

const BACKEND = AutoEnzyme(; mode=Enzyme.Reverse)

# Functions of the model's module that compute an index.
pick(i) = i - 1
half(i) = i / 2

module Elsewhere
using ReactiveKernelsPPL
last_but(i) = i - 1
@rkppl observe(kk, yy, scale) = begin
    q ~ Normal(0, 1)
    yy .~ Normal.(kk[last_but(end)] .* kk .+ q, scale)
    return q
end
end

shifted(v; by) = v + by
raised(v, by) = v + by

# `r` repetitions of four rows. The selections read rows 1 and 3 at any size.
rows(r) = (; M=[0.5 -1.1; 2.0 1.5], eta=repeat([0.3, -0.5, 1.2, 0.8], r),
    g=repeat([2, 1, 4, 4], r), j=4, w=[1.5, 0.7],
    y=repeat([0.1, -0.2, 0.9, 0.4], r), z=[0.2, -0.1])

# The law on `total`, a value the model defines, reads every declared site, so
# each is a parameter with its prior whichever sites a shape reads.
const PRELUDE = quote
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    s ~ Exponential(1)
    c[1:4] .~ Normal.(0, 1)
    total = a + b + s + sum(c)
    total ~ Normal(0, 1)
    k = a .* eta
    @plate for i in eachindex(eta)
        num[i] = 2.0 * b + eta[i]
    end
end

prior(p) = logpdf(Normal(0, 1), p.a) + logpdf(Normal(0, 1), p.b) +
    logpdf(Exponential(1), p.s) + sum(logpdf.(Normal(0, 1), p.c)) +
    logpdf(Normal(0, 1), p.a + p.b + p.s + sum(p.c))

k(p, d) = p.a .* d.eta
num(p, d) = 2.0 .* p.b .+ d.eta
mu(p, d) = p.a .+ p.b .* d.eta
normal(location, scale, values) = sum(logpdf.(Normal.(location, scale), values))

# Each shape: its inline statements, the named twin, and the likelihood in
# plain Julia from the constrained values.
const SHAPES = (
    one_entry = (
        [:(y .~ Normal.(k[2] .* a .+ eta, s))],
        [:(r = k[2]), :(y .~ Normal.(r .* a .+ eta, s))],
        (p, d) -> normal(k(p, d)[2] .* p.a .+ d.eta, p.s, d.y)),
    last_entry = (
        [:(y .~ Normal.(k[end] .* k, s))],
        [:(r = k[end]), :(y .~ Normal.(r .* k, s))],
        (p, d) -> normal(k(p, d)[end] .* k(p, d), p.s, d.y)),
    # `m` reads a declared array, so it was never a sub-predictor here.
    last_entry_of_array_value = (
        [:(m = c[g] .* eta), :(y .~ Normal.(m[end] .* eta, s))],
        [:(m = c[g] .* eta), :(r = m[end]), :(y .~ Normal.(r .* eta, s))],
        (p, d) -> normal((p.c[d.g] .* d.eta)[end] .* d.eta, p.s, d.y)),
    entry_in_call = (
        [:(y .~ Normal.(exp(k[2]) .* b .* eta, s))],
        [:(r = exp(k[2])), :(y .~ Normal.(r .* b .* eta, s))],
        (p, d) -> normal(exp(k(p, d)[2]) .* p.b .* d.eta, p.s, d.y)),
    entry_in_dotted_call = (
        [:(y .~ Normal.(exp.(k[2]) .+ k, s))],
        [:(r = exp(k[2])), :(y .~ Normal.(r .+ k, s))],
        (p, d) -> normal(exp(k(p, d)[2]) .+ k(p, d), p.s, d.y)),
    # The `end` belongs to the read inside the call, so the call is a value
    # like `raised.(k, k[2])` (snag `dotted-module-fu-1634e408`).
    last_entry_in_module_call = (
        [:(y .~ Normal.(raised.(k, k[end]), s))],
        [:(r = k[end]), :(y .~ Normal.(raised.(k, r), s))],
        (p, d) -> normal(k(p, d) .+ k(p, d)[end], p.s, d.y)),
    last_entry_as_keyword = (
        [:(y .~ Normal.(shifted.(eta; by=eta[end]) .* a, s))],
        [:(r = eta[end]), :(y .~ Normal.(shifted.(eta; by=r) .* a, s))],
        (p, d) -> normal((d.eta .+ d.eta[end]) .* p.a, p.s, d.y)),
    first_entry_in_base_call = (
        [:(y .~ Normal.(max.(k, c[begin]), s))],
        [:(r = c[begin]), :(y .~ Normal.(max.(k, r), s))],
        (p, d) -> normal(max.(k(p, d), p.c[begin]), p.s, d.y)),
    entry_in_scale = (
        [:(y .~ Normal.(k, exp.(k[2] .* eta)))],
        [:(r = k[2]), :(y .~ Normal.(k, exp.(r .* eta)))],
        (p, d) -> normal(k(p, d), exp.(k(p, d)[2] .* d.eta), d.y)),
    # A call computes the position from a literal, a bound number or `end`.
    entry_at_call = (
        [:(y .~ Normal.(k[pick(4)] .+ k, s))],
        [:(r = k[pick(4)]), :(y .~ Normal.(r .+ k, s))],
        (p, d) -> normal(k(p, d)[3] .+ k(p, d), p.s, d.y)),
    entry_at_named_call = (
        [:(i = pick(j)), :(y .~ Normal.(k[i] .* k, s))],
        [:(r = k[pick(j)]), :(y .~ Normal.(r .* k, s))],
        (p, d) -> normal(k(p, d)[d.j - 1] .* k(p, d), p.s, d.y)),
    entry_at_call_of_end = (
        [:(y .~ Normal.(k[pick(end)] .+ k, s))],
        [:(r = k[pick(end)]), :(y .~ Normal.(r .+ k, s))],
        (p, d) -> normal(k(p, d)[end - 1] .+ k(p, d), p.s, d.y)),
    location_at_call_of_end = (
        [:(loc = k[pick(end)] .+ k), :(y .~ Normal.(loc, s))],
        [:(r = k[pick(end)]), :(loc = r .+ k), :(y .~ Normal.(loc, s))],
        (p, d) -> normal(k(p, d)[end - 1] .+ k(p, d), p.s, d.y)),
    entry_at_least_end = (
        [:(y .~ Normal.(k, exp.(k[min(end, 3)] .* eta)))],
        [:(r = k[min(end, 3)]), :(y .~ Normal.(k, exp.(r .* eta)))],
        (p, d) -> normal(k(p, d), exp.(k(p, d)[3] .* d.eta), d.y)),
    entry_of_unnamed_value = (
        [:(y .~ Normal.((a .* eta)[pick(end)] .* k, s))],
        [:(r = k[pick(end)]), :(y .~ Normal.(r .* k, s))],
        (p, d) -> normal(k(p, d)[end - 1] .* k(p, d), p.s, d.y)),
    entries_with_end = (
        [:(z .~ Normal.(k[[1, end]] .* w, s))],
        [:(r = k[[1, end]]), :(z .~ Normal.(r .* w, s))],
        (p, d) -> normal(k(p, d)[[1, end]] .* d.w, p.s, d.z)),
    declared_entry_at_call = (
        [:(y .~ Normal.(c[pick(4)] .+ c[pick(end)] .* k, s))],
        [:(r = c[pick(4)]), :(q = c[pick(end)]), :(y .~ Normal.(r .+ q .* k, s))],
        (p, d) -> normal(p.c[3] .+ p.c[3] .* k(p, d), p.s, d.y)),
    matrix_entry_at_call_of_end = (
        [:(m = c .* w'), :(y .~ Normal.(m[pick(end), min(end, 9)] .+ k, s))],
        [:(m = c .* w'), :(r = m[pick(end), min(end, 9)]), :(y .~ Normal.(r .+ k, s))],
        (p, d) -> normal(p.c[3] * d.w[2] .+ k(p, d), p.s, d.y)),
    # One entry of data, at a position that other data give, is one number
    # (snag `bind-a-model-who-a7967e63`).
    data_entry_at_data_position = (
        [:(m = a .* w[g[2]] .+ eta), :(y .~ Normal.(m, s))],
        [:(r = w[g[2]]), :(m = a .* r .+ eta), :(y .~ Normal.(m, s))],
        (p, d) -> normal(p.a .* d.w[d.g[2]] .+ d.eta, p.s, d.y)),
    data_entry_at_nested_position = (
        [:(y .~ Normal.(eta .- w[g[g[1]]] .* a, s))],
        [:(r = w[g[g[1]]]), :(y .~ Normal.(eta .- r .* a, s))],
        (p, d) -> normal(d.eta .- d.w[d.g[d.g[1]]] .* p.a, p.s, d.y)),
    data_entry_at_computed_position = (
        [:(y .~ Normal.(a ./ w[length(w) - 1] .+ eta, s))],
        [:(r = w[length(w) - 1]), :(y .~ Normal.(a ./ r .+ eta, s))],
        (p, d) -> normal(p.a ./ d.w[length(d.w) - 1] .+ d.eta, p.s, d.y)),
    data_entry_in_dotted_call = (
        [:(y .~ Normal.(a .* exp.(w[g[2]]) .+ b .* eta, s))],
        [:(r = exp(w[g[2]])), :(y .~ Normal.(a .* r .+ b .* eta, s))],
        (p, d) -> normal(p.a .* exp(d.w[d.g[2]]) .+ p.b .* d.eta, p.s, d.y)),
    matrix_data_entry = (
        [:(y .~ Normal.(a .* M[g[2], g[1]] .+ eta, s))],
        [:(r = M[g[2], g[1]]), :(y .~ Normal.(a .* r .+ eta, s))],
        (p, d) -> normal(p.a .* d.M[d.g[2], d.g[1]] .+ d.eta, p.s, d.y)),
    gather = (
        [:(y .~ Normal.(k[g] .* k, s))],
        [:(r = k[g]), :(y .~ Normal.(r .* k, s))],
        (p, d) -> normal(k(p, d)[d.g] .* k(p, d), p.s, d.y)),
    plate_entry = (
        [:(y .~ Normal.(num[2] .* num, s))],
        [:(r = num[2]), :(y .~ Normal.(r .* num, s))],
        (p, d) -> normal(num(p, d)[2] .* num(p, d), p.s, d.y)),
    plate_selection = (
        [:(z .~ Normal.(num[[1, 3]] .* w, s))],
        [:(r = num[[1, 3]]), :(z .~ Normal.(r .* w, s))],
        (p, d) -> normal(num(p, d)[[1, 3]] .* d.w, p.s, d.z)),
    named_plate_selection = (
        [:(l = num[[1, 3]] .* w), :(z .~ Normal.(l, s))],
        [:(r = num[[1, 3]]), :(l = r .* w), :(z .~ Normal.(l, s))],
        (p, d) -> normal(num(p, d)[[1, 3]] .* d.w, p.s, d.z)),
    two_selections = (
        [:(z .~ Normal.(num[[1, 3]] .* k[[2, 4]], s))],
        [:(r = num[[1, 3]]), :(q = k[[2, 4]]), :(z .~ Normal.(r .* q, s))],
        (p, d) -> normal(num(p, d)[[1, 3]] .* k(p, d)[[2, 4]], p.s, d.z)),
    # `mu` is a response's location, read again by another one.
    selected_location = (
        [:(mu = a .+ b .* eta), :(y .~ Normal.(mu, s)),
            :(z .~ Normal.(mu[[1, 3]] ./ w, s))],
        [:(mu = a .+ b .* eta), :(y .~ Normal.(mu, s)), :(r = mu[[1, 3]]),
            :(z .~ Normal.(r ./ w, s))],
        (p, d) -> normal(mu(p, d), p.s, d.y) +
            normal(mu(p, d)[[1, 3]] ./ d.w, p.s, d.z)),
)

# A shape supplies the responses it observes, and no other.
function supplied(statements, data)
    text = string(statements)
    unread = Tuple(n for n in (:y, :z) if !occursin("$n .~", text))
    return Base.structdiff(data, NamedTuple{unread})
end
function lowered(statements, data)
    observed = Tuple(n for n in (:y, :z) if haskey(data, n))
    return lower_rkppl(Expr(:block, PRELUDE.args..., statements...),
        Tuple(keys(data)); mod=@__MODULE__, conditioned=observed)
end

function differences(f, u)
    h = cbrt(eps(Float64))
    [begin
        up, down = copy(u), copy(u)
        up[i] += h
        down[i] -= h
        (f(up) - f(down)) / (2h)
    end for i in eachindex(u)]
end

# Posterior value and ordinary Enzyme reverse against the independent density.
function check(bound, data, likelihood)
    built = build_kernel(bound)
    sampler = prepare_sampler(built, bound, zeros(built.layout.total); backend=BACKEND)
    target(u) = begin
        p = constrain(built.layout, u)
        prior(p) + likelihood(p, data) + logjac(built.layout, u)
    end
    u = [0.4, -0.7, 0.2, 0.6, -0.3, 0.5, 0.1, 0.25][1:built.layout.total]
    saved = copy(u)
    value, grad = sampler_value_and_gradient!(sampler, similar(u), u)
    @test value ≈ target(u) rtol=1e-12
    @test grad ≈ differences(target, u) rtol=1e-5 atol=1e-7
    @test u == saved
    return (; value, grad, built)
end

structure(spec) = [(e.kind, e.depth) for e in recipe_inventory(spec)
    if e.kind !== :ordinary]

@testset "an inline read of a computed value matches its named twin" begin
    @testset "$name" for (name, (inline, named, likelihood)) in pairs(SHAPES)
        data = supplied(inline, rows(1))
        original = deepcopy(data)
        ri = Base.invokelatest(check, bind_data(lowered(inline, data), data), data,
            likelihood)
        rn = Base.invokelatest(check, bind_data(lowered(named, data), data), data,
            likelihood)
        @test ri.value ≈ rn.value rtol=1e-12
        @test ri.grad ≈ rn.grad rtol=1e-12
        @test coordinate_names(ri.built.layout) == coordinate_names(rn.built.layout)
        @test data == original
    end
end

@testset "an inline read keeps its structure as rows grow" begin
    @testset "$name" for name in (:one_entry, :entry_at_call, :entry_at_call_of_end,
            :data_entry_at_data_position, :data_entry_at_computed_position,
            :matrix_data_entry, :gather, :plate_selection)
        inline, _, likelihood = SHAPES[name]
        plan = lowered(inline, supplied(inline, rows(1)))
        specs = map((1, 3)) do r
            data = supplied(inline, rows(r))
            Base.invokelatest(check, bind_data(plan, data), data, likelihood).built.spec
        end
        @test structure(specs[1]) == structure(specs[2])
    end
end

# The model lowers and builds; the call throws, under either spelling.
@testset "a read past the end of a computed value throws, as in Julia" begin
    @testset "$name" for (name, statements) in (
            inline = [:(y .~ Normal.(k[9] .* a .+ eta, s))],
            named = [:(r = k[9]), :(y .~ Normal.(r .* a .+ eta, s))],
            call = [:(y .~ Normal.(k[pick(10)] .* a .+ eta, s))],
            call_of_end = [:(y .~ Normal.(k[pick(end + 6)] .* a .+ eta, s))]) |> pairs
        data = supplied(statements, rows(1))
        bound = bind_data(lowered(statements, data), data)
        built = build_kernel(bound)
        query = prepare_query(built, bound, :sampler)
        @test_throws BoundsError Base.invokelatest(query, zeros(built.layout.total))
    end
end

# An entry of data is the same for every parameter value, so it is read once,
# when the query is prepared.
@testset "a read past the end of data throws, as in Julia" begin
    @testset "$name" for (name, statements) in (
            inline = [:(y .~ Normal.(w[g[3]] .* a .+ eta, s))],
            named = [:(r = w[g[3]]), :(y .~ Normal.(r .* a .+ eta, s))]) |> pairs
        data = supplied(statements, rows(1))
        bound = bind_data(lowered(statements, data), data)
        @test_throws BoundsError prepare_query(build_kernel(bound), bound, :sampler)
    end
end

# The submodel's module defines the function that computes the index.
@testset "a submodel reads an entry at its own function's position" begin
    @test !isdefined(@__MODULE__, :last_but)
    data = supplied([:(y .~ k)], rows(1))
    @testset "$argument" for argument in (:k, :(a .* eta))
        plan = lowered([:(m ~ Elsewhere.observe($argument, y, s))], data)
        Base.invokelatest(check, bind_data(plan, data), data, (p, d) ->
            logpdf(Normal(0, 1), p.m.q) +
            normal(k(p, d)[end - 1] .* k(p, d) .+ p.m.q, p.s, d.y))
    end
end

# The error a statement's lowering or binding raises.
function refusal(statements)
    data = supplied(statements, rows(1))
    try
        bind_data(lowered(statements, data), data)
        return ""
    catch err
        return sprint(showerror, err)
    end
end

@testset "a computed position that cannot be read says why" begin
    # Binding knows a declared array's size, as for a literal position.
    @test occursin("is out of bounds", refusal([:(y .~ Normal.(c[pick(9)] .+ k, s))]))
    @test occursin("must be an integer", refusal([:(y .~ Normal.(c[half(3)] .+ k, s))]))
    # A computed number is no label to look up per observation.
    @test occursin("not along a `levels(…)` axis", refusal([
        :(q[levels(g)] .~ Normal.(0, 1)), :(y .~ Normal.(q[pick(3)] .+ q[g] .+ k, s))]))
    # Data keep their expression, so the author names what `end` counts.
    message = refusal([:(y .~ Normal.((eta .* 2)[pick(end)] .+ k, s))])
    @test occursin("`pick(end)`", message) && occursin("Name it first", message)
end
end
