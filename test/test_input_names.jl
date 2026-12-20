module InputNameTests

using ReactiveKernelsPPL, Test
import ReactiveKernels

# Plan records carry tags (`:none` evidence, a law's `:gamma`), labels
# (`:y_resp`, `:x_term`) and keyword names beside the model names they read. An
# input may have any of those names. Every check below binds one program under
# such a name and under `past`, which no record holds, and expects the same.

summed(x, m) = x .+ sum(m)
rename(ex, name) = ex === :INPUT ? name :
    ex isa Expr ? Expr(ex.head, map(a -> rename(a, name), ex.args)...) : ex

function bound(program, name, value, data)
    all = merge(data, NamedTuple{(name,)}((value,)))
    plan = lower_rkppl(rename(program, name), all; conditioned = (:y,), mod = @__MODULE__)
    return bind_data(plan, all)
end
function density(plan)
    built = build_kernel(plan)
    u = [0.2 * cos(i) for i in 1:built.layout.total]
    return Base.invokelatest(prepare_query(built, plan, :sampler), u)
end
binds(args...) = bound(args...) isa StructuralPlan

const Y5 = (; y = [0.1, -0.4, 0.3, 0.8, -0.2])

@testset "an unused input binds whatever its name" begin
    cases = [
        "one law" => (quote
            a ~ Normal(0.0, 1.0)
            y .~ Normal.(a, 1.0)
        end, Y5, (:none, :normal, :y_resp, :y_eta_value)),
        "scalar laws" => (quote
            a ~ Normal(0.0, 1.0)
            s ~ Gamma(2.0, 1.0)
            t ~ Exponential(1.0)
            b ~ Beta(2.0, 2.0)
            y .~ Normal.(a + b, s + t)
        end, Y5, (:none, :normal, :gamma, :exponential, :beta)),
        "supports" => (quote
            a ~ truncated(Normal(0.0, 1.0), 0.0, Inf)
            b ~ restricted(Normal(0.0, 1.0), 0.0, Inf)
            y .~ Normal.(a + b, 1.0)
        end, Y5, (:truncated, :restricted, :restricted_half, :positive)),
        "predictor terms" => (quote
            a ~ Normal(0.0, 1.0)
            b ~ Normal(0.0, 1.0)
            mu = a .+ b .* x
            y .~ Normal.(mu, 1.0)
        end, merge(Y5, (; x = collect(1.0:5.0))),
            (:none, :Intercept, :intercept, :x_term, :y_resp)),
        "group effects" => (quote
            a ~ Normal(0.0, 1.0)
            z[levels(g)] .~ Normal.(0.0, 1.0)
            y .~ Normal.(a .+ z[g], 1.0)
        end, merge(Y5, (; g = ["u", "v", "u", "v", "u"])),
            (:none, :normal, :levels, :g_term, :Intercept)),
        "censored response" => (quote
            a ~ Normal(0.0, 1.0)
            y .~ censored.(Normal.(a, 1.0), -0.5, Inf)
        end, Y5, (:none, :censored)),
        "latent plate" => (quote
            a ~ Normal(0.0, 1.0)
            s ~ Gamma(2.0, 1.0)
            @plate for i in eachindex(y)
                z[i] ~ Normal(a, s)
                y[i] ~ Normal(z[i], 1.0)
            end
        end, Y5, (:none, :normal, :gamma, :z_lat, :y_resp)),
        "simplex" => (quote
            w ~ Dirichlet([1.0, 1.0, 1.0])
            y .~ Normal.(w[1], 1.0)
        end, Y5, (:none, :simplex_dirichlet)),
        "simplex in each cell" => (quote
            @plate for i in eachindex(y)
                w[i] ~ Dirichlet(alpha)
                y[i] ~ Normal(w[i][1], 1.0)
            end
        end, merge(Y5, (; alpha = [1.0, 2.0, 3.0])), (:none, :shared, :cells)),
        "recurrence" => (quote
            @scan begin
                h[1] ~ Normal(0.0, 1.0)
                for t in 2:T
                    h[t] ~ Normal(h[t - 1], 1.0)
                end
            end
            y .~ Normal.(h, 1.0)
        end, merge(Y5, (; T = 5)), (:none, :normal, :sample)),
        "keyword" => (quote
            a ~ Normal(0.0, 1.0)
            c = sum(M; dims = 1)
            y .~ Normal.(a + c[1], 1.0)
        end, merge(Y5, (; M = ones(2, 3))), (:none, :dims)),
    ]
    for (title, (program, data, names)) in cases
        @testset "$title" begin
            # Neither five rows nor one: no observation axis accepts it.
            @test binds(program, :past, [1.0, 2.0], data)
            for name in names
                @test binds(program, name, [1.0, 2.0], data)
            end
        end
    end
end

@testset "a whole-value input keeps its shape whatever its name" begin
    program = quote
        scale ~ Normal(0.0, 1.0)
        Y = summed(x .* exp(scale), INPUT)
        y .~ Normal.(Y, 1.0)
    end
    for value in (zeros(0, 3), fill(0.25, 2, 3), fill(-0.25, 1, 3), Float64[])
        n = value isa Matrix ? 9 : 4
        data = (; x = collect(range(0.1, 1.0; length = n)), y = zeros(n))
        scale = 0.2 * cos(1)
        z = data.x .* exp(scale) .+ sum(value)
        expected = -(n + 1) * log(2pi) / 2 - scale^2 / 2 - sum(abs2, z) / 2
        for name in (:past, :none, :normal, :y_resp)
            @test density(bound(program, name, value, data)) ≈ expected
        end
    end
end

@testset "a row operand still needs the response's rows whatever its name" begin
    program = quote
        a ~ Normal(0.0, 1.0)
        b ~ Normal(0.0, 1.0)
        y .~ Normal.(a .+ b .* INPUT, 1.0)
    end
    x = collect(1.0:5.0)
    expected = density(bound(program, :past, x, Y5))
    for name in (:past, :none, :normal, :Intercept, :intercept, :y_resp)
        @test_throws ContractValidationError bound(program, name, [1.0, 2.0], Y5)
        @test density(bound(program, name, x, Y5)) == expected
    end
end

function response_density(program, name, value, others = (;))
    data = merge(NamedTuple{(name,)}((value,)), others)
    plan = lower_rkppl(rename(program, name), data;
        conditioned = keys(data), mod = @__MODULE__)
    return density(bind_data(plan, data))
end

@testset "a grouping column and a response can have a tag's name" begin
    groups = quote
        z[levels(INPUT)] .~ Normal.(0.0, 1.0)
        y .~ Normal.(z[INPUT], 1.0)
    end
    labels = ["u", missing, "u", "v", missing]
    expected = density(bound(groups, :past, labels, Y5))
    for name in (:none, :normal)
        @test density(bound(groups, name, labels, Y5)) == expected
    end

    response = quote
        a ~ Normal(0.0, 1.0)
        INPUT .~ Normal.(a, 1.0)
    end
    # A response named after the density its program calls (`normal`) gets a
    # renamed cell variable, so its sum may round differently.
    a = 0.2 * cos(1)
    expected = -(a^2 + sum(abs2, Y5.y .- a) + 6log(2pi)) / 2
    for name in (:past, :none, :normal, :sum)
        @test response_density(response, name, Y5.y) ≈ expected
    end
end

@testset "an observation cannot mask generated calls" begin
    # Even a scalar observation shares a kernel with the reduction for y.
    for (statement, value) in ((:(INPUT ~ Normal(a, 0.1)), 0.0),
                               (:(INPUT .~ Normal.(a, 0.1)), [0.0]))
        program = quote
            a ~ Normal(0.0, 1.0)
            $statement
            y .~ Normal.(a, 1.0)
        end
        expected = response_density(program, :past, value, Y5)
        @test response_density(program, :sum, value, Y5) ≈ expected
    end

    # The simplex transform and prior use both ordinary and dotted calls.
    simplex = quote
        w ~ Dirichlet([1.0, 2.0, 3.0])
        INPUT .~ Normal.(w[1], 1.0)
    end
    expected = response_density(simplex, :past, Y5.y)
    for name in (:sum, :exp, :log, :length, :view, :plate)
        @test response_density(simplex, name, Y5.y) ≈ expected
    end
end

@testset "only free call heads take the kernel function binding" begin
    bind_calls(ex) = ReactiveKernelsPPL._bind_shadowed_calls(ex, Set([:sum]))
    f = ReactiveKernelsPPL._vocabulary_ref(:sum)
    @test bind_calls(:(sum(sum; sum=sum))) == :($f(sum; sum=sum))
    @test bind_calls(:(obj.sum(sum))) == :(obj.sum(sum))
    @test bind_calls(:(sum -> sum(xs))) == :(sum -> sum(xs))
    @test bind_calls(:((sum(x) for sum in sum(xs) if sum(y)))) ==
        :((sum(x) for sum in $f(xs) if sum(y)))
end

function direct_value(plan, name, position)
    built = build_kernel(plan)
    bound = bound_inputs(plan)
    @test bound isa NamedTuple
    @test !haskey(bound, :unconstrained)
    kernel = ReactiveKernels.prepare(built.spec;
        have = (:unconstrained, keys(bound)...), want = (name,), bound)
    result = Base.invokelatest(kernel, position)
    @test result == Base.invokelatest(prepare_query(built, plan, (name,)), position)
    return result
end

double(value) = 2value
multiply(factor) = value -> factor * value

@testset "bound_inputs supplies callable ports and the graph's scalar inputs" begin
    program = quote
        latent ~ Normal(0, 1)
        location = helper(latent) + shift
        response ~ Normal(location, 1)
    end
    data = (; response = 0.7, shift = 0.25)
    for (helper, slope) in ((double, 2.0), (multiply(3.0), 3.0), (multiply(5.0), 5.0))
        model = RKPPLModel(program; mod = @__MODULE__, bindings = (; helper))
        structure = lower_rkppl(model, data; conditioned = (:response,))
        @test_throws ContractValidationError bound_inputs(structure)
        plan = bind_data(structure, data)
        @test any(value -> value === helper, values(bound_inputs(plan)))
        @test direct_value(plan, :location, [0.5]) == slope * 0.5 + data.shift
    end
end

@testset "bound_inputs fixes a graph definition when the source changes" begin
    model = @rkppl begin
        saved = copy(features)
        latent ~ Normal(0, 1)
        location = saved .+ latent
        response .~ Normal.(location, 1)
    end
    features = [1.0, 2.0]
    response = [0.2, 0.3]
    design = model(; features)
    @test bound_inputs(design) == bound_inputs(bind_data(design))
    fit = design | (; response)
    replay = bind_data(fit, (; features = -features, response);
        frozen = frozen_values(fit, :saved))
    @test bound_inputs(replay).saved == features
    @test direct_value(replay, :location, [0.5]) == features .+ 0.5
end

# A number is bound under an input of RKPPL's own (`_rkppl_value_s`), as is the
# value of a conditioned declaration. `entry_data(plan; derived = false)` lists
# the data by the names the caller passed, wherever the program reads them.
squared(x, t) = x .* t
# The same names from the inputs the binding holds, with or without a value:
# `bound_value_inputs` names RKPPL's own copies, and what binding computed is
# left out.
function given_names(plan)
    own = bound_value_inputs(plan)
    held = unique(get(own, name, name) for name in keys(plan.columns))
    computed = setdiff(keys(entry_data(plan; derived = :binding)), keys(entry_data(plan; derived = false)))
    return sort!(setdiff(held, computed))
end
@testset "entry_data lists a binding's data by the caller's names" begin
    cases = [
        "numbers in a prior, a location and a call" => (@rkppl(begin
            a ~ Normal(0.0, s)
            b ~ Normal(0.0, 1.0)
            y .~ Normal.(a .+ lam .* x .+ squared(x, tt) .* b, 1.0)
        end), (; lam = 0.5, s = 2.0, tt = 0.25, x = [1.0, 2.0, 3.0]),
            (; y = [0.1, 0.2, 0.3])),
        "a number read only in a coefficient's term" => (@rkppl(begin
            a ~ Normal(0.0, 1.0)
            y .~ Normal.(a .* squared(x, tt), 1.0)
        end), (; tt = 0.5, x = [1.0, 2.0]), (; y = [0.1, 0.2])),
        "definitions of the data" => (@rkppl(begin
            centre = sum(x) / length(x)
            xc = (x .- centre) ./ s
            a ~ Normal(0.0, s)
            y .~ Normal.(a .* xc, 1.0)
        end), (; s = 1.5, x = [1.0, 2.0, 4.0]), (; y = [0.1, 0.2, 0.4])),
        "a conditioned declaration" => (@rkppl(begin
            a ~ Normal(0.0, 1.0)
            b ~ Normal(a, s)
            y .~ Normal.(b, 1.0)
        end), (; s = 1.5), (; b = 0.3, y = [0.1, 0.2])),
        "group labels" => (@rkppl(begin
            s ~ Exponential(r)
            z[levels(g)] .~ Normal.(0.0, s)
            y .~ Normal.(z[g], 1.0)
        end), (; g = ["u", "v", "u"], r = 1.0), (; y = [0.1, 0.2, 0.3])),
        "an integer parameter" => (@rkppl(begin
            p ~ Beta(a, 3.0)
            k ~ Binomial(n, p)
            y .~ Normal.(k, 1.0)
        end), (; a = 2.0, n = 5), (; y = [1.2, 2.1])),
        "no data" => (@rkppl(begin
            a ~ Normal(0.0, 1.0)
        end), (;), (;)),
    ]
    for (title, (model, data, observed)) in cases
        @testset "$title" begin
            plan = model(; data...) | observed
            all = merge(data, observed)
            names = Tuple(sort!(collect(Symbol, keys(all))))
            expected = NamedTuple{names}(all)
            @test entry_data(plan; derived = false) == expected
            @test entry_data(build_kernel(plan), plan; derived = false) == expected
            @test given_names(plan) == collect(names)
        end
    end
end

# `derived = :binding` adds what binding computed, without the values the
# default prepares (a count law's normalizer sum) and without a bound number's
# internal copy.
@testset "entry_data lists what binding computed apart from the data" begin
    definitions = @rkppl begin
        centre = sum(x) / length(x)
        xc = (x .- centre) ./ s
        a ~ Normal(0.0, s)
        y .~ Normal.(a .* xc, 1.0)
    end
    plan = definitions(; s = 1.5, x = [1.0, 2.0, 6.0]) | (; y = [0.1, 0.2, 0.4])
    data = entry_data(plan; derived = false)
    both = entry_data(plan; derived = :binding)
    # Binding stores the mean. The program computes `xc` from it.
    @test keys(both) == (keys(data)..., :centre)
    @test both.centre == 3.0 && !haskey(plan.columns, :xc)

    counts = @rkppl begin
        s ~ Exponential(r)
        z[1:K] .~ Normal.(0.0, s)
        y .~ Poisson.(exp.(z[g]))
    end
    plan = counts(; g = [1, 2, 1], K = 2, r = 1.0) | (; y = [1, 0, 4])
    data = entry_data(plan; derived = false)
    both = entry_data(plan; derived = :binding)
    full = entry_data(plan)
    @test data == (; K = 2, g = [1, 2, 1], r = 1.0, y = [1, 0, 4])
    # The default record is this one and then what the split prepares.
    @test keys(full)[1:length(both)] == keys(both)
    @test full[keys(both)] == both
    @test any(startswith("_ppl_lnorm"), string.(keys(full)))
    @test !any(startswith("_ppl_lnorm"), string.(keys(both)))
    built = build_kernel(plan)
    @test entry_data(built, plan; derived = :binding) == both
    # Every bound input is data, computed, or the copy of a bound number.
    for name in keys(plan.columns)
        @test haskey(both, name) || startswith(string(name), "_rkppl_value_")
    end
    # refused: only these three levels exist
    @test_throws ArgumentError entry_data(plan; derived = :data)
    @test_throws ArgumentError entry_data(built, plan; derived = :data)
end

# With `bound_value_inputs` a tool lists every input once, also one the binding
# leaves without a value, which `entry_data` omits (snag
# `bound-copies-of-c3fbea88`, decision `13ydidw`).
@testset "bound_value_inputs gives the caller's name of each input RKPPL names" begin
    normal = @rkppl begin
        a ~ Normal(0.0, s)
        y .~ Normal.(a .* x, tau)
    end
    data, observed = (; s = 2.0, tau = 0.5, x = [1.0, 2.0]), (; y = [0.1, 0.2])
    plan = normal(; data...) | observed
    own = bound_value_inputs(plan)
    @test own isa Dict{Symbol,Symbol}
    @test sort!(collect(values(own))) == [:s, :tau]
    @test all(plan.columns[input] === data[name] for (input, name) in own)
    @test given_names(plan) == [:s, :tau, :x, :y]
    # It also names the inputs of `bound_inputs`, which the graph takes.
    @test issubset(keys(own), keys(bound_inputs(plan)))
    # The caller owns the dictionary.
    empty!(own)
    @test length(bound_value_inputs(plan)) == 2

    @testset "a copy without an input of the caller's name beside it" begin
        model = @rkppl begin
            a ~ Normal(0.0, 1.0)
            f = squared(x, a * tau)
            y .~ Normal.(f, 1.0)
        end
        alone = model(; data.tau, data.x) | observed
        @test haskey(plan.columns, :tau) && !haskey(alone.columns, :tau)
        @test collect(values(bound_value_inputs(alone))) == [:tau]
        @test given_names(alone) == [:tau, :x, :y]
    end
    @testset "an input without a value" begin
        design = bind_data(plan, Dict{Symbol,Any}(pairs(data)))
        @test !haskey(entry_data(design; derived = :binding), :y)
        @test bound_value_inputs(design) == bound_value_inputs(plan)
        @test given_names(design) == [:s, :tau, :x, :y]
    end
    @testset "a missing entry" begin
        partly = normal(; data...) | (; y = [0.1, missing])
        @test bound_value_inputs(partly) == bound_value_inputs(plan)
        @test given_names(partly) == [:s, :tau, :x, :y]
    end
    @testset "a conditioned declaration, with and without its value" begin
        model = @rkppl begin
            a ~ Normal(0.0, 1.0)
            b ~ Normal(a, s)
            y .~ Normal.(b, 1.0)
        end
        plan = model(; s = 1.5) | (; b = 0.3, y = [0.1, 0.2])
        @test sort!(collect(values(bound_value_inputs(plan)))) == [:b, :s]
        design = bind_data(plan, Dict{Symbol,Any}(:s => 1.5))
        @test !haskey(entry_data(design; derived = :binding), :b)
        @test bound_value_inputs(design) == bound_value_inputs(plan)
        @test given_names(design) == given_names(plan) == [:b, :s, :y]
    end
    @testset "ordinary data, computed and frozen values are no keys" begin
        program = quote
            centre = sum(x) / length(x)
            a ~ Normal(0.0, 1.0)
            y .~ Normal.(a .* (x .- centre), 1.0)
        end
        data = (; x = [1.0, 2.0, 6.0], y = [0.1, 0.2, 0.4])
        lowered(data; kw...) =
            bind_data(lower_rkppl(program, data; conditioned = (:y,), mod = @__MODULE__, kw...), data)
        fit = lowered(data)
        @test haskey(fit.columns, :centre)
        @test bound_value_inputs(fit) == Dict{Symbol,Symbol}()
        design = lowered((; x = [5.0]); frozen = frozen_values(fit, (:centre,)))
        @test design.columns[:centre] == 3.0
        @test bound_value_inputs(design) == Dict{Symbol,Symbol}()
    end
    @testset "a model bound to its data, or with nothing to bind" begin
        prior = @rkppl begin
            a ~ Normal(0.0, s)
        end
        @test collect(values(bound_value_inputs(prior(; s = 2.0)))) == [:s]
        @test isempty(bound_value_inputs(@rkppl begin
            a ~ Normal(0.0, 1.0)
        end))
    end
    # refused: an unbound plan holds no inputs to name
    unbound = lower_rkppl(quote
        a ~ Normal(0.0, s)
        y .~ Normal.(a, 1.0)
    end, (; s = 2.0, y = [0.1]); conditioned = (:y,), mod = @__MODULE__)
    @test_throws ContractValidationError bound_value_inputs(unbound)
end

# Binding stores a missing observation as a number beside a presence mask. The
# record has `missing` again, so binding it gives the same density.
@testset "entry_data keeps a missing observation missing" begin
    normal = @rkppl begin
        a ~ Normal(0.0, s)
        y .~ Normal.(a, 1.0)
    end
    labels = @rkppl begin
        p ~ Dirichlet([1.0, 1.0, 1.0])
        y .~ Categorical(p)
    end
    cases = [
        "some missing" => (normal, (; s = 2.0), [0.1, missing, 0.3]),
        "none missing" => (normal, (; s = 2.0), Union{Missing,Float64}[0.1, 0.3]),
        "integers" => (labels, (;), [1, missing, 3, 1]),
    ]
    for (title, (model, data, y)) in cases
        @testset "$title" begin
            plan = model(; data...) | (; y)
            record = entry_data(plan; derived = false)
            @test isequal(record, merge(data, (; y)))
            @test eltype(record.y) === eltype(y)
            again = model(; (k => record[k] for k in keys(data))...) | (; record.y)
            @test density(again) == density(plan)
        end
    end
    # One observed number binds as a one-entry vector.
    @test entry_data(normal(; s = 2.0) | (; y = 0.4); derived = false) == (; s = 2.0, y = [0.4])
end

end
