# FlatPPL: the bound model as one program in FlatPPL's idiom (a prior measure,
# the observation kernel, its likelihood at the data and the Bayes update).
# Each site takes the first form that states it: a draw from the exact law its
# typed record declares (with the distribution kernel RKPPL's lowering calls
# for it), or a value of its domain weighted by its own density in
# constrained values (`Lebesgue`, `logweighted`). ReactiveKernels translates
# the deterministic values and densities, each cut from the graph with the
# sites given (`have`). FlatPPL owns the sites' transforms.

# A site with no FlatPPL form yet. `improper` marks a density no
# normalized law states.
struct _FlatPPLNoDraw <: Exception
    site::Symbol
    improper::Bool
    reason::String
end
Base.showerror(io::IO, e::_FlatPPLNoDraw) = print(io, "[flatppl] `", e.site, "`: ",
    e.reason, e.improper ? " has no normalized FlatPPL law" : "", " has no FlatPPL form yet; " *
        "the model's packed log density is `flatppl_source`")

_no_draw(site, reason; improper = false) = throw(_FlatPPLNoDraw(site, improper, reason))

# A law to print: the kernel object RKPPL's lowering evaluates, its arguments
# in that kernel's positional order (literals, site names or graph values),
# and whether it is observed under the data name `response`.
struct _FlatPPLSite
    name::Symbol
    kernel::Any
    args::Vector{Any}
    response::Union{Nothing,Symbol}
    # The normalized window a declared support truncates the law to, as
    # `(lo, hi)`, or `nothing`. A bound is a number or the name of the bound
    # datum holding it.
    window::Union{Nothing,Tuple{Union{Float64,Symbol},Union{Float64,Symbol}}}
    # The kernel input coordinates the arguments are in (a link's coordinate,
    # `(:log_rate,)`), or `nothing` for the law's positional parameters.
    ports::Union{Nothing,Tuple{Vararg{Symbol}}}
end
_FlatPPLSite(name, kernel, args, response, window) =
    _FlatPPLSite(name, kernel, args, response, window, nothing)

# An ordered categorical law the lowering states by its category masses
# (`Ordinal`, `OrderedLogistic`): `structure` is `:cumulative` or `:stopping`,
# `link` maps a scaled cutpoint distance to a probability, and the law has
# `cutpoints + 1` categories. A literal `discrimination` scales each
# distance (1 when the response states none). FlatPPL states it exactly as a
# categorical law whose probabilities are those masses.
struct _FlatPPLOrdinal
    structure::Symbol
    link::LinkFunction
    cutpoints::Int
    discrimination::Float64
end

# A finite mixture of `k` components of one FlatPPL law (`Normal`), drawn per
# row as its superposition normalized (`normalize(ksuperpose(Normal, w, mu =
# …, sigma = …))`; its weights sum to one, so normalizing changes no
# density). The law reads each component's location and scale, then its
# weights: `:first`/`:second` one probability `p` that weighs the first or
# second of two components (`[p, 1 - p]`, `[1 - p, p]`), `:vector` one vector
# of `k` weights, or `:literal` the weights in `literal`.
struct _FlatPPLMixture
    law::String
    k::Int
    weights::Symbol
    literal::Vector{Float64}
end

# A count law with an extra probability of zero, drawn per row as FlatPPL's
# own formulas state it: a superposition of a weighted zero atom and the
# weighted count law (`normalize(superpose(weighted(p, Dirac(0)), weighted(1 -
# p, Poisson(…))))`). Zero-inflated, the count law is the Poisson itself; a
# hurdle's is the Poisson restricted to positive counts and normalized. The
# law reads the count's location at `port`, then the probability.
struct _FlatPPLZeroCount
    hurdle::Bool
    port::Symbol
end

# A Binomial law over trials some of which are zero, drawn per row as
# FlatPPL's own formulas state it: `Binomial(max(n, 1), ifelse(equal(n, 0),
# 0.0, p))`, one trial that never succeeds where there are none. The law
# reads the trials, then the probability at `port` (`:logit` or `:p`).
struct _FlatPPLZeroTrials
    port::Symbol
end

# A site with no FlatPPL set, stated by its packed block (step 3): an LKJ
# Cholesky factor, `LKJCholesky(K, eta)`. FlatPPL has the law but no set of
# Cholesky correlation factors and no free chart for it, so its field holds
# the factor's packed coordinates in RKPPL's own chart, a value of
# `cartpow(reals, P)` weighted by FlatPPL's density of the factor they give
# plus that map's log-Jacobian. The factor itself, computed from them, is
# what the other sites and the observations read.
struct _FlatPPLPackedLKJ
    eta::Any
end

# FlatPPL source text, so that the lowering's argument conversions
# (`_prior_endpoint`) apply to a translated value as they do to graph code.
struct _FlatPPLText
    text::String
end
_gamma_rate(v::_FlatPPLText) = _FlatPPLText("(1.0 / $(v.text))")
_flatppl_text(v::_FlatPPLText) = v.text

"""
    flatppl_model(built, plan; name = :model)

The bound `plan` as a core FlatPPL program in the language's own idiom:
the prior measure `Pi_prior`, the observation kernel `K_model`, its
likelihood `L` at the data, `Pi_post = bayesupdate(L, Pi_prior)`, and
`outputs` its log density at `point`, a record of the sites' constrained
values. FlatPPL chooses the transforms. `built` is the
[`build_kernel`](@ref) output for `plan`.

Each site takes the first of these that states it:

1. A draw `x ~ L(args...)` from the exact law its typed record declares,
   printed from the distribution kernel RKPPL's lowering evaluates
   (`ReactiveKernelsDistributionKernels.flatppl_law`). Half and literal
   truncations normalize the law on their window.
2. A value of its domain, `x = elementof(domain)`: under `Lebesgue(domain)`
   for a flat law, else weighted by the site's own density in constrained
   values (`logweighted`), the term RKPPL records for it
   ([`density_factors`](@ref)).
3. Its packed block, for a site whose values FlatPPL has no set for (an
   `LKJCholesky` factor): a value of `cartpow(reals, P)`, the block's
   coordinates in RKPPL's chart, weighted by the law's FlatPPL density at the
   value they give plus that map's log-Jacobian. The other sites and the
   observations read the value, computed from the coordinates.

A plate latent and a dotted cell latent are vector sites drawn elementwise.
For a stochastic `@scan` inside a plate, the packed sites hold the draws.
The joint prior is weighted once by the scan's initial and transition
densities summed over cells.
An observed response is a draw from its law. A response with no draw
(another law, a link, per-index data in a plate), and an observation under a
caller's law, is its own term: the density the lowering states for it,
weighting a point mass at zero that the likelihood observes
(`o_y = logweighted(…, Dirac(0))` beside the drawn responses, observed at 0).

A law argument or density that is neither a literal, a site nor bound data
is the graph value ReactiveKernels translates, cut with the sites it reads
given. A part of the prior that reads an earlier part is a kernel of every
earlier site (`jointchain`).

As for `ReactiveKernels.flatppl_source`, checks on bound data are settled while
translating, so the program belongs to that data. The model's array sizes, and a
truncation bound given as data, are inputs the main program passes. Two forms
have text for one size: an `LKJCholesky` factor, stated entry by entry, and a
recurrence whose elements have different supports, such as a positive first
value, stated as one set per element. A site used as a distribution
parameter that must not be negative needs a prior whose support is nonnegative.

Returns `(; code, main, data, meta)` like `ReactiveKernels.flatppl_source`, with
`meta.program = "generative"`,
`meta.sites` (each point field holding a site's value, and its RKPPL site),
`meta.packed` (each point field holding a packed block instead, with its
`site` and its sampler `coordinates`, as [`coordinate_names`](@ref) names
them) and `meta.point` (each field's FlatPPL domain). A site with no FlatPPL form yet is refused with its reason.
"""
flatppl_model(built::NamedTuple, m::_PlanSource; kwargs...) =
    flatppl_model(built, _bound_plan(m); kwargs...)
function flatppl_model(built::NamedTuple, plan::StructuralPlan; name::Symbol = :model)
    built = _entry_build(built, plan, "flatppl_model")
    sites, undrawn = _flatppl_sites(plan)
    # The arguments' cuts read each site's value, never a view of its packed
    # coordinates (an affine coefficient block, a correlation factor's raw
    # coordinates): build, cut and query a program with every coordinate
    # block unviewed, as a charted program does. The scope covers each
    # query too, whose check regenerates the program it was built from
    # (`_check_built_program`).
    unviewed = Tuple(e.name for e in (built.layout::LayoutTable).entries)
    return _with_unviewed_coordinates(unviewed) do
        _flatppl_model(build_kernel(plan), plan, sites, undrawn, name)
    end
end

function _flatppl_model(built, plan::StructuralPlan, sites, undrawn, name::Symbol)
    latent = Symbol[s.name for s in sites if s.response === nothing]
    layout = built.layout::LayoutTable
    # Example values give the translated cuts their input types: data as
    # bound, and the sites' constrained values at the origin.
    data, _ = program = _flatppl_program_data(built, plan)
    sites = _flatppl_windowed(sites, data)
    values = isempty(latent) ? (;) : let r = Base.invokelatest(
            prepare_query(built, plan, Tuple(latent)), zeros(layout.total))
        NamedTuple{Tuple(latent)}(map(v -> v isa AbstractArray ? collect(v) : v,
            r isa Tuple ? r : (r,)))
    end
    var = Dict{Symbol,String}(s.name => "s$(i)_" * _flatppl_identifier(s.name)
        for (i, s) in enumerate(sites))
    # The value a law or a cut reads for each site: its field, or a packed
    # site's value computed from its coordinates.
    value = Dict{Symbol,String}(s.name => s.kernel isa _FlatPPLPackedLKJ ?
        "$(_flatppl_lkj_factor_name(var[s.name]))($(var[s.name]))" : var[s.name]
        for s in sites)
    fields = Pair{String,String}[]
    record = Dict{String,Any}()
    inputs = Dict{String,String}()
    held = Dict{Symbol,_FlatPPLBinding}()
    sizes = _FlatPPLSizes()
    observed_data = Set(s.response for s in sites if s.response !== nothing)
    function bound!(input::Symbol, value, src = nothing)
        b = get!(held, input) do
            field = _flatppl_field(input, length(held) + 1)
            # FlatPPL needs a number of groups when it compiles, before it reads
            # data: the model is loaded with it.
            value isa Int && input ∉ observed_data && return _FlatPPLBinding(nothing,
                nothing, _flatppl_size!(sizes, field, value), Pair{String,String}[])
            b = _flatppl_binding(input, value, "bound.$field", sizes)
            if b.domain !== nothing
                push!(fields, field => b.domain)
                record[field] = b.value
                inputs[field] = String(input)
            end
            b
        end
        src === nothing || _flatppl_check_read(src, input, b)
        return b.text
    end
    # A truncation's bound named by bound data. FlatPPL maps a truncated law's
    # interval to free coordinates only if it knows the bounds when it compiles.
    bound_number!(name::Symbol) = _flatppl_size!(sizes, name, Float64(data[name]))
    function constant!(field::String, value::Float64)
        haskey(record, field) && throw(ContractValidationError(
            "[flatppl] constant $field reuses a data field name"))
        push!(fields, field => "reals")
        record[field] = value
    end
    definitions = String[]
    reads = Dict{Symbol,Set{Symbol}}(s.name => Set{Symbol}() for s in sites)
    laws = Dict{Symbol,String}()
    elementwise = Dict{Symbol,Bool}()
    terms = Dict{Symbol,Tuple{String,Vector{Symbol}}}()
    # The program that records each site's own density (`density_factors`),
    # built when a site needs its term.
    recorded = _DensitySite[]
    densities = Ref{Any}(nothing)
    density_data = Ref{Any}(nothing)
    function recorded_prior(site)
        if densities[] === nothing
            # Cell priors are already named sums in the original graph. They
            # have no single owning site in the density catalogue. Record
            # only the remaining priors, keeping all the cell definitions.
            declarations = isempty(plan.cell_priors) ? plan : _with(plan; cell_priors = Symbol[])
            densities[] = (; spec = _density_factor_spec(declarations, layout, recorded), layout)
            density_data[] = _flatppl_program_data(densities[], declarations)
        end
        found = [d for d in recorded if d.kind === :prior && d.site === site]
        length(found) == 1 || _no_draw(site,
            "a density the lowering records in $(length(found)) parts")
        return only(found).total
    end
    # A response's law argument is one number for every row or one per row, as
    # the lowering's `_ppl_rows` reads it over the rows. The rows of a dotted
    # cell's response are its entries in cell order, and an argument with one
    # value per cell (`sigma[c]`) is read at each entry's cell.
    function rows(s, text, dims, k)
        (s.response === nothing || isempty(dims) || _flatppl_whole_argument(s.kernel, k)) &&
            return text
        y = data[s.response]
        n = _flatppl_response_rows(s, y)
        Tuple(dims) == n && return text
        cells = _flatppl_entry_cells(y)
        cells !== nothing && Tuple(dims) == size(y) &&
            return "$text[$(bound!(Symbol(s.response, :_cell), cells))]"
        _no_draw(s.name, "a law argument of $(Tuple(dims)) entries over $n observations")
    end
    observation_terms = Dict{Symbol,String}()
    for (i, s) in enumerate(sites)
        # A site with constant density is a value of its domain (step 2).
        s.kernel === :lebesgue && (elementwise[s.name] = false; continue)
        # An observation stated by its log density, translated with every
        # site given: the node the lowering names its total (a response's
        # `_ppl_lik_` term, `_external_density_statements`' prior).
        if s.kernel === :observation_term
            text, used, dims = try
                _flatppl_value!(definitions, built, plan, only(s.args),
                    latent, values, program, value, bound!, constant!, "obs$(i)")
            catch e
                e isa ArgumentError || rethrow()
                why = haskey(undrawn, s.name) ?
                    ", stated because the response has no draw: $(undrawn[s.name].reason)" : ""
                _no_draw(s.name, "an observation density ReactiveKernels does not " *
                    "translate yet ($(e.msg))$why")
            end
            isempty(dims) || _no_draw(s.name, "an observation density that is not one number")
            observation_terms[s.name] = text
            union!(reads[s.name], used)
            continue
        end
        # A packed block (step 3) is weighted by its law's density at the value
        # its coordinates give, plus that map's log-Jacobian.
        if s.kernel isa _FlatPPLPackedLKJ
            terms[s.name] = _flatppl_lkj_term!(definitions, layout, s, i, var[s.name],
                data, bound!)
            elementwise[s.name] = false
            continue
        end
        # A site with no exact law is a value of its domain weighted by its
        # own density in constrained values (step 2), cut from the recorded
        # program with every site given.
        if s.kernel === :term
            # The site's set comes first: a block it cannot state needs no cut.
            _flatppl_site_domain(layout, s.name, s.window)
            # The recording program computes its own binding-derived inputs (a
            # plate's argument vectors), which its data entry holds.
            total = recorded_prior(s.name)
            text, used, dims = try
                _flatppl_value!(definitions, densities[], plan, total,
                    latent, values, density_data[], value, bound!, constant!, "t$(i)")
            catch e
                e isa ArgumentError || rethrow()
                _no_draw(s.name, "a density ReactiveKernels does not translate yet ($(e.msg))")
            end
            isempty(dims) || _no_draw(s.name, "a density term that is not one number")
            others = [n for n in latent if n in used && n !== s.name]
            fn = "term$(i)_" * _flatppl_identifier(s.name)
            push!(definitions, "$fn($(join([var[s.name]; [var[o] for o in others]], ", "))) = $text")
            terms[s.name] = (fn, others)
            union!(reads[s.name], others)
            elementwise[s.name] = false
            continue
        end
        # Each argument's source, and whether it holds one value per element.
        args = map(enumerate(s.args)) do (k, a)
            # A per-coefficient list of literals (`[1.0, 0.4]`, as BRM writes
            # priors that differ by coefficient) is that vector, one entry per
            # element of the site.
            if a isa Expr && a.head === :vect
                all(x -> x isa Real && isfinite(x), a.args) ||
                    _no_draw(s.name, "a law argument written as `$a`")
                a = Float64[x for x in a.args]
                width = prod(_flatppl_site_dims(layout, s.name); init = 1)
                s.response === nothing && length(a) == width || _no_draw(s.name,
                    "a law argument of $(length(a)) literals for $width elements")
            end
            a isa Real && return _FlatPPLText(_flatppl_number(a)), false
            # Per-coefficient literals (a block whose priors differ by
            # coefficient) are bound as data, one value per element.
            a isa AbstractVector{<:Real} && return _FlatPPLText(
                bound!(Symbol(s.name, :_law_argument_, k), Float64.(a))), true
            if a isa ScalePredictorRef
                text, used, dims = _flatppl_cut!(s.name, definitions, built, plan,
                    a.predictor, latent, values, program, value, bound!, constant!, "v$(i)_$(k)")
                union!(reads[s.name], used)
                text = rows(s, text, dims, k)
                f = _FLATPPL_SCALE_LINKS[a.link]
                isempty(f) && return _FlatPPLText(text), !isempty(dims)
                return _FlatPPLText(isempty(dims) ? "$f($text)" : "$f.($text)"), !isempty(dims)
            end
            a isa Symbol || _no_draw(s.name, "a law argument written as `$a`")
            # A dotted cell's per-index column of one shared value is that value.
            a = _flatppl_shared_column(plan, a)
            if a in latent
                push!(reads[s.name], a)
                return _FlatPPLText(rows(s, value[a], size(values[a]), k)), values[a] isa AbstractArray
            end
            if haskey(data, a)
                x = data[a]
                _flatppl_parts(ReactiveKernels._flatppl_input(x)) === nothing ||
                    _no_draw(s.name, "a law argument that is a record")
                return _FlatPPLText(rows(s, bound!(a, x), size(x), k)), x isa AbstractArray
            end
            text, used, dims = _flatppl_cut!(s.name, definitions, built, plan, a,
                latent, values, program, value, bound!, constant!, "v$(i)_$(k)")
            union!(reads[s.name], used)
            return _FlatPPLText(rows(s, text, dims, k)), !isempty(dims)
        end
        kernel, converted = _flatppl_endpoint(s.kernel, first.(args))
        # A law with per-element arguments is broadcast; one with scalar
        # arguments is repeated over the site's shape (`iid`). A law over a
        # whole vector reads its vector argument as one value.
        elementwise[s.name] = any(last(a) for (k, a) in enumerate(args)
            if !_flatppl_whole_argument(kernel, k))
        window = s.window === nothing ? nothing :
            map(b -> b isa Symbol ? bound_number!(b) : b, s.window)
        laws[s.name] = _flatppl_site_law(kernel, map(_flatppl_text, Tuple(converted)),
            window, elementwise[s.name], s.ports)
    end
    order = _flatppl_draw_order(sites, reads)
    # A joint density weights the prior by a function of the sites it reads.
    # Cut just its scalar total with every site given.
    factors = Tuple{String,Vector{Symbol}}[]
    function add_factor!(site, source, node, inputs)
        k = length(factors) + 1
        text, used, dims = try
            _flatppl_value!(definitions, source, plan, node,
                latent, values, inputs, value, bound!, constant!, "f$(k)")
        catch e
            e isa ArgumentError || rethrow()
            _no_draw(site, "a density ReactiveKernels does not translate yet ($(e.msg))")
        end
        isempty(dims) || _no_draw(site, "a joint density that is not one number")
        args = [n for n in latent if n in used]
        isempty(args) && _no_draw(site, "a joint density that reads no site")
        fn = "factor$(k)_" * _flatppl_identifier(site)
        push!(definitions, "$fn($(join((var[a] for a in args), ", "))) = $text")
        push!(factors, (fn, args))
    end
    for f in plan.factors
        total = recorded_prior(f.name)
        add_factor!(f.name, densities[], total, density_data[])
    end
    # A cell scan's seed and step arrays are flat sites. Their conditional
    # laws share a single sum across the plate, independent of how many
    # responses read the trajectory.
    for prior in plan.cell_priors
        add_factor!(prior, built, prior, program)
    end
    observed = [s for s in sites if s.response !== nothing]
    isempty(observed) && throw(ContractValidationError(
        "[flatppl] the model observes no response; a generative program needs data"))
    isempty(latent) && throw(ContractValidationError(
        "[flatppl] the model samples no site; a generative program needs one"))
    windows = Dict(s.name => s.window for s in sites if s.response === nothing)
    domains = Dict{Symbol,String}(n => _flatppl_site_domain(layout, n,
        windows[n] === nothing ? nothing :
            map(b -> b isa Symbol ? bound_number!(b) : b, windows[n]), sizes, var[n])
        for n in latent)
    statements = String[]
    for s in order
        s.kernel === :observation_term && continue
        # A site without a draw (a constant density or its own density term)
        # is a value of its domain; the prior measure weights it.
        if s.kernel === :lebesgue || s.kernel === :term || s.kernel isa _FlatPPLPackedLKJ
            push!(statements, "$(var[s.name]) = elementof($(domains[s.name]))")
            continue
        end
        law = laws[s.name]
        if !elementwise[s.name]
            # A law with scalar arguments repeats over the site's shape, or
            # over an observed response's data; a vector law states a latent
            # site whole.
            dims = s.response === nothing ?
                (_flatppl_vector_law(s.kernel) ? Int[] : _flatppl_site_dims(layout, s.name)) :
                collect(_flatppl_response_rows(s, data[s.response]))
            if !isempty(dims)
                law = "iid($law, $(_flatppl_dims(sizes, var[s.name], dims)))"
            end
        end
        push!(statements, "$(var[s.name]) ~ $law")
    end
    prior = _flatppl_prior_measure(
        [s for s in order if s.response === nothing], reads, var, domains, terms, factors)
    fieldsof(names) = join(("$(var[n]) = $(var[n])" for n in names), ", ")
    drawn = [s for s in observed if s.kernel !== :observation_term]
    termed = [s for s in observed if s.kernel === :observation_term]
    responses = fieldsof(s.name for s in drawn)
    given = String["$(var[s.name]) = $(_flatppl_observed_values(bound!(s.response,
        data[s.response]), data[s.response]))" for s in drawn]
    # Observations stated by their log densities weight point masses at zero
    # that the likelihood observes, beside the drawn observations' kernel.
    weight(s) = "o_" * var[s.name]
    observation = if isempty(termed)
        "K_model = kernelof(record($responses), $(fieldsof(latent)))\n" *
            "L = likelihoodof(K_model, record($(join(given, ", "))))"
    else
        weights = "joint($(join(("$(weight(s)) = logweighted($(observation_terms[s.name]), Dirac(0))"
            for s in termed), ", ")))"
        parts = isempty(drawn) ? weights :
            "joint(K_draws($(fieldsof(latent))), $weights)"
        append!(given, ("$(weight(s)) = 0" for s in termed))
        (isempty(drawn) ? "" :
            "K_draws = kernelof(record($responses), $(fieldsof(latent)))\n") *
            "K_model = functionof($parts, $(fieldsof(latent)))\n" *
            "L = likelihoodof(K_model, record($(join(given, ", "))))"
    end
    point = Pair{String,String}[var[n] => _flatppl_site_domain(layout, n) for n in latent]
    packed_sites = [s.name for s in sites if s.kernel isa _FlatPPLPackedLKJ]
    declared = isempty(fields) ? "" :
        "bound = load_data(\"data.json\", cartprod($(_flatppl_record(fields))))\n"
    code = """
        flatppl_compat = "0.1"
        $(_flatppl_declarations(sizes))$(declared)
        $(join(definitions, "\n"))

        $(join(statements, "\n"))

        $(join(prior.statements, "\n"))
        $(observation)
        Pi_post = bayesupdate(L, Pi_prior)
        """
    main = _flatppl_main(sizes, _flatppl_record(point), "logdensityof(model.Pi_post, point)")
    meta = (; format = "RKPPL-FlatPPL-2", program = "generative",
        rkppl = string(pkgversion(@__MODULE__)),
        sites = Dict(var[n] => string(n) for n in latent if !(n in packed_sites)),
        packed = Dict(var[n] => (; site = string(n),
            coordinates = _flatppl_block_coordinates(layout, n)) for n in packed_sites),
        point = Dict(point), inputs,
        observations = [[var[s.name] for s in drawn]; [weight(s) for s in termed]],
        correlation_factors = String[])
    return (; code, main, data = record, meta)
end

# A law from the shared table, truncated and normalized to a declared support
# window. A law with per-element arguments is a function broadcast over them,
# not a dotted call: with the pinned FlatPPL tools a dotted positive law's free
# chart maps to the wrong domain, while the function form keeps the support.
_flatppl_site_law(kernel, args, window, broadcast, ::Nothing = nothing) =
    broadcast ? _flatppl_broadcast_law(kernel, args, window) :
        _flatppl_window(flatppl_law(kernel, args), window)
# A law at a link coordinate: its kernel's table applies the inverse link once.
_flatppl_site_law(kernel, args, ::Nothing, broadcast, ports::Tuple) =
    flatppl_law(kernel, args; broadcast, ports)
# An ordered categorical law over rows: one categorical law per row, its
# location and cutpoints passed to the row's function (a function FlatPPL
# reifies captures no draw).
function _flatppl_site_law(k::_FlatPPLOrdinal, args, ::Nothing, broadcast, ::Nothing)
    eta, cut = args
    cuts = ["$cut[$j]" for j in 1:k.cutpoints]
    broadcast || return _flatppl_ordinal_law(k, "($eta)", cuts)
    params = ["c$j" for j in 1:k.cutpoints]
    return "broadcast((e, $(join(params, ", "))) -> $(_flatppl_ordinal_law(k, "e", params)), " *
        "$eta, $(join(cuts, ", ")))"
end

# The categorical law of the category masses at location `e` and cutpoints
# `c`, as the lowering states them (`_ordinal_cumulative_cell`,
# `_ordinal_stopping_stmts`). It is given by its log masses (`softmax` of
# masses summing to one is those masses), which stay exact in both tails
# where the masses themselves underflow: a logit interior mass is
# `F(hi) (1 - F(lo)) (1 - exp(lo - hi))`, a cloglog one
# `CC(lo) (1 - exp(exp(hi) expm1(lo - hi)))` and a probit one the standard
# normal's mass between the two distances. A stopping-ratio category stops
# at its stage after surviving every earlier one.
function _flatppl_ordinal_law(k::_FlatPPLOrdinal, e, c)
    logF, logCC, interior = _flatppl_ordinal_logmasses(k.link)
    d = k.discrimination
    scaled(x) = d == 1 ? "($x)" : "($(_flatppl_number(d)) * ($x))"
    z = [scaled("$(c[j]) - $e") for j in eachindex(c)]
    logmasses = if k.structure === :cumulative
        [logF(z[1]); [interior(z[j - 1], z[j], scaled("$(c[j - 1]) - $(c[j])")) for j in 2:length(c)];
            logCC(z[end])]
    else
        survived(j) = join((logCC(z[i]) for i in 1:j - 1), " + ")
        [[j == 1 ? logF(z[1]) : "$(survived(j)) + $(logF(z[j]))" for j in eachindex(z)];
            survived(length(z) + 1)]
    end
    return "Categorical(softmax([$(join(logmasses, ", "))]))"
end

# A link's log distribution function, its log complement and the log mass
# between two distances `lo < hi` (`gap = lo - hi`), each exact in its tails.
# FlatPPL names no normal distribution function: the probit's are the
# standard normal's mass between the distances.
function _flatppl_ordinal_logmasses(link::LinkFunction)
    if link === LogitLink
        logF = x -> "-logsumexp([0.0, -$x])"
        logCC = x -> "-logsumexp([0.0, $x])"
        return logF, logCC, (lo, hi, gap) -> "$(logF(hi)) + $(logCC(lo)) + log(-expm1($gap))"
    elseif link === ProbitLink
        mass = (lo, hi) -> "log(totalmass(truncate(Normal(0.0, 1.0), interval($lo, $hi))))"
        return x -> mass("-inf", x), x -> mass(x, "inf"), (lo, hi, gap) -> mass(lo, hi)
    elseif link === CloglogLink
        return x -> "log(-expm1(-exp($x)))", x -> "-exp($x)",
            (lo, hi, gap) -> "-exp($lo) + log(-expm1(exp($hi) * expm1($gap)))"
    end
    throw(ArgumentError("no ordinal link $link"))
end

function _flatppl_broadcast_law(kernel, args, window)
    params = Tuple("p$j" for j in eachindex(args))
    law = _flatppl_window(flatppl_law(kernel, params), window)
    # FlatPPL writes a one-argument function without parentheses.
    head = length(params) == 1 ? only(params) : "(" * join(params, ", ") * ")"
    return "broadcast($head -> $law, $(join(args, ", ")))"
end
_flatppl_window(law, ::Nothing) = law
_flatppl_window(law, (lo, hi)) =
    "normalize(truncate($law, interval($(_flatppl_bound(lo)), $(_flatppl_bound(hi)))))"
_flatppl_bound(x::String) = x
_flatppl_bound(x) = x == Inf ? "inf" : x == -Inf ? "-inf" : _flatppl_number(x)

# A site whose truncation has a named bound that is not a number of the data
# takes its density.
_flatppl_windowed(sites, data) = map(sites) do s
    s.window === nothing && return s
    all(b -> !(b isa Symbol) || haskey(data, b) && data[b] isa Real, s.window) && return s
    return _FlatPPLSite(s.name, :term, Any[], nothing, nothing)
end

_flatppl_identifier(name::Symbol) = replace(String(name), r"[^A-Za-z0-9_]" => "_")
_flatppl_number(x::Integer) = string(x)
_flatppl_number(x::Real) = (isfinite(x) || throw(ContractValidationError(
    "[flatppl] a law argument is not finite: $x")); repr(Float64(x)))

# The kernel and argument order the lowering uses for a prior family
# (`_prior_endpoint`). A response's law already names its kernel.
_flatppl_endpoint(family::Symbol, args) = let (ep, a) = _prior_endpoint(family, args)
    getglobal(PPLGeneratedModels, ep), collect(a)
end
_flatppl_endpoint(kernel, args) = (kernel, args)

# A law argument ReactiveKernels translates, or the site refused with its
# reason when it does not translate it yet.
function _flatppl_cut!(site, args...)
    try
        return _flatppl_value!(args...)
    catch e
        e isa ArgumentError || rethrow()
        _no_draw(site, "a law argument ReactiveKernels does not translate yet ($(e.msg))")
    end
end

# One graph value a law reads, translated with the sites it reads given.
# Returns the call's source and the sites it reads. `data` and `records` are
# `_flatppl_program_data` of `built`.
function _flatppl_value!(definitions, built, plan, value::Symbol, latent, values,
        (data, records), var, bound!, constant!, fname)
    entry, _, _ = _cpp_entry_plan(built, plan, value, (),
        (latent..., (nm for nm in records if nm !== value)...))
    # Every input of the cut takes an example in its own type, so RK runs the
    # cut's checks; the call binds only the inputs RK lists as read
    # (`src.inputs`). The packed point is given as the origin, where `values`
    # were taken.
    examples = Dict{Symbol,Any}()
    for v in entry.have
        port = v.name
        examples[port] = port === :unconstrained ? zeros(built.layout.total) :
            port in latent ? values[port] :
            haskey(data, port) ? data[port] : throw(ContractValidationError(
                "[flatppl] `$value` reads `$port`, which is neither a site nor data"))
    end
    # A check may read data, whose value is known, or a site, which this
    # program states only by its set.
    src = ReactiveKernels.flatppl_source(entry, examples; name = Symbol(fname),
        fixed = Tuple(p for p in _flatppl_fixed(entry, data) if !(p in latent)),
        nonnegative = Tuple(p for p in latent
            if get(examples, p, nothing) isa Union{Float64,Vector{Float64}} &&
                _flatppl_nonnegative(built.layout, p)))
    used = Set{Symbol}()
    bindings = Dict{Symbol,String}()
    for port in src.inputs
        port === :unconstrained && throw(ContractValidationError(
            "[flatppl] `$value` reads the packed point although every site is given"))
        if port in latent
            push!(used, port)
            bindings[port] = var[port]
        else
            bindings[port] = bound!(port, data[port], src)
        end
    end
    # RK reads each constant as the `bound` field of its own name.
    for (constant, c) in src.constants
        constant!(constant, c)
    end
    push!(definitions, src.text)
    return src(bindings), used, src.dims
end

# Draws in an order where every law reads only earlier sites. A law reading
# its own site, directly or through others (a centered recurrence), states no
# draw.
# The prior measure `Pi_prior` in FlatPPL's idiom, from the sites in draw
# order. Its first part joins the sites that read none of the others' values
# but draws: constant densities (`Lebesgue`), density terms
# (`logweighted(term, Lebesgue(domain))`) and the draws (`lawof`). Each later
# part adds, as a kernel of every earlier field (`jointchain`), the draws that
# read an earlier part; then the terms that do, as the earlier part joined with
# their Lebesgue measures and weighted by the terms as a function of every
# field (`logweighted(functionof(…), joint(…))`). `terms` holds each term
# site's function and the other sites it reads.
function _flatppl_prior_measure(latent, reads, var, domain, terms, factors = ())
    kind(s) = s.kernel === :lebesgue ? :lebesgue : haskey(terms, s.name) ? :term : :draw
    kinds = Dict(s.name => kind(s) for s in latent)
    placed = Set{Symbol}()
    levels = Vector{Vector{Symbol}}()
    pending = [s.name for s in latent]
    while !isempty(pending)
        level = Symbol[]
        # Draws relate among themselves (`lawof`, `kernelof`); a term reads
        # earlier parts only.
        grown = true
        while grown
            grown = false
            for n in pending
                n in level && continue
                ok = kinds[n] === :draw ?
                    reads[n] ⊆ union(placed, filter(m -> kinds[m] === :draw, level)) :
                    reads[n] ⊆ placed
                ok && (push!(level, n); grown = true)
            end
        end
        isempty(level) && _no_draw(first(pending), "a law that reads a later site")
        push!(levels, level)
        union!(placed, level)
        filter!(n -> !(n in level), pending)
    end
    field(n) = "$(var[n]) = $(var[n])"
    # A first-part term reads no other site: a function of its own value.
    weighted(n) = "$(var[n]) = logweighted($(first(terms[n])), Lebesgue($(domain[n])))"
    first_level = levels[1]
    flat = [n for n in first_level if kinds[n] === :lebesgue]
    term = [n for n in first_level if kinds[n] === :term]
    drawn = [n for n in first_level if kinds[n] === :draw]
    parts = String[]
    isempty(flat) || push!(parts,
        "Lebesgue(cartprod($(join(("$(var[n]) = $(domain[n])" for n in flat), ", "))))")
    isempty(term) || push!(parts, "joint($(join((weighted(n) for n in term), ", ")))")
    isempty(drawn) || push!(parts, "lawof(record($(join(map(field, drawn), ", "))))")
    statements = String["Pi_1 = $(length(parts) == 1 ? only(parts) : "joint(" * join(parts, ", ") * ")")"]
    earlier = copy(first_level)
    step = 1
    for level in levels[2:end]
        any(n -> kinds[n] === :lebesgue, level) &&
            _no_draw(first(level), "a constant density after a draw")
        drawn = [n for n in level if kinds[n] === :draw]
        term = [n for n in level if kinds[n] === :term]
        if !isempty(drawn)
            step += 1
            push!(statements, "K_$step = kernelof(record($(join(map(field, drawn), ", "))), " *
                "$(join(map(field, earlier), ", ")))")
            push!(statements, "Pi_$step = jointchain(Pi_$(step - 1), K_$step)")
            append!(earlier, drawn)
        end
        if !isempty(term)
            # A term reading earlier sites weights the joint measure of the
            # earlier part and the term sites' Lebesgue measures by a function
            # of the joint record's fields. A kernel's argument is a
            # placeholder no inner `functionof` may close over, and a third
            # `logweighted` argument is not the earlier site's value.
            step += 1
            weight = join(("$(first(terms[n]))($(join([var[n]; [var[a] for a in last(terms[n])]], ", ")))"
                for n in term), " + ")
            push!(statements, "Pi_$step = logweighted(functionof($weight, " *
                "$(join(map(field, [earlier; term]), ", "))), joint(Pi_$(step - 1), " *
                "joint($(join(("$(var[n]) = Lebesgue($(domain[n]))" for n in term), ", ")))))")
            append!(earlier, term)
        end
    end
    # Joint densities weight the whole prior by a function of its
    # record: a lambda reads the fields, where a `functionof` of one input
    # would take a one-field record whole.
    if !isempty(factors)
        step += 1
        weight = join(("$fn($(join(("r.$(var[a])" for a in args), ", ")))" for (fn, args) in factors), " + ")
        push!(statements, "Pi_$step = logweighted(r -> $weight, Pi_$(step - 1))")
    end
    push!(statements, "Pi_prior = Pi_$step")
    return (; statements)
end

function _flatppl_draw_order(sites, reads)
    order = _FlatPPLSite[]
    placed = Set{Symbol}()
    pending = collect(sites)
    while !isempty(pending)
        i = findfirst(s -> reads[s.name] ⊆ placed, pending)
        i === nothing && _no_draw(first(pending).name,
            "a law that reads its own site through `$(join(sort!(collect(setdiff(
                reads[first(pending).name], placed))), "`, `"))`")
        s = popat!(pending, i)
        push!(order, s)
        push!(placed, s.name)
    end
    return order
end

function _flatppl_layout_entry(layout::LayoutTable, name::Symbol)
    i = findfirst(e -> e.name === name, layout.entries)
    i === nothing && throw(ContractValidationError(
        "[flatppl] site `$name` has no sampler coordinates"))
    return layout.entries[i]
end

# A coefficient block and a plate latent (one number per index) are vectors
# of their size; other entries state dims.
_flatppl_site_dims(layout, name) = let e = _flatppl_layout_entry(layout, name)
    e.kind in (:coefficient, :plate, :external_plate) ||
        e.kind === :scan && isempty(e.dims) ? [e.size] :
        e.kind === :vector && isempty(e.dims) ? [_vector_constrained_size(e)] : e.dims
end

# A window's text is the name the site's law reads its bound by; the layout holds
# the value. With `sizes`, the site's lengths are named too, after `owner`.
function _flatppl_site_domain(layout, name, window = nothing, sizes = nothing, owner = name)
    e = _flatppl_layout_entry(layout, name)
    # A recurrence whose blocks have their own transforms (a positive seed)
    # is a vector whose elements are in their blocks' sets, in packed order:
    # a positional product of scalar sets (FlatPPL spec §03). The product of
    # the blocks' vector sets, which the spec also allows, has no membership
    # test in the pinned compiler.
    e.kind === :scan && !isempty(e.scan_blocks) && return "cartprod(" * join(
        (_flatppl_element_set(name, b, b.lo, b.hi) for b in e.scan_blocks
            for _ in 1:b.size), ", ") * ")"
    # An LKJ factor's site is its packed block (`_FlatPPLPackedLKJ`).
    e.kind === :cholesky_corr && e.transform in (:lkj, :lkj_upper) &&
        return _flatppl_cartpow(sizes, owner, "reals", [e.size])
    # FlatPPL's sets of n-vectors: a simplex and an ordered vector.
    e.kind === :vector && e.transform === :simplex && window === nothing &&
        return "stdsimplex($(_flatppl_size!(sizes, owner, _vector_constrained_size(e))))"
    e.kind === :vector && e.transform === :ordered && window === nothing &&
        return "ordered($(_flatppl_size!(sizes, owner, _vector_constrained_size(e))))"
    named(x, w) = w isa String ? w : x
    lo, hi = window === nothing ? (e.lo, e.hi) : (named(e.lo, window[1]), named(e.hi, window[2]))
    base = _flatppl_element_set(name, e, lo, hi)
    dims = _flatppl_site_dims(layout, name)
    isempty(dims) && return base
    return _flatppl_cartpow(sizes, owner, base, dims)
end

# An LKJ Cholesky factor of size `k` in FlatPPL, from its packed coordinates
# `u` as RKPPL's chart maps them (`_ppl_lkj_lower`, `_ppl_lkj_upper`,
# `_ppl_lkj_logdiagonal`, `_ppl_lkj_logjac`): entry `i` of column block `j`
# reads coordinate `(j - 1)(j - 2)/2 + i`, its value `tanh(u) exp(logw)` with
# `logw` minus the `logcosh` of the block's earlier coordinates, and the
# block's diagonal entry `exp(ld(j))`, `ld(j)` minus the sum of all of them.
# `logcosh` is stated stably, `|x| + softplus(-2|x|) - log(2)`.
_flatppl_logcosh(x) = "(abs($x) + softplus(-2.0 * abs($x)) - $(log(2.0)))"
_flatppl_lkj_base(j) = (j - 1) * (j - 2) ÷ 2
_flatppl_lkj_logdiagonal(k, u) = j -> j == 1 ? "0.0" :
    "(-(" * join((_flatppl_logcosh("$u[$(_flatppl_lkj_base(j) + m)]") for m in 1:j - 1), " + ") * "))"
# The factor's entries in column-major order, lower or upper triangular.
function _flatppl_lkj_entries(k, lower::Bool, u, ld)
    function entry(j, i)
        w = i == 1 ? "" : " * exp(-(" * join((_flatppl_logcosh(
            "$u[$(_flatppl_lkj_base(j) + m)]") for m in 1:i - 1), " + ") * "))"
        return "(tanh($u[$(_flatppl_lkj_base(j) + i)])$w)"
    end
    return [r == c ? (r == 1 ? "1.0" : "exp($(ld(r)))") :
        lower ? (r > c ? entry(r, c) : "0.0") : (r < c ? entry(c, r) : "0.0")
        for c in 1:k for r in 1:k]
end
# The factor as a FlatPPL matrix, its columns stacked as ReactiveKernels
# states a matrix value.
_flatppl_lkj_matrix(k, lower::Bool, u, ld) =
    "colstack(splitblocks([$(join(_flatppl_lkj_entries(k, lower, u, ld), ", "))], $k))"
# The chart's log-Jacobian at `u`, `-2 w_p logcosh(u_p)` summed with weights
# `w_p = (j - i + 1) / 2` (`_ppl_lkj_weights`).
_flatppl_lkj_logjac(k, u) = "(-2.0 * (" * join(("$(_flatppl_number((j - i + 1) / 2)) * " *
    _flatppl_logcosh("$u[$(_flatppl_lkj_base(j) + i)]") for j in 2:k for i in 1:j - 1), " + ") * "))"

_flatppl_lkj_factor_name(field) = "lkj_$field"

# The density term of a packed LKJ site: FlatPPL's `LKJCholesky` density of
# the lower factor its coordinates give, plus the chart's log-Jacobian. Its
# shape is a number or bound data; its size is the layout's. Returns the
# term's function and the other sites it reads (none).
function _flatppl_lkj_term!(definitions, layout, s, i, field, data, bound!)
    e = _flatppl_layout_entry(layout, s.name)
    k = first(e.dims)
    k >= 2 && e.size == k * (k - 1) ÷ 2 ||
        _no_draw(s.name, "an LKJ factor of $(e.size) coordinates for size $k")
    eta = s.kernel.eta
    shape = eta isa Real ? _flatppl_number(eta) :
        eta isa Symbol && get(data, eta, nothing) isa Real ? bound!(eta, data[eta]) :
        _no_draw(s.name, "an LKJ shape that is neither a number nor bound data")
    ld = _flatppl_lkj_logdiagonal(k, "u")
    lower = !_is_upper_lkj(e.transform)
    factor = _flatppl_lkj_factor_name(field)
    push!(definitions, "$factor(u) = $(_flatppl_lkj_matrix(k, lower, "u", ld))")
    # The law's density reads the lower factor, the transpose of an upper one.
    density_factor = lower ? factor : "lkjlower_$field"
    lower || push!(definitions, "$density_factor(u) = $(_flatppl_lkj_matrix(k, true, "u", ld))")
    fn = "term$(i)_" * _flatppl_identifier(s.name)
    push!(definitions, "$fn($field) = logdensityof(LKJCholesky($k, $shape), " *
        "$density_factor($field)) + $(_flatppl_lkj_logjac(k, field))")
    return (fn, Symbol[])
end

# The sampler coordinates of a site's packed block, by name.
_flatppl_block_coordinates(layout, name) = let e = _flatppl_layout_entry(layout, name)
    [string(c) for c in coordinate_names(layout)[e.offset:e.offset + e.size - 1]]
end

# The set of one element of a coordinate block, from its transform.
function _flatppl_element_set(name, e, lo, hi)
    e.transform === :identity && return "reals"
    e.transform === :exp && return "interval(0.0, inf)"
    e.transform === :floored && _flatppl_domain_bound(lo) !== nothing &&
        return "interval($(_flatppl_domain_bound(lo)), inf)"
    e.transform === :logistic && return "interval(0.0, 1.0)"
    e.transform === :interval && _flatppl_domain_bound(lo) !== nothing &&
        _flatppl_domain_bound(hi) !== nothing &&
        return "interval($(_flatppl_domain_bound(lo)), $(_flatppl_domain_bound(hi)))"
    # A caller's law declares its own support and maps its own coordinates.
    # FlatPPL chooses a site's coordinates itself, so the site needs the
    # support alone: `:real` with one coordinate per value is every real value
    # of its shape. Fewer coordinates than values lie on a smaller set.
    if e.kind === :external || e.kind === :external_plate
        support = e.sampling.geometry.support
        support === :real && (e.kind === :external_plate || e.size == prod(e.dims; init = 1)) &&
            return "reals"
        _no_draw(name, "a caller's law with $(e.size) coordinates and support `$(repr(support))`")
    end
    _no_draw(name, "the support of a `$(e.transform)` coordinate block")
end

# Whether the set of a site (`_flatppl_site_domain`) holds no negative number.
_flatppl_nonnegative(layout, name) = let e = _flatppl_layout_entry(layout, name)
    all(_flatppl_nonnegative_block, isempty(e.scan_blocks) ? (e,) : e.scan_blocks)
end
_flatppl_nonnegative_block(e) = e.transform in (:exp, :logistic, :simplex) ||
    e.transform in (:interval, :floored) && e.lo isa Real && e.lo >= 0

# A coordinate block's bound: a number, or the external holding a datum.
_flatppl_domain_bound(x::Real) = _flatppl_number(x)
_flatppl_domain_bound(x::String) = x
_flatppl_domain_bound(x) = nothing

# The typed law records of `plan` as draws, or the first site that has none.
# A plate latent is a vector site whose law reads one argument value per
# index, and a dotted cell latent (`v[i] .~ D.(…)`) the array parameter
# packing every index's values; both are drawn elementwise. Returns the sites
# and why each response that is its own density term has no draw
# (`_flatppl_observed`).
function _flatppl_sites(plan::StructuralPlan)
    isempty(plan.cell_geometries) || _no_draw(_flatppl_first_name(plan.cell_geometries),
        "a cell latent with its own geometry")
    isempty(plan.marginalized_integers) || _no_draw(first(plan.marginalized_integers),
        "a marginalized integer"; improper = true)
    # A conditioned declaration has no coordinates: it is data, and its density
    # is an observation's (below).
    given(d) = d.name in plan.conditioned
    for d in plan.factors
        given(d) && _no_draw(d.name, "a conditioned definition")
    end
    sites = _FlatPPLSite[]
    for p in plan.parameters
        given(p) && continue
        p = _flatppl_branch_arm(p, plan)
        push!(sites, _flatppl_prior_site(p, p.args, p.support_override))
    end
    for a in plan.array_parameters
        given(a) && continue
        push!(sites, a.family === :lkj_cholesky ?
            _FlatPPLSite(a.name, _FlatPPLPackedLKJ(a.args.arg1), Any[], nothing, nothing) :
            _flatppl_prior_site(a, a.args, a.support_override))
    end
    for p in plan.plate_parameters
        given(p) && continue
        push!(sites, _flatppl_prior_site(p, p.args, p.support_override))
    end
    for v in plan.vector_parameters
        given(v) && continue
        push!(sites, _flatppl_vector_site(v))
    end
    # A recurrence is its packed block (a non-centered scan's seeds and
    # steps, or a centered scan's states), a value weighted by the density
    # the lowering records for it; its trajectory is a value the observations
    # read, which ReactiveKernels translates as a FlatPPL `scan`.
    for raw in plan.scans
        sc = _resolve_scan(plan, raw)
        name = _is_noncentered_scan(sc) ? _scan_innovation_name(sc) : only(sc.states)
        push!(sites, _FlatPPLSite(name, :term, Any[], nothing, nothing))
    end
    for pred in plan.predictors
        pred = _legacy_predictor(pred)
        shape = _bound_design_shape(plan, pred)
        shape.width == 0 && continue
        push!(sites, _flatppl_coefficient_site(pred, shape, plan))
    end
    # A response without a draw, and an observation under a law from a
    # caller's constructor, is its own density term: the one the lowering
    # states for it (its argument), the other responses drawn beside it.
    # `undrawn` says why each response has no draw.
    responses = _FlatPPLSite[]
    undrawn = Dict{Symbol,_FlatPPLNoDraw}()
    for r in plan.responses
        site = _flatppl_observed(r, plan)
        if site isa _FlatPPLNoDraw
            undrawn[r.response] = site
            site = _FlatPPLSite(r.response, :observation_term, Any[_lik_name(r.label)],
                r.response, nothing)
        end
        push!(responses, site)
    end
    for p in plan.external_observations
        push!(responses, _FlatPPLSite(p.name, :observation_term,
            Any[Symbol(:_ppl_prior_, p.name)], p.name, nothing))
    end
    for c in (plan.parameters, plan.array_parameters, plan.plate_parameters,
            plan.vector_parameters), d in c
        given(d) && push!(responses, _FlatPPLSite(d.name, :observation_term,
            Any[Symbol(:_ppl_prior_, d.name)], d.name, nothing))
    end
    return append!(sites, responses), undrawn
end

# An observed response drawn from its law, or why it has no draw (a law with
# no FlatPPL form, structured or weighted evidence, per-index data in a
# plate): the response is then its own density term, the one RKPPL's
# lowering states.
_flatppl_observed(r, plan) = try
    haskey(plan.cell_broadcasts, r.response) && !_flatppl_cell_response(r, plan) &&
        _no_draw(r.response, "per-index observations in a plate cell")
    _flatppl_response_site(r, plan)
catch e
    e isa _FlatPPLNoDraw || rethrow()
    e
end

# A predicted scale is its link's inverse applied once to the predictor.
const _FLATPPL_SCALE_LINKS = Dict{LinkFunction,String}(IdentityLink => "", LogLink => "exp",
    LogitLink => "invlogit")

_flatppl_first_name(x::AbstractDict) = first(keys(x))
_flatppl_first_name(x) = let r = first(x)
    hasproperty(r, :name) ? r.name : hasproperty(r, :predictor) ? r.predictor : :model
end

# A vector of entries that are not all literals.
_flatppl_computed_argument(a) = a isa Expr && a.head === :vect &&
    !all(x -> x isa Real && isfinite(x), a.args)

function _flatppl_prior_site(p, args, support)
    # A flat law is constant density on the site's domain (step 2); its
    # support comes from the site's coordinate transform.
    p.family === :flat && (support === nothing || support === :positive) &&
        return _FlatPPLSite(p.name, :lebesgue, Any[], nothing, nothing)
    # A site whose law the table cannot state exactly takes its own density
    # (step 2): a flat law on a window, a law chosen by a condition on a
    # sampled value (`_flatppl_branch_arm`), a restriction that keeps its mass,
    # a truncation with computed bounds, a family outside the table, and a
    # law argument the program does not read as a value (a vector computed
    # entry by entry, as BRM writes R2D2's prior scales).
    term = _FlatPPLSite(p.name, :term, Any[], nothing, nothing)
    (p.family === :flat || p.family === :branch) && return term
    any(_flatppl_computed_argument, values(args)) && return term
    support isa Tuple && support[1] in (:restricted, :restricted_half) && return term
    # A half law at a literal-zero location and a truncation with literal or
    # named bounds normalize the law on its window; a named bound that is not
    # a number of the bound data takes the site's density instead
    # (`_flatppl_windowed`).
    bound(x) = x isa Real ? Float64(x) : x isa Symbol ? x : nothing
    window = support === nothing ? nothing :
        support === :positive ? (0.0, Inf) :
        support isa Tuple && support[1] === :truncated && length(support) == 3 &&
            bound(support[2]) !== nothing && bound(support[3]) !== nothing ?
            (bound(support[2]), bound(support[3])) : return term
    haskey(_PRIOR_ENDPOINTS, p.family) || return term
    return _FlatPPLSite(p.name, p.family, Any[args...], nothing, window)
end

# A law chosen by conditions (`s ~ flag ? A : B`) whose conditions are bound
# Bool data or literals is, for that data, the first arm whose condition
# holds, as Julia evaluates the choice: FlatPPL states no choice between laws.
# A condition on any other value keeps the site's own density.
function _flatppl_branch_arm(p, plan::StructuralPlan)
    p.family === :branch || return p
    for (condition, law) in p.arms
        holds = condition isa Bool ? condition :
            condition isa Symbol && get(plan.columns, condition, nothing) isa Bool ?
                plan.columns[condition] : return p
        holds && return law
    end
    return p
end

# A constrained vector (`VectorParameter`): a simplex drawn from its Dirichlet
# law, a plain or positive vector from its element law, and an ordered vector
# a value of `ordered(K)` weighted by its element densities (Stan's `ordered`
# prior: the elements' law restricted to ordered vectors, with the mass it
# keeps there, so no law states it) or, with flat elements, of constant
# density there.
function _flatppl_vector_site(v::VectorParameter)
    f = v.family
    f === :simplex_dirichlet && return _FlatPPLSite(v.name,
        DistributionKernelSources.dirichlet, Any[v.args.arg1], nothing, nothing)
    f === :positive_exponential && return _FlatPPLSite(v.name, :exponential,
        Any[v.args.arg1], nothing, nothing)
    # FlatPPL's Cholesky correlation set is not in the pinned tools yet.
    f === :cholesky_corr_lkj && _no_draw(v.name, "an LKJ Cholesky correlation factor")
    element = get(_VECTOR_ELEMENT_FAMILIES, f, nothing)
    element === nothing && _no_draw(v.name, "a `$f` vector")
    element === :flat && return _FlatPPLSite(v.name, :lebesgue, Any[], nothing, nothing)
    _is_ordered_parameter(f) && return _FlatPPLSite(v.name, :term, Any[], nothing, nothing)
    haskey(_PRIOR_ENDPOINTS, element) || _no_draw(v.name, "a `$element` element law")
    return _FlatPPLSite(v.name, element, Any[values(v.args)...], nothing, nothing)
end

# A mixture over rows: one normalized superposition per row, its components'
# arguments and weights passed to the row's function.
function _flatppl_site_law(k::_FlatPPLMixture, args, ::Nothing, broadcast, ::Nothing)
    args = String[a for a in args]
    locs, scales = args[1:k.k], args[k.k + 1:2k.k]
    weights = k.weights === :literal ? String[] :
        k.weights === :vector ? ["$(args[end])[$j]" for j in 1:k.k] : [args[end]]
    params = [["m$j" for j in 1:k.k]; ["s$j" for j in 1:k.k];
        k.weights === :vector ? ["w$j" for j in 1:k.k] :
        k.weights === :literal ? String[] : ["p"]]
    law(m, s, w) = "normalize(ksuperpose($(k.law), $(_flatppl_mixture_weights(k, w)), " *
        "mu = [$(join(m, ", "))], sigma = [$(join(s, ", "))]))"
    broadcast || return law(locs, scales, weights)
    return "broadcast(($(join(params, ", "))) -> " *
        "$(law(params[1:k.k], params[k.k + 1:2k.k], params[2k.k + 1:end])), " *
        "$(join([locs; scales; weights], ", ")))"
end
function _flatppl_site_law(k::_FlatPPLZeroCount, args, ::Nothing, broadcast, ::Nothing)
    function law(m, p)
        count = flatppl_law(DistributionKernelSources.poisson, (m,); ports = (k.port,))
        k.hurdle && (count = "normalize(truncate($count, interval(1, inf)))")
        return "normalize(superpose(weighted($p, Dirac(0)), weighted(1.0 - $p, $count)))"
    end
    location, probability = args
    broadcast || return law("($location)", "($probability)")
    return "broadcast((m, p) -> $(law("m", "p")), $location, $probability)"
end
function _flatppl_site_law(k::_FlatPPLZeroTrials, args, ::Nothing, broadcast, ::Nothing)
    probability(m) = k.port === :logit ? "invlogit($m)" : m
    law(n, m) = "Binomial(max($n, 1), ifelse(equal($n, 0), 0.0, $(probability(m))))"
    n, m = args
    broadcast || return law("($n)", "($m)")
    return "broadcast((n, m) -> $(law("n", "m")), $n, $m)"
end
_flatppl_mixture_weights(k::_FlatPPLMixture, w) =
    k.weights === :literal ? "[$(join(_flatppl_number.(k.literal), ", "))]" :
    k.weights === :vector ? "[$(join(w, ", "))]" :
    k.weights === :first ? "[$(only(w)), 1.0 - $(only(w))]" :
        "[1.0 - $(only(w)), $(only(w))]"

# A law over a whole vector, whose one argument is a vector: drawn once, not
# repeated or broadcast over its elements.
_flatppl_vector_law(kernel) = kernel === DistributionKernelSources.dirichlet ||
    kernel === DistributionKernelSources._categorical_distribution
# Whether a law reads its `k`th argument whole (a concentration, a vector of
# probabilities, an ordinal's cutpoints), not one value per element or row.
_flatppl_whole_argument(kernel, k) = k == 1 && _flatppl_vector_law(kernel)
_flatppl_whole_argument(::_FlatPPLOrdinal, k) = k == 2
_flatppl_whole_argument(m::_FlatPPLMixture, k) = m.weights === :vector && k == 2m.k + 1

# A predictor's coefficient block (`<predictor>_coef`) with its population
# priors, one per coefficient (`coefficient_prior_specs`): one law over the
# block, its arguments shared or given per coefficient.
function _flatppl_coefficient_site(pred::PredictorSpec, shape, plan::StructuralPlan)
    name = block_name(pred.name)
    specs = coefficient_prior_specs(shape, plan.population_priors)
    family = first(specs).family
    all(s -> s.family === family, specs) ||
        _no_draw(name, "coefficients with priors of several families")
    family === :flat && return _FlatPPLSite(name, :lebesgue, Any[], nothing, nothing)
    # Uniform coefficients split the block into interval runs.
    family === :uniform && _no_draw(name, "uniform coefficients")
    haskey(_PRIOR_ENDPOINTS, family) || _no_draw(name, "a `$family` coefficient law")
    lanes = [_population_endpoint_args(s) for s in specs]
    args = Any[_flatppl_lane(name, [l[k] for l in lanes]) for k in eachindex(first(lanes))]
    return _FlatPPLSite(name, family, args, nothing, nothing)
end

# One law argument over a block's coefficients: one value for all, or one
# literal per coefficient.
function _flatppl_lane(name, values)
    all(isequal(first(values)), values) && return first(values)
    all(v -> v isa Real, values) && return Float64[v for v in values]
    _no_draw(name, "coefficient priors whose arguments differ and are not all literals")
end

# Count and binary families the lowering evaluates at its link's coordinate
# of a distribution kernel: the kernel, the parameter the link maps, and
# whether the law reads trials.
const _FLATPPL_LINKED_FAMILIES = Dict{LikelihoodFamily,Tuple{Symbol,Symbol,Bool}}(
    PoissonLogFam => (:poisson, :rate, false),
    BernoulliLogitFam => (:bernoulli, :p, false),
    BinomialLogitFam => (:binomial, :p, true))

# The response at the coordinate the lowering's plate reads
# (`_response_coordinate!`): the linear predictor at `(:log_rate,)` or
# `(:logit,)`, or a bare parameter at the natural `(:rate,)` or `(:p,)`.
function _flatppl_linked_site(r::LikelihoodSpec, plan::StructuralPlan, law, parameter, trials)
    r.weights === nothing || _no_draw(r.response, "a power-weighted observation";
        improper = true)
    r.evidence.kind === :none || _no_draw(r.response, "censored or bounded evidence")
    # A dotted cell's observations are drawn over their entries; trials
    # read per cell are not yet.
    (_flatppl_unranged(r, plan) && r.thresholds === nothing && isempty(r.extra_predictors) &&
        r.mixture_family === nothing && isempty(r.extra_responses) &&
        (trials || r.trials === nothing)) || _no_draw(r.response, "a structured observation")
    kernel = getglobal(DistributionKernelSources, law)
    link = _is_bare_param_location(r, plan) ? IdentityLink : r.link
    port = _law_coordinate(kernel, parameter, link)
    port === parameter && link !== IdentityLink && _no_draw(r.response,
        "a `$(r.family)` observation whose link ($(link)) is no coordinate of its law")
    trials || return _FlatPPLSite(r.response, kernel, Any[_flatppl_location(r, plan)],
        r.response, nothing, (port,))
    r.trials isa Union{Symbol,Int} ||
        _no_draw(r.response, "trials given as a `$(typeof(r.trials))`")
    # FlatPPL's Binomial takes positive trials; a row of zero trials is the
    # point mass at zero, which FlatPPL's formulas state as one trial that
    # never succeeds.
    n = r.trials isa Int ? r.trials : get(plan.columns, r.trials, nothing)
    args = Any[r.trials, _flatppl_location(r, plan)]
    n !== nothing && any(iszero, n) &&
        return _FlatPPLSite(r.response, _FlatPPLZeroTrials(port), args, r.response, nothing)
    return _FlatPPLSite(r.response, kernel, args, r.response, nothing, (:n, port))
end

# Two-parameter families the lowering evaluates at a coordinate of a
# distribution kernel's location parameter, beside an auxiliary it reads at
# its natural value (`_law_plate_stmts`, `_nb2_plate_stmts`): the kernel, the
# location parameter and the auxiliary.
const _FLATPPL_AUXILIARY_FAMILIES = Dict{LikelihoodFamily,Tuple{Symbol,Symbol,Symbol}}(
    NegativeBinomial2Fam => (:negative_binomial2, :mu, :phi),
    GammaValueFam => (:gamma, :scale, :shape),
    GammaLogFam => (:gamma, :mu, :shape),
    WeibullFam => (:weibull, :theta, :k),
    WeibullValueFam => (:weibull, :theta, :k),
    BetaLogitFam => (:beta, :mu, :precision))

# The response at the coordinate the lowering's plate reads its location
# (`_response_coordinate!`: a linked predictor at `(:log_mu,)`,
# `(:log_scale,)`, `(:logit_mu,)` or `(:log_theta,)`, or a bare value at the
# parameter itself), and its auxiliary as a positive value, which the
# kernel's FlatPPL law reads on its natural scale (`flatppl_law`'s `ports`).
function _flatppl_auxiliary_site(r::LikelihoodSpec, plan::StructuralPlan, law, parameter,
        auxiliary)
    r.weights === nothing || _no_draw(r.response, "a power-weighted observation";
        improper = true)
    r.evidence.kind === :none || _no_draw(r.response, "censored or bounded evidence")
    (_flatppl_unranged(r, plan) && r.thresholds === nothing && isempty(r.extra_predictors) &&
        r.mixture_family === nothing && isempty(r.extra_responses) &&
        r.trials === nothing) || _no_draw(r.response, "a structured observation")
    kernel = getglobal(DistributionKernelSources, law)
    link = _is_bare_param_location(r, plan) ? IdentityLink : r.link
    port = _law_coordinate(kernel, parameter, link)
    port === parameter && link !== IdentityLink && _no_draw(r.response,
        "a `$(r.family)` observation whose link ($(link)) is no coordinate of its law")
    aux = _flatppl_positive_argument(r, r.scale, String(auxiliary))
    return _FlatPPLSite(r.response, kernel, Any[_flatppl_location(r, plan), aux],
        r.response, nothing, (port, auxiliary))
end

function _flatppl_response_site(r::LikelihoodSpec, plan::StructuralPlan)
    r.family === CategoricalFam && return _flatppl_categorical_site(r, plan)
    r.family === MixtureFam && return _flatppl_mixture_site(r, plan)
    r.family in (ZeroInflatedPoissonFam, HurdlePoissonFam) &&
        return _flatppl_zero_count_site(r, plan)
    r.family in (OrdinalFam, OrderedLogisticFam) && return _flatppl_ordinal_site(r, plan)
    linked = get(_FLATPPL_LINKED_FAMILIES, r.family, nothing)
    linked === nothing || return _flatppl_linked_site(r, plan, linked...)
    auxiliary = get(_FLATPPL_AUXILIARY_FAMILIES, r.family, nothing)
    auxiliary === nothing || return _flatppl_auxiliary_site(r, plan, auxiliary...)
    law = _location_scale_law(r.family)
    law === nothing && _no_draw(r.response, "a `$(r.family)` observation")
    # A Student-t law also reads its degrees of freedom, first in its
    # constructor's order.
    student = r.family === StudentTFam
    law.ports == (student ? (:nu, :location, :scale) : (:location, :scale)) ||
        _no_draw(r.response, "an observation law with ports $(law.ports)")
    r.link === IdentityLink || _no_draw(r.response, "a linked location ($(r.link))")
    r.weights === nothing || _no_draw(r.response, "a power-weighted observation";
        improper = true)
    r.evidence.kind === :none || _no_draw(r.response, "censored or bounded evidence")
    (r.trials === nothing && _flatppl_unranged(r, plan) &&
        r.thresholds === nothing && isempty(r.extra_predictors) &&
        r.mixture_family === nothing && isempty(r.extra_responses)) ||
        _no_draw(r.response, "a structured observation")
    scale = _flatppl_positive_argument(r, r.scale, "scale")
    location = _flatppl_location(r, plan)
    args = student ? Any[_flatppl_positive_argument(r, r.nu, "degrees of freedom"),
        location, scale] : Any[location, scale]
    kernel = getglobal(law.binding.mod, law.binding.name)
    return _FlatPPLSite(r.response, kernel, args, r.response, nothing)
end

# A categorical response reads one shared simplex (`g .~ Categorical.(Ref(p))`):
# its observations are draws of one law.
function _flatppl_categorical_site(r::LikelihoodSpec, plan::StructuralPlan)
    r.weights === nothing || _no_draw(r.response, "a power-weighted observation";
        improper = true)
    r.evidence.kind === :none || _no_draw(r.response, "censored or bounded evidence")
    any(v -> v.name === r.predictor && v.family === :simplex_dirichlet,
        plan.vector_parameters) && r.range === nothing && r.trials === nothing ||
        _no_draw(r.response, "a categorical observation without one shared simplex")
    return _FlatPPLSite(r.response, DistributionKernelSources._categorical_distribution,
        Any[r.predictor], r.response, nothing)
end

# An ordered response over one vector of cutpoints (a declared vector or
# bound data), its location the linear predictor: one categorical law per row.
function _flatppl_ordinal_site(r::LikelihoodSpec, plan::StructuralPlan)
    r.weights === nothing || _no_draw(r.response, "a power-weighted observation";
        improper = true)
    r.evidence.kind === :none || _no_draw(r.response, "censored or bounded evidence")
    structure = r.family === OrderedLogisticFam ? :cumulative : r.ordinal_structure
    link = r.family === OrderedLogisticFam ? LogitLink : r.link
    link in (LogitLink, ProbitLink, CloglogLink) ||
        _no_draw(r.response, "an ordinal observation with link $link")
    # A literal discrimination scales the distances; one read from data or a
    # predictor varies by row.
    d = something(r.discrimination, 1.0)
    d isa Real && isfinite(d) && d > 0 ||
        _no_draw(r.response, "an ordinal observation with discrimination `$d`")
    (r.range === nothing && isempty(r.extra_predictors) &&
        isempty(r.threshold_columns) && r.threshold_coefs === nothing &&
        r.threshold_effects === nothing && r.thresholds isa Symbol &&
        !_group_thresholds(plan, r) && !_computed_thresholds(plan, r)) ||
        _no_draw(r.response, "a structured ordinal observation")
    r.n_levels isa Int && r.n_levels >= 2 ||
        _no_draw(r.response, "an ordinal observation of $(r.n_levels) levels")
    return _FlatPPLSite(r.response, _FlatPPLOrdinal(structure, link, r.n_levels - 1, d),
        Any[_flatppl_location(r, plan), r.thresholds], r.response, nothing)
end

# A zero-inflated or hurdle Poisson response: its rate at the coordinate the
# lowering's plate reads, and its probability of zero (`zi`, or the hurdle's
# `p_zero` in the scale slot).
function _flatppl_zero_count_site(r::LikelihoodSpec, plan::StructuralPlan)
    r.weights === nothing || _no_draw(r.response, "a power-weighted observation";
        improper = true)
    r.evidence.kind === :none || _no_draw(r.response, "censored or bounded evidence")
    (_flatppl_unranged(r, plan) && r.thresholds === nothing && isempty(r.extra_predictors) &&
        r.mixture_family === nothing && isempty(r.extra_responses) && r.trials === nothing) ||
        _no_draw(r.response, "a structured observation")
    hurdle = r.family === HurdlePoissonFam
    link = _is_bare_param_location(r, plan) ? IdentityLink : r.link
    port = _law_coordinate(DistributionKernelSources.poisson, :rate, link)
    port === :rate && link !== IdentityLink && _no_draw(r.response,
        "a `$(r.family)` observation whose link ($(link)) is no coordinate of its law")
    probability = _flatppl_positive_argument(r, hurdle ? r.scale : r.zi,
        "probability of zero")
    return _FlatPPLSite(r.response, _FlatPPLZeroCount(hurdle, port),
        Any[_flatppl_location(r, plan), probability], r.response, nothing)
end

# A finite-mixture response of Gaussian components (`y .~ MixtureModel.(…)`):
# each component's location (a predictor, a parameter or a number) and
# scale, and its weights as the lowering records them.
function _flatppl_mixture_site(r::LikelihoodSpec, plan::StructuralPlan)
    r.weights === nothing || _no_draw(r.response, "a power-weighted observation";
        improper = true)
    r.evidence.kind === :none || _no_draw(r.response, "censored or bounded evidence")
    (r.range === nothing && r.thresholds === nothing && isempty(r.extra_predictors) &&
        isempty(r.extra_responses) && r.trials === nothing && isempty(r.mixture_trials)) ||
        _no_draw(r.response, "a structured observation")
    isempty(r.mixture_components) || _no_draw(r.response,
        "a mixture of components with their own constructors")
    r.mixture_family === GaussianFam || _no_draw(r.response,
        "a mixture of `$(r.mixture_family)` components")
    k = length(r.mixture_locs)
    k >= 1 && length(r.mixture_scales) == k ||
        _no_draw(r.response, "a mixture of $k components with $(length(r.mixture_scales)) scales")
    any(isnothing, r.mixture_scales) &&
        _no_draw(r.response, "a mixture component without a scale")
    scales = Any[_flatppl_positive_argument(r, s, "scale") for s in r.mixture_scales]
    w = r.mixture_weights
    form, arg, literal = if w isa MixtureComplementWeights
        k == 2 || _no_draw(r.response, "complement weights for $k components")
        (w.param_first ? :first : :second), w.param, Float64[]
    elseif w isa MixtureWeightRows
        k == 2 || _no_draw(r.response, "per-row weights for $k components")
        side, p = _flatppl_complement_rows(plan, w.name)
        p === nothing && _no_draw(r.response,
            "per-row mixture weights other than a complement pair")
        side, p, Float64[]
    elseif w isa Vector{Float64}
        length(w) == k || _no_draw(r.response, "$(length(w)) weights for $k components")
        :literal, nothing, w
    elseif w isa MixtureWeightValue
        # One computed vector of weights every row reads: a complement pair
        # of one probability (`[1 - w, w]`) is that probability, any other
        # vector is read whole.
        side, p = k == 2 ? _flatppl_complement_value(plan, w.name) : (nothing, nothing)
        p === nothing ? (:vector, w.name, Float64[]) : (side, p, Float64[])
    elseif w isa Symbol
        :vector, w, Float64[]
    else
        _no_draw(r.response, "mixture weights given as a `$(typeof(w))`")
    end
    args = Any[Any[_flatppl_mixture_location(plan, l) for l in r.mixture_locs]; scales]
    arg === nothing || push!(args, arg)
    return _FlatPPLSite(r.response, _FlatPPLMixture("Normal", k, form, literal), args,
        r.response, nothing)
end

# A component's location: a number, a parameter, or a predictor, read as the
# value it names when it is that value alone (as the lowering reads a
# response's location, `_location_node`).
_flatppl_mixture_location(plan, loc) = loc
function _flatppl_mixture_location(plan, loc::Symbol)
    i = findfirst(p -> p.name === loc, plan.predictors)
    i === nothing && return loc
    pred = plan.predictors[i]
    length(pred.terms) == 1 || return loc
    term = only(pred.terms)
    term.kind === ComposedTerm && term.options.tree isa Symbol || return loc
    value = term.options.tree
    (any(a -> a.name === value, plan.assignments) ||
        any(d -> d.name === value, plan.derived)) || return loc
    _composed_needs_rows(plan, pred, term, value) && return loc
    return value
end

# Per-row weights the lowering writes as a complement pair of one probability
# per row (`vcat.(1 .- p, p)` or `vcat.(p, 1 .- p)`): which component `p`
# weighs and `p`, or `(nothing, nothing)`.
function _flatppl_complement_rows(plan, name)
    d = _find_definition(plan, name)
    d === nothing && return nothing, nothing
    ex = d.expr
    Meta.isexpr(ex, :., 2) && Meta.isexpr(ex.args[2], :tuple, 2) || return nothing, nothing
    f = ex.args[1]
    (f === :vcat || f isa GlobalRef && f.name === :vcat &&
        isdefined(f.mod, :vcat) && getglobal(f.mod, :vcat) === vcat) || return nothing, nothing
    return _flatppl_complement_pair(ex.args[2].args...)
end

# The weights every row reads as one computed pair, `[1 - p, p]` or
# `[p, 1 - p]` (`Base.vect`), as for `_flatppl_complement_rows`.
function _flatppl_complement_value(plan, name)
    d = _find_definition(plan, name)
    d === nothing && return nothing, nothing
    ex = d.expr
    Meta.isexpr(ex, :vect, 2) && return _flatppl_complement_pair(ex.args...)
    Meta.isexpr(ex, :call, 3) && _flatppl_base_function(ex.args[1], :vect) ||
        return nothing, nothing
    return _flatppl_complement_pair(ex.args[2:3]...)
end
_flatppl_base_function(f, name) = f === name ||
    f isa GlobalRef && f.name === name && f.mod === Base
# Which of two weights is one probability `p` the other complements
# (`1 - p`, or `1 .- p` per row): `(:first, p)`, `(:second, p)`, or
# `(nothing, nothing)`.
function _flatppl_complement_pair(a, b)
    complement(x, p) = Meta.isexpr(x, :call, 3) &&
        (_flatppl_base_function(x.args[1], :-) || _flatppl_base_function(x.args[1], :.-)) &&
        x.args[2] isa Real && isone(x.args[2]) && x.args[3] === p
    b isa Symbol && complement(a, b) && return :second, b
    a isa Symbol && complement(b, a) && return :first, a
    return nothing, nothing
end

# A response observed by a dotted plate cell (`y[c] .~ D.(…)`) that holds one
# vector of observations per index: its entries, in cell order.
_flatppl_cell_response(r, plan) = haskey(plan.cell_broadcasts, r.response) &&
    _flatppl_cell_observations(get(plan.columns, r.response, nothing))
# A response with no range of rows, or a dotted cell's observations without
# trials, whose entries it is drawn over.
_flatppl_unranged(r, plan) = r.range === nothing ||
    r.trials === nothing && _flatppl_cell_response(r, plan)
# Observations in cells FlatPPL data hold as a segment record: real values,
# or counts in nonempty cells (an integer segment record has no empty cell).
_flatppl_cell_observations(y) = false
_flatppl_cell_observations(y::AbstractVector{<:AbstractVector{Float64}}) = true
_flatppl_cell_observations(y::AbstractVector{<:AbstractVector{Int}}) = !any(isempty, y)

# The value a per-index plate column repeats when its body is one name the
# index does not bind (`plate(collect(eachindex(y))) do c; sigma end`, a shared
# scale a dotted cell reads per index), or the argument itself.
function _flatppl_shared_column(plan, a::Symbol)
    d = _find_definition(plan, a)
    d === nothing && return a
    ex = d.expr
    _is_plate_column_expr(ex) && length(ex.args[1].args) == 2 || return a
    lam = ex.args[2]
    Meta.isexpr(lam, :->, 2) || return a
    formals = Meta.isexpr(lam.args[1], :tuple) ? lam.args[1].args : Any[lam.args[1]]
    body = filter(x -> !(x isa LineNumberNode),
        Meta.isexpr(lam.args[2], :block) ? lam.args[2].args : Any[lam.args[2]])
    length(body) == 1 && only(body) isa Symbol && !(only(body) in formals) || return a
    return only(body)
end

# A response's rows: its shape, or for one vector of observations per cell
# the count of their entries. When that count equals the count of cells, an
# argument per cell and one per entry are told apart only when every cell has
# one entry, where they agree.
_flatppl_response_rows(s, y) = size(y)
function _flatppl_response_rows(s, y::AbstractVector{<:AbstractVector})
    m = sum(length, y; init = 0)
    m == length(y) && any(v -> length(v) != 1, y) && _no_draw(s.name,
        "observations in cells whose entries and cells have the same count")
    return (m,)
end
# Each entry's cell, in cell order, or `nothing` for observations not in cells.
_flatppl_entry_cells(y) = nothing
_flatppl_entry_cells(y::AbstractVector{<:AbstractVector}) =
    reduce(vcat, (fill(c, length(v)) for (c, v) in enumerate(y)); init = Int[])
# The observed values: the bound data, or the entries of a segment record.
_flatppl_observed_values(text, y) = text
_flatppl_observed_values(text, y::AbstractVector{<:AbstractVector}) = "$text.values"

# A response law's positive argument: a parameter, a number, or a predicted
# value on a scale whose inverse link the writer applies (`_FLATPPL_SCALE_LINKS`).
_flatppl_positive_argument(r, value::Union{Symbol,Real}, what) = value
_flatppl_positive_argument(r, value::ScalePredictorRef, what) =
    haskey(_FLATPPL_SCALE_LINKS, value.link) ? value :
        _no_draw(r.response, "a predicted $what with $(value.link)")
_flatppl_positive_argument(r, value, what) =
    _no_draw(r.response, "a $what given as a `$(typeof(value))`")

# The node holding a response's location. A location that is a definition
# (`pmf = …; y .~ Normal.(pmf, s)`) is that definition: the lowering reads it
# over the rows at the plate (`_ppl_rows`) and states no predictor node, so
# the cut is at the value and its rows are checked where it is drawn.
function _flatppl_location(r::LikelihoodSpec, plan::StructuralPlan)
    value = _identity_location_value(plan, r.predictor)
    return value === nothing ? _location_node(r, plan) : value
end
