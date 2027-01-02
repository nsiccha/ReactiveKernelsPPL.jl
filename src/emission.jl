# Requests for code. The extension that loads with a back end answers them, so
# that no printer is part of this package's image: `ReactiveKernelsPPLJAXExt` with
# `ReactiveKernelsJAX`, `ReactiveKernelsPPLCppExt` with `ReactiveKernelsCpp`,
# `ReactiveKernelsPPLFlatPPLExt` with `ReactiveKernelsFlatPPL`.
const _EMISSION_EXTENSIONS = (jax = :ReactiveKernelsPPLJAXExt, cpp = :ReactiveKernelsPPLCppExt,
    flatppl = :ReactiveKernelsPPLFlatPPLExt)

# The answer of the back end `target` to `request` for a program of this package.
# Without the extension the request stops and names the package to load.
function _emit(target::Symbol, request, program...; options...)
    isnothing(Base.get_extension(@__MODULE__, _EMISSION_EXTENSIONS[target])) &&
        throw(ReactiveKernels.Emission.MissingTargetError(target, nameof(request)))
    ReactiveKernels.Emission.emit(target, request, program...; options...)
end

"""
    jax_source(built, plan; values = (), doc = nothing, float_type = Float64, plate_layout = nothing,
               cells = nothing, structure = false, runtime_checks = :raise, have = ()) -> JAXSource

A Python module for the `build_kernel` output `built`, evaluating the program
with `jax.numpy` over the sampler boundary: the packed unconstrained
parameters, then the prepared data. Its functions:

- `prepare_data(data...)`: the functions' data inputs, computed in host NumPy
  from the data the model is bound with, by the names the model reads them
  (sorted, or by name; a name Python reserves, such as `class`, only by name,
  through `**data`), including the data-only definitions `bind_data`
  evaluates; frozen definitions are inputs too;

- `log_density(unconstrained, data...)`: the `:sampler` value (prior,
  likelihood and log Jacobian), the log density a NumPyro or BlackJAX
  sampler targets as `-log_density` potential;
- `log_prior`, `log_likelihood` and `log_jacobian`: its parts;
- `constrain(unconstrained, data...)`: a `dict` of every declared
  parameter's constrained value (an empty parameter has none), plus each value
  named in `values` (a definition such as `:mu`; a parameter named there is
  returned once). A submodel's values are nested under its name, as native
  `constrain(layout, u)` nests them, and the value of a submodel call `e` whose
  name holds other values is under `return` there: `constrain(u, **p)["e"]["return"]`.

`cells` makes a model's partial centering a runtime argument. It takes the
cells of `adaptive_centering_problem` (`(z = (location = :z_location,
log_scale = :z_log_scale, target = 0.0),)`, without `source`), and every
function then takes `(q, chart, **prepared)`, where `chart` is a dict of one
chart value `c` per cell. The cells' packed coordinates are chart
coordinates `q = c·loc + exp(c·ls)·(m − t·loc)·exp(−t·ls)` of their model
values `m`, with the cell's location `loc`, log-scale `ls` and authored
target `t`. The density adds `Σ (t − c)·ls` over each cell's elements, so
`c = t` gives the module without `cells`. The chart is computed in the
program: the endpoints are evaluated once and shared with the model's own
terms, nested cells read their parents' model values, and one compiled
function serves every chart value. `to_model` returns the packed model
coordinates, `endpoints` each cell's location and log-scale at the model
point, and the constant `CELLS` the cells' names, targets and levels.
Optional Boolean `coupled` sampler metadata is accepted without changing
the emitted module.

`structure = true` adds the model's structure read-out, and leaves the module
otherwise as it is. The constant `STRUCTURE` lists, under `statements`, each
observed statement by its observed name with its family, link and, per role
(`location`, `scale`, `trials`, ...), what feeds it (`parameter`, `data`,
`constant` or `computed`), the parameters it reads, those it is linear in, and
per parameter array the form of each read term; under `values`, each named
value the read-out found linear in some parameter (a linear predictor).
`observation_reads(prepared)` returns the terms' tables, which `prepare_data`
computes from the data: `index` (observation `i` reads element `index[i]`,
1-based in the array's column-major order, with weight `weight[i]`), `shared`
(observation `i` reads every element `j` with weight `rows[i] * columns[j]`: a
scalar parameter, or a sum over an array), `matrix` (weight `matrix[i, j]`) and
`everything` (a dependence the read-out did not follow). A weight that is not
data is `None`, and `STRUCTURE` names the parameters it reads.
Every observed statement is listed, and its roles together read every
parameter its density depends on. A statement of a caller-owned law
(`y .~ LogDensity.(f, x)`, a caller's own distribution type) has the law's
name as its family, no link (`None`) and one role per argument that is a
value of the model, named by its position as written (`argument_2` is `x`
above) or by its keyword. A parameter the density reads through no such role
(the cutpoints of an ordinal family, a zero-inflation probability) is read by
the statement's role `other`, which has no value and is not followed
(`everything` for an array, `shared` without weights for a scalar); a
statement the read-out does not describe (a declaration given an observed
value) has no family (`None`) and that role alone.
`structure_values(u, **prepared)` (with `cells`, `(q, chart, **prepared)`)
returns the role values at a point under `statements`, and the linear named
values under `values`. The read-out follows broadcast arithmetic, gathers by a
data index (one index, or one per axis of a declared matrix, as in `b[g, 2]`),
sums, products with a data matrix and elementwise functions (which keep the
index and drop the weight).

`plate_layout = :groups` lets the Python caller group a plate's prepared
ragged rows by length. In a module with eligible plates, pass
`prepare_plate_layout(prepared, groups=4)` to the density functions in place
of `prepared`.

For independent chains, `plate_layout = :chains` selects sequential plate evaluation
and packed variable-length vector rows at export time. Prepare the data once
and batch gradients over the unconstrained parameter vectors, for example
`jax.vmap(jax.grad(lambda u: log_density(u, **prepared)))`. Row-local
variable-length loops use Equinox for reverse-mode differentiation.

With explicit integer parameters, each function takes their named state
between `unconstrained` and the data: `log_density(u, {"k": 2}, **prepared)`.
Nested parameters use nested dictionaries. Integer arrays retain their
declared shape; these values occupy no continuous coordinates. Differentiate
with respect to `u`, keeping the integer state fixed.

`have` cuts the program, as `cpp_source(built, plan; have)` does. It names
values of the program, such as a parameter, a definition or a submodel's
value by its path (`Symbol("lv.tau")`), that every function takes as given
instead of computing them. They follow `unconstrained` (and the integer state
and `chart`) in the order `have` names them, `log_density(u, k, **prepared)`,
under the Python names `INPUTS` lists (`lv_tau`). Each has the type the
program declares for it, or else the type of its value at the binding.
`prepare_query(built, plan, :sampler; have)` is the same cut natively. `have`
refuses what `cpp_source`'s refuses, each by name: `unconstrained`, a datum
or a value the binding computes from the data, a name the program does not
define and a name given twice. Bind a cut's gradient over a closure,
`bind_gradient(lambda u, **d: log_density(u, k, **d), prepared)`.

By default (`runtime_checks = :raise`), ordinary runtime checks raise.
Use `runtime_checks = :nan` to handle them on the device in `log_density`,
`log_prior`, `log_likelihood` and `log_jacobian`. The first failure in a
call determines its result. An ordinary check gives NaN in this mode.
A numerical failure first (such as an ODE solve exceeding its step
budget) gives `-inf` in either mode, as the native sampler returns `-Inf`.
A failed plate cell or scan step affects only its own chain under
`jax.vmap`. Gradients at failures are unspecified. `prepare_data` and
`constrain` still raise.

With `:nan`, pass the uncompiled function to
`model.explain(model.log_density, u, **prepared)` to raise the first error
at that point or return `None` on success. Device checks require the JAX
fork with `checkify.Error.has_error` and the differentiation fixes described
in `ReactiveKernels.jax_source`. Independent callbacks, including Equinox
checks in Diffrax, are unaffected.

In every other mode a module that looks for a numerical failure needs that
fork too: one with an ODE solve, a covariance factored at the point, or a
distribution argument computed from it, as in `y ~ BetaBinomial(n, a, b)`
with sampled `a` and `b`. With `runtime_checks = :debug_check` no module
needs it, and the checks do not slow down a compiled loop. The cost: a failed
check goes unnoticed. The value of a density function is then what the
arithmetic gives, which can be NaN, infinite or a finite wrong number, so a
sampler may accept a point where the other modes give `-inf` or NaN, or raise.
To look for a failure at a point, run the function through JAX's `checkify`:
`error, value = checkify.checkify(m.log_density)(u, **prepared)`, then
`error.throw()`, which raises the first failed check, a numerical failure too.

Module constants describe the inputs: `DIMENSION` (the length of
`unconstrained`), `PARAMETERS` (each parameter's 0-based `start`/`stop` in
`unconstrained`, its transform and dimensions), `INPUTS` (the parameter names
in order), `DATA` (each `prepare_data` parameter's dtype and rank) and
`UNTRANSLATED` (each data-only definition `prepare_data` takes as an input
instead of computing it, with the reason; `{}` when none).

`float_type = Float32` emits floating-point values in float32
(`ReactiveKernels.jax_source`'s `float_type`), and the module does not turn on
JAX's 64-bit mode. Integer state and index data retain integer dtypes. The
default `Float64` module is its reference.

The module docstring starts with the generated line naming
`ReactiveKernelsPPL.jax_source`, then `Data:` (the names `prepare_data` takes)
and `Model documentation:` (each statement's docstring, by name). `doc` adds
the author's description of the model between the generated line and `Data:`:
a string, or a Julia docstring such as `@doc TOY_MODEL` (its Markdown text). A
docstring written above `const TOY_MODEL = @rkppl …` belongs to the binding,
not to the model value, so the caller passes it.

`plan` is any binding that generates the same program as `built`, as for
[`prepare_query`](@ref); its values only type the inputs. Data arrays keep
Julia's dimension order and integer index data stay 1-based. See
`ReactiveKernels.jax_source` for the translation. Like it, this method reads
the program in Julia's latest world: a function that builds a model and
translates it needs no `Base.invokelatest`.
"""
ReactiveKernels.jax_source(built::NamedTuple, plan::StructuralPlan; options...) =
    _emit(:jax, ReactiveKernels.jax_source, built, plan; options...)::ReactiveKernels.JAXSource

"""
    jax_source(built, plan, observations; by, partitioned = (), global_factors,
               unit_factors, expected_layout, partition_only = false,
               values = (), doc = nothing, float_type = Float64,
               runtime_checks = :raise)

Export one model module and the numeric ownership data for this binding.
`global_factors` and each integer label's selection in `unit_factors` must
select disjoint atomic events of the same density catalogue. The observation
keys and `partitioned` have the meaning they have in [`prepare_partition`](@ref).
An explicitly named unit may own no observations or factors.

By default the module also exports the full model. Set `partition_only = true`
to translate just the requested observations and the prior and log-Jacobian
sites with at least one selected entry. A parameter whose prior is omitted
keeps its packed coordinates and can still be read by any selected event.
Each retained site must translate as a whole. Re-export if the set of
retained sites changes. In this mode a nonempty `values` also requests
`constrain` with all parameters and those values.

`runtime_checks` controls how runtime checks in both the model kernels and
partition label / coordinate lookups are reported:

- `:raise` (the default): failed checks raise through a host callback.
- `:checkify`: failed checks become `jax.experimental.checkify` checks with
  no host callbacks in the compiled program. Wrap compiled calls with
  `checkify.checkify` (inside `jax.vmap` when lanes branch) and check the
  returned error on the host.
- `:debug_check`: checks become `checkify.debug_check` so the module runs on
  released JAX without our fork and compiles away checks unless wrapped in
  `checkify.checkify`.

`:nan` is not supported on partitioned modules and raises an `ArgumentError`.

Write `out.source` as usual. Pass `out.partition_data` alongside the matching
model data. In Python, `q = prepare_partition(prepare_data(**raw), partition_data)`
prepares the two targets `global_log_density(u, **q)` and
`unit_log_density(u, label, **q)`. Both take the full packed point.
To vary selected coordinates, call
`c = prepare_unit_coordinates(q, reference, shared_indices, local_indices_by_label)`.
`unit_log_density_parts(shared_values, local_values, label, **c)` then takes values
in the supplied index order. Indices are zero-based and local rows follow `q["labels"]`.
"""
ReactiveKernels.jax_source(built::NamedTuple, plan::StructuralPlan, observations; options...) =
    _emit(:jax, ReactiveKernels.jax_source, built, plan, observations; options...)::NamedTuple

# A binding is the plan `bind_data` lowers it to (`_bound_plan`), also for the
# partitioned form.
ReactiveKernels.jax_source(built::NamedTuple, m::_PlanSource, args...; kwargs...) =
    ReactiveKernels.jax_source(built, _bound_plan(m), args...; kwargs...)

"""
    jax_source(q; doc = nothing) -> JAXSource

Export a prepared [`indexed_value`](@ref) query. Write the module with
`write("query.py", src)`. For `data = entry_data(q)`, pass
`Dict(k => data[n] for (k, n) in ReactiveKernels.jax_data_inputs(src))`
as the keywords of `p = query.prepare_data(**raw)`.

`query.indexed_value(x, row, **p)` reads one row at a one-based integer
position. Differentiate with respect to the compact vector `x` in the
query's coordinate order. The selected positions and the other coordinates'
base values are data, so another binding of the same program can reuse the
source. A binding needs a common row shape for JAX compilation. Preparation
rejects parameter-dependent runtime checks that the indexed reader would
execute on unrequested rows.
"""
ReactiveKernels.jax_source(q::_IndexedValueQuery; options...) =
    _emit(:jax, ReactiveKernels.jax_source, q; options...)::ReactiveKernels.JAXSource

"""
    jax_source(q; doc = nothing) -> JAXSource

The JAX module of the keyed generated query `q` ([`prepare_generated`](@ref)
with `keyed = true`). `prepare_data(**raw)` prepares the data as for
`jax_source(built, plan)`. `generated(u, given..., **prepared)` returns a
dict of the values `q` returns, nested by submodel as `q`'s named tuple is.
`given` is the keys in [`keyed_sites`](@ref) order, `Int64` scalars or
vectors, then each retaining site's values, row map (0 for a new row),
columns and, for Student-t rows, weights, then the position. The constant
`KEYED_SITES` lists the sites and their kinds in that order. A plate member
site of ragged lengths, such as
`w[i] .~ Normal.(m[i], 1)`, returns its members as the rows of a padded
matrix, with their lengths under `w_lengths`. The draws are ReactiveKernels'
counter-based ones, equal to `q`'s to rounding. The module needs JAX's
64-bit mode, which it turns on.

JAX traces each draw at a static length: a site's length is an input's
length, a literal, or what `prepare_data` computes from the data. A site
whose length the program computes at run time, such as from a parameter,
has no JAX translation, and is refused by name.
"""
ReactiveKernels.jax_source(q::_KeyedDrawQuery; options...) =
    _emit(:jax, ReactiveKernels.jax_source, q; options...)::ReactiveKernels.JAXSource

"""
    cpp_source(built, plan; want = :sampler, name = :kernel, runtime = :portable,
               gradient = (), have = ()) -> String

C++17 source of one entry of the `build_kernel` output `built`, through
`ReactiveKernels.cpp_source`. `plan` is a binding of the same program, as for
[`prepare_query`](@ref); its values only type the inputs, and the data stay
run-time inputs, so one source serves every data set of the program.

`want` selects what the entry computes:

- a preset of [`WORKFLOW_WANTS`](@ref): `:sampler` (the log density a sampler
  targets: prior, likelihood and log Jacobian), `:prior`, `:likelihood`,
  `:log_jacobian`;
- any other value of the program by name: a parameter, or a definition such
  as a trajectory `traj = exp.(eta)`;
- a tuple of those, or a named tuple, whose names then name the fields of the
  output record;
- `:data`, the data entry (below).

The entry takes `unconstrained`, the packed unconstrained parameters in the
order of `coordinate_names(built.layout)`, then the model's data by the names
the model reads them, in sorted order; the declarations
`ReactiveKernels.cpp_header` returns name them. A function the model gets
through `bindings` is no input: its calls translate as a module's function
does. Lengths and extents stay
run-time values: a declared array `b[1:K]` reads `K` from its argument, and the
length of `unconstrained` must be the layout's total for that data, else the
entry returns status 2, the length error, as native evaluation throws.

What binding computes from the data (data-only definitions such as
`lnrm = log(sum(cases) / length(cases))`, presence masks, plate extents and
response ranges) and every data-only array or looped value that
`ReactiveKernels.data_split` prepares from the graph — including likelihood
normalizer sums, Dirichlet prior terms, and basis matrices or index arrays
computed inside submodels and called kernels — are computed once per data set by
the data entry (`want = :data`). Every other entry takes them as constant inputs
after the data, in the split's order. Call `want = :data` once per data set and
pass what it returns to the other entries, which then compute only what reads
the parameters. A model with nothing to prepare has no data entry.

`have` cuts the program: it names values of the program the entry takes as
given instead of computing them, such as a parameter, a definition or a
submodel's value by its path (`have = (:R, Symbol("delays.delay_params"))`).
The entry then computes `want` from them, the data and `unconstrained`, as
`ReactiveKernels.cpp_source(built.spec; have, want)` would, but it still takes
the data by the model's names: the given values follow the data entry's
values, in the order `have` names them, each under the name `have` gives it,
and with the type the program declares for it or else the type of its value at
the binding, an array dense. `unconstrained` stays the first input; a cut that
reads none of its coordinates leaves it unread, and its length is then not
checked.
`have` may not name `unconstrained`, a datum or a value the data entry
computes, and the data entry takes none.

`runtime = :portable` (the default) returns an integer status and writes its
result through caller-owned pointers; `runtime = :exceptions` returns the
value and throws. See `ReactiveKernels.cpp_source` for both C ABIs: one scalar
or vector output takes plain arguments, while several outputs, or a matrix,
use the input and output records `cpp_header` declares.

`gradient = :unconstrained` adds the entry's value-and-gradient function
`name_gradient`, as `ReactiveKernels.cpp_source`'s `gradient` does: it takes
the entry's inputs, writes the value, and writes the derivative of the value
with respect to `unconstrained`, a buffer of its length. Static Enzyme
computes it, so the source then compiles only with the Enzyme plugin. It
needs `runtime = :portable` and one scalar `want`, such as `:sampler`. The
derivative is with respect to the packed parameters only: naming a data input,
or asking a gradient of the data entry, is refused.

`cpp_entry(built, plan; ...)` returns the portable entry with its argument
layout, from which ReactiveKernels writes its R and WebAssembly bindings.

Not translated yet, each refused naming it: integer parameters, a response
with missing entries, and a definition whose
computation in the graph reads a function with no C++ translation.
"""
ReactiveKernels.cpp_source(built::NamedTuple, plan::StructuralPlan; options...) =
    _emit(:cpp, ReactiveKernels.cpp_source, built, plan; options...)::String

"""
    cpp_header(built, plan; kwargs...) -> String

The C declarations of `cpp_source(built, plan; kwargs...)`.
"""
ReactiveKernels.cpp_header(built::NamedTuple, plan::StructuralPlan; kwargs...) =
    ReactiveKernels.cpp_header(ReactiveKernels.cpp_source(built, plan; kwargs...))

"""
    cpp_entry(built, plan; want = :sampler, name = :kernel, gradient = (), have = ()) -> CppEntry

The portable C++ entry `cpp_source(built, plan; want, name, gradient, have)` writes,
translated once and returned as a `ReactiveKernels.CppEntry`: its `source` is
that source, and `cpp_header(entry)`, `cpp_r_bindings`, `cpp_r_registration`
and `cpp_wasm_bindings` write its header and its R and WebAssembly bindings
from the argument layout the translation recorded, as for a kernel's entry.
`want`, `name`, `gradient` and `have` are `cpp_source`'s, with its refusals;
the runtime is the portable one. A cut's entry, `have = (…)`, takes the
model's data names and the given values' own names, so its R and WebAssembly
bindings take them too.

`cpp_r_bindings(built, plan; kwargs...)` and
`cpp_wasm_bindings(built, plan; kwargs...)` bind the one entry these keywords
select. To bind several entries of a program in one file, such as the data
entry and the density, pass their entries together.
"""
ReactiveKernels.cpp_entry(built::NamedTuple, plan::StructuralPlan; options...) =
    _emit(:cpp, ReactiveKernels.cpp_entry, built, plan; options...)::ReactiveKernels.CppEntry

# A binding, or a model with nothing to bind, is the plan `bind_data` lowers it
# to, as for every other entry point that reads a bound plan (`_bound_plan`).
ReactiveKernels.cpp_source(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_source(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_header(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_header(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_entry(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.cpp_entry(built, _bound_plan(m); kwargs...)
ReactiveKernels.cpp_r_bindings(built::NamedTuple, plan::Union{StructuralPlan,_PlanSource}; kwargs...) =
    ReactiveKernels.cpp_r_bindings(ReactiveKernels.cpp_entry(built, plan; kwargs...))
ReactiveKernels.cpp_wasm_bindings(built::NamedTuple, plan::Union{StructuralPlan,_PlanSource}; kwargs...) =
    ReactiveKernels.cpp_wasm_bindings(ReactiveKernels.cpp_entry(built, plan; kwargs...))

# A keyed query is the same cut of its program.
ReactiveKernels.cpp_source(q::_KeyedDrawQuery; name = :generated, runtime = :portable) =
    ReactiveKernels.cpp_source(q.built, q.plan; want = _keyed_wants(q), name, runtime,
        have = _keyed_have(q))
ReactiveKernels.cpp_header(q::_KeyedDrawQuery; kwargs...) =
    ReactiveKernels.cpp_header(ReactiveKernels.cpp_source(q; kwargs...))
ReactiveKernels.cpp_entry(q::_KeyedDrawQuery; name = :generated) =
    ReactiveKernels.cpp_entry(q.built, q.plan; want = _keyed_wants(q), name,
        have = _keyed_have(q))

"""
    ReactiveKernels.flatppl_source(built, plan; want = :sampler, name = :model)

A core FlatPPL program for the entry `want` of a bound `plan`, as
[`cpp_source`](@ref ReactiveKernels.cpp_source) cuts it: the sampler's log
density over `unconstrained` by default, or another entry (`:prior`,
`:likelihood`, `:log_jacobian`, a named value) over the same point.
`built` is the [`build_kernel`](@ref) output for `plan`.

ReactiveKernels translates the entry's graph, with its transforms and
Jacobians in RKPPL's own coordinates. The program is two files. The model binds
what [`entry_data`](@ref) returns as the record `bound`, loaded from
`data.json`. The main program loads the model and declares one free point,
`point.unconstrained`, of the sampler's [`coordinate_names`](@ref) length. Its
`outputs` is the entry's value at `point`.

Returns `(; code, main, data, meta)`:

- `code`: the text of `model.flatppl`. Its array sizes are declared inputs
  (`n_d1_x = external(integers)`), because FlatPPL needs them when it compiles,
  before it reads data. Data of another size with the same structure give the
  same text.
- `main`: the text of `main.flatppl`, which loads the model with this data set's
  sizes (`load_module("model.flatppl", n_d1_x = 3)`).
- `data`: the `data.json` record, one field per entry input except the scalar
  integers; a record is a field with one entry per part. Field names are
  sanitized; `meta.inputs` maps each field to the entry input it holds. A scalar
  integer that is not observed, such as a number of groups, is a size as above.
- `meta`: `format = "RKPPL-FlatPPL-2"`, the RKPPL version, `want`, the
  `coordinates` map from each FlatPPL coordinate (`"unconstrained[j]"`) to
  RKPPL's coordinate name, `inputs`, `observations` (the fields holding
  observed values) and `correlation_factors` (none: transforms are
  RKPPL's arithmetic).

Inputs include `Float64` or `Int` scalars, nonempty vectors or matrices of
them, and nonempty vectors of `Float64` or `Int` vectors (bound as
`ReactiveKernels.flatppl_segments`). A group of counts may be empty. An
empty group of indices is refused. A definition computed from data alone may
also be a named tuple, an immutable struct, or a tuple or vector of structs: the
program holds its value as a record of such parts, with `v1`, `v2`, ... for the
entries of a tuple or vector, and does not repeat the call that makes it. A
scalar integer in a record is a size. A type of another package
can give the value that stands for it with a method of
`ReactiveKernelsFlatPPL.translate_input`. A
part without such a form, such as a string, is refused only if the program reads
it. Anything else, and any operation the translation does not support, is
refused with the construct it names. `name` and its underscore prefix are
reserved in the model. A model with an `LKJCholesky` factor states the factor
entry by entry, so its text belongs to the factor's dimension.

FlatPPL has no exceptions. A check on bound data, such as a shape that must be
positive, is settled while translating and leaves no text, so the program
belongs to the values in `data` and does not check others: write it again for
other data. A distribution parameter computed from the point is checked in the
program, which gives NaN where Julia rejects the point.
"""
ReactiveKernels.flatppl_source(built::NamedTuple, plan::StructuralPlan; options...) =
    _emit(:flatppl, ReactiveKernels.flatppl_source, built, plan; options...)
ReactiveKernels.flatppl_source(built::NamedTuple, m::_PlanSource; kwargs...) =
    ReactiveKernels.flatppl_source(built, _bound_plan(m); kwargs...)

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
(another law, a link, per-index data in a plate, an argument that does not
translate), and an observation under a caller's law, is its own term: the
density the lowering states for it, weighting a point mass at zero that the
likelihood observes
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
value, stated as one set per element. An empty group can also change the text
when a response becomes a density term instead of a draw. A site used as a distribution
parameter that must not be negative needs a prior whose support is nonnegative.

Returns `(; code, main, data, meta)` like `ReactiveKernels.flatppl_source`, with
`meta.program = "generative"`,
`meta.sites` (each point field holding a site's value, and its RKPPL site),
`meta.packed` (each point field holding a packed block instead, with its
`site` and its sampler `coordinates`, as [`coordinate_names`](@ref) names
them) and `meta.point` (each field's FlatPPL domain). A site with no FlatPPL form yet is refused with its reason.
"""
flatppl_model(built::NamedTuple, plan::StructuralPlan; options...) =
    _emit(:flatppl, flatppl_model, built, plan; options...)
flatppl_model(built::NamedTuple, m::_PlanSource; kwargs...) =
    flatppl_model(built, _bound_plan(m); kwargs...)

"""
    write_flatppl(built, plan, destination; program = :density, want = :sampler,
        name = :model, cli = nothing)

Write a FlatPPL program of `plan` as a bundle in the new directory
`destination`: the density program
`ReactiveKernels.flatppl_source(built, plan; want, name)`, or with
`program = :generative` the generative one [`flatppl_model`](@ref)`(built,
plan; name)`. The bundle holds

- `model.flatppl`, the model. It declares its array sizes as inputs. See
  [`flatppl_model`](@ref) for cases where the text depends on the data shape.
- `main.flatppl`, the program to load: the model with this data set's sizes,
  its point and its log density.
- `data.json`, `map.json` (the `meta` record) and `SHA256SUMS` over the four
  other files.

With `cli`, the path of the FlatPPL command line compiler, the program must
pass `cli infer` before the directory appears. Returns the directory's
absolute path. Requires the packages JSON and ReactiveKernelsFlatPPL to be loaded.
"""
function write_flatppl end
