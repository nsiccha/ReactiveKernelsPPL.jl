# Whether a prepared program can throw a `ReactiveKernels.NumericalFailure`.
#
# A `SamplerQuery` answers `-Inf` (gradient `NaN`) where its program throws a
# `NumericalFailure`, and to catch one Julia enters an exception handler on
# every call: 2-8 ns on small models, as much as some whole densities.
# Julia's own exception inference cannot rule the failure out, since it answers
# `Any` for every prepared density and gradient. So `prepare_sampler` decides
# from what the prepared program can call, and a query whose program cannot
# fail enters no handler (`_InfallibleSampler`).
#
# Only code that can see `ReactiveKernels` can construct a `NumericalFailure`.
# Within ReactiveKernels, ReactiveKernelsPPL and ReactiveKernelsDistributionKernels,
# three kinds of code throw one: the ODE solves (`ODESolveFailure`, from RK's ODE
# extensions, reached through the entries in `_ODE_FUNCTIONS`), the trial check
# of a distribution argument computed from the trial point
# (`DistributionParameterFailure`, in `_TRIAL_CHECK_FUNCTIONS`; the lowering
# calls it, `trial_parameters.jl`), and this package's multivariate laws, whose
# covariance or Cholesky factor may not factor at a point
# (`FactorizationFailure`, `mv_slices.jl` and the keyed rows of
# `keyed_generation.jl`), reached through the functions
# `_fallible_entries` reads from this package's code;
# `test_sampler_direct_calls` pins that. Any other package that depends on RK,
# such as the caller's model module (a helper function, a caller-owned law
# `LogDensity.(f, …)`), may throw one. A package that does not depend on RK,
# Base included, could only pass one on from a function value the program hands
# it, and every such value is part of what is checked here. (A method added to
# a package's function for a package's types, type piracy, is outside this
# argument.)
#
# So a program cannot fail numerically when every module, function and type it
# references or holds belongs to one of `_numerical_failure_free_roots()`, no
# function is an ODE entry, a trial check or one of `_fallible_entries()`, and
# no type is a `NumericalFailure`. The check walks what runs: a prepared kernel's
# compiled body (the `RuntimeGeneratedFunction`'s expression, whose bare names
# and `A.b` paths it resolves in the function's module), its operation table
# and its bound constants, into embedded kernels, closures' captured values and
# the fields of every other value, and the methods of what the build defined
# for the model (`_generated_scope`). Anything it does not recognize keeps the
# handler.

# Root modules whose code throws no `NumericalFailure` of its own: Base and
# Core, the standard libraries and packages these three packages use, none of
# which depends on ReactiveKernels, and the three packages themselves and their
# loaded extensions (the ODE entries and extensions and the trial check aside). An extension is its
# own root module; Julia names it `uuid5(package uuid, extension name)`.
function _numerical_failure_free_roots()
    roots = Base.IdSet{Module}()
    for m in (Core, Base, ReactiveKernels, @__MODULE__,
              parentmodule(DistributionKernelSources),
              ReactiveKernels.LinearAlgebra, ReactiveKernels.Random,
              ReactiveKernels.LogExpFunctions, ReactiveKernels.RuntimeGeneratedFunctions,
              ReactiveKernels.OutputSignatures, ReactiveKernels.Random123,
              ReactiveKernels.DifferentiationInterface, ReactiveKernels.EnzymeCore,
              ReactiveKernels.DiffRules, ReactiveKernels.SLEEFPirates,
              parentmodule(ReactiveKernels.inverse), SpecialFunctions, DataAPI,
              MutatingFunctions, parentmodule(mean), parentmodule(sparsevec))
        push!(roots, Base.moduleroot(m))
    end
    isdefined(LogExpFunctions, :IrrationalConstants) &&
        push!(roots, Base.moduleroot(LogExpFunctions.IrrationalConstants))
    for m in _loaded_extensions((ReactiveKernels, @__MODULE__,
                                 parentmodule(DistributionKernelSources)))
        nameof(m) in _ODE_EXTENSIONS || push!(roots, m)
    end
    return roots
end

# The loaded extensions of `packages`, in load order.
function _loaded_extensions(packages)
    uuids = map(p -> Base.PkgId(p).uuid, packages)
    return filter(Base.loaded_modules_array()) do m
        uuid = Base.PkgId(m).uuid
        uuid !== nothing && any(p -> Base.uuid5(p, String(nameof(m))) == uuid, uuids)
    end
end
# ReactiveKernels' ODE entries and the adapter behind them (`native_ode.jl`):
# their methods, in RK's ODE extensions, throw `ODESolveFailure`.
const _ODE_FUNCTIONS = (ReactiveKernels.rk_ode_bdf_tol, ReactiveKernels.rk_ode_rk45_tol,
    ReactiveKernels._native_ode_tol, ReactiveKernels._native_ode_steps_to_outputs,
    ReactiveKernels._native_ode_controller)
const _ODE_NAMES = map(nameof, _ODE_FUNCTIONS)
const _ODE_TYPES = map(typeof, _ODE_FUNCTIONS)
# The extensions that define their methods.
const _ODE_EXTENSIONS = (:ReactiveKernelsSciMLODEExt, :ReactiveKernelsBDFExt,
                         :ReactiveKernelsLowOrderRKExt)
# The trial check of ReactiveKernelsDistributionKernels: it throws
# `DistributionParameterFailure` where an argument computed from the trial
# point is NaN, negative infinity or a forbidden zero.
const _TRIAL_CHECK_FUNCTIONS = (DistributionKernelSources._checked_trial_distribution_parameter,)
# Every function of the three packages, outside this package's own code, that
# throws a `NumericalFailure`.
const _FAILING_FUNCTIONS = (_ODE_FUNCTIONS..., _TRIAL_CHECK_FUNCTIONS...)
const _FAILING_NAMES = map(nameof, _FAILING_FUNCTIONS)
const _FAILING_TYPES = map(typeof, _FAILING_FUNCTIONS)

# The functions of this package and its loaded extensions whose methods may
# throw a `NumericalFailure`, read from their lowered code: those whose code
# builds one (the multivariate laws' factorization checks, `mv_slices.jl`) or
# names an ODE entry or a trial check, and, to a fixed point, those whose code
# names one of them (`_ppl_mvnormal_logdensity` calls `_covariance_cholesky`). Code that only
# catches a failure (`err isa NumericalFailure`) builds none. The check treats
# them as it treats the ODE entries, wherever a program names or holds one, so
# a program that factors no covariance keeps no handler. A function counts as a
# whole: one fallible method keeps the handler for every call of it. A closure
# counts by its own type.
struct _FallibleEntries
    types::Base.IdSet{Any}
    names::Set{Symbol}
end

# Read once per set of loaded extensions; this package's code does not change.
const _WORLD_ANSWERS_LOCK = ReentrantLock()
const _FALLIBLE_ENTRIES = Ref{Any}(nothing)

function _fallible_entries()
    # A closure of setup code belongs to `Setup` (`setup_code.jl`).
    modules = (@__MODULE__, Setup, _loaded_extensions((@__MODULE__,))...)
    lock(_WORLD_ANSWERS_LOCK) do
        cached = _FALLIBLE_ENTRIES[]
        cached !== nothing && first(cached) == modules && return last(cached)
        entries = _read_fallible_entries(modules)
        _FALLIBLE_ENTRIES[] = (modules, entries)
        entries
    end
end

function _read_fallible_entries(modules)
    owned = Base.IdSet{Module}(modules)
    world = Base.get_world_counter()
    # Every callable type the modules define: a named function's or a closure's.
    callables, seen = Any[], Base.IdSet{Any}()
    for m in modules, name in names(m; all = true)
        isdefined(m, name) && isconst(m, name) || continue
        T = _callable_type(getglobal(m, name))
        (T === nothing || !(T.name.module in owned) || T in seen) && continue
        push!(seen, T)
        push!(callables, T)
    end
    read = map(T -> _callable_code(T, world), callables)
    fallible = Base.IdSet{Any}()
    for (T, (_, called)) in zip(callables, read)
        any(_builds_failure, called) && push!(fallible, T)
    end
    grown = true
    while grown
        grown = false
        for (T, (named, _)) in zip(callables, read)
            T in fallible && continue
            any(v -> any(f -> v === f, _FAILING_FUNCTIONS) ||
                     (C = _callable_type(v); C !== nothing && C in fallible), named) || continue
            push!(fallible, T)
            grown = true
        end
    end
    # The names of the named functions among them (a closure's is `#…`).
    named = Set{Symbol}(n for n in (nameof(T.instance) for T in fallible
                                    if isdefined(T, :instance)) if !startswith(String(n), '#'))
    return _FallibleEntries(fallible, named)
end

_callable_type(@nospecialize(x)) = x isa Function ? typeof(x) :
    x isa DataType && x <: Function && !isabstracttype(x) ? x : nothing

_builds_failure(@nospecialize(v)) =
    v isa DataType && !isabstracttype(v) && v <: ReactiveKernels.NumericalFailure

# What the methods of callable type `T` name (their globals, `M.x` for a module
# `M`, and literal values) and what they call.
function _callable_code(@nospecialize(T), world)
    named, called = Any[], Any[]
    matches = Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, world)
    matches isa Vector || return named, called
    for match in matches
        m = match.method
        isdefined(m, :source) && m.source !== nothing && !Base.hasgenerator(m) || continue
        code = Base.uncompressed_ast(m).code
        # The global each statement names, if any: `M.x` is a statement of its
        # own in lowered code, and a call refers to its callee by position.
        values = Vector{Any}(nothing, length(code))
        for (i, stmt) in enumerate(code)
            values[i] = _named_value(stmt, values)
            _collect_named!(named, called, stmt, values)
        end
    end
    return named, called
end

# `Some(value)` of the global `x` names, or `nothing`.
function _named_value(@nospecialize(x), values)
    if x isa GlobalRef
        return isdefined(x.mod, x.name) && isconst(x.mod, x.name) ?
            Some{Any}(getglobal(x.mod, x.name)) : nothing
    elseif x isa Core.SSAValue
        return values[x.id]
    elseif x isa Expr && x.head === :call && length(x.args) == 3 &&
           x.args[3] isa QuoteNode && x.args[3].value isa Symbol
        f = _named_value(x.args[1], values)
        (f === nothing || something(f) !== Base.getproperty) && return nothing
        m = _named_value(x.args[2], values)
        (m === nothing || !(something(m) isa Module)) && return nothing
        m, name = something(m), x.args[3].value
        return isdefined(m, name) && isconst(m, name) ? Some{Any}(getglobal(m, name)) : nothing
    end
    return nothing
end

function _collect_named!(named, called, @nospecialize(x), values)
    v = _named_value(x, values)
    v === nothing || push!(named, something(v))
    if x isa Expr
        if x.head === :call && !isempty(x.args)
            callee = _named_value(x.args[1], values)
            callee === nothing || push!(called, something(callee))
        end
        for a in x.args
            _collect_named!(named, called, a, values)
        end
    elseif x isa Function || x isa Type
        push!(named, x)
    end
    return named
end

# The check only spares a handler: if reading a program fails, the query keeps
# it, as before the check existed, and the failure is reported once. An
# interrupt is the caller's, not a failure to read.
"""
    _numerical_failure_possible(kernels...) -> Bool

Whether calling any of the prepared `kernels` (or differentiating it) may
throw a `ReactiveKernels.NumericalFailure`: `false` only when the check above
finds nothing that could. `_numerical_failure_witness` names the first thing
it found.
"""
function _numerical_failure_possible(@nospecialize(kernels...))
    witness = try
        _numerical_failure_witness(kernels...)
    catch err
        err isa InterruptException && rethrow()
        @warn "ReactiveKernelsPPL could not read a prepared program to rule out a \
               `ReactiveKernels.NumericalFailure`; its query keeps the exception handler" exception = (err, catch_backtrace()) maxlog = 1
        return true
    end
    return witness !== nothing
end

# Inspect bindings in the same world as the method table and the scan's
# cache keys. A caller can install a helper or add a method during a scan's
# lifetime (see test_sampler_numerical_failure.jl).
_numerical_failure_witness(@nospecialize(kernels...)) =
    Base.invokelatest(_latest_failure_witness, kernels...)

# A program's values have types as large as the program, so the scan
# specializes on none of them: it reads fields through builtins
# (`_failure_free_fields`) and takes every value, kernels included, as
# `@nospecialize`. Otherwise it compiles a method instance for nearly every
# value it reads, which took minutes for a large program (todo `0yrjjhn`).
function _latest_failure_witness(@nospecialize(kernels...))
    scan = _FailureScan(_current_failure_free_roots(), _fallible_entries())
    _failure_free_fields(scan, kernels) && return nothing
    return something(scan.witness[])
end

struct _FailureScan
    roots::Base.IdSet{Module}
    seen::Base.IdSet{Any}
    witness::Base.RefValue{Any}
    fallible::_FallibleEntries
    # A mutable value can change in the same world. A recursive read depends
    # on an unfinished answer. Neither answer can be kept.
    volatile::Base.RefValue{Bool}
    active::Base.IdSet{Any}
end
_FailureScan(roots, fallible::_FallibleEntries = _fallible_entries(),
             active::Base.IdSet{Any} = Base.IdSet{Any}()) =
    _FailureScan(roots, Base.IdSet{Any}(), Ref{Any}(nothing), fallible, Ref(false), active)

# What the check reads changes only with the world: the modules loaded, the
# methods defined, the constant bindings (an RGF's expression never changes) —
# except the contents of a mutable value, such as a constant `Vector{Any}` of
# functions. So the roots and reusable type answers are computed once per
# world. A world that moves without changing any of these (a method defined
# elsewhere) only reads them again.
const _ROOTS_BY_WORLD = Ref{Union{Nothing,Tuple{UInt,Base.IdSet{Module}}}}(nothing)

function _current_failure_free_roots()
    world = Base.get_world_counter()
    lock(_WORLD_ANSWERS_LOCK) do
        cached = _ROOTS_BY_WORLD[]
        cached !== nothing && first(cached) == world && return last(cached)
        roots = _numerical_failure_free_roots()
        _ROOTS_BY_WORLD[] = (world, roots)
        roots
    end
end

# Every preparation of a shared build checks the same types of constants,
# operations and buffers. A type's answer includes the compiled bodies and
# generated methods it reaches, but never replaces the check of a value's fields.
# The witness is `nothing`, or `Some` of what keeps the handler.
const _TYPE_ANSWERS = IdDict{Any,Tuple{UInt,Base.IdSet{Module},_FallibleEntries,Any}}()

function _cached_type_answer(scan::_FailureScan, @nospecialize(T::DataType), generated)
    world = Base.get_world_counter()
    cached = lock(() -> get(_TYPE_ANSWERS, T, nothing), _WORLD_ANSWERS_LOCK)
    witness = if cached !== nothing && cached[1] == world &&
                 cached[2] === scan.roots && cached[3] === scan.fallible
        cached[4]
    else
        # A generated method can refer back to a type being checked. Finish
        # that check in the outer scan, without caching a partial proof here.
        if T in scan.active
            scan.volatile[] = true
            return true
        end
        own = _FailureScan(scan.roots, scan.fallible, scan.active)
        push!(scan.active, T)
        found = try
            _read_type(own, T, generated) ? nothing :
                own.witness[] === nothing ? Some{Any}(T) : own.witness[]
        finally
            delete!(scan.active, T)
        end
        if own.volatile[]
            scan.volatile[] = true
        else
            lock(_WORLD_ANSWERS_LOCK) do
                length(_TYPE_ANSWERS) >= _STRUCTURAL_CACHE_LIMIT && empty!(_TYPE_ANSWERS)
                _TYPE_ANSWERS[T] = (world, scan.roots, scan.fallible, found)
            end
        end
        found
    end
    witness === nothing && return true
    return _rejects(scan, something(witness))
end

# Record what keeps the handler: the first module, type or function found.
_rejects(scan::_FailureScan, @nospecialize(x)) =
    (scan.witness[] === nothing && (scan.witness[] = Some{Any}(x)); false)

_failure_free_module(scan::_FailureScan, m::Module) = Base.moduleroot(m) in scan.roots

function _failure_free_type(scan::_FailureScan, @nospecialize(T))
    T === Union{} && return true
    T isa TypeVar && return _failure_free_type(scan, T.lb) && _failure_free_type(scan, T.ub)
    T isa UnionAll && return _failure_free_type(scan, T.var) && _failure_free_type(scan, T.body)
    T isa Union && return _failure_free_type(scan, T.a) && _failure_free_type(scan, T.b)
    T isa DataType || return _rejects(scan, T)
    _failure_free_module(scan, T.name.module) || return _rejects(scan, T)
    # A failure type, an ODE entry, a trial check or a fallible function of this
    # package, also where it travels as a type (a singleton in a tuple).
    (T <: ReactiveKernels.NumericalFailure || any(F -> T === F, _FAILING_TYPES) ||
     T in scan.fallible.types) && return _rejects(scan, T)
    generated = _generated_scope(T.name.module)
    !generated && isempty(T.parameters) && return true
    return _cached_type_answer(scan, T, generated)
end

function _read_type(scan::_FailureScan, @nospecialize(T::DataType), generated)
    generated && !_read_methods(scan, T) && return false
    T <: _CompiledBody && return _read_compiled_body(scan, T)
    return all(p -> _failure_free_parameter(scan, p), T.parameters)
end

# A type parameter: a type, or a value a type can carry (symbols, numbers,
# tuples of them, a function's singleton instance).
_failure_free_parameter(scan::_FailureScan, @nospecialize(p)) =
    p isa Type || p isa TypeVar ? _failure_free_type(scan, p) : _failure_free(scan, p)

const _CompiledBody = ReactiveKernels.RuntimeGeneratedFunctions.RuntimeGeneratedFunction

# A compiled body's type names its expression (by `id`, in the cache of the
# cache tag's module) and the module its names resolve in (the context tag's,
# whose `generated_callfunc` method splices the expression in). The two tags
# mark modules and run nothing; the expression is what runs. RK compiles a body
# in its own module, except while a package image that prepares models
# precompiles: then the image's package holds the body, with every global
# qualified (RK's `_compile`). Such a body keeps the handler only if its
# expression calls something of the caller's. Read from the type, so a body
# counts wherever its type travels.
function _read_compiled_body(scan::_FailureScan, T::DataType)
    argnames, cache_tag, context_tag, id, B = T.parameters
    _failure_free_parameter(scan, argnames) && _failure_free_parameter(scan, id) &&
        _failure_free_parameter(scan, B) || return false
    cache_tag isa DataType && context_tag isa DataType && argnames isa Tuple ||
        return _rejects(scan, T)
    body = ReactiveKernels.RuntimeGeneratedFunctions._lookup_body(cache_tag, id)
    body === nothing && return _rejects(scan, T)
    return _failure_free_body(scan, parentmodule(context_tag),
        Expr(:->, Expr(:tuple, argnames...), body))
end

# Values whose own type says everything about them.
_failure_free(scan::_FailureScan, ::Union{Nothing,Missing,Char,String,LineNumberNode}) = true
_failure_free(scan::_FailureScan, @nospecialize(x::Number)) =
    isbits(x) ? _failure_free_type(scan, typeof(x)) : _rejects(scan, x)
_failure_free(scan::_FailureScan, x::Symbol) = !_fallible_name(scan, x) || _rejects(scan, x)
_fallible_name(scan::_FailureScan, x::Symbol) = x in _FAILING_NAMES || x in scan.fallible.names
_failure_free(scan::_FailureScan, x::Module) = _failure_free_module(scan, x) || _rejects(scan, x)
_failure_free(scan::_FailureScan, x::Type) = _failure_free_type(scan, x)
_failure_free(scan::_FailureScan, x::TypeVar) = _failure_free_type(scan, x)
_failure_free(scan::_FailureScan, x::QuoteNode) = _failure_free(scan, x.value)
_failure_free(scan::_FailureScan, x::Expr) = all(a -> _failure_free(scan, a), x.args)

# A global the compiled body reads, in any module: what runs is the function or
# other value bound there, checked as such. RKPPL resolves names the model
# writes in the model's module (`Main.:(:)` for `2:H`), where they are often
# bindings of Base's functions. A binding that can change, or is not defined
# yet, may later hold anything.
function _failure_free(scan::_FailureScan, x::GlobalRef)
    !_fallible_name(scan, x.name) && isdefined(x.mod, x.name) && isconst(x.mod, x.name) ||
        return _rejects(scan, x)
    return _failure_free(scan, getglobal(x.mod, x.name))
end

# A prepared kernel runs its compiled body over its constants and operation
# table (and a non-allocating one over its buffers); its plan and lowering are
# provenance.
_failure_free(scan::_FailureScan, @nospecialize(k::ReactiveKernels.PreparedKernel)) =
    _failure_free_value(scan, k, (k.f, k.constants, k.callables))
_failure_free(scan::_FailureScan, @nospecialize(k::ReactiveKernels.NonAllocatingKernel)) =
    _failure_free_value(scan, k, (k.f, k.constants, k.callables, k.caches, k.cache_apply))

# A compiled body keeps its expression in RuntimeGeneratedFunctions' cache, not
# in a field: its type check reads it (`_read_compiled_body`).
_failure_free(scan::_FailureScan, @nospecialize(f::_CompiledBody)) =
    _failure_free_type(scan, typeof(f))

function _failure_free_body(scan::_FailureScan, context::Module, @nospecialize(x))
    x isa Symbol && return _failure_free(scan, x) &&
        (!isdefined(context, x) || _failure_free(scan, GlobalRef(context, x)))
    x isa Expr || return _failure_free(scan, x)
    # `A.b` with `A` a module reads a global of `A`.
    if x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode &&
       x.args[2].value isa Symbol
        m = _body_module(context, x.args[1])
        m === nothing || return _failure_free(scan, GlobalRef(m, x.args[2].value))
    end
    return all(a -> _failure_free_body(scan, context, a), x.args)
end

# The build evaluates a model's own code (its recipe closures and generator
# folds) in `PPLGeneratedModels`, not in the package: a function or closure
# defined there can call whatever the model names, so the code of its methods
# is read as well. The build defines only such callables there.
_generated_scope(m::Module) =
    m === PPLGeneratedModels || (p = parentmodule(m); p !== m && _generated_scope(p))

function _read_methods(scan::_FailureScan, @nospecialize(T::DataType))
    matches = Base._methods_by_ftype(Tuple{T,Vararg{Any}}, -1, Base.get_world_counter())
    matches isa Vector || return _rejects(scan, T)
    return all(match -> _failure_free_method(scan, match.method), matches)
end

function _failure_free_method(scan::_FailureScan, m::Method)
    m in scan.seen && return true
    push!(scan.seen, m)
    # Code a generator writes per call, or that has no source, is not read.
    Base.hasgenerator(m) && return _rejects(scan, m)
    isdefined(m, :source) && m.source !== nothing || return _rejects(scan, m)
    return all(s -> _failure_free_body(scan, m.module, s), Base.uncompressed_ast(m).code)
end

# The module a body expression names, if it names one through constant bindings.
function _body_module(context::Module, @nospecialize(x))
    x isa Module && return x
    ref = x isa Symbol ? GlobalRef(context, x) : x isa GlobalRef ? x :
        x isa Expr && x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode &&
        x.args[2].value isa Symbol ?
            (m = _body_module(context, x.args[1]); m === nothing ? nothing : GlobalRef(m, x.args[2].value)) :
        nothing
    ref === nothing && return nothing
    isdefined(ref.mod, ref.name) && isconst(ref.mod, ref.name) || return nothing
    value = getglobal(ref.mod, ref.name)
    return value isa Module ? value : nothing
end

_failure_free(scan::_FailureScan, @nospecialize(x)) = _failure_free_value(scan, x, x)

# `parts`: `x` itself (every field), or a tuple of the fields that run.
function _failure_free_value(scan::_FailureScan, @nospecialize(x), @nospecialize(parts))
    _failure_free_type(scan, typeof(x)) || return false
    isbits(x) && !_reaches_body(typeof(x)) && return true
    ismutable(x) && (scan.volatile[] = true)
    x in scan.seen && return true
    push!(scan.seen, x)
    _stores_elements(x) && return _failure_free_elements(scan, x)
    return _failure_free_fields(scan, parts)
end

# Every defined field of `x`, through builtins: `all` over a tuple specializes
# on the tuple's type.
function _failure_free_fields(scan::_FailureScan, @nospecialize(x))
    for i in 1:nfields(x)
        isdefined(x, i) && !_failure_free(scan, getfield(x, i)) && return false
    end
    return true
end

# A bits value's type says everything about it, except a compiled body it
# holds: a `RuntimeGeneratedFunction` is bits, and its type carries only the
# body's id.
_reaches_body(@nospecialize(T)) =
    T <: _CompiledBody ||
    T isa DataType && !isprimitivetype(T) && any(_reaches_body, fieldtypes(T))

# An array's (or memory's) elements are not fields.
@static if isdefined(Core, :GenericMemory)
    _stores_elements(@nospecialize(x)) = x isa Union{Array,Core.GenericMemory}
    _element_store(@nospecialize(T)) = T <: Union{Array,Core.GenericMemory}
else
    _stores_elements(@nospecialize(x)) = x isa Array
    _element_store(@nospecialize(T)) = T <: Array
end
# Elements whose type says everything about them, so that none is read: bits
# values that hold no compiled body, and arrays of such elements, such as a
# non-allocating kernel's per-cell buffers (one `Vector{Float64}` per cell). A
# concrete element type is every element's own type, which the array's type
# check has already read. Reading 2048 such cells one by one made the check of
# a non-allocating program about 3 ms dearer than that of its ordinary program,
# which holds none.
_plain_elements(@nospecialize(T)) =
    isbitstype(T) ? !_reaches_body(T) :
    isconcretetype(T) && _element_store(T) && _plain_elements(eltype(T))
_failure_free_elements(scan::_FailureScan, @nospecialize(x)) =
    _plain_elements(eltype(x)) ||
    all(i -> !isassigned(x, i) || _failure_free(scan, x[i]), eachindex(x))
