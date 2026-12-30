# Three files read a model, bind it to data and write its program:
# `contract.jl`, `generator.jl` and `surface.jl`. Nearly all of that code runs
# once per model, and optimizing it takes longer than it saves. Julia chooses
# the optimization level by the module a method is defined in, so
# `include(_setup_code, file)` defines the methods of such a file in the
# submodule `Setup`, which Julia compiles without optimization. Functions,
# names, constants, types and docstrings stay in this module, and so does
# everything in the other files.
#
# A loop over numbers would run there tens of times slower, without an error.
# `@optimized` before a method of these three files keeps it in this module, and
# so do `@inline` and `@traceable`. What a finished program calls has one of
# them, and so has a loop over all of the data's entries. `test_setup_code.jl`
# follows the calls of finished programs and queries and names the methods it
# finds without a mark (`test/setup_code_calls.jl` says which calls it follows).
#
# Two functions without a mark also run after the model is built: a bound that
# reads other values and a data definition over a query's runtime input are
# evaluated from their expressions (`_value_symbols`, `_eval_value_expr`).
module Setup
Base.Experimental.@compiler_options optimize=0
end

"""
    @optimized definition

Compile this method at Julia's usual optimization level, although its file
holds setup code (`src/setup_code.jl`). For the methods that finished programs
call.
"""
macro optimized(definition)
    return esc(definition)
end

# Macros that leave the definition after them a setup method. `@kernel function`,
# say, defines a kernel instead, and a finished program calls what is marked
# `@optimized`, `@inline` or `@traceable`.
const _METHOD_MACROS = Set(Symbol.(("@noinline", "@propagate_inbounds",
    "@constprop", "@assume_effects", "@nospecializeinfer", "@generated")))
_macro_name(@nospecialize(x)) = x isa Expr && x.head === :. ? _macro_name(x.args[end]) :
    x isa QuoteNode ? x.value : x isa GlobalRef ? x.name : x

# What the method definition `ex` adds a method to: a name, `M.name` or `q::Q`.
# `nothing` for any other statement.
function _defined_callee(@nospecialize(ex))
    ex isa Expr || return nothing
    ex.head === :macrocall && return _macro_name(ex.args[1]) in _METHOD_MACROS ?
        _defined_callee(ex.args[end]) : nothing
    ex.head in (:function, :(=)) && length(ex.args) == 2 || return nothing
    sig = ex.args[1]
    while sig isa Expr && sig.head in (:where, :(::))
        sig = sig.args[1]
    end
    return sig isa Expr && sig.head === :call ? sig.args[1] : nothing
end

# `include` runs in the world before its file: asked with `invokelatest`.
_names_type(name) = isdefined(@__MODULE__, name) && getglobal(@__MODULE__, name) isa Type

# Each statement of a setup file, as `include` evaluates it.
function _setup_code(@nospecialize(ex))
    documented = ex isa Expr && ex.head === :macrocall && length(ex.args) == 4 &&
        _macro_name(ex.args[1]) === Symbol("@doc")
    definition = documented ? ex.args[4] : ex
    callee = _defined_callee(definition)
    callee === nothing && return ex
    statements = Any[]
    # The function belongs to this module. A type is there already.
    callee isa Symbol && !Base.invokelatest(_names_type, callee) &&
        push!(statements, Expr(:function, callee))
    # A docstring documents this function first, and the method takes it over.
    documented && push!(statements,
        Expr(:macrocall, ex.args[1:3]..., Expr(:function, :_setup_docstring)))
    push!(statements, Expr(:call, _define_setup, QuoteNode(definition)))
    return Expr(:toplevel, statements...)
end

function _take_setup_docstring!()
    binding = Base.Docs.Binding(@__MODULE__, :_setup_docstring)
    found = pop!(Base.Docs.meta(@__MODULE__), binding, nothing)
    return found === nothing ? nothing : only(values(found.docs))
end

function _define_setup(definition::Expr)
    # Macros expand here, so what they record or ask of their module (the source
    # `@traceable` keeps for the exports, `@__MODULE__`) does not change.
    expanded = macroexpand(@__MODULE__, definition)
    _import_setup!(_names!(Set{Symbol}(), expanded))
    doc = _take_setup_docstring!()
    doc === nothing && return (Core.eval(Setup, expanded); nothing)
    # The macro below records its own place; the docstring is from the file's.
    origin = (; (key => doc.data[key] for key in (:module, :path, :linenumber))...)
    Core.eval(Setup, :(Core.@doc $doc $expanded))
    _move_setup_docs!(origin)
    return nothing
end

# A docstring goes to the table of the module that evaluates it, `Setup`. The
# site's API pages and `Docs.meta` read this module's.
function _move_setup_docs!(origin::NamedTuple)
    documented = Base.Docs.meta(Setup)
    for (binding, multidoc) in documented, signature in multidoc.order
        doc = multidoc.docs[signature]
        merge!(doc.data, pairs(origin))
        Base.Docs.doc!(@__MODULE__, binding, doc, signature)
    end
    empty!(documented)
    return nothing
end

# A QuoteNode holds data. In `ReactiveKernels.valtype`, only `ReactiveKernels`
# needs a binding here. A bare lookup of `valtype` warns because Base exports it too.
_names!(names, @nospecialize(x)) = names
_names!(names, x::Symbol) = push!(names, x)
_names!(names, x::Expr) = (foreach(a -> _names!(names, a), x.args); names)

# Names that mean in `Setup` what they mean here, and those that a definition
# used before this module defined them. A module has its own binding of the rest.
const _SETUP_IMPORTED = Set{Symbol}()
const _SETUP_LATER = Set{Symbol}()
const _SETUP_OWN = (:Base, :Core, :Main, :Setup, :eval, :include)

function _import_setup!(names)
    for name in names
        (name in _SETUP_OWN || name in _SETUP_IMPORTED) && continue
        if isdefined(@__MODULE__, name)
            Core.eval(Setup, :(import ..ReactiveKernelsPPL: $name))
            push!(_SETUP_IMPORTED, name)
        else
            push!(_SETUP_LATER, name)
        end
    end
    return nothing
end

# After the last file: the names that later files defined.
function _finish_setup_code!()
    later = filter(name -> isdefined(@__MODULE__, name), _SETUP_LATER)
    empty!(_SETUP_LATER)
    return _import_setup!(later)
end
