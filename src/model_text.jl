# A captured program as text. A statement stands where documentation capture
# finds one (`_documentation_statement`): in the program's block, a loop, a
# `@plate` or a `@scan`. Julia's own printer writes the code inside a statement.

"""
    model_text(model) -> String

The program of an [`RKPPLModel`](@ref) or [`RKPPLSubmodel`](@ref) as text, as
its author wrote it: `@rkppl begin … end`, or `@rkppl name(args…) = begin … end`
under the definition's docstring. Each docstring stands above its statement.
Comments and line breaks are not kept, and Julia's printer spells the code
inside a statement: `x^2` reads `x ^ 2`.

After `merge` the text has the replaced statements, each under the docstring it
kept. It does not have what the model holds beside its block: fixed values,
observations and changes inside a submodel. Displaying the model lists those
below the text, as comments.

```julia
print(ReactiveKernelsPPL.model_text(model))
```

`rkppl_source` is another function: it translates a Wren model.
"""
model_text(m::Union{RKPPLModel,RKPPLSubmodel}) = sprint(_write_model, m)

function _write_model(io::IO, m::RKPPLModel)
    print(io, "@rkppl ")
    _write_block(io, m.ast, 0, _merged_documentation(m, m.ast))
end
function _write_model(io::IO, sm::RKPPLSubmodel)
    for d in sm.documentation
        d.owner === :definition && isempty(d.path) || continue
        _write_docstring(io, d.markdown, 0)
        println(io)
    end
    call = Expr(:call, sm.name, sm.argnames...)
    isempty(sm.kwdefaults) || insert!(call.args, 2,
        Expr(:parameters, (Expr(:kw, name, value) for (name, value) in sm.kwdefaults)...))
    print(io, "@rkppl ")
    _write_code(io, call, 0)
    print(io, " = ")
    _write_block(io, sm.body, 0, _merged_documentation(sm, sm.body))
end

# The docstrings a merge kept for a statement it replaced: the model has them,
# its block does not. Each is written once, above the first statement it names.
function _merged_documentation(m, block)
    written = Set((d.path, d.markdown) for d in last(_documentation_source(block)))
    return filter(d -> d.owner === :declaration && (d.path, d.markdown) ∉ written, m.documentation)
end

function _write_block(io::IO, block, indent::Int, merged)
    println(io, "begin")
    _write_body(io, block, indent, merged)
end
function _write_body(io::IO, body, indent::Int, merged)
    for st in (Meta.isexpr(body, :block) ? body.args : Any[body])
        st isa LineNumberNode && continue
        _write_statement(io, st, indent + 4, merged)
        println(io)
    end
    print(io, " "^indent, "end")
end

function _write_statement(io::IO, st, indent::Int, merged)
    # Inside a loop Julia leaves a docstring as a string before its statement.
    st isa String && return _write_docstring(io, st, indent)
    if Meta.isexpr(st, :macrocall) && _is_doc_macro(st.args[1])
        _write_docstring(io, st.args[3], indent)
        println(io)
        return _write_statement(io, last(st.args), indent, merged)
    end
    # A statement that binds several names has a record for each, and takes one
    # docstring.
    texts = String[]
    for name in _documentation_names(_documentation_lhs(st))
        k = findfirst(d -> d.path == _documentation_path(name), merged)
        k === nothing || push!(texts, popat!(merged, k).markdown)
    end
    if !isempty(texts)
        _write_docstring(io, join(unique!(texts), "\n\n"), indent)
        println(io)
    end
    print(io, " "^indent)
    _write_form(io, st, indent, merged)
end

# A statement whose first line is already indented.
function _write_form(io::IO, st, indent::Int, merged)
    if Meta.isexpr(st, :block)
        _write_block(io, st, indent, merged)
    elseif Meta.isexpr(st, :for, 2)
        loops = Meta.isexpr(st.args[1], :block) ? st.args[1].args : Any[st.args[1]]
        for (k, loop) in enumerate(loops)
            print(io, k == 1 ? "for " : ", ")
            _write_code(io, loop.args[1], indent)
            print(io, " in ")
            _write_code(io, loop.args[2], indent)
        end
        println(io)
        _write_body(io, st.args[2], indent, merged)
    elseif _is_block_macro(st)
        print(io, st.args[1], " ")
        _write_form(io, last(st.args), indent, merged)
    elseif Meta.isexpr(st, :(=), 2) && _is_block_macro(st.args[2])
        _write_code(io, st.args[1], indent)
        print(io, " = ")
        _write_form(io, st.args[2], indent, merged)
    else
        _write_code(io, st, indent)
    end
end

_write_code(io::IO, x, indent::Int) = Base.show_unquoted(io, _plain_syntax(x), indent, -1)

# Without source lines, which Julia prints as comments inside a macro call. A
# function body of one expression is that expression, and a value `merge` fixed
# in a submodel is the value.
_plain_syntax(x) = x
function _plain_syntax(ex::Expr)
    ex.head === :macrocall && return Expr(:macrocall, ex.args[1], nothing,
        Any[_plain_syntax(a) for a in ex.args[3:end]]...)
    Meta.isexpr(ex, :if, 3) && !any(a -> Meta.isexpr(a, :block), ex.args[2:3]) &&
        return _Conditional(map(_plain_syntax, ex.args)...)
    Meta.isexpr(ex, :call, 2) && ex.args[1] in (:.-, :.+, :.!, :.~) &&
        return _DottedSign(ex.args[1], _plain_syntax(ex.args[2]))
    # The function of a `do` call keeps its block, which Julia's printer reads.
    ex.head === :do && return Expr(:do, _plain_syntax(ex.args[1]),
        Expr(:->, map(_plain_syntax, ex.args[2].args)...))
    _is_bound_value_call(ex) && ex.args[2] isa QuoteNode && return ex.args[2].value
    args = Any[_plain_syntax(a) for a in ex.args if !(a isa LineNumberNode)]
    if (ex.head === :-> || _is_submodel_def(ex)) && Meta.isexpr(last(args), :block, 1)
        args[end] = only(last(args).args)
    end
    return Expr(ex.head, args...)
end

# `a ? b : c`, which Julia prints as an `if` over five lines.
struct _Conditional
    condition::Any
    yes::Any
    no::Any
end
function Base.show(io::IO, c::_Conditional)
    print(io, "(")
    Base.show_unquoted(io, c.condition, 0, 1)
    # Between `?` and `:` Julia reads a range only in parentheses.
    range = _is_open_range(c.yes)
    print(io, range ? " ? (" : " ? ")
    Base.show_unquoted(io, c.yes, 0, 1)
    print(io, range ? ") : " : " : ")
    Base.show_unquoted(io, c.no, 0, 1)
    print(io, ")")
end

# Whether `x` prints with a range outside every bracket: `1:3`, `i in 1:n`.
_is_open_range(x) = false
function _is_open_range(x::Expr)
    infix = x.head in (:comparison, :&&, :||) ||
        x.head === :call && x.args[1] isa Symbol && Base.operator_precedence(x.args[1]) > 0
    return Meta.isexpr(x, :call) && x.args[1] === :(:) ||
        infix && any(_is_open_range, x.args)
end

# `.-(x)`, which Julia prints as `(.-)(x)`: read back, that calls a function.
# The outer parentheses keep `(.-(x)) .^ 2` apart from `.-(x) .^ 2`.
struct _DottedSign
    operator::Symbol
    argument::Any
end
function Base.show(io::IO, s::_DottedSign)
    print(io, "(", s.operator, "(")
    Base.show_unquoted(io, s.argument)
    print(io, "))")
end

# A docstring of whole lines is a block, any other a string on one line. The
# closing quotes fix the indentation that Julia removes from a block.
function _write_docstring(io::IO, text::String, indent::Int)
    pad = " "^indent
    endswith(text, '\n') || return print(io, pad, repr(text))
    println(io, pad, "\"\"\"")
    for line in split(chop(text), '\n')
        println(io, isempty(line) ? "" : pad,
            replace(escape_string(line, "\$"), "\"\"\"" => "\\\"\\\"\\\""))
    end
    print(io, pad, "\"\"\"")
end

_names_beside_program(m::RKPPLModel) = ("Fixed" => keys(m.fixed), "Observed" => keys(m.conditioned),
    "Integrated out" => m.marginalized, "Sampled as Markov chains" => m.chains)
_names_beside_program(sm::RKPPLSubmodel) = ("Fixed" => keys(sm.fixed),)

function Base.show(io::IO, ::MIME"text/plain", m::Union{RKPPLModel,RKPPLSubmodel})
    _write_model(io, m)
    for (title, names) in _names_beside_program(m)
        isempty(names) || print(io, "\n# ", title, ": ", join(sort!(collect(Symbol, names)), ", "))
    end
    for edit in m.rewrites
        text = sprint(_write_statement, edit, 0, RKPPLDocumentation[])
        print(io, "\n# Changed inside a submodel: ", replace(text, "\n" => "\n# "))
    end
end
