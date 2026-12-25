# `model_text`: a captured program as its author wrote it.
module ModelTextTests
using ReactiveKernels, ReactiveKernelsPPL, Test

const PPL = ReactiveKernelsPPL
const model_text = PPL.model_text

shown(m) = sprint(show, MIME"text/plain"(), m)
# The program a text holds, captured again.
reread(text) = RKPPLModel(last(Meta.parse(text).args); mod = @__MODULE__)
described(m) = [(d.path, d.markdown) for d in rkppl_documentation(m)]
# A refusal names the authored line, which a text read back moves.
program(plan) = replace(sprint(print, Base.remove_linenums!(kernel_expr(plan, assign_layout(plan)))),
    r"\(line \d+\)" => "(a line)")

"A slope with its own scale."
@rkppl scaled_slope(x; scale = 1.0) = begin
    "Unscaled slope."
    raw ~ Normal(0, scale)
    return raw .* x
end

const CELLS = @rkppl begin
    "Intercept."
    a ~ Normal(0, 1)
    """
    Spread of the "cells", in \$.
    """
    tau ~ Exponential(1)
    mu ~ scaled_slope(x; scale = 2.0)
    n = length(x)
    @plate for i in 1:n
        "One cell."
        z[i] ~ Normal(a, tau)
        eta[i] = x[i] > 1 ? z[i] : mu[i]
        y[i] ~ Normal(eta[i], 1)
    end
end

const CELLS_TEXT = """
@rkppl begin
    "Intercept."
    a ~ Normal(0, 1)
    \"\"\"
    Spread of the "cells", in \\\$.
    \"\"\"
    tau ~ Exponential(1)
    mu ~ scaled_slope(x; scale = 2.0)
    n = length(x)
    @plate for i in 1:n
        "One cell."
        z[i] ~ Normal(a, tau)
        eta[i] = (x[i] > 1 ? z[i] : mu[i])
        y[i] ~ Normal(eta[i], 1)
    end
end"""

@testset "a model reads as written, and its text is the same model" begin
    @test model_text(CELLS) == CELLS_TEXT
    @test shown(CELLS) == CELLS_TEXT
    again = reread(model_text(CELLS))
    @test model_text(again) == CELLS_TEXT
    @test described(again) == described(CELLS)
    data, seen = (; x = [0.5, 1.5, 2.5]), (; y = [0.1, 0.2, 0.3])
    @test program(again(; data...) | seen) == program(CELLS(; data...) | seen)
end

@testset "a scan, functions and a do block" begin
    steps = @rkppl begin
        s ~ Exponential(1)
        w = map(v -> v^2, x)
        u = map(x) do v
            v + 1
        end
        @scan begin
            "Start."
            h[1] ~ Normal(0, s)
            for t in 2:T
                "Step."
                h[t] ~ Normal(h[t-1], s)
            end
        end
        y .~ Normal.(h .+ w .+ u, 1)
    end
    text = model_text(steps)
    @test !occursin("#=", text)
    @test !occursin("@doc", text)
    @test occursin("\n        for t in 2:T\n            \"Step.\"\n            h[t] ~ ", text)
    again = reread(text)
    @test model_text(again) == text
    @test described(again) == described(steps)
end

# Julia's own printer writes these so that they read back as something else, or
# not at all.
@testset "dotted signs and ranges in a conditional read back" begin
    signs = @rkppl begin
        b ~ Normal(0, 1)
        mu = .-(x .* b)
        nu = (.-x) .^ 2 .+ .+(x)
        rows = n > 1 ? (1:3) : (2:4)
        some = n > 1 ? (n in 1:3) : false
        y .~ Normal.(mu .+ nu, 1)
    end
    again = reread(model_text(signs))
    @test Base.remove_linenums!(again.ast) == Base.remove_linenums!(deepcopy(signs.ast))
    @test model_text(again) == model_text(signs)
end

@testset "a submodel has its signature and its docstring" begin
    text = "\"A slope with its own scale.\"\n@rkppl scaled_slope(x; scale = 1.0) = begin\n" *
        "    \"Unscaled slope.\"\n    raw ~ Normal(0, scale)\n    return raw .* x\nend"
    @test model_text(scaled_slope) == text
    @test shown(scaled_slope) == text
end

@testset "merge, fixed values and observations" begin
    # The replaced statement keeps the docstring that the model keeps for it.
    replaced = merge(CELLS, :(a ~ Normal(0, 9)))
    @test model_text(replaced) == replace(CELLS_TEXT, "a ~ Normal(0, 1)" => "a ~ Normal(0, 9)")
    renamed = merge(CELLS, quote
        "Another intercept."
        a ~ Normal(0, 9)
    end)
    @test occursin("\"Another intercept.\"\n    a ~ Normal(0, 9)", model_text(renamed))
    @test !occursin("\"Intercept.\"", model_text(renamed))

    # One docstring stands above a statement that binds two names.
    joint = @rkppl begin
        a ~ Normal(0, 1)
        "Two outcomes."
        eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(a .* x, x)), Ref(L))
    end
    wider = merge(joint,
        :(eachrow(hcat(y1, y2)) .~ MvNormalCholesky.(eachrow(hcat(x, a .* x)), Ref(L))))
    @test count("Two outcomes.", model_text(wider)) == 1
    @test described(reread(model_text(wider))) == described(wider)

    # What the block does not hold stands below it when the model is displayed.
    held = condition(merge(CELLS, (; tau = 0.5), :(mu.raw ~ Normal(0, 3))); y = [0.1, 0.2, 0.3])
    text = model_text(held)
    @test !occursin("tau ~", text) && !occursin("cells", text)
    @test shown(held) == text * "\n# Fixed: tau\n# Observed: y\n" *
        "# Changed inside a submodel: mu.raw ~ Normal(0, 3)"

    fixed = merge(scaled_slope, (; raw = 0.25))
    @test occursin("    raw = 0.25\n", model_text(fixed))
end
end
