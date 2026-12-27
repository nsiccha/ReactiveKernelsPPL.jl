# Hosted `Run tests` splits this suite across parallel jobs: a single hosted
# job cannot finish it within GitHub's 360-minute job limit (decision
# `ReactiveKernels:hosted-acceptance.02l6qzp/decisions/2026-10-07T12-17-13-677-1i4nqqs`).
#
# `RKPPL_TEST_SHARD=k/N` runs the k-th of N groups of `_PPL_TEST_FILES` with
# about equal measured minutes (`shard_minutes.toml`, `_ppl_shard_assignment`).
# `RKPPL_TEST_FILES=a.jl,b.jl` runs only the named files. Either way, every
# file before the last selected one is still evaluated, with its tests
# removed, because later files reuse its helper functions, constants and
# modules. With neither set, every file runs; setting both is an error.
#
# A failing top-level testset, or a file that throws, is recorded and the run
# continues, so one failure does not hide the results of every later file.
# `_throw_ppl_test_failures` then fails the run and lists every recorded failure.
# A file that was not selected and cannot be loaded fails the run only together
# with a selected one (`_ppl_run_failures`).

# `_run_ppl_test_files` also uses `PPLConstructionChecks` (`constructor_checks.jl`),
# which loads ReactiveKernels; the plan of a run needs no package.

using TOML, Test

function _ppl_test_shard(spec::AbstractString)
    isempty(spec) && return nothing
    m = match(r"^([0-9]+)/([0-9]+)$", spec)
    m === nothing && error("RKPPL_TEST_SHARD must have the form k/N, got $(repr(spec))")
    k, n = parse(Int, m[1]), parse(Int, m[2])
    1 <= k <= n || error("RKPPL_TEST_SHARD needs 1 <= k <= N, got $(repr(spec))")
    return (k, n)
end

# Measured minutes per test file, from `shard_minutes.toml`.
_ppl_file_minutes(path = joinpath(@__DIR__, "shard_minutes.toml")) =
    Dict{String,Float64}(file => minutes for (file, minutes) in TOML.parsefile(path))

# The shard (1..n) of each file: the longest file first, each to the shard
# with the fewest minutes so far (the lowest such shard on ties). A file
# without a measurement weighs the median measurement.
function _ppl_shard_assignment(files, n::Int, minutes::AbstractDict)
    known = sort!(collect(values(minutes)))
    unlisted = isempty(known) ? 1.0 : known[cld(length(known), 2)]
    weight(i) = get(minutes, files[i], unlisted)
    load, shard = zeros(n), zeros(Int, length(files))
    for i in sort!(collect(eachindex(files)); by = i -> (-weight(i), i))
        shard[i] = argmin(load)
        load[shard[i]] += weight(i)
    end
    return shard
end

function _ppl_test_names(spec::AbstractString)
    isempty(spec) && return nothing
    names = String.(strip.(split(spec, ',')))
    any(isempty, names) && error("RKPPL_TEST_FILES must be comma-separated file names, got $(repr(spec))")
    return names
end

# The files to evaluate and the indices of those that run their tests, for
# the RKPPL_TEST_* settings in `env`.
function _ppl_test_plan(files, env; minutes = _ppl_file_minutes())
    shard = _ppl_test_shard(get(env, "RKPPL_TEST_SHARD", ""))
    names = _ppl_test_names(get(env, "RKPPL_TEST_FILES", ""))
    shard === nothing || names === nothing ||
        error("set RKPPL_TEST_SHARD or RKPPL_TEST_FILES, not both")
    kept = collect(String, files)
    if names === nothing
        shard === nothing && return kept, collect(eachindex(kept))
        k, n = shard
        return kept, findall(==(k), _ppl_shard_assignment(kept, n, minutes))
    end
    selected = map(names) do name
        i = findfirst(==(name), kept)
        i === nothing || return i
        error("$name is not in _PPL_TEST_FILES")
    end
    return kept, sort!(unique!(selected))
end

_macro_name(name::Symbol) = name
_macro_name(name::GlobalRef) = name.name
_macro_name(name::QuoteNode) = _macro_name(name.value)
_macro_name(name::Expr) = Meta.isexpr(name, :.) ? _macro_name(name.args[end]) : Symbol()
_macro_name(_) = Symbol()

_is_test_macrocall(ex) =
    Meta.isexpr(ex, :macrocall) && startswith(String(_macro_name(ex.args[1])), "@test")

# Applies `f` to every top-level `@test…` call, inside module bodies, the
# branches of a top-level `if` and nested includes too (which `include` through
# `mapexpr`), and keeps every other top-level expression, an `if`'s condition
# among them.
function _map_tests(mapexpr, f, ex)
    _is_test_macrocall(ex) && return f(ex)
    if Meta.isexpr(ex, :module)
        return Expr(:module, ex.args[1], ex.args[2], _map_tests(mapexpr, f, ex.args[3]))
    elseif Meta.isexpr(ex, (:block, :toplevel, :||, :&&))
        return Expr(ex.head, (_map_tests(mapexpr, f, a) for a in ex.args)...)
    elseif Meta.isexpr(ex, (:if, :elseif))
        return Expr(ex.head, ex.args[1], (_map_tests(mapexpr, f, a) for a in ex.args[2:end])...)
    elseif Meta.isexpr(ex, :call) && ex.args[1] === :include && length(ex.args) == 2
        return Expr(:call, :include, mapexpr, ex.args[2])
    end
    return ex
end

# `include` map: drops top-level `@test…` calls.
_without_tests(ex) = _map_tests(_without_tests, _ -> nothing, ex)

# A top-level `@testset … for` loop ends at its first failing iteration: that
# iteration's test set has no parent to record its failures, so it throws.
# Inside one enclosing test set every iteration runs.
function _enclosed_loop(label, test)
    _macro_name(test.args[1]) === Symbol("@testset") && Meta.isexpr(test.args[end], :for) ||
        return test
    return Expr(:macrocall, GlobalRef(Test, Symbol("@testset")), test.args[2],
        :(verbose = true), label, Expr(:block, test))
end

# Whether the result of a top-level `@test…` call has a skipped test. A failed
# test set tells only how many of its tests were broken or skipped.
_skipped_tests(result::Test.Broken) = result.test_type === :skipped
_skipped_tests(result::Test.DefaultTestSet) = any(_skipped_tests, result.results)
_skipped_tests(result::Test.TestSetException) = result.broken > 0
_skipped_tests(_) = false

# `include` map: runs each top-level `@test…` call, recording a thrown failure
# as `label => exception` in `failures` instead of stopping the include, and in
# `skipped` whether a test was skipped.
#
# Each call is evaluated as a top-level expression of its own, as a plain
# `include` evaluates it. Within a larger expression that uses its result, Julia
# before 1.14 defines all local functions of a test set before its body runs. Of
# two with one name, every call then runs the second.
function _continuing_tests(failures, label, skipped = Ref(false))
    function run(m, test)
        try
            skipped[] |= _skipped_tests(Core.eval(m, test))
        catch err
            skipped[] |= _skipped_tests(err)
            push!(failures, label => err)
        end
        return nothing
    end
    record(test) = :($run(@__MODULE__, $(QuoteNode(_enclosed_loop(label, test)))))
    mapexpr(ex) = _map_tests(mapexpr, record, ex)
    return mapexpr
end

# The failures of a run: those of its selected files, and with them those of
# the files evaluated only for their definitions (`setup`), which may be why a
# selected file failed. Alone, the latter are printed: every selected test ran.
function _ppl_run_failures(failures, setup)
    isempty(setup) && return failures
    isempty(failures) || return append!(failures, setup)
    println("RKPPL: every selected file passed; $(length(setup)) other file(s) did not load:")
    for (label, err) in setup
        println("RKPPL   ", label, ": ", sprint(showerror, err))
    end
    return failures
end

# One line of a run's progress, for a program that reads the log: what became of
# a selected file, with its seconds. `whole` says before them that they are the
# time of all its tests. Several processes may share the log, so this is written
# in one piece.
function _print_file_status(status, file, seconds = nothing; whole = false)
    scope = whole ? string("TEST_FILE scope test/", file, " full\n") : ""
    took = seconds === nothing ? "" : string(" ", round(seconds; digits = 1), " s")
    print(stdout, string(scope, "TEST_FILE ", status, " test/", file, took, "\n"))
    flush(stdout)
end

# The selected files in the order they run, with the seconds each has taken.
function _print_queued_files(all_files, env; minutes = _ppl_file_minutes())
    files, selected = _ppl_test_plan(all_files, env; minutes)
    for file in files[selected]
        _print_file_status("queued", file, haskey(minutes, file) ? 60 * minutes[file] : nothing)
    end
end

# Returns the recorded `label => exception` failures.
function _run_ppl_test_files(all_files, env; dir = @__DIR__)
    files, selected = _ppl_test_plan(all_files, env)
    length(selected) < length(files) &&
        println("RKPPL: running $(length(selected)) of $(length(files)) test files")
    failures, setup = Pair{String,Any}[], Pair{String,Any}[]
    # Without JAX some files leave tests out and record no skip, so no time of
    # such a run is said to be of a whole file.
    jax = isfile(get(env, "RK_JAX_PYTHON", ""))
    for i in 1:(isempty(selected) ? 0 : last(selected))
        path = joinpath(dir, files[i])
        label = "test file $i/$(length(files)): $(files[i])"
        before = PPLConstructionChecks.count_generated()
        started, recorded, skipped = time(), length(failures), Ref(false)
        try
            if i in selected
                println("RKPPL ", label)
                _print_file_status("start", files[i])
                started = time()
                include(_continuing_tests(failures, label, skipped), path)
                println("RKPPL ", label, " took ", round(time() - started; digits = 1), " s")
            else
                include(_without_tests, path)
            end
        catch err
            # The rest of this file did not run; later files may miss its definitions.
            println("RKPPL $label stopped: ", sprint(showerror, err))
            push!(i in selected ? failures : setup, label => err)
        finally
            # Include setup-only files too. A fixture can build a model at
            # top level. Keep this failure even when the file also threw.
            PPLConstructionChecks.check_file!(failures, label, before)
        end
        i in selected && _print_file_status(length(failures) == recorded ? "passed" : "failed",
            files[i], time() - started; whole = jax && !skipped[])
    end
    return _ppl_run_failures(failures, setup)
end

function _throw_ppl_test_failures(failures)
    isempty(failures) && return nothing
    for (label, err) in failures
        println("RKPPL failure in ", label, ": ", sprint(showerror, err))
    end
    error("$(length(failures)) RKPPL test failure(s) in ",
        join(unique(first.(failures)), "; "))
end
