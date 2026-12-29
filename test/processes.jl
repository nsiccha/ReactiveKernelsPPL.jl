# Runs the files of RKPPL_TEST_FILES in up to N Julia processes at once:
#
#     RKPPL_TEST_FILES=a.jl,b.jl,c.jl julia --project=<env> test/processes.jl N
#
# One process keeps about one CPU busy, and a GitHub runner has four. Each
# process runs `runtests.jl` with its part of the files, so it also evaluates
# the definitions of the files before them and compiles what its tests call.
# The `TEST_FILE` lines appear at once, the rest of a process's log when it
# ends. Until then the log is in the directory RKPPL_TEST_LOGS, if that is set.
#
# The run fails if a process fails, is killed, or ends without the result of
# one of its files.

isdefined(@__MODULE__, :_ppl_test_plan) || include("sharding.jl")

# These fail on a running time, so nothing else may run beside them.
const _PPL_TIMED_FILES = ("test_activity_roles.jl", "test_cell_factors.jl",
    "test_concurrent_build.jl")

# The files of each process, with about equal measured minutes, and the files
# that run alone afterwards.
function _ppl_process_parts(names, n::Int; minutes = _ppl_file_minutes(), timed = _PPL_TIMED_FILES)
    n >= 1 || error("the number of processes must be at least 1, got $n")
    together = filter(!in(timed), names)
    shard = _ppl_shard_assignment(together, n, minutes)
    parts = [together[shard .== k] for k in 1:n]
    return filter!(!isempty, parts), filter(in(timed), names)
end

# Runs `command` with the files `names` and returns what went wrong, or
# `nothing` if every file passed. `whole` prints the log as it comes.
function _ppl_run_process(command, names, log; whole = false)
    output = Pipe()
    passed = String[]
    # The logs are this run's: `runtests.jl` tests this script in each process.
    command = addenv(command, "RKPPL_TEST_FILES" => join(names, ','), "RKPPL_TEST_LOGS" => nothing)
    process = run(pipeline(ignorestatus(command); stdout = output, stderr = output); wait = false)
    close(output.in)
    open(log; write = true) do io
        for line in eachline(output; keep = true)
            progress = startswith(line, "TEST_FILE ")
            # Printed below only once: a program that reads the log counts these.
            progress || print(io, line)
            (whole || progress) && print(stdout, line)
            flush(progress ? stdout : io)
            m = match(r"^TEST_FILE passed test/(\S+)", line)
            m === nothing || push!(passed, m[1])
        end
    end
    wait(process)
    whole || print(stdout, string("\n===== The log of ", join(names, ", "), " =====\n",
        read(log, String), "\n"))
    rm(log)
    process.termsignal == 0 || return "stopped by signal $(process.termsignal)"
    process.exitcode == 0 || return "exit code $(process.exitcode)"
    lost = setdiff(names, passed)
    return isempty(lost) ? nothing : "no result for $(join(lost, ", "))"
end

# Runs the files `names` and returns the problems as `files => problem`.
function _ppl_run_processes(command, names, n::Int; logs = mktempdir(), kwargs...)
    parts, timed = _ppl_process_parts(names, n; kwargs...)
    whole = length(parts) + !isempty(timed) == 1
    problems = Pair{String,String}[]
    function part((k, files))
        problem = _ppl_run_process(command, files, joinpath(logs, "process-$k.log"); whole)
        problem === nothing || push!(problems, join(files, ", ") => problem)
    end
    asyncmap(part, enumerate(parts); ntasks = n)
    isempty(timed) || part((length(parts) + 1, timed))
    return problems
end

function _ppl_processes_main(args)
    length(args) == 1 || error("usage: julia test/processes.jl <number of processes>")
    files = _ppl_test_names(get(ENV, "RKPPL_TEST_FILES", ""))
    files === nothing && error("set RKPPL_TEST_FILES")
    logs = mkpath(get(mktempdir, ENV, "RKPPL_TEST_LOGS"))
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) $(joinpath(@__DIR__, "runtests.jl"))`
    problems = _ppl_run_processes(command, unique(files), parse(Int, only(args)); logs)
    for (part, problem) in problems
        println("RKPPL failure in the process of ", part, ": ", problem)
    end
    return isempty(problems) ? 0 : 1
end

abspath(PROGRAM_FILE) == @__FILE__() && exit(_ppl_processes_main(ARGS))
