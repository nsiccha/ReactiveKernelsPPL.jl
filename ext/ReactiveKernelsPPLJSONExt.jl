module ReactiveKernelsPPLJSONExt

# The FlatPPL bundle writer: the program's data and map are JSON files. The
# program itself comes from `ReactiveKernelsPPLFlatPPLExt`.
import JSON, SHA
import ReactiveKernels
import ReactiveKernelsPPL: write_flatppl, flatppl_model, ContractValidationError

function write_flatppl(built, plan, destination; program::Symbol = :density,
        want = :sampler, name = :model, cli = nothing)
    dest = abspath(destination)
    ispath(dest) && throw(ContractValidationError(
        "[flatppl] destination already exists: $dest"))
    out = program === :density ? ReactiveKernels.flatppl_source(built, plan; want, name) :
        program === :generative ? flatppl_model(built, plan; name) :
        throw(ContractValidationError(
            "[flatppl] program is `:density` or `:generative`, not `$program`"))
    mkpath(dirname(dest))
    # Publish the directory only once every file, and the compiler check, is
    # complete: a failure leaves nothing at `destination`.
    mktempdir(dirname(dest)) do work
        stage = mkdir(joinpath(work, "model"))
        main = joinpath(stage, "main.flatppl")
        write(main, out.main)
        write(joinpath(stage, "model.flatppl"), out.code)
        write(joinpath(stage, "data.json"), JSON.json(out.data))
        write(joinpath(stage, "map.json"), JSON.json(out.meta))
        if cli !== nothing
            ir = joinpath(work, "checked.flatpir")
            run(`$cli infer $main $ir`)
            isfile(ir) && filesize(ir) > 0 || throw(ContractValidationError(
                "[flatppl] `$cli infer` wrote no compiled program"))
        end
        open(joinpath(stage, "SHA256SUMS"), "w") do io
            for file in ("main.flatppl", "model.flatppl", "data.json", "map.json")
                println(io, bytes2hex(open(SHA.sha256, joinpath(stage, file))), "  ", file)
            end
        end
        mv(stage, dest)
    end
    return dest
end

end
