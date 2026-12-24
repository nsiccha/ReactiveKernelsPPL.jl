module BackendTests
using Test, ReactiveKernels, ReactiveKernelsPPL
using ReactiveKernelsCpp, ReactiveKernelsFlatPPL, ReactiveKernelsJAX

# In a fresh process, as this one has the back ends loaded: ReactiveKernelsPPL
# loads none, a request for code names the package to load, and the request works
# once that package is there.
const FRESH = raw"""
using ReactiveKernels, ReactiveKernelsPPL
loaded(name) = any(key -> key.name == name, keys(Base.loaded_modules))
backends = ("ReactiveKernelsJAX", "ReactiveKernelsCpp", "ReactiveKernelsJS", "ReactiveKernelsFlatPPL")
println("LOADED ", join(filter(loaded, backends), " "))
model = @rkppl begin
    mu ~ Normal(0, 1)
    y .~ Normal.(mu, 1.0)
end
plan = model() | (; y = [0.4, -0.1])
built = build_kernel(plan)
# The data of a program do not depend on the back ends that are loaded. A number
# among them reaches the program through a value of its own.
scaled = @rkppl begin
    mu ~ Normal(0, s)
    y .~ Normal.(mu .+ x, s)
end
bound = scaled(; s = 2.0, x = [0.1, 0.2]) | (; y = [0.4, -0.1])
program = build_kernel(bound)
function record()
    data = entry_data(program, bound)
    data, prepare(entry_kernel(program, bound))([0.3], data)
end
alone = record()
println("DATA ", join(keys(first(alone)), " "))
for request in (jax_source, cpp_source, cpp_header, cpp_entry, ReactiveKernels.flatppl_source, flatppl_model)
    message = try
        request(built, plan)
        "no error"
    catch e
        string(typeof(e), " ", sprint(showerror, e))
    end
    println("WITHOUT ", nameof(request), ": ", message)
end
using ReactiveKernelsJAX, ReactiveKernelsCpp, ReactiveKernelsFlatPPL
println("SAME ", isequal(record(), alone))
println("WITH ", occursin("def log_density", string(jax_source(built, plan))), " ",
    occursin("kernel", cpp_header(built, plan)), " ",
    occursin("model_logdensity", ReactiveKernels.flatppl_source(built, plan).code), " ",
    occursin("bayesupdate", flatppl_model(built, plan).code))
"""

@testset "a back end is loaded only when it is asked for" begin
    lines = readlines(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $FRESH`)
    @test "LOADED " in lines
    for (request, package) in (("jax_source", "ReactiveKernelsJAX"), ("cpp_source", "ReactiveKernelsCpp"),
            ("cpp_header", "ReactiveKernelsCpp"), ("cpp_entry", "ReactiveKernelsCpp"),
            ("flatppl_source", "ReactiveKernelsFlatPPL"), ("flatppl_model", "ReactiveKernelsFlatPPL"))
        line = only(filter(startswith("WITHOUT $request:"), lines))
        @test occursin("MissingTargetError", line)
        @test occursin("using $package", line)
    end
    @test startswith(only(filter(startswith("DATA "), lines)), "DATA s x y")
    @test "SAME true" in lines
    @test "WITH true true true true" in lines
end

# The translations of the package's own functions use the declared names of
# ReactiveKernels' back ends, whose private names go when their files move.
@testset "no private printer name of ReactiveKernels" begin
    private = r"\b(?:ReactiveKernels|RK|rk)\.(_(?:jax|cpp|js|flatppl|Jax|Cpp|JAX|CPP|FlatPPL|PyVal|py|host)\w*!?)"
    found = Set{String}()
    for dir in ("src", "ext"), file in readdir(joinpath(pkgdir(ReactiveKernelsPPL), dir); join = true)
        endswith(file, ".jl") || continue
        for line in eachline(file)
            startswith(lstrip(line), '#') && continue
            union!(found, (m[1] for m in eachmatch(private, line)))
        end
    end
    @test isempty(found)
end
end
