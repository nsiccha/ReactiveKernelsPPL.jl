using ReactiveKernelsPPL, Test

# Adding Base methods for unrelated types discarded most of lowering and
# binding (snag rkppl-constructi-7e06bc2a). Use a separate process so the
# other probes cannot hide a dependency by invalidating it first.
@testset "downstream methods preserve model construction" begin
    fixture = raw"""
        using ReactiveKernelsPPL, ReactiveKernels
        model = @rkppl begin
            a ~ Normal(0, 3)
            b ~ Normal(0, 1)
            sigma ~ Exponential(1)
            y .~ Normal.(a .+ b .* x, sigma)
        end
        build_kernel(model(; x = [0.0, 1.0, 2.0]) | (; y = [0.2, 1.1, 1.9]))

        # Positive control in the same module as the methods we count.
        @eval ReactiveKernelsPPL _guard_call(f, xs::Vector{Any}) = f(first(xs))
        predicate(x::Int) = x > 0
        ReactiveKernelsPPL._guard_call(predicate, Any[1])
        # And one for this package's own hooks: a direct call on a value
        # inference cannot type, as lowering made before.
        @eval ReactiveKernelsPPL _guard_hook(xs::Vector{Any}) = sampling_fragment(first(xs))
        ReactiveKernelsPPL._guard_hook(Any[1])

        # Watch the construction methods that reached Base here. Counting
        # every caller would also count invalidations inherited from older
        # ReactiveKernels versions and broadcasts in numerical transforms.
        const watched = (:_guard_call, :_guard_hook,
            :_name_plate_cell, :_converted_cell_arguments, :_shape_walk!, :_integer_cell_expr,
            :_marginalize_cell_latent, :_gibbs_reads, :_observation_rows_compatible,
            :_sampling_graph_arguments, :StructuralPlan,
            :_support_args, :_lower_law, :_scan_density!, :_observed_scan_law_density,
            :_eval_value_expr, :_eval_plate_column, :_eval_type_application, :_query_bound,
            :_array_literal_size, :_scope_namedtuple, :_complete_plate_declarations,
            :_integer_ref_access, :_apply_subset, :_plate_column_call, :_value_matrix,
            :_concrete_guarded_numeric_storage, :_prepare_missing_responses!,
            :_lower_mixture_weights, :_materialize_derived_responses!,
            :_standard_binding, :_shape_standard,
            :_linear_extent, :_response_rows, :_observation_axes, :_largest_observed_level,
            # The bind-time plate shape check and plate-cell pin expansion
            # (snag rkppl-constructi-d72e3e81).
            :_shape_prepare_one_law, :_cell_pins, :_expand_cell_stmt!,
            # The cached name tables nearly all of lowering and binding read,
            # and the literal a captured function becomes in a sampling graph.
            :_union_names, :_all_names, :_derived_response_names, :_sampling_ast_literal,
            # Constructors that convert an untyped argument to an array or
            # string field, and the other calls on untyped values that a large
            # model's environment dropped this package's cached code for.
            :TermSpec, :LayoutEntry, :RKPPLDocumentation, :_DrawSource, :_ScopeExpansion,
            :_ActivityStatement, :_AbsentCells, :SampleStmt, :JointSampleStmt,
            :_canonical_response_ranges, :_needed_cell_local_indices,
            :_same_binding_field, :_active_plate_cells, :_shape_prepare_stmts,
            :_validate_response_data, :_static_scan_bound,
            # What the same environment still dropped once those were kept:
            # the entry functions of lowering and binding, through these.
            :_range_reads, :_trial_rewrite, :_expand_plates, :_absent_typed_as,
            :_absent_value_matrix, :_live_names, :_shape_child_call,
            :_law_value_arguments, :_prepare_model_source,
            # What a package that gives its own RHS types a geometry dropped
            # in that environment: lowering, from its entry down.
            :_plan_rkppl, :_lower_rkppl_once, :_partition_statements,
            :_lower_parameters, :_lower_plate_parameter, :_external_parameter,
            :_lower_response, :_lower_mixture_response,
            :_lower_graph_mixture_response, :_expand_cell_joint_latents,
            :_cell_joint_geometry, :_law_value, :_external_graph_density,
            :_sampling_fragment,
            # Binding's entry, which that environment still compiled again:
            # through the bind-time shape check, which calls the numeric
            # transforms, and through `summary` in the refusals.
            :_bind_data_latest, :_check_julia_shapes, :_shape_stand_ins,
            :_checked_columns, :_dirichlet_size, :_data_threshold_extent)
        # A function with keywords runs its body under the name `#name#N`.
        function watched_name(name::Symbol)
            m = match(r"^#(.+)#\d+$", String(name))
            m === nothing ? name : Symbol(m[1])
        end
        construction(mi) = mi isa Core.MethodInstance && mi.def isa Method &&
            mi.def.module in (ReactiveKernelsPPL, ReactiveKernelsPPL.Setup) &&
            watched_name(mi.def.name) in watched
        function probe(name, ex)
            log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
            try
                Core.eval(Main, ex)
            finally
                ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            end
            methods = unique(watched_name(mi.def.name) for mi in log if construction(mi))
            println(name, " ", isempty(methods) ? "ok" : join(methods, ", "))
        end

        struct GuardSet end
        struct GuardSorted <: AbstractSet{Int} end
        struct GuardDict{K,V} <: AbstractDict{K,V} end
        struct GuardLevel{T} end
        struct GuardArray{T,N} <: AbstractArray{T,N} end
        struct GuardComponent <: Function end
        struct GuardLaw end
        probe(:control, :(predicate(::GuardSet) = false))
        # DataStructures
        probe(:zip, :(Base.zip(a::GuardSet, s::GuardSet...; kwargs...) = a))
        probe(:iterate, :(Base.iterate(v::Union{Base.KeySet{<:Any,<:GuardDict},
            Base.ValueIterator{<:GuardDict}}, state = 0) = nothing))
        probe(:iterator_size, :(Base.IteratorSize(::Type{GuardSorted}) = Base.SizeUnknown()))
        # CategoricalArrays
        probe(:similar, :(Base.similar(A::Vector, ::Type{GuardLevel{T}},
            dims::NTuple{N,Int} = size(A)) where {T,N} = Array{GuardLevel{T},N}(undef, dims)))
        probe(:similar_type, :(Base.similar(::Type{A}, dims::Dims) where
            {T,A<:Array{GuardLevel{T}}} = Array{GuardLevel{T}}(undef, dims)))
        # FillArrays
        probe(:broadcasted, :(Base.Broadcast.broadcasted(
            ::Base.Broadcast.DefaultArrayStyle{N}, op, r::GuardArray{T,N}) where {T,N} = r))
        # BayesianRegressionModels
        probe(:nameof, :(Base.nameof(::GuardComponent) = :component))
        probe(:parentmodule, :(Base.parentmodule(::GuardComponent) = Main))
        # StaticArrays
        probe(:prod, :(Base.prod(f, ::GuardArray; init = 1) = init))
        probe(:prod_array, :(Base.prod(::GuardArray; init = 1) = init))
        probe(:maximum, :(Base.maximum(f, ::GuardArray; init = 0) = init))
        # StaticArrays' `SizedArray`: in a large model's environment these
        # two were the first failed call of 998 of the 1,189 cached instances
        # of this package dropped at load, 801 of them through the declared
        # `Vector{Symbol}` return type of `_union_names` and the rest through
        # constructors given an untyped argument for an array field.
        probe(:convert_array, :(Base.convert(::Type{Array{T,N}}, ::GuardArray{T,N}) where {T,N} =
            Array{T,N}(undef, ntuple(_ -> 0, N))))
        probe(:convert_array_eltype, :(Base.convert(::Type{Array{T}}, ::GuardArray{T}) where {T} =
            Array{T}(undef, 0)))
        # CategoricalArrays' `CategoricalValue` and LLVM's `MDString`: 55
        # more, through the `String` field of `RKPPLDocumentation`.
        probe(:convert_text, :(Base.convert(::Type{S}, ::GuardLevel) where
            {S<:Union{AbstractChar,AbstractString,Number}} = S("")))
        probe(:convert_string, :(Base.convert(::Type{String}, ::GuardSet) = ""))
        # LLVM's `GenericValue`: Base reads the alignment of an element type
        # stored inline through a `convert` to a pointer type that it cannot
        # type, when `append!` copies a vector of this package's tuples.
        probe(:convert_pointer, :(Base.convert(::Type{Ptr{T}}, ::GuardSet) where {T} = Ptr{T}(0)))
        # CategoricalArrays' `CategoricalValue` and FillArrays' `AbstractOnes`.
        probe(:fill, :(Base.fill(v::GuardLevel{T}, dims::NTuple{N,Integer}) where {T,N} =
            Array{GuardLevel{T},N}(undef, dims)))
        probe(:reduce_first, :(Base.reduce_first(::typeof(+), x::GuardArray) = x))
        # AbstractFFTs' `ScaledPlan`.
        probe(:summary, :(Base.summary(::GuardSet) = "guard"))
        # The package's own Distributions extension names the functions of
        # a law this way.
        probe(:law_function, :(ReactiveKernelsPPL._law_function_endpoint(::GuardComponent) = :logpdf))
        # BayesianRegressionModels gives its own RHS types a geometry and a
        # density graph, as the hooks are documented for. The first such
        # method dropped 55 cached instances of lowering.
        probe(:hook_control, :(ReactiveKernelsPPL.sampling_fragment(::GuardSet) = nothing))
        probe(:sampling_geometry, :(ReactiveKernelsPPL.sampling_geometry(
            ::Type{<:GuardLaw}, args, shape) = nothing))
        probe(:sampling_distribution_graph, :(ReactiveKernelsPPL.sampling_distribution_graph(
            ::Type{<:GuardLaw}, args::Tuple) = nothing))
        probe(:sampling_fragment, :(ReactiveKernelsPPL.sampling_fragment(::GuardLaw) = nothing))
        """
    out = read(`$(Base.julia_cmd()) --startup-file=no
               --project=$(Base.active_project()) -e $fixture`, String)
    rows = split(chomp(out), '\n')
    @test length(rows) == 25
    @test first(rows) == "control _guard_call"
    @test "hook_control _guard_hook" in rows
    for row in rows[2:end]
        startswith(row, "hook_control ") && continue
        @test endswith(row, " ok")
    end
end

# A package loaded after RK/RKPPL that adds a method to a Base function RK's
# construction code calls on a value inference cannot type invalidates the
# construction code RK's and RKPPL's images hold, so a fresh process
# recompiles lowering, binding and `build_kernel` on its first model (snag
# `downstream-workl-75f8cba4`: JSON 1.x's `lastindex` and `foreach` on its
# lazy values and StructUtils' `hasproperty` invalidated 3,882 RK/RKPPL
# instances, about 30 s per process; LibGit2's `IteratorSize` for its
# `GitBranchIter`, loaded with Pkg or Enzyme, about 12,000; snag
# `construction-inv-d4b01a5e`: NLopt's `==` between its `Result` and a
# Symbol, about 17 s of a cold RK build in Bruno's environment). A fresh child
# loads both images, builds a model the workload does not build, defines
# methods of those shapes on its own types, and counts the RK/RKPPL instances
# they invalidate.
@testset "methods like JSON's and LibGit2's do not invalidate RK/RKPPL construction" begin
    fixture = raw"""
        using ReactiveKernels, ReactiveKernelsPPL
        model = @rkppl begin
            a ~ Normal(0, 3)
            b ~ Normal(0, 1)
            sigma ~ Exponential(1)
            y .~ Normal.(a .+ b .* x, sigma)
        end
        build_kernel(model(; x = [0.0, 1.0, 2.0]) | (; y = [0.2, 1.1, 1.9]))
        ours(m) = m isa Core.MethodInstance && m.def isa Method &&
            nameof(parentmodule(m.def)) in (:ReactiveKernels, :ReactiveKernelsPPL, :Setup)
        function invalidated(ex)
            log = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
            Core.eval(Main, ex)
            ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
            count(ours, log)
        end
        # The types and what an AbstractVector needs first, uncounted, so each
        # count is the one method's alone.
        Core.eval(Main, quote
            struct LazyVec <: AbstractVector{Any} end
            Base.size(::LazyVec) = (0,)
            Base.getindex(::LazyVec, ::Int) = nothing
            struct LazyVal end
            struct Selector end
            struct FakeIter end
            Base.iterate(::FakeIter, s = 1) = s > 2 ? nothing : (s, s + 1)
            struct Status end
        end)
        counts = (
            lastindex = invalidated(:(Base.lastindex(::LazyVec) = 0)),
            foreach = invalidated(:(Base.foreach(f, ::LazyVal) = nothing)),
            hasproperty = invalidated(:(Base.hasproperty(::Selector, ::Symbol) = false)),
            iteratorsize = invalidated(:(Base.IteratorSize(::Type{FakeIter}) = Base.SizeUnknown())),
            # NLopt's `Result` compares with a Symbol in both orders.
            eq_symbol = invalidated(:(Base.:(==)(::Status, ::Symbol) = false)) +
                invalidated(:(Base.:(==)(::Symbol, ::Status) = false)),
            isequal_symbol = invalidated(:(Base.isequal(::Status, ::Symbol) = false)) +
                invalidated(:(Base.isequal(::Symbol, ::Status) = false)),
        )
        print(counts.lastindex, " ", counts.foreach, " ", counts.hasproperty, " ",
              counts.iteratorsize, " ", counts.eq_symbol, " ", counts.isequal_symbol)
        """
    out = read(`$(Base.julia_cmd()) --startup-file=no
               --project=$(Base.active_project()) -e $fixture`, String)
    lastindex_n, foreach_n, hasproperty_n, iteratorsize_n, eq_symbol_n, isequal_symbol_n =
        parse.(Int, split(out))
    # Measured in session on RK main 9eb56917 (Julia 1.13.1): JSON's own
    # methods invalidated 1,906 (`lastindex`), 651 (`foreach`) and 1,325
    # (`hasproperty`) RK/RKPPL instances.
    @test foreach_n == 0
    @test hasproperty_n == 0
    @test lastindex_n == 0
    # Measured in session after RK's construction workload and two Wren ports
    # on RK 5a2342956: 11,816 (`IteratorSize(::Type{FakeIter})`).
    @test iteratorsize_n == 0
    # Measured on RK main 4db7f960f (Julia 1.10.12), each method alone in a
    # fresh process: `==(::Status, ::Symbol)` invalidated 5,707 RK/RKPPL
    # instances, `==(::Symbol, ::Status)` 6,233 and `isequal(::Symbol, ::Status)`
    # 6,230, through Symbol-keyed lookups of untyped keys (snag
    # construction-inv-d4b01a5e: NLopt's `Result`, loaded with NLMEEstimation).
    @test eq_symbol_n == 0
    @test isequal_symbol_n == 0
end

# The same methods defined BEFORE the images load (JSON, Pkg, Enzyme or NLopt
# imported first) reach construction another way: an image edge to a Base
# function whose matching methods changed fails verification when the image
# loads, and everything compiled on it is compiled again. Loading JSON first
# cost a cold WellsDist build 51-59 s of recompilation on RK 35f8068d9 (snag
# `downstream-workl-75f8cba4`), through `foreach(f, ::Any)` calls that the
# check above does not see; with Pkg first (LibGit2's `IteratorSize` and
# `sort!(::GitRevWalker)`) it cost 7-8 s. A fresh child defines the methods,
# loads both images and counts the RK/RKPPL code that fails verification; a
# control child defines only the types. Julia 1.12+ logs this through
# `Base.Compiler.ReinferUtils`.
@testset "methods like JSON's and LibGit2's defined first fail no RK/RKPPL image edge" begin
    R = isdefined(Base, :Compiler) && isdefined(Base.Compiler, :ReinferUtils) ?
        Base.Compiler.ReinferUtils : nothing
    if R === nothing || !isdefined(R, :debug_method_invalidation)
        @test_skip "the load-time verification log needs Julia 1.12+"
    else
        types = raw"""
            struct LazyVec <: AbstractVector{Any} end
            Base.size(::LazyVec) = (0,)
            Base.getindex(::LazyVec, ::Int) = nothing
            struct LazyVal end
            struct Selector end
            struct FakeIter end
            Base.iterate(::FakeIter, s = 1) = s > 2 ? nothing : (s, s + 1)
            struct Walker end
            struct Status end
            """
        methods_like_json = raw"""
            Base.lastindex(::LazyVec) = 0
            Base.foreach(f, ::LazyVal) = nothing
            Base.hasproperty(::Selector, ::Symbol) = false
            Base.IteratorSize(::Type{FakeIter}) = Base.SizeUnknown()
            Base.sort!(w::Walker; kws...) = w
            Base.:(==)(::Status, ::Symbol) = false
            Base.:(==)(::Symbol, ::Status) = false
            Base.isequal(::Status, ::Symbol) = false
            Base.isequal(::Symbol, ::Status) = false
            """
        load = raw"""
            R = Base.Compiler.ReinferUtils
            R.debug_method_invalidation(true)
            using ReactiveKernels, ReactiveKernelsPPL
            log = R._jl_debug_method_invalidation[]
            R.debug_method_invalidation(false)
            owner(x) = x isa Core.CodeInstance ? owner(x.def) :
                (isdefined(Core, :ABIOverride) && x isa Core.ABIOverride) ? owner(x.def) :
                x isa Core.MethodInstance ? (x.def isa Method ? parentmodule(x.def) : x.def) :
                nothing
            ours(x) = (m = owner(x); m isa Module &&
                nameof(m) in (:ReactiveKernels, :ReactiveKernelsPPL, :Setup))
            # Entries are `(code, "verify_methods", cause)` or
            # `(cause, reason, code, matches)`.
            function failed_codes(log)
                failed, i = 0, 1
                while i + 2 <= length(log)
                    reason = log[i+1]
                    if !(reason isa String)
                        i += 1
                        continue
                    end
                    code = reason == "verify_methods" ? log[i] : log[i+2]
                    failed += ours(code)
                    i += reason == "verify_methods" ? 3 : 4
                end
                return failed
            end
            print(failed_codes(log))
            """
        child(script) = parse(Int, read(`$(Base.julia_cmd()) --startup-file=no
            --project=$(Base.active_project()) -e $script`, String))
        control = child(types * load)
        defined_first = child(types * methods_like_json * load)
        @test defined_first == control
    end
end

@testset "first construction reuses native syntax walkers" begin
    fixture = raw"""
        using ReactiveKernels, ReactiveKernelsPPL
        @kernel column_average(x) = begin
            return sum(x) / length(x)
        end
        @rkppl projected(X) = begin
            weights[axes(X, 2)] .~ Normal.(0.0, 1.0)
            return X * weights
        end
        body = quote
            center = column_average(training)
            design = hcat(ones(length(x)), x .- center)
            mu ~ projected(design)
            sigma ~ Exponential(1.0)
            y .~ Normal.(mu, sigma)
        end
        data = (; x=[0.0, 1.0, 2.0], training=[2.0, 3.0], y=[2.0, 1.0, 4.0])
        plan = lower_rkppl(body, keys(data); mod=Main, conditioned=(:y,))
        @assert build_kernel(bind_data(plan, Dict(pairs(data)))).layout.total == 3
        """
    options = Base.JLOptions()
    if options.code_coverage != 0 || options.use_pkgimages == 0 || options.use_compiled_modules == 0
        @test_skip "requires native package images"
    else
        # The walkers are in the image only where the environment switches the
        # workloads on, as test/Project.toml does.
        @test ReactiveKernelsPPL._WORKLOADS
        mktempdir() do dir
            trace = joinpath(dir, "construction.trace")
            run(`$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project())
                 --trace-compile=$trace -e $fixture`)
            statements = readlines(trace)
            # The keyword bodies have compiler-generated names. Match their
            # ordinary function argument and the syntax node's type instead.
            for signature in ("typeof(ReactiveKernelsPPL._canonical_expr), Expr,",
                              "typeof(ReactiveKernelsPPL._mentions_array), Symbol,",
                              "typeof(ReactiveKernelsPPL._value_metadata), ReactiveKernelsPPL.StructuralPlan, Expr,",
                              "typeof(ReactiveKernels._kernel_hygienic_catches), Float64,",
                              "typeof(ReactiveKernels._kernel_constructed_endpoint), Expr, Module,")
                @test isempty(filter(contains(signature), statements))
            end
        end
    end
end
