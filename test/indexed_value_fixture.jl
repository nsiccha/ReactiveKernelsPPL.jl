using DifferentiationInterface, Enzyme, ReactiveKernels, ReactiveKernelsPPL, Test

const _INDEXED_MODEL = @rkppl begin
    a ~ Normal(0, 1)
    z[levels(group)] .~ Normal.(0, 1)
    grouped = z[group]
    @plate for i in eachindex(rows)
        coefficients[i] = a .+ grouped[rows[i]]
    end
    @plate for i in eachindex(group)
        offset[i] = a + z[group[i]]
    end
    # The observation reads `a` and every `z`, so they are the packed
    # coordinates the indexed values are evaluated over.
    seen ~ Normal(a + sum(z), 1.0)
end

function _indexed_fixture(n; rows = [[1, 2], Int[], [2], [2, 1, 2]])
    model = _INDEXED_MODEL(; group=collect(1:n), rows) | (; seen = 0.5)
    built = build_kernel(model)
    names = coordinate_names(built.layout)
    selected = [findfirst(==(:a), names), findfirst(==(Symbol("z.2")), names)]
    base = zeros(length(names))
    base[findfirst(==(Symbol("z.1")), names)] = 1.5
    (; model, built, base, selected, rows)
end

function _indexed_queries(f, name, seed, coordinates=f.selected)
    target = indexed_value(name)
    q = prepare_query(f.built, f.model, target; f.base, coordinates, locality=:error)
    pb = prepare_query_ad(prepare_ad_pullback, f.built, f.model, target,
        AutoEnzyme(; mode=Enzyme.Reverse), seed, f.base[coordinates], 1;
        f.base, coordinates, locality=:error)
    return q, pb
end
