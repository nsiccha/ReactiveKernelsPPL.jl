# data: y x
begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    mu = a .+ b .* x
    s ~ HalfNormal(2)
    t ~ HalfCauchy(5)
    y .~ Normal.(mu .+ t, s)
end
