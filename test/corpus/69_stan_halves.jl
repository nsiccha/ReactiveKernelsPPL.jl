# data: y x
begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    mu = a .+ b .* x
    s ~ HalfNormal(2)
    y .~ Normal.(mu, s)
    t ~ HalfCauchy(5)
end
