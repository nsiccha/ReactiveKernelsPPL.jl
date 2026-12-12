# data: y x
begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    mu = a .+ b .* x
    s ~ Exponential(1)
    y .~ truncated.(Normal.(mu, s), 0, 10)
end
