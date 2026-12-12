# data: y x lo hi
begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    mu = a .+ b .* x
    s ~ Exponential(1)
    y .~ censored.(Normal.(mu, s), lo, hi)
end
