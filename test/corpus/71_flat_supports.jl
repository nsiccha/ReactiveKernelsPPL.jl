# data: y x
begin
    a ~ Normal(0, 1)
    b ~ Normal(0, 1)
    mu = a .+ b .* x
    s ~ Exponential(1)
    y .~ Normal.(mu, s)
    u ~ Uniform(0,100)
end
