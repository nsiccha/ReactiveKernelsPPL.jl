# data: y x
begin
    a ~ Cauchy(0, 1)
    b ~ Flat()
    mu = a .+ b .* x
    y .~ Normal.(mu, s)
    s ~ Exponential(1)
end
