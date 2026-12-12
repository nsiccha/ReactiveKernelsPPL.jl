# data: y x
begin
    a ~ Cauchy(0, 1)
    b ~ Flat()
    mu = a .+ b .* x
    s ~ Exponential(1)
    y .~ Normal.(mu, s)
end
