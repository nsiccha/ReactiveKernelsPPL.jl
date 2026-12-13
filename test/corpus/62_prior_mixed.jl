# data: y x
begin
    a ~ StudentT(4, 0, 2)
    b ~ Laplace(0, 1)
    mu = a .+ b .* x
    s ~ Exponential(1)
    y .~ Normal.(mu, s)
end
