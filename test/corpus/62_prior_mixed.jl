# data: y x
begin
    a ~ StudentT(4, 0, 2)
    b ~ Laplace(0, 1)
    mu = a .+ b .* x
    y .~ Normal.(mu, s)
    s ~ Exponential(1)
end
