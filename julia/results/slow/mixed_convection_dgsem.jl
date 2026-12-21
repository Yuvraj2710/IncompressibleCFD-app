# Iwatsu, Hyun & Kuwahara's (1993) cavity with a hot lid on the DGSEM, as the package's example
# mixed_convection/iwatsu.jl runs it: 8 × 8 elements of degree p = 4, 6 and 8, from rest at θ = 0 to a
# residual of 1e-7; the lid's average Nusselt number by its quadrature.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "mixed_convection", "helpers.jl"))

const DEGREES = (4, 6, 8)

cases = [(Re, Gr, p, nusselt(solve(Re, Gr, DGSEM(8, p))).lid) for Gr in GRS for Re in RES for p in DEGREES]
write_csv(joinpath(OUT, "mixed_convection_dgsem.csv"),
          ["The lid's average Nusselt number, as for MAC2, on the DGSEM's 8 x 8 elements of degree p"],
          ["Re", "Gr", "solution", "Nu"], getindex.(cases, 1), getindex.(cases, 2), ["DGSEM K=8 p=$(c[3])" for c in cases],
          getindex.(cases, 4))
