# Iwatsu, Hyun & Kuwahara's (1993) lid-driven cavity with a hot lid and a cold floor, as the
# package's example mixed_convection/iwatsu.jl runs it: Re = 100, 400 and 1000 and Gr = 10², 10⁴ and
# 10⁶, MAC2 with central convection and RK3CN from rest at θ = 0 to a residual of 1e-7, on 32, 64 and
# 128 cells across; the lid's average Nusselt number.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "mixed_convection", "helpers.jl"))

const NS = (32, 64, 128)

cases = [(Re, Gr, N, nusselt(solve(Re, Gr, N)).lid) for Gr in GRS for Re in RES for N in NS]
write_csv(joinpath(OUT, "mixed_convection.csv"),
          ["The lid's average Nusselt number in the cavity with a hot lid and a cold floor, Pr = 0.71: MAC2 on",
           "N x N cells"],
          ["Re", "Gr", "solution", "Nu"], getindex.(cases, 1), getindex.(cases, 2), ["MAC2 N=$(c[3])" for c in cases],
          getindex.(cases, 4))
refs = [(Re, Gr, name, ref[(Re, Gr)]) for (name, ref) in REFERENCES for Gr in GRS for Re in RES
        if haskey(ref, (Re, Gr)) && !isnan(ref[(Re, Gr)])]
write_csv(joinpath(OUT, "mixed_convection_references.csv"),
          ["The lid's average Nusselt number: Iwatsu, Hyun & Kuwahara (1993), Int. J. Heat Mass Transfer 36,",
           "1601-1608; Sharif (2007), Appl. Therm. Eng. 27, 1036-1042; Abu-Nada & Chamkha (2010), Eur. J. Mech.",
           "B Fluids 29, 472-482; as the package's example quotes them"],
          ["Re", "Gr", "source", "Nu"], getindex.(refs, 1), getindex.(refs, 2), getindex.(refs, 3), getindex.(refs, 4))
