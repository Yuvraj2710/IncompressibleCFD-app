# The lid-driven cavity filled with power-law fluids at Re = 100 and 500, as the package's example
# non_newtonian_cavity/power_law.jl runs it: MAC2 with central convection and RK3CN on N = 64, 128
# and 256 cells, each run to a steady state, the shear-thinning fluids' viscosity capped at 100K
# (about half an hour).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "non_newtonian_cavity", "helpers.jl"))

const NS = (64, 128, 256)

# A field on N x N cells averaged over blocks of them, to 64 x 64.
function coarse(A, n = 64)
    k = size(A, 1) ÷ n
    return [sum(A[(i-1)*k+1:i*k, (j-1)*k+1:j*k]) / k^2 for i in 1:n, j in 1:n]
end
const CASES = ((100, 0.5), (100, 0.75), (100, 1.0), (100, 1.5), (500, 0.5), (500, 1.0), (500, 1.5))

rows = [(Re, n, N, primary_vortex(solve(power_law_cavity(Re, n), N))) for (Re, n) in CASES for N in NS]
write_csv(joinpath(OUT, "power_law.csv"),
          ["The primary vortex of power-law fluids, MAC2 on N x N cells: the stream function's minimum and",
           "where it lies"],
          ["Re", "n", "N", "psi", "x", "y"], getindex.(rows, 1), getindex.(rows, 2), getindex.(rows, 3),
          [r[4].ψ for r in rows], [r[4].x for r in rows], [r[4].y for r in rows])

refs = [(Re, n, name, v) for (Re, n) in CASES
        for (name, v) in (("Neofytou (2005)", NEOFYTOU[(Re, n)]), ("Li et al. (2014)", LI[(Re, n)]))]
append!(refs, [(100, 1.0, "Bell & Surana (1994)", (ψ = -0.103, x = NaN, y = NaN)),
               (100, 1.5, "Bell & Surana (1994)", (ψ = -0.117, x = NaN, y = NaN))])
write_csv(joinpath(OUT, "power_law_references.csv"),
          ["Neofytou (2005), Adv. Eng. Softw. 36, 664-680; Li, Hong, Shi & Chai (2014), Commun. Comput. Phys.",
           "15, 265-284, Tables 1-4; Bell & Surana (1994), Int. J. Numer. Meth. Fluids 18, 127-162; as the",
           "package's example quotes them, NaN where a source gives no value"],
          ["Re", "n", "source", "psi", "x", "y"], getindex.(refs, 1), getindex.(refs, 2), getindex.(refs, 3),
          [r[4].ψ for r in refs], [r[4].x for r in refs], [r[4].y for r in refs])

# log10(ν/K) at Re = 100 on 128 x 128 cells, shear-thinning and shear-thickening
field = (n = Float64[], x = Float64[], y = Float64[], nu = Float64[])
for n in (0.5, 1.5)
    s = solve(power_law_cavity(100, n), 128)
    model = IncompressibleCFD.viscosity_model(power_law_cavity(100, n))
    ν = coarse([log10(model(0.0, 0.0, 0.0, γ̇) * 100) for γ̇ in strain_rate(s)])
    for I in CartesianIndices(ν)
        push!(field.n, n); push!(field.x, (I[1] - 0.5) / 64); push!(field.y, (I[2] - 0.5) / 64)
        push!(field.nu, ν[I])
    end
end
write_csv(joinpath(OUT, "power_law_viscosity.csv"),
          ["log10 of the viscosity over the consistency K at Re = 100 on 128 x 128 cells, averaged over 2 x 2",
           "of them"],
          ["n", "x", "y", "log10_nu"], field.n, field.x, field.y, field.nu)
