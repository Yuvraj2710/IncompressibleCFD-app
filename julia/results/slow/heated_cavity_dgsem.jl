# The differentially heated cavity at Ra = 10³ to 10⁶ on the DGSEM, as the package's example
# differentially_heated_cavity/benchmark.jl runs it: K × K elements of degree p = 4, 6 and 8, K
# growing with Ra (4, 4, 8 and 16), to a residual of 1e-7, scored from its polynomials (about 7
# minutes in all).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "differentially_heated_cavity", "helpers.jl"))

const RAS = (1e3, 1e4, 1e5, 1e6)
const DEGREES = (4, 6, 8)
elements(Ra) = Ra <= 1e4 ? 4 : Ra <= 1e5 ? 8 : 16
const NAMES = Dict(:ψmid => "psi_mid", :ψmax => "psi_max", :xψ => "psi_max_x", :yψ => "psi_max_y",
                   :umax => "u_max", :yu => "u_max_y", :vmax => "v_max", :xv => "v_max_x", :nu => "Nu",
                   :numax => "Nu_max", :ynu => "Nu_max_y")

rows = Tuple{Float64, String, String, Float64}[]
for Ra in RAS, p in DEGREES
    K = elements(Ra)
    r = analyse(solve(Ra, DGSEM(K, p)), Ra)
    append!(rows, [(Ra, "DGSEM K=$K p=$p", NAMES[k], getfield(r, k)) for k in first.(QUANTITIES)])
end
write_csv(joinpath(OUT, "heated_cavity_dgsem.csv"),
          ["The differentially heated cavity in kappa/L units, as for MAC2, on the DGSEM's K x K elements of",
           "degree p, scored from its polynomials"],
          ["Ra", "solution", "quantity", "value"], getindex.(rows, 1), getindex.(rows, 2), getindex.(rows, 3),
          getindex.(rows, 4))
