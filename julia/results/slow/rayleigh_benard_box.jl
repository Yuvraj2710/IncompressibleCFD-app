# The square box heated from below of Ouertatani et al. (2008) at Ra = 10⁴, 10⁵ and 10⁶, as the
# package's example rayleigh_benard/ouertatani.jl runs it on the DGSEM: 8 × 8 elements of degree
# p = 4, 6 and 8, from the perturbed conduction state to a residual of 1e-7, scored from its
# polynomials (about 12 minutes in all). The example's MAC2 grids take an hour and a half.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "rayleigh_benard", "helpers.jl"))

const RAS = (1e4, 1e5, 1e6)
const DEGREES = (4, 6, 8)
const NAMES = Dict(:nu => "Nu_floor", :nuc => "Nu_ceiling", :umax => "u_max", :yu => "u_max_y", :vmax => "v_max",
                   :xv => "v_max_x", :numax => "Nu_max", :xnu => "Nu_max_x")
const ORDER = first.(QUANTITIES)

rows = Tuple{Float64, String, String, Float64}[]
for Ra in RAS, p in DEGREES
    r = analyse_box(solve_box(Ra, DGSEM(8, p)))
    append!(rows, [(Ra, "DGSEM K=8 p=$p", NAMES[k], getfield(r, k)) for k in ORDER])
end
write_csv(joinpath(OUT, "rayleigh_benard_box.csv"),
          ["The box heated from below, in free-fall units, on the DGSEM's 8 x 8 elements of degree p: Nu over",
           "the floor and the ceiling, the largest u on x = 0.5 and downward v on y = 0.5 with where, and the",
           "floor's largest local Nu with where"],
          ["Ra", "solution", "quantity", "value"], getindex.(rows, 1), getindex.(rows, 2), getindex.(rows, 3),
          getindex.(rows, 4))
refs = [(Ra, NAMES[k], getfield(OUERTATANI[Ra], k)) for Ra in RAS for k in ORDER]
write_csv(joinpath(OUT, "rayleigh_benard_box_references.csv"),
          ["Ouertatani, Ben Cheikh, Ben Beya & Lili (2008), C. R. Mécanique 336, 464-470, Tables 4 and 5:",
           "finite volumes with multigrid on a non-uniform 256 x 256 grid"],
          ["Ra", "quantity", "value"], getindex.(refs, 1), getindex.(refs, 2), getindex.(refs, 3))
