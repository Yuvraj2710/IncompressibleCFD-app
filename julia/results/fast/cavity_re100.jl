# The lid-driven cavity at Re = 100 against Ghia, Ghia & Shin (1982), as the package's example
# lid_driven_cavity/ghia_re100.jl runs it: MAC2 with central convection on N = 16-128 cells, MAC4
# on 64 and the DGSEM on K × K elements of degree p, each run to a steady state.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "lid_driven_cavity", "helpers.jl"))

const RE = 100.0
const SOURCE_U = "Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Table I: u on x = 0.5"
const SOURCE_V = "Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Table II: v on y = 0.5"

ref = (reference("ghia_re100_u.csv"), reference("ghia_re100_v.csv"))
pb = LidDrivenCavity(Re = RE)
labels, eu, ev = String[], Float64[], Float64[]
function score!(label, e)
    push!(labels, label); push!(eu, e.u); push!(ev, e.v)
end

mac2 = Dict(N => simulate(pb, MAC2(N), RK3CN(); tol = 1e-9) for N in (16, 32, 64, 128))
for N in (16, 32, 64, 128)
    score!("MAC2 N=$N", centreline_errors(mac2[N], ref...))
end
score!("MAC4 N=64", centreline_errors(simulate(pb, MAC4(64), RK3CN(); tol = 1e-9), ref...; interp = interp3))
for (K, p) in ((4, 4), (8, 4), (4, 6), (8, 6))
    score!("DGSEM K=$K p=$p", dg_centreline_errors(simulate(pb, DGSEM(K, p), RK3CN(); tol = 1e-9), ref...))
end

write_csv(joinpath(OUT, "cavity_re100_deviations.csv"),
          ["Largest deviation of the centreline profiles from Ghia et al. (1982) at Re = 100",
           "MAC2 interpolated linearly, MAC4 cubically, the DGSEM by its polynomials"],
          ["solution", "u", "v"], labels, eu, ev)
p = profiles(mac2[128])
write_csv(joinpath(OUT, "cavity_re100_u.csv"), ["u on x = 0.5, MAC2 on 128 x 128 cells, walls included"],
          ["y", "u"], p.ys, p.us)
write_csv(joinpath(OUT, "cavity_re100_v.csv"), ["v on y = 0.5, MAC2 on 128 x 128 cells, walls included"],
          ["x", "v"], p.xs, p.vs)
copy_reference(OUT, "lid_driven_cavity", "ghia_re100_u.csv", "ghia_re100_u.csv", SOURCE_U)
copy_reference(OUT, "lid_driven_cavity", "ghia_re100_v.csv", "ghia_re100_v.csv", SOURCE_V)
