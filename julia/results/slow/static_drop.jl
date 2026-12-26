# The static drop, as the package's example static_drop/static_drop.jl runs it: a drop of radius 0.25
# at rest in a unit box with no-slip walls, surface tension 1, on N = 32, 64 and 128 cells a side,
# with RK3CN: as a phase field, its interface 2ε wide for ε = 2h, to a residual of 1e-10, and as a
# volume fraction and a conservative level set to t = 2, their fluids of density 1 or of densities 1
# and 0.1 (about 5 minutes).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "static_drop", "helpers.jl"))
# One BLAS thread, as the package's examples take: runs side by side otherwise hold each other up
IncompressibleCFD.LinearAlgebra.BLAS.set_num_threads(1)

const FLUIDS = ((1.0, nothing), (0.1, TwoFluids(densities = (1.0, 0.1), viscosities = (0.1, 0.01))))

rows, xs, ps, names = [], Float64[], Float64[], String[]
# A run's row, and on 128 cells with equal densities its pressure along y = 1/2 less the corner's:
# the mean of the two rows of cells either side of the line.
function record(method, density, N, s, R, peak)
    st = s.state
    push!(rows, (method, density, N, s.iters, s.t, R, laplace_pressure(st), 1 / R, max_velocity(st), peak))
    N == 128 && density == 1 || return
    P = size(st.P) == size(first(st.C)) ? interior(st.P) : st.P
    append!(names, fill(method, N)); append!(xs, ((1:N) .- 0.5) ./ N)
    append!(ps, (P[:, N÷2] .+ P[:, N÷2+1]) ./ 2 .- P[1, 1])
end
for N in (32, 64, 128)
    _, s, peak = run_drop(N)
    record("phase field", 1.0, N, s, drop_radius(s.state), peak)
end
for (method, level_set) in (("volume of fluid", false), ("level set", true)), (density, fluids) in FLUIDS, N in (32, 64, 128)
    pb, s, peak = run_vof_drop(N; fluids, level_set)
    record(method, density, N, s, pb.R, peak)
end

column(k) = getindex.(rows, k)
write_csv(joinpath(OUT, "static_drop.csv"),
          ["A drop at rest, of density 1 in a fluid of the density given: the steps and the time of the run, the",
           "drop's radius R (the phase field's at the end), the pressure at its centre less the corner's, sigma/R",
           "and the largest velocity component at the end and over the run"],
          ["method", "density", "N", "steps", "t", "radius", "jump", "laplace", "velocity_end", "velocity_run"],
          (column(k) for k in 1:10)...)
write_csv(joinpath(OUT, "static_drop_pressure.csv"),
          ["The pressure along y = 1/2 through the drop's centre less the corner's, on 128 x 128 cells, both",
           "fluids of density 1"],
          ["method", "x", "p"], names, xs, ps)
