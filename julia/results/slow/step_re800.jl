# Gartling's (1990) backward-facing step at Re = 800, as the package's example
# backward_facing_step/gartling_re800.jl runs it: MAC2 with central convection on 30N × N cells,
# N = 16, 32 and 64 across the channel, each run with RK3CN to a residual of 1e-6 (about 20 minutes
# in all). The example's N = 128 takes some 3 hours.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "backward_facing_step", "helpers.jl"))

const NS = (16, 32, 64)
const STATIONS = (3, 7, 15)

sols = Dict(N => simulate(BackwardFacingStep(L = 30.0), MAC2(30N, N), RK3CN(); tol = 1e-6) for N in NS)
res = Dict(N => analyse(sols[N]) for N in NS)

# The eddies' points and centres of each solution, then of the references
point_columns(rs) = ([r.x1 for r in rs], [r.x2 for r in rs], [r.x3 for r in rs],
                     [r.lower.ψ for r in rs], [r.lower.x for r in rs], [r.lower.y for r in rs], [r.lower.ω for r in rs],
                     [r.upper.ψ for r in rs], [r.upper.x for r in rs], [r.upper.y for r in rs], [r.upper.ω for r in rs])
const POINT_HEADER = ["solution", "x1", "x2", "x3", "psi_lower", "x_lower", "y_lower", "omega_lower",
                      "psi_upper", "x_upper", "y_upper", "omega_upper"]
write_csv(joinpath(OUT, "step_re800_points.csv"),
          ["The lower eddy's reattachment x1, the upper eddy's separation x2 and reattachment x3, and",
           "each eddy's centre: psi there, where it is and omega there. MAC2 on 30N x N cells"],
          POINT_HEADER, ["MAC2 N=$N" for N in NS], point_columns([res[N] for N in NS])...)
write_csv(joinpath(OUT, "step_re800_references.csv"),
          ["Gartling (1990), Int. J. Numer. Methods Fluids 11, 953-967, and three independent studies, as",
           "Erturk (2008), Tables 8 and 9, quotes them; NaN where one gives no value"],
          POINT_HEADER, first.(REFERENCES), point_columns(last.(REFERENCES))...)

# The profiles across the channel at Erturk's stations: the finest solution's, and the largest
# deviation of each solution's from his at his 21 points
at(p, y) = (interp1(p.yu, p.u, y), interp1(p.yv, p.v, y))
stations, sizes, eu, ev = Int[], Int[], Float64[], Float64[]
for x0 in STATIONS
    yr, ur, vr = reference("erturk_re800_x$x0.csv")
    for N in NS
        p = profile(sols[N], x0)
        push!(stations, x0); push!(sizes, N)
        push!(eu, maximum(abs(at(p, y)[1] - u) for (y, u) in zip(yr, ur)))
        push!(ev, maximum(abs(at(p, y)[2] - v) for (y, v) in zip(yr, vr)))
    end
    p = profile(sols[last(NS)], x0)
    write_csv(joinpath(OUT, "step_re800_x$(x0)_u.csv"), ["u across the channel at x = $x0, MAC2 on 1920 x 64 cells"],
              ["y", "u"], p.yu, p.u)
    write_csv(joinpath(OUT, "step_re800_x$(x0)_v.csv"), ["v across the channel at x = $x0, MAC2 on 1920 x 64 cells"],
              ["y", "v"], p.yv, p.v)
    copy_reference(OUT, "backward_facing_step", "erturk_re800_x$x0.csv", "erturk_re800_x$x0.csv",
                   "Erturk (2008), Comput. Fluids 37, 633-655, Table $(1 + findfirst(==(x0), STATIONS)): " *
                   "u and v at x = $x0, with an inlet channel of 10 ahead of the step")
end
write_csv(joinpath(OUT, "step_re800_profile_deviations.csv"),
          ["Largest deviation of the profiles from Erturk's (2008) at his 21 points, interpolated linearly"],
          ["x", "N", "u", "v"], stations, sizes, eu, ev)

# The stream function of the finest solution over 0 <= x <= 15, at every fourth vertex
s = sols[last(NS)]
g = s.state.grid
ψ = streamfunction(s.state.U, g.dy)
is, js = 1:4:round(Int, 15 / g.dx) + 1, 1:4:g.Ny + 1
write_csv(joinpath(OUT, "step_re800_streamfunction.csv"),
          ["The stream function of MAC2 on 1920 x 64 cells over 0 <= x <= 15, at every fourth vertex:",
           "zero on the lower wall and 1/2 on the upper"],
          ["x", "y", "psi"], [(i - 1) * g.dx for i in is for j in js], [(j - 1) * g.dy - YSHIFT for i in is for j in js],
          [ψ[i, j] for i in is for j in js])
