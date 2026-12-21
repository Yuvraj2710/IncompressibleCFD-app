# The lid-driven cavity at Re = 1000 against Botella & Peyret (1998), as the package's example
# lid_driven_cavity/botella_re1000.jl runs it: MAC2 with van Leer convection on N = 64-256 cells,
# each run to a steady state. Their Chebyshev solution is accurate to about seven digits, so the
# deviation from it is the error of the discretization.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "lid_driven_cavity", "helpers.jl"))

const NS = (64, 128, 256)
const SOURCE_U = "Botella & Peyret (1998), Comput. Fluids 27, 421-433, Table 9: u on x = 0.5"
const SOURCE_V = "Botella & Peyret (1998), Comput. Fluids 27, 421-433, Table 10: v on y = 0.5"

ref = (reference("botella_re1000_u.csv"), reference("botella_re1000_v.csv"))
sols = Dict(N => simulate(LidDrivenCavity(Re = 1000.0), MAC2(N; scheme = VanLeer()), RK3CN(); tol = 1e-6)
            for N in NS)
errors = [centreline_errors(sols[N], ref...) for N in NS]
extrema_of(s) = (extremum(s.yu, s.u_cl, argmin), extremum(s.xv, s.v_cl, argmax), extremum(s.xv, s.v_cl, argmin))
ext = [extrema_of(sols[N]) for N in NS]

write_csv(joinpath(OUT, "cavity_re1000_errors.csv"),
          ["Largest error of the centreline profiles against Botella & Peyret (1998) at Re = 1000",
           "MAC2 with van Leer convection, interpolated linearly; the extrema of the sampled centrelines"],
          ["N", "u", "v", "umin", "umin_y", "vmax", "vmax_x", "vmin", "vmin_x"],
          collect(NS), getfield.(errors, :u), getfield.(errors, :v),
          [e[1][1] for e in ext], [e[1][2] for e in ext], [e[2][1] for e in ext],
          [e[2][2] for e in ext], [e[3][1] for e in ext], [e[3][2] for e in ext])
write_csv(joinpath(OUT, "cavity_re1000_extrema.csv"),
          ["Centreline extrema at Re = 1000 from Papadopoulos's benchmark (acenumerics.com), which",
           "agrees with Botella & Peyret (1998) to about 1e-7"],
          ["umin", "umin_y", "vmax", "vmax_x", "vmin", "vmin_x"],
          [REF_UMIN[1]], [REF_UMIN[2]], [REF_VMAX[1]], [REF_VMAX[2]], [REF_VMIN[1]], [REF_VMIN[2]])
p = profiles(sols[last(NS)])
write_csv(joinpath(OUT, "cavity_re1000_u.csv"), ["u on x = 0.5, MAC2 on 256 x 256 cells, walls included"],
          ["y", "u"], p.ys, p.us)
write_csv(joinpath(OUT, "cavity_re1000_v.csv"), ["v on y = 0.5, MAC2 on 256 x 256 cells, walls included"],
          ["x", "v"], p.xs, p.vs)
copy_reference(OUT, "lid_driven_cavity", "botella_re1000_u.csv", "botella_re1000_u.csv", SOURCE_U)
copy_reference(OUT, "lid_driven_cavity", "botella_re1000_v.csv", "botella_re1000_v.csv", SOURCE_V)
