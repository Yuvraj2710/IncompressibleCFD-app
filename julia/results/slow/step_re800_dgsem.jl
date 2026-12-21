# Gartling's (1990) backward-facing step at Re = 800 on the DGSEM, as the package's example
# backward_facing_step/gartling_re800.jl runs it: 60 × 4 elements of 0.5 × 0.25 of degree p = 4, 6
# and 8, each run with RK3CN to a residual of 1e-6 (about half an hour in all), and scored from its
# polynomials.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "backward_facing_step", "helpers.jl"))

const DEGREES = (4, 6, 8)

sols = [simulate(BackwardFacingStep(), DGSEM(60, 4, p), RK3CN(); tol = 1e-6) for p in DEGREES]
res = analyse.(sols)
a, b = GARTLING.lower, GARTLING.upper
at_gartling = [(point(s.state, a.x, a.y), point(s.state, b.x, b.y)) for s in sols]

write_csv(joinpath(OUT, "step_re800_dgsem_points.csv"),
          ["The eddies' points and centres, as for MAC2, of the DGSEM on 60 x 4 elements of degree p,",
           "and omega at Gartling's centres, (3.35, -0.20) and (7.40, 0.30)"],
          ["solution", "x1", "x2", "x3", "psi_lower", "x_lower", "y_lower", "omega_lower",
           "psi_upper", "x_upper", "y_upper", "omega_upper", "omega_gartling_lower", "omega_gartling_upper"],
          ["DGSEM p=$p" for p in DEGREES], [r.x1 for r in res], [r.x2 for r in res], [r.x3 for r in res],
          [r.lower.ψ for r in res], [r.lower.x for r in res], [r.lower.y for r in res], [r.lower.ω for r in res],
          [r.upper.ψ for r in res], [r.upper.x for r in res], [r.upper.y for r in res], [r.upper.ω for r in res],
          [l.ω for (l, u) in at_gartling], [u.ω for (l, u) in at_gartling])
