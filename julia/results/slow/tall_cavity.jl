# The 8:1 tall cavity of Christon, Gresho & Sutton (2002) at Ra = 3.4 × 10⁵, as the package's example
# tall_cavity/christon.jl runs it on the DGSEM: 4 × 32 elements of degree 6, from rest to t = 1200 at
# the default step, probed after every step (about 10 minutes). The flow oscillates; over the last
# 200 time units, each quantity's mean, peak-to-valley amplitude and period. The example's MAC2 on
# 128 × 1024 cells takes one to two hours.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "tall_cavity", "helpers.jl"))

const TEND, WINDOW = 1200.0, 200.0
const NAMES = (u1 = "u1", θ1 = "theta1", ψ1 = "psi1", ω1 = "omega1", ΔP14 = "dP14", nu = "Nu", û = "u_hat",
               ω̂ = "omega_hat")

h = history(DGSEM(4, 32, 6); tend = TEND)
k = findall(>=(TEND - WINDOW), h.t)
found = [(string(NAMES[q]), oscillation(h.t, getfield(h, q), k)) for q in keys(NAMES)]
write_csv(joinpath(OUT, "tall_cavity.csv"),
          ["The tall cavity on the DGSEM's 4 x 32 elements of degree 6, over t = 1000 to 1200: each quantity's",
           "mean, peak-to-valley amplitude and period. Point 1 is at (0.181, 7.37), point 4 at (0.819, 7.37)"],
          ["quantity", "mean", "amplitude", "period"], first.(found), [o.mean for (_, o) in found],
          [o.amplitude for (_, o) in found], [o.period for (_, o) in found])
refs = [[(string(NAMES[q]), "Xin & Le Quéré", v...) for (q, v) in pairs(XIN_LE_QUERE) if q != :period];
        [(string(NAMES[q]), "workshop", v...) for (q, v) in pairs(WORKSHOP)]]
write_csv(joinpath(OUT, "tall_cavity_references.csv"),
          ["Christon, Gresho & Sutton (2002), Int. J. Numer. Methods Fluids 40, 953-980: Xin & Le Quéré's",
           "Chebyshev solution (Table III, No. 31; period 3.4115) and the workshop's averages (Table IV)"],
          ["quantity", "source", "mean", "amplitude"], getindex.(refs, 1), getindex.(refs, 2), getindex.(refs, 3),
          getindex.(refs, 4))
# θ₁ over the run, at about one sample per time unit, and over the last 20 time units at every step
every = max(1, round(Int, length(h.t) / TEND))
last20 = findall(>=(TEND - 20), h.t)
write_csv(joinpath(OUT, "tall_cavity_history.csv"),
          ["The temperature at point 1, theta1, over the run at about one sample per time unit, and over the",
           "last 20 time units at every step"],
          ["series", "t", "theta1"], [fill("run", length(1:every:length(h.t))); fill("last 20", length(last20))],
          [h.t[1:every:end]; h.t[last20]], [h.θ1[1:every:end]; h.θ1[last20]])
