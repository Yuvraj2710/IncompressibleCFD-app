# The seven flows with exact solutions of the package's example exact_solutions/convergence.jl, from
# the exact solution at t = 0, transient ones to a fixed time and steady ones to the discretization's
# steady state: the largest velocity and pressure errors (L∞, the pressure's mean removed), and with
# an inflow the pressure's a quarter of the shorter side away from every corner. MAC2 with central
# convection and RK3CN on n = 16 to 128, and with van Leer on the flows the example runs it on, and
# AB2 on the periodic vortex; the DGSEM of degree 3 and 4 on n = 4 to 16, in a quarter of MAC2's steps.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "exact_solutions", "helpers.jl"))

const NS = (16, 32, 64, 128)
# The flow's name without its comma: "Kovasznay, Re = 40" is "Kovasznay (Re = 40)"
label(f) = occursin(", ", f.name) ? replace(f.name, ", " => " (") * ")" : f.name

rows = []
record(solution, f, r) = append!(rows, [(solution, label(f), n, r.eu[k], r.ep[k], r.ea[k]) for (k, n) in enumerate(r.ns)])
for f in FLOWS
    record("MAC2 central", f, convergence(f, NS))
end
record("MAC2 AB2", flow("Taylor–Green, periodic"), convergence(flow("Taylor–Green, periodic"), NS; ts = AB2()))
for name in ("Taylor–Green, free-slip walls", "Taylor–Green, periodic", "Poiseuille, inflow and outflow",
             "Kovasznay, Re = 40")
    record("MAC2 van Leer", flow(name), convergence(flow(name), NS; scheme = VanLeer()))
end
for p in (3, 4), f in FLOWS
    record("DGSEM p=$p", f, convergence(f, (4, 8, 16); make = (nx, ny) -> DGSEM(nx, ny, p), substeps = 4))
end
write_csv(joinpath(OUT, "exact_solutions.csv"),
          ["The largest velocity and pressure errors (L-infinity) of the flows with exact solutions, n being",
           "the cells (MAC2) or elements (DGSEM) across a side of length 1 (or pi, or 2 pi); with an inflow,",
           "the pressure's a quarter of the shorter side away from every corner too (NaN without one)"],
          ["solution", "flow", "n", "velocity", "pressure", "pressure_away"], getindex.(rows, 1),
          getindex.(rows, 2), getindex.(rows, 3), getindex.(rows, 4), getindex.(rows, 5), getindex.(rows, 6))
