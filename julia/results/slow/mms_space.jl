# The order in space against the package's manufactured solutions, as its studies/mms.jl and
# studies/dgsem_mms.jl find it: the largest velocity and pressure errors (L∞, the pressure's mean
# removed) of the steady flow, with RK3CN. The default solution at Re = 100 on MAC2 with central and
# van Leer convection; the generic one, symmetric about no wall and with a pressure gradient across
# them, at Re = 10 on MAC4, MAC2 and the DGSEM of degree 2, 3 and 4.
include(joinpath(@__DIR__, "..", "common.jl"))

const NS = (16, 32, 64, 128)
default, generic = ManufacturedSolution(), ManufacturedSolution(Re = 10.0, generic = true)
runs = [("MAC2 central", "default", default, n -> MAC2(n; scheme = Central()), NS),
        ("MAC2 van Leer", "default", default, n -> MAC2(n; scheme = VanLeer()), NS),
        ("MAC4", "generic", generic, n -> MAC4(n), (8, NS...)),
        ("MAC2 central", "generic", generic, n -> MAC2(n), NS),
        (("DGSEM p=$p", "generic", generic, K -> DGSEM(K, p), (4, 8, 16, 32)) for p in (2, 3, 4))...]
rows = []
for (solution, flow, pb, make, ns) in runs
    r = mms_convergence(make, ns; pb)
    append!(rows, [(solution, flow, n, eu, ep) for (n, eu, ep) in zip(r.ns, r.eu, r.ep)])
end
write_csv(joinpath(OUT, "mms_space.csv"),
          ["The largest velocity and pressure errors (L-infinity) of the steady manufactured flow against",
           "the cells (MAC2, MAC4) or elements (DGSEM) across the unit square, with RK3CN: the default",
           "solution at Re = 100 and the generic one at Re = 10"],
          ["solution", "flow", "n", "velocity", "pressure"], getindex.(rows, 1), getindex.(rows, 2),
          getindex.(rows, 3), getindex.(rows, 4), getindex.(rows, 5))
