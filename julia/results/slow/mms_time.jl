# The order in time of each time scheme against the package's transient manufactured solution, whose
# forcing varies in time, as its studies/mms.jl and studies/dgsem_mms.jl find it: to T = 0.5 in
# steps T/n, from the scheme's default step down, against a run in steps 16 times smaller on the
# same discretization, so that the error in space cancels. The errors are the largest of the first
# velocity component (L∞). RK3CN is also run on a grid twice as fine, where its steps are half as
# large and its second order shows.
include(joinpath(@__DIR__, "..", "common.jl"))

const SCHEMES = (Euler(), AB2(), RK3(), RK3CN())
runs = [(("MAC2 N=16", MAC2(16), SCHEMES), ("MAC2 N=32", MAC2(32), (RK3CN(),)),
         ("MAC4 N=16", MAC4(16), SCHEMES), ("DGSEM K=4 p=3", DGSEM(4, 3), SCHEMES),
         ("DGSEM K=8 p=3", DGSEM(8, 3), (RK3CN(),)))...]
rows = []
for (solution, d, schemes) in runs, ts in schemes
    r = mms_temporal_order(d, ts)
    append!(rows, [(solution, string(nameof(typeof(ts))), n, 0.5 / n, e) for (n, e) in zip(r.ns, r.e)])
end
write_csv(joinpath(OUT, "mms_time.csv"),
          ["The largest error of the first velocity component (L-infinity) at T = 0.5 of the transient",
           "manufactured flow, in n steps of dt = T/n, against steps 16 times smaller"],
          ["solution", "scheme", "n", "dt", "velocity"], getindex.(rows, 1), getindex.(rows, 2),
          getindex.(rows, 3), getindex.(rows, 4), getindex.(rows, 5))
