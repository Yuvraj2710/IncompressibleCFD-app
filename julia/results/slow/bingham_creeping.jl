# The lid-driven cavity filled with a Bingham plastic in creeping flow (Re = 0) at Bn = 2, as the
# package's example non_newtonian_cavity/syrakos_creeping.jl runs it: Papanastasiou's
# regularization with M = 400, MAC2 with central convection and RK3CN on N = 64, 128 and 256
# cells, each run to a steady state, then on 256 cells with M = 200 and 100 (about a minute).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "non_newtonian_cavity", "helpers.jl"))

# A field on N x N cells averaged over blocks of them, to 64 x 64.
function coarse(A, n = 64)
    k = size(A, 1) ÷ n
    return [sum(A[(i-1)*k+1:i*k, (j-1)*k+1:j*k]) / k^2 for i in 1:n, j in 1:n]
end

# log10 of the stress over the yield stress on the finest grid, averaged over blocks of cells: at
# most 0 where the plastic is unyielded, as Syrakos et al. draw it.
function write_field(path, s, Re, Bn)
    r = coarse(log10.(stress_over_yield(s, Re, Bn)))
    I = vec(CartesianIndices(r))
    write_csv(path, ["log10 of the stress over the yield stress on 256 x 256 cells, averaged over 4 x 4 of",
                     "them: at most 0 where the plastic is unyielded"],
              ["x", "y", "log10_stress"], [(i[1] - 0.5) / 64 for i in I], [(i[2] - 0.5) / 64 for i in I], r[I])
end

const NS = (64, 128, 256)
const SOURCE = "Syrakos, Georgiou & Alexandrou (2013), J. Non-Newtonian Fluid Mech. 195, 19-31, Table 1: " *
               "u on x = 0.5 in creeping flow at Bn = 2"

y = reference("syrakos2013_bn2.csv")[1]
inside = filter(yi -> 0 < yi < 1, y)
sols = Dict(N => solve(bingham_cavity(0, 2), N) for N in NS)
regularized = Dict(M => solve(bingham_cavity(0, 2; M), last(NS)) for M in (200, 100))
u(s) = centreline_u(s, inside)                 # linearly, as Syrakos et al. interpolate
write_csv(joinpath(OUT, "bingham_creeping.csv"),
          ["u on x = 0.5 in creeping flow at Bn = 2, MAC2 on N x N cells with M = 400, and on 256 x 256 with",
           "M = 200 and 100, interpolated linearly between the faces at Syrakos et al.'s heights"],
          ["y", "u64", "u128", "u256", "u256_M200", "u256_M100"],
          inside, (u(sols[N]) for N in NS)..., u(regularized[200]), u(regularized[100]))
copy_reference(OUT, "non_newtonian_cavity", "syrakos2013_bn2.csv", "syrakos2013_bn2.csv", SOURCE)
write_field(joinpath(OUT, "bingham_creeping_field.csv"), sols[last(NS)], 0, 2)
