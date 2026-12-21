# The lid-driven cavity filled with a Bingham plastic at Re = 1000, Bn = 10, as the package's
# example non_newtonian_cavity/syrakos_re1000.jl runs it: Papanastasiou's regularization with
# M = 400, MAC2 with central convection and RK3CN on N = 64, 128 and 256 cells, each run to a
# steady state (about 4 minutes).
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
const SOURCE = "Syrakos, Georgiou & Alexandrou (2014), J. Non-Newtonian Fluid Mech. 208-209, 88-107, " *
               "Table 2: u on x = 0.5 at Re = 1000 and Bn = 10 on their 2048 x 2048 grid"

y = reference("syrakos2014_re1000_bn10.csv")[1]
inside = filter(yi -> 0 < yi < 1, y)
sols = Dict(N => solve(bingham_cavity(1000, 10), N) for N in NS)
write_csv(joinpath(OUT, "bingham_re1000.csv"),
          ["u on x = 0.5 at Re = 1000, Bn = 10, MAC2 on N x N cells with M = 400, interpolated with cubics",
           "through the four nearest points at Syrakos et al.'s heights"],
          ["y", "u64", "u128", "u256"], inside, (centreline_u(sols[N], inside; interp = interp3) for N in NS)...)
norms = [l1_norms(sols[N]) for N in NS]
write_csv(joinpath(OUT, "bingham_re1000_norms.csv"),
          ["The averages of |u| and |v| over the cells (Syrakos et al.'s L1 norms; theirs, on 2048 x 2048,",
           "are 5.555e-2 and 3.260e-2: their Table 1)"],
          ["N", "u", "v"], collect(NS), getfield.(norms, :u), getfield.(norms, :v))
copy_reference(OUT, "non_newtonian_cavity", "syrakos2014_re1000_bn10.csv", "syrakos2014_re1000_bn10.csv", SOURCE)
write_field(joinpath(OUT, "bingham_re1000_field.csv"), sols[last(NS)], 1000, 10)
