# The capillary wave, as the package's example capillary_wave/capillary_wave.jl runs it: a wave of
# wavelength 1 and amplitude 0.01 between two fluids of density 1 and viscosity 1/√3000, told apart by
# a phase field, on N × 3N cells for N = 32 to 256, its interface 2ε wide for ε = 2h, with RK3CN from
# rest to τ = ω₀t = 25; and Prosperetti's (1981) solution (about 20 minutes).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "capillary_wave", "helpers.jl"))
# One BLAS thread, as the package's examples take: runs side by side otherwise hold each other up
IncompressibleCFD.LinearAlgebra.BLAS.set_num_threads(1)

rows, hN, hτ, ha = [], Int[], Float64[], Float64[]
for N in (32, 64, 128, 256)
    pb, s, τs, as, e = run_wave(N)
    push!(rows, (N, pb.scalars.φ.cahn_hilliard.width, s.iters, e))
    # The amplitude at some 250 of the run's steps, the last with them
    kept = unique(round.(Int, range(1, length(τs), length = 251)))
    append!(hN, fill(N, length(kept))); append!(hτ, τs[kept]); append!(ha, as[kept] ./ pb.a0)
end
column(k) = getindex.(rows, k)
write_csv(joinpath(OUT, "capillary_wave.csv"),
          ["The capillary wave on N x 3N cells: the interface's width epsilon, the steps to tau = 25, and the",
           "largest difference of the amplitude from Prosperetti's (1981) over the run, in units of a_0"],
          ["N", "epsilon", "steps", "error"], (column(k) for k in 1:4)...)
write_csv(joinpath(OUT, "capillary_wave_history.csv"),
          ["The wave's amplitude, in units of a_0, against tau = omega_0 t"], ["N", "tau", "amplitude"], hN, hτ, ha)
pb = wave(32)
τ = range(0, 25, length = 501)
write_csv(joinpath(OUT, "prosperetti1981.csv"),
          ["Prosperetti (1981), Phys. Fluids 24, 1217-1223: the amplitude of a small wave between two unbounded",
           "fluids of the same density and viscosity, in units of a_0, against tau = omega_0 t, worked out from",
           "his solution as Denner (2016), arXiv:1607.08266, eqs. (12) and (13), gives it"],
          ["tau", "amplitude"], τ, [prosperetti(t / IncompressibleCFD.capillary_frequency(pb), pb) / pb.a0 for t in τ])
