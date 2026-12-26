# The turbulent channel with the k-ε model and wall functions, as the package's example
# turbulent_channel/channel.jl runs it: Re_τ ≈ 1000, 2000 and 5200 on 4 × Ny cells, the centres of
# those next to the walls near y⁺ = 100, 50 and 30, each with RK3CN to a residual of 1e-8, against
# Lee & Moser's (2015) DNS and Dean's (1978) correlation (about 2 minutes).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "turbulent_channel", "helpers.jl"))

const SOURCE = "Lee & Moser (2015), J. Fluid Mech. 774, 395-415"

retau, Ny, ypp, Ub, dev = Float64[], Int[], Float64[], Float64[], Float64[]
pre, pyp, pU = Float64[], Float64[], Float64[]
for case in DNS
    ref = reference(case.file)
    for yp in (100, 50, 30)
        n = 2round(Int, case.Re_τ / 2yp)              # even, so the centreline is a grid line
        s = channel_run(case.Re_τ, n)
        y, u = profile(s.state)
        lower = 1:n÷2
        push!(retau, case.Re_τ); push!(Ny, n); push!(ypp, case.Re_τ / n); push!(Ub, bulk(s.state))
        push!(dev, maximum(abs(u[j] / dns_velocity(ref, case.Re_τ * y[j]) - 1) for j in lower))
        if yp == 50
            append!(pre, fill(case.Re_τ, length(lower))); append!(pyp, case.Re_τ .* y[lower])
            append!(pU, u[lower])
        end
    end
end

write_csv(joinpath(OUT, "turbulent_channel_wall.csv"),
          ["The turbulent channel with the k-epsilon model and wall functions on 4 x Ny cells: the first",
           "centres' y+, the bulk velocity U_b+ and the largest relative deviation of U+ from the DNS over the",
           "cells from the wall to the centreline"],
          ["Re_tau", "Ny", "y_plus_p", "Ub", "max_deviation"], retau, Ny, ypp, Ub, dev)
write_csv(joinpath(OUT, "turbulent_channel_wall_profiles.csv"),
          ["U+ at the cell centres from the wall to the centreline, the first centres near y+ = 50"],
          ["Re_tau", "y_plus", "U_plus"], pre, pyp, pU)
write_csv(joinpath(OUT, "turbulent_channel_wall_references.csv"),
          ["$SOURCE: the DNS's bulk velocity U_b+ = 1/u_tau, U_b being 1; and Dean (1978), J. Fluids Eng.",
           "100, 215-223: U_b+ from his correlation C_f = 0.073 Re_m^(-1/4)"],
          ["Re_tau", "Ub_dns", "Ub_dean"], [c.Re_τ for c in DNS], [c.Ub for c in DNS],
          [dean_bulk(c.Re_τ) for c in DNS])
for case in DNS
    copy_reference(OUT, "turbulent_channel", case.file, case.file, "$SOURCE: U+ at Re_tau = $(case.Re_τ)")
end
