# The turbulent channel with the models that resolve the viscous sublayer, as the package's example
# turbulent_channel/low_re.jl runs them: Launder & Sharma's and Chien's low-Reynolds-number k-ε
# models, Wilcox's k-ω, Menter's SST and Spalart–Allmaras, at the Re_τ of the DNS of Moser, Kim &
# Mansour (1999) and Lee & Moser (2015), on 4 × Ny cells clustered at the walls, Ny = 64, 128 and
# 256, each with RK3CN to a residual of 1e-8 (about 10 minutes).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "turbulent_channel", "helpers.jl"))

const MODELS = (("Chien", ChienKEpsilon()), ("Launder-Sharma", LaunderSharmaKEpsilon()),
                ("k-omega", KOmega()), ("SST", KOmegaSST()), ("Spalart-Allmaras", SpalartAllmaras()))
const SOURCES = Dict("Moser, Kim & Mansour (1999)" => "Moser, Kim & Mansour (1999), Phys. Fluids 11, 943-945",
                     "Lee & Moser (2015)" => "Lee & Moser (2015), J. Fluid Mech. 774, 395-415")

retau, names, Ny, y1, Ub = Float64[], String[], Int[], Float64[], Float64[]
pre, pnames, pyp, pU, pk = Float64[], String[], Float64[], Float64[], Float64[]
for case in LOW_RE_DNS, (name, model) in MODELS, n in (64, 128, 256)
    s = low_re_run(model, case.Re_τ, n)
    y, u, k = profile(s.state)
    push!(retau, case.Re_τ); push!(names, name); push!(Ny, n); push!(y1, case.Re_τ * y[1])
    push!(Ub, bulk(s.state))
    if n == 256
        lower = 1:n÷2
        append!(pre, fill(case.Re_τ, length(lower))); append!(pnames, fill(name, length(lower)))
        append!(pyp, case.Re_τ .* y[lower]); append!(pU, u[lower])
        append!(pk, k === nothing ? fill(NaN, length(lower)) : k[lower])
    end
end

write_csv(joinpath(OUT, "turbulent_channel_low_re.csv"),
          ["The turbulent channel with the models that resolve the viscous sublayer on 4 x Ny cells clustered",
           "at the walls, ClusteredSpacing(2.5): the first centres' y+ and the bulk velocity U_b+"],
          ["Re_tau", "model", "Ny", "y_plus_1", "Ub"], retau, names, Ny, y1, Ub)
write_csv(joinpath(OUT, "turbulent_channel_low_re_profiles.csv"),
          ["U+ and k+ at the cell centres from the wall to the centreline on 4 x 256 cells; Spalart-Allmaras",
           "has no k"],
          ["Re_tau", "model", "y_plus", "U_plus", "k_plus"], pre, pnames, pyp, pU, pk)
write_csv(joinpath(OUT, "turbulent_channel_low_re_references.csv"),
          ["The DNS's bulk velocities U_b+: Lee & Moser's (2015) 1/u_tau, U_b being 1, and Moser, Kim &",
           "Mansour's (1999) by the trapezoid rule over all the points of their mean profiles"],
          ["Re_tau", "Ub_dns"], [c.Re_τ for c in LOW_RE_DNS], [c.Ub for c in LOW_RE_DNS])
for case in LOW_RE_DNS
    copy_reference(OUT, "turbulent_channel", case.file, case.file,
                   "$(SOURCES[case.source]): U+ and k+ at Re_tau = $(case.Re_τ)")
end
