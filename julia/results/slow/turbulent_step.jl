# Driver & Seegmiller's (1985) backward-facing step with the k-ε model and wall functions, as the
# package's example turbulent_backward_step/driver_seegmiller.jl runs it: MAC2 with van Leer's limiter
# and RK3 on three grids, each halving the cells of the one before, to a residual of 1e-5, against
# their measurements as NASA's Turbulence Modeling Resource gives them (about 25 minutes).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "turbulent_backward_step", "helpers.jl"))

const SOURCE = "Driver & Seegmiller (1985), AIAA J. 23, 163-171"
const LEVELS = 0:2

# y⁺ of the centres of the cells on the channel's floor at x/H = −4, from the wall's shear stress, as
# the example finds it.
function first_yplus(st, pb)
    g = st.grid
    c = skin_friction(st, pb)
    k = argmin(abs.(c.x .+ 4))
    uτ = sqrt(abs(c.cf[k]) / 2) * reference_velocity(st, pb)
    j = findfirst(j -> ICFD.cell_at(g.yaxis, j) > 1, 2:g.Ny+1) + 1
    return (ICFD.cell_at(g.yaxis, j) - 1) * uτ / ICFD.viscosity(pb)
end

pb = TurbulentBackwardStep()
data = measured_profiles()
runs = (level = Int[], Nx = Int[], Ny = Int[], y_plus = Float64[], Re_theta = Float64[], cf = Float64[],
        Re_H = Float64[], x_r = Float64[], steps = Int[], residual = Float64[])
devs = Dict(s => Float64[] for s in STATIONS)
profiles = (level = Int[], x = Float64[], y = Float64[], u = Float64[], uv = Float64[])
friction = (level = Int[], x = Float64[], cf = Float64[])
peaks = (level = Int[], x = Float64[], uv = Float64[], y = Float64[], measured = Float64[], y_measured = Float64[])
for level in LEVELS
    d = step_discretization(pb; level)
    s = simulate(pb, d, RK3(); dt = step_dt(level), tol = 1e-5, maxit = 400_000)
    st = s.state
    U = reference_velocity(st, pb)
    c = skin_friction(st, pb)
    push!(runs.level, level); push!(runs.Nx, d.Nx); push!(runs.Ny, d.Ny); push!(runs.y_plus, first_yplus(st, pb))
    push!(runs.Re_theta, momentum_thickness(st, pb).Reθ); push!(runs.cf, interp1(c.x, c.cf, -4.0))
    push!(runs.Re_H, U / ICFD.viscosity(pb)); push!(runs.x_r, reattachment(st, pb)); push!(runs.steps, s.iters)
    push!(runs.residual, s.residual)
    dev = profile_deviations(st, pb, data)
    foreach(x -> push!(devs[x], dev[x].dev), STATIONS)
    # The profiles up to y/H = 4, above which the measurements stop, and the skin friction from
    # x/H = −10 to 40
    for x in STATIONS
        l, τ = u_line(st, pb, x), shear_stress_line(st, pb, x)
        keep = l.y .<= 4
        n = count(keep)
        append!(profiles.level, fill(level, n)); append!(profiles.x, fill(x, n))
        append!(profiles.y, l.y[keep]); append!(profiles.u, l.u[keep] ./ U); append!(profiles.uv, τ.τ[keep])
    end
    keep = -10 .<= c.x .<= 40
    append!(friction.level, fill(level, count(keep))); append!(friction.x, c.x[keep]); append!(friction.cf, c.cf[keep])
    p = stress_peaks(st, pb)
    for x in STATIONS[2:end]
        push!(peaks.level, level); push!(peaks.x, x); push!(peaks.uv, p[x].τ); push!(peaks.y, p[x].y)
        push!(peaks.measured, p[x].measured); push!(peaks.y_measured, p[x].ymeasured)
    end
end

write_csv(joinpath(OUT, "turbulent_step.csv"),
          ["Driver & Seegmiller's step with the k-epsilon model and wall functions on three grids: at x/H = -4",
           "the first cells' y+ over the floor, Re_theta and C_f; Re_H on U_ref; the reattachment x_r; the steps",
           "and the residual; and the largest deviation of u/U_ref from each measured profile, dev_* at x/H"],
          ["level", "Nx", "Ny", "y_plus", "Re_theta", "cf", "Re_H", "x_r", "steps", "residual", "dev_m4", "dev_1",
           "dev_4", "dev_6", "dev_10"],
          runs..., (devs[x] for x in STATIONS)...)
write_csv(joinpath(OUT, "turbulent_step_profiles.csv"),
          ["u/U_ref and the model's Reynolds shear stress -u'v'/U_ref^2 = nu_t du/dy / U_ref^2 at the cell centres",
           "of each station x/H, from the wall to y/H = 4"],
          ["level", "x_H", "y_H", "u", "uv"], profiles...)
write_csv(joinpath(OUT, "turbulent_step_cf.csv"),
          ["The skin friction C_f = tau_w/(U_ref^2/2) on the lower walls, at the walls' nodes from x/H = -10 to 40"],
          ["level", "x_H", "cf"], friction...)
write_csv(joinpath(OUT, "turbulent_step_peaks.csv"),
          ["The peak of -u'v'/U_ref^2 across the shear layer behind the step at each station x/H, the model's and",
           "the measured, with their heights y/H"],
          ["level", "x_H", "uv", "y_H", "measured", "y_measured"], peaks...)
write_csv(joinpath(OUT, "turbulent_step_references.csv"),
          ["$SOURCE: the reattachment by oil-flow interferometry, where the skin friction vanishes, with its",
           "uncertainty, Re_theta at x/H = -4 and Re_H on U_ref, as NASA's Turbulence Modeling Resource gives them"],
          ["quantity", "value", "error"], ["x_r", "Re_theta", "Re_H"], [REATTACHMENT.x, 5000.0, 36000.0],
          [REATTACHMENT.error, NaN, NaN])
copy_reference(OUT, "turbulent_backward_step", "driver_seegmiller_profiles.csv", "driver_seegmiller_profiles.csv",
               "$SOURCE: u/U_ref and u'v'/U_ref^2 at x/H = -4, 1, 4, 6 and 10, from profiles.exp.dat of NASA's TMR")
copy_reference(OUT, "turbulent_backward_step", "driver_seegmiller_cf.csv", "driver_seegmiller_cf.csv",
               "$SOURCE: C_f on the lower wall with its uncertainty, from cf.exp.dat of NASA's TMR")
