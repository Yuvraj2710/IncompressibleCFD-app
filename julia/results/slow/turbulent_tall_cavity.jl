# Betts & Bokhari's (2000) tall cavity, ERCOFTAC's case 79, at Ra = 0.86 × 10⁶ and 1.43 × 10⁶ with the
# models that resolve the viscous sublayer, as the package's example turbulent_tall_cavity/betts_bokhari.jl
# runs it: MAC2 on 32 × 256 cells clustered toward all four sides, RK3CN with steps of 0.02, from rest
# to a residual of 1e-5 (about 70 minutes). The measurements are licensed CC BY-NC-SA 4.0, so this
# script downloads them into a folder of its own, as the example does, and writes only the runs and
# what the measurements make of them: their peaks of v and θ at mid-width, and the runs' largest
# deviations from them; not the measured profiles themselves.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "turbulent_tall_cavity", "helpers.jl"))
using Downloads

const MODELS = (("Launder-Sharma", LaunderSharmaKEpsilon()), ("Chien", ChienKEpsilon()), ("k-omega", KOmega()),
                ("SST", KOmegaSST()), ("Spalart-Allmaras", SpalartAllmaras()))
const NX = 32
#: Every how many of the 256 rows the hot plate's local Nusselt number keeps.
const EVERY = 2

measured = mktempdir()
for f in data_files()
    Downloads.download(f.url, joinpath(measured, f.file))
end

runs = (case = String[], model = String[], steps = Int[], t = Float64[], residual = Float64[], Nu = Float64[],
        y_plus = Float64[])
heights = (case = String[], model = String[], y_H = Float64[], up = Float64[], down = Float64[], theta_mid = Float64[],
           dv = Float64[], dtheta = Float64[])
peaks = (case = String[], y_H = Float64[], up = Float64[], down = Float64[], theta_mid = Float64[])
profiles = (case = String[], model = String[], y_H = Float64[], x = Float64[], v = Float64[], theta = Float64[])
plate = (case = String[], model = String[], y_H = Float64[], Nu = Float64[])
for case in keys(CASES)
    m = measurements(case, measured)
    for h in HEIGHTS
        p = m.profiles[h]
        push!(peaks.case, string(case)); push!(peaks.y_H, h); push!(peaks.up, maximum(p.v))
        push!(peaks.down, minimum(p.v)); push!(peaks.theta_mid, interpolate(p.xθ, p.θ, 0.5))
    end
    for (name, model) in MODELS
        s, _ = steady(case, model, NX)
        st, pb = s.state, tall_cavity(case; model)
        nu = nusselt(st)
        push!(runs.case, string(case)); push!(runs.model, name); push!(runs.steps, s.iters); push!(runs.t, s.t)
        push!(runs.residual, s.residual); push!(runs.Nu, nu.mean); push!(runs.y_plus, first_yplus(st, pb))
        for h in HEIGHTS
            c = computed_profile(st, h * ASPECT)
            sc = scores(c, m.profiles[h])
            push!(heights.case, string(case)); push!(heights.model, name); push!(heights.y_H, h)
            push!(heights.up, sc.up); push!(heights.down, sc.down); push!(heights.theta_mid, sc.θmid)
            push!(heights.dv, sc.dv); push!(heights.dtheta, sc.dθ)
            n = length(c.x)
            append!(profiles.case, fill(string(case), n)); append!(profiles.model, fill(name, n))
            append!(profiles.y_H, fill(h, n)); append!(profiles.x, c.x); append!(profiles.v, c.v)
            append!(profiles.theta, c.θ)
        end
        g = st.grid
        rows = 1:EVERY:g.Ny
        append!(plate.case, fill(string(case), length(rows))); append!(plate.model, fill(name, length(rows)))
        append!(plate.y_H, [ICFD.cell_at(g.yaxis, j + 1) / ASPECT for j in rows]); append!(plate.Nu, nu.local_[rows])
    end
end

write_csv(joinpath(OUT, "turbulent_tall_cavity.csv"),
          ["Betts & Bokhari's tall cavity on 32 x 256 cells, case lo at Ra = 0.86e6 and hi at 1.43e6: each model's",
           "steps, time and residual, the hot plate's mean Nusselt number, and the largest y+ of the first cells"],
          ["case", "model", "steps", "t", "residual", "Nu", "y_plus"], runs...)
write_csv(joinpath(OUT, "turbulent_tall_cavity_heights.csv"),
          ["At each measured height y/H: the peaks of v on the hot (up) and cold (down) sides, theta at mid-width,",
           "and the largest deviations of v and theta from the measured points, in free-fall units"],
          ["case", "model", "y_H", "up", "down", "theta_mid", "dv", "dtheta"], heights...)
write_csv(joinpath(OUT, "turbulent_tall_cavity_measured_peaks.csv"),
          ["Betts & Bokhari (2000), Int. J. Heat Fluid Flow 21, 675-683, ERCOFTAC case 79 (CC BY-NC-SA 4.0): the",
           "peaks of their measured v and their theta at mid-width at each height, in free-fall units, T_m from the",
           "anti-symmetry; derived from the database's profiles, which are not stored"],
          ["case", "y_H", "up", "down", "theta_mid"], peaks...)
write_csv(joinpath(OUT, "turbulent_tall_cavity_profiles.csv"),
          ["v and theta across the cavity at each measured height, at the cell centres with the walls, x from the",
           "hot plate, in free-fall units"],
          ["case", "model", "y_H", "x", "v", "theta"], profiles...)
write_csv(joinpath(OUT, "turbulent_tall_cavity_nusselt.csv"),
          ["The hot plate's local Nusselt number on every $(EVERY)nd row of cells, at their heights y/H"],
          ["case", "model", "y_H", "Nu"], plate...)
