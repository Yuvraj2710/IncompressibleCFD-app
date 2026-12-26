# The self-similar plane mixing layer and plane jet with the k-ε model, Wilcox's k-ω, Menter's SST and
# Spalart–Allmaras, as the package's example free_shear_flows/spreading.jl solves them, against the
# spreading rates NASA TM 110446 (Bardina, Huang & Coakley 1997) recommends and its own similarity
# solutions: the spreading rates on 801 to 6401 nodes, their sensitivity to the free streams' eddy
# viscosity on 3201, and the profiles on 3201 (about 3 minutes).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "free_shear_flows", "helpers.jl"))

const MODELS = (("k-epsilon", KEpsilon()), ("k-omega", KOmega()), ("SST", KOmegaSST()),
                ("Spalart-Allmaras", SpalartAllmaras()))
const FLOWS = (MIXING_LAYER, PLANE_JET)
const NODES = (801, 1601, 3201, 6401)
const FREESTREAM = (1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3)
#: Every how many of the 3201 nodes a profile keeps.
const EVERY = 8

rates = (flow = String[], model = String[], n = Int[], rate = Float64[], steps = Int[], residual = Float64[])
free = (flow = String[], model = String[], N_inf = Float64[], rate = Float64[])
profiles = (flow = String[], model = String[], eta = Float64[], U = Float64[], Nt = Float64[])
for flow in FLOWS, (name, model) in MODELS
    for n in NODES
        s = similarity(model, flow; n)
        push!(rates.flow, flow.name); push!(rates.model, name); push!(rates.n, n)
        push!(rates.rate, spreading_rate(s, flow)); push!(rates.steps, s.iters); push!(rates.residual, s.residual)
        if n == 3201
            # The mixing layer's profiles centred where U = 1/2, as the TM plots them with the data
            shift = flow === PLANE_JET ? 0.0 : interp1(s.U, s.η, 0.5)
            keep = 1:EVERY:n
            append!(profiles.flow, fill(flow.name, length(keep))); append!(profiles.model, fill(name, length(keep)))
            append!(profiles.eta, s.η[keep] .- shift); append!(profiles.U, s.U[keep]); append!(profiles.Nt, s.Nt[keep])
        end
    end
    for N∞ in FREESTREAM
        s = similarity(model, flow; n = 3201, N∞)
        push!(free.flow, flow.name); push!(free.model, name); push!(free.N_inf, N∞)
        push!(free.rate, s.residual < 1e-10 ? spreading_rate(s, flow) : NaN)
    end
end

write_csv(joinpath(OUT, "free_shear_flows.csv"),
          ["The self-similar mixing layer and plane jet: each model's spreading rate on n nodes, the pseudo-time",
           "steps and the residual; across the mixing layer the distance between (U/U1)^2 = 0.9 and 0.1, across",
           "the jet the height where U/U_c = 1/2"],
          ["flow", "model", "n", "rate", "steps", "residual"], rates...)
write_csv(joinpath(OUT, "free_shear_flows_freestream.csv"),
          ["The spreading rates on 3201 nodes with the free streams' eddy viscosity N_inf, k staying at 1e-6;",
           "NaN where the run does not converge"],
          ["flow", "model", "N_inf", "rate"], free...)
write_csv(joinpath(OUT, "free_shear_flows_profiles.csv"),
          ["The velocity U, over U1 or U_c, and the eddy viscosity Nt = nu_t/(U x) against eta = y/x on 3201",
           "nodes, every $(EVERY)th; the mixing layer's centred where U = 1/2"],
          ["flow", "model", "eta", "U", "Nt"], profiles...)
tm = TM_RATES
write_csv(joinpath(OUT, "free_shear_flows_references.csv"),
          ["Bardina, Huang & Coakley (1997), NASA TM 110446: the measured spreading rates it recommends, the",
           "mixing layer's 0.115 +- 10%, and those of its similarity solutions; its k-omega is Wilcox's of 1988,",
           "over its range of the free streams' eddy viscosity"],
          ["flow", "source", "low", "high"],
          repeat(["mixing layer", "plane jet"]; inner = 5),
          repeat(["measured", "TM k-epsilon", "TM k-omega (1988)", "TM SST", "TM Spalart-Allmaras"], 2),
          [0.9 * MEASURED.mixing_layer, tm.mixing_layer.kε, 0.068, tm.mixing_layer.sst, tm.mixing_layer.sa,
           MEASURED.plane_jet[1], tm.plane_jet.kε, 0.092, tm.plane_jet.sst, tm.plane_jet.sa],
          [1.1 * MEASURED.mixing_layer, tm.mixing_layer.kε, 0.143, tm.mixing_layer.sst, tm.mixing_layer.sa,
           MEASURED.plane_jet[2], tm.plane_jet.kε, 0.132, tm.plane_jet.sst, tm.plane_jet.sa])
copy_reference(OUT, "free_shear_flows", "liepmann_laufer_mixing_layer.csv", "liepmann_laufer_mixing_layer.csv",
               "Liepmann & Laufer (1947), NACA TN-1257: u/U1 against y/x across the mixing layer, as NASA TM 110446 lists them")
copy_reference(OUT, "free_shear_flows", "bradbury_plane_jet.csv", "bradbury_plane_jet.csv",
               "Bradbury (1965), J. Fluid Mech. 23, 31-64: u/U_c against y/x across the plane jet, as NASA TM 110446 lists them")
