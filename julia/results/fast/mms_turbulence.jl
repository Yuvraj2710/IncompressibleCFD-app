# The order in space with each turbulence model against the package's manufactured_turbulence, as its
# tests find it: MAC2 from the exact state to t = 0.5 with RK3CN on 16, 32 and 64 cells across the unit
# square, the largest errors (L∞) of the velocity, the pressure (its mean removed) and each of the
# model's fields, without a scalar and with a buoyant one, whose errors it adds. The k-ε model's
# solution without a scalar is the generic manufactured flow at Re = 100; the others', and every one
# with a scalar, the channel at Re = 100.
include(joinpath(@__DIR__, "..", "common.jl"))

const NS = (16, 32, 64)
const MODELS = (("k-epsilon", KEpsilon()), ("Launder-Sharma", LaunderSharmaKEpsilon()), ("Chien", ChienKEpsilon()),
                ("k-omega", KOmega()), ("SST", KOmegaSST()), ("Spalart-Allmaras", SpalartAllmaras()))
const FIELDS = Dict(:k => "k", :ε => "epsilon", :ω => "omega", :ν̃ => "nu_tilde", :c => "c")
const BUOYANCY = Buoyancy(expansion = 2.0, gravity = (0.6, -0.8), reference = 0.3)

rows = (model = String[], scalar = String[], n = Int[], field = String[], error = Float64[])
function record!(model, scalar, ns, field, errors)
    for (n, e) in zip(ns, errors)
        push!(rows.model, model); push!(rows.scalar, scalar); push!(rows.n, n); push!(rows.field, field)
        push!(rows.error, e)
    end
end
for (name, model) in MODELS, (scalar, buoyancy) in (("none", nothing), ("buoyant", BUOYANCY))
    pb = manufactured_turbulence(; model, buoyancy)
    r = mms_convergence(n -> MAC2(n), NS; pb, tend = 0.5)
    record!(name, scalar, r.ns, "velocity", r.eu)
    record!(name, scalar, r.ns, "pressure", r.ep)
    foreach(f -> record!(name, scalar, r.ns, FIELDS[f], r.et[f]), keys(r.et))
    foreach(f -> record!(name, scalar, r.ns, FIELDS[f], r.ec[f]), keys(r.ec))
end

write_csv(joinpath(OUT, "mms_turbulence.csv"),
          ["The largest errors (L-infinity) of manufactured_turbulence with each model on MAC2, from the exact",
           "state to t = 0.5 with RK3CN, against the cells across the unit square: the velocity, the pressure",
           "(its mean removed) and each of the model's fields, without a scalar and with a buoyant one, c"],
          ["model", "scalar", "n", "field", "error"], rows...)
