# Runs result scripts and writes their results into data/, with what wrote each in its manifest:
#   julia --project=julia julia/results/run.jl fast        the fast scripts
#   julia --project=julia julia/results/run.jl slow        the slow ones, by hand
#   julia --project=julia julia/results/run.jl fast/x.jl   one script
# Several runs may go at once, each with its own scripts.
include(joinpath(@__DIR__, "common.jl"))
using FileWatching.Pidfile: mkpidlock

function record(script)
    out = mktempdir()
    @info "Running" script
    t = @elapsed run_script(script, out)
    written = readdir(out)
    isempty(written) && error("$script wrote no result")
    # Runs of other scripts may finish at the same time: one updates the manifest at a time
    mkpidlock(joinpath(DATA, ".manifest.lock")) do
        save(script, out, written)
    end
    println(rpad(script, 28), join(written, ", "), " in ", round(t, digits = 1), " s")
end

function save(script, out, written)
    path = joinpath(DATA, MANIFEST)
    manifest = isfile(path) ? TOML.parsefile(path) : Dict{String, Any}()
    for (file, entry) in collect(manifest)               # the script's results from an earlier run
        entry["script"] == script || continue
        delete!(manifest, file)
        rm(joinpath(DATA, file); force = true)
    end
    for file in written
        haskey(manifest, file) && error("$file is written by $(manifest[file]["script"]) too")
        cp(joinpath(out, file), joinpath(DATA, file); force = true)
        manifest[file] = Dict("script" => script, "sources_sha256" => sources_sha256(script),
                              "package_version" => package_version())
    end
    open(io -> TOML.print(io, manifest; sorted = true), path, "w")
end

mkpath(DATA)
targets = isempty(ARGS) ? ["fast"] : ARGS
for target in targets
    foreach(record, target in ("fast", "slow") ? scripts(target) : [target])
end
