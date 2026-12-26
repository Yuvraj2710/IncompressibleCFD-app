# Checks the committed results are current, as CI does: julia --project=julia julia/results/check.jl
# [data folder]. Each was written by its script and common.jl as they stand, a fast one by the
# package's version and a slow one by it or an earlier one, which a slow result, hours long, may
# keep while its script does not change; every script has results and every result its script; and
# the fast scripts, run again, write the committed results to within rounding. Exits 1 on a failure.
include(joinpath(@__DIR__, "common.jl"))

data = isempty(ARGS) ? DATA : abspath(ARGS[1])
failures = String[]
fail(message) = (push!(failures, message); println("FAIL  ", message))

path = joinpath(data, MANIFEST)
manifest = isfile(path) ? TOML.parsefile(path) : (fail("no $path"); Dict{String, Any}())
for (file, entry) in sort(collect(manifest); by = first)
    script = entry["script"]
    if !isfile(joinpath(RESULTS, script))
        fail("$file: its script $script is gone")
    elseif entry["sources_sha256"] != sources_sha256(script)
        fail("$file: $script, or common.jl, has changed since it was written")
    end
    written, installed = VersionNumber(entry["package_version"]), VersionNumber(package_version())
    if startswith(script, "fast/")
        written == installed || fail("$file: written by the package's version $written, not $installed")
    else
        written <= installed || fail("$file: written by the package's version $written, later than $installed")
    end
    isfile(joinpath(data, file)) || fail("$file: missing")
end
# The API's dump (julia/dump_api.jl) lives in data/ too, and is checked on its own
for file in readdir(data)
    file in (MANIFEST, "api.json") || haskey(manifest, file) || fail("$file: in no script's results")
end
for script in scripts()
    any(entry["script"] == script for entry in values(manifest)) || fail("$script: no results")
end

# Two results agree when their headers and text do, and their numbers to within rounding.
function same(a, b)
    (ha, ra), (hb, rb) = read_csv(a), read_csv(b)
    ha == hb && length(ra) == length(rb) || return false
    near(x::Float64, y::Float64) = isapprox(x, y; rtol = 1e-6, atol = 1e-9) || (isnan(x) && isnan(y))
    near(x, y) = x == y
    return all(length(r) == length(s) && all(near.(r, s)) for (r, s) in zip(ra, rb))
end

for script in scripts("fast")
    out = mktempdir()
    run_script(script, out)
    committed = sort([file for (file, entry) in manifest if entry["script"] == script])
    written = readdir(out)
    written == committed || fail("$script writes $(join(written, ", ")), not $(join(committed, ", "))")
    for file in intersect(written, committed)
        isfile(joinpath(data, file)) || continue
        same(joinpath(out, file), joinpath(data, file)) ? println("ok    ", file) :
            fail("$file: $script writes it otherwise now")
    end
end

isempty(failures) || exit(1)
