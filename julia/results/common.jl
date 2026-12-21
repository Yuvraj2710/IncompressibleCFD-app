# Shared by the result scripts (fast/ and slow/), run.jl and check.jl.
using IncompressibleCFD, SHA, TOML

const APP = normpath(joinpath(@__DIR__, "..", ".."))
const RESULTS = @__DIR__
#: The committed results, and the manifest saying what wrote each.
const DATA = joinpath(APP, "data")
const MANIFEST = "manifest.toml"
#: The package's examples, with their reference data and helpers.
const EXAMPLES = joinpath(pkgdir(IncompressibleCFD), "examples")

# The scripts of the results: the fast ones CI runs again, the slow ones it runs no more.
scripts(speed) = sort([joinpath(speed, f) for f in readdir(joinpath(RESULTS, speed)) if endswith(f, ".jl")])
scripts() = [scripts("fast"); scripts("slow")]

# The SHA-256 of what writes a script's results: this file, then the script.
sources_sha256(script) = bytes2hex(sha256([read(joinpath(RESULTS, "common.jl")); read(joinpath(RESULTS, script))]))
package_version() = string(pkgversion(IncompressibleCFD))

# Writes a CSV file, its comment lines first (each after a #), then the header and the rows. Numbers
# are written to 10 significant digits, integers as they are, text as it is: it holds no comma.
function write_csv(path, comments, header, columns...)
    all(length(c) == length(columns[1]) for c in columns) || error("$path: columns of different lengths")
    cell(x::Integer) = string(x)
    cell(x::Real) = string(round(Float64(x), sigdigits = 10))
    cell(x) = (s = string(x); occursin(',', s) && error("$path: a comma in $s"); s)
    open(path, "w") do io
        foreach(c -> println(io, "# ", c), comments)
        println(io, join(header, ","))
        for row in zip(columns...)
            println(io, join(cell.(row), ","))
        end
    end
end

# A reference table of the package's examples, copied with its source.
function copy_reference(out, example, file, name, source)
    lines = filter(l -> !startswith(l, '#'), readlines(joinpath(EXAMPLES, example, "data", file)))
    open(joinpath(out, name), "w") do io
        println(io, "# ", source)
        foreach(l -> println(io, l), lines)
    end
end

# The rows of a CSV file written by write_csv: the header, and each row's cells, numbers parsed.
function read_csv(path)
    lines = filter(l -> !isempty(l) && !startswith(l, '#'), readlines(path))
    parse_cell(s) = something(tryparse(Float64, s), s)
    return split(first(lines), ','), [parse_cell.(split(l, ',')) for l in lines[2:end]]
end

# Runs a result script in a module of its own, its output folder being out.
function run_script(script, out)
    m = Module(Symbol(basename(script)))
    Core.eval(m, :(const OUT = $out))
    Core.eval(m, :(include(x) = Base.include($m, x)))
    Base.include(m, joinpath(RESULTS, script))
    return nothing
end
