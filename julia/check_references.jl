# Checks that each Julia reference of the model equations page names something in the
# package: a keyword of an exported constructor or function, or one that a constructor takes
# through its `kw...` to a field of its type ("Name:keyword"), a field of an exported type
# ("Name.field"), or a function of the package ("IncompressibleCFD.method").
# Run in the app's Julia project, with the file of references, one a line:
#   julia --project=julia julia/check_references.jl julia/references.txt
# It prints each reference and exits with 1 when one names nothing.
using IncompressibleCFD

const PACKAGE = IncompressibleCFD

keywords(f) = unique(vcat([Base.kwarg_decl(m) for m in methods(f)]...))

exported(name) = Base.isexported(PACKAGE, name) && isdefined(PACKAGE, name)

function names_something(reference)
    if occursin(':', reference)
        name, keyword = Symbol.(split(reference, ':'))
        exported(name) || return false
        found = getfield(PACKAGE, name)
        declared = keywords(found)
        through = any(k -> endswith(String(k), "..."), declared)
        return keyword in declared || through && found isa Type && keyword in fieldnames(found)
    end
    name, field = Symbol.(split(reference, '.'))
    name === :IncompressibleCFD &&
        return isdefined(PACKAGE, field) && getfield(PACKAGE, field) isa Function
    found = exported(name) ? getfield(PACKAGE, name) : nothing
    return found isa Type && field in fieldnames(found)
end

missing_references = String[]
for reference in eachline(ARGS[1])
    isempty(strip(reference)) && continue
    found = names_something(reference)
    println(found ? "ok       " : "MISSING  ", reference)
    found || push!(missing_references, reference)
end
isempty(missing_references) ||
    (println(length(missing_references), " references name nothing in the package"); exit(1))
