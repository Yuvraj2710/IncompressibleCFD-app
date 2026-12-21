# Writes the package's exported names to data/api.json, for the app's API reference: each name's
# kind, its documentation, the signatures and keywords of its methods (a type's are its
# constructors), each with its own documentation, and a type's fields with their types and notes.
# Run in the app's Julia project:
#   julia --project=julia julia/dump_api.jl              writes data/api.json
#   julia --project=julia julia/dump_api.jl check [path] checks that data/api.json (or path) is
#                                                        what it would write, and exits with 1 if not
#
# The package documents its names with the comment block above each definition rather than with
# docstrings: a name's documentation is its docstring where it has one, and otherwise that block.
# Nothing that moves when the package's source does, a file or a line, is written, so the dump
# changes only when the documentation or the interface does.
using IncompressibleCFD

const PACKAGE = IncompressibleCFD
const OUT = normpath(joinpath(@__DIR__, "..", "data", "api.json"))

# ── reading the source ───────────────────────────────────────────────────────

lines_of(file) = get!(() -> readlines(file), LINES, file)
const LINES = Dict{String, Vector{String}}()

# A definition on one line, as `struct RK3 <: TimeScheme end` or `f(x) = ...`: several such lines in
# a row share the comment above the first.
one_liner(line) = occursin(r"^(?:(?:mutable\s+)?struct|abstract\s+type)\b.*\bend\b", line) ||
                  occursin(r"^[\w.!]+(?:\{[^}]*\})?\(.*\)(?:\s+where\b.*)?\s*=[^=]", line)

# The comment that ends a line of code, as `struct RK3 <: TimeScheme end  # low-storage RK3`.
trailing_comment(line) = (m = match(r"^[^#\"]*\S\s+#\s*(.*)$", line); m === nothing ? "" : strip(m.captures[1]))

# The documentation of the definition at a line: the comment block directly above it, its #s taken
# off, the lines of a paragraph joined and the paragraphs kept apart by an empty comment line. A
# one-line definition's own comment, at the end of its line, comes first, then the block above the
# run of one-line definitions it is in.
function comment_above(file, line)
    isfile(file) || return ""
    lines, k = lines_of(file), line - 1
    own = trailing_comment(lines[line])
    if one_liner(lines[line])
        isempty(own) || return own
        while k >= 1 && one_liner(lines[k])
            k -= 1
        end
    end
    block = String[]
    while k >= 1 && (m = match(r"^\s*#(?:\s(.*)|())$", lines[k])) !== nothing
        pushfirst!(block, something(m.captures[1], ""))
        k -= 1
    end
    isempty(block) && return own
    paragraphs = split(join(rstrip.(block), "\n"), r"\n\s*\n")
    return join((join(strip.(split(p, "\n")), " ") for p in paragraphs if !isempty(strip(p))), "\n\n")
end

# Whether a method belongs to the package rather than to Base or another package.
ours(m::Method) = (mod = m.module; while mod !== parentmodule(mod) && mod !== PACKAGE
                       mod = parentmodule(mod)
                   end; mod === PACKAGE)

# The package's source files, in a stable order.
source_files() = sort([joinpath(root, f) for (root, _, files) in walkdir(joinpath(pkgdir(PACKAGE), "src"))
                       for f in files if endswith(f, ".jl")])

# Where a type is defined: its file and line, found by its declaration.
function definition(name)
    pattern = Regex("^\\s*(?:mutable\\s+)?(?:struct|abstract\\s+type|primitive\\s+type)\\s+$(name)\\b")
    for file in source_files(), (k, line) in enumerate(lines_of(file))
        occursin(pattern, line) && return file, k
    end
    return nothing
end

# A struct's fields with their notes, the comment that ends each field's line.
function field_notes(file, line)
    notes = Dict{String, String}()
    for text in lines_of(file)[line+1:end]
        occursin(r"^\s*end\b", text) && break
        m = match(r"^\s*(\w+)(?:::[^#]*)?\s*#\s*(.*)$", text)
        m === nothing || (notes[m.captures[1]] = strip(m.captures[2]))
    end
    return notes
end

# ── the entries ──────────────────────────────────────────────────────────────

docstring(name) = (binding = Base.Docs.Binding(PACKAGE, name);
                   meta = Base.Docs.meta(PACKAGE);
                   haskey(meta, binding) ?
                       join((strip(join(d.text)) for d in values(meta[binding].docs)), "\n\n") : "")

kind(value, name) = value isa Module ? "module" :
                    value isa Type ? (isabstracttype(Base.unwrap_unionall(value)) ? "abstract type" : "type") :
                    value isa Function ? (startswith(string(name), "@") ? "macro" : "function") : "constant"

function signature(name, m::Method)
    decls = Base.arg_decl_parts(m)[2][2:end]
    arguments = [isempty(type) ? string(arg) : string(arg, "::", type) for (arg, type) in decls]
    keywords = string.(Base.kwarg_decl(m))
    return string(name, "(", join(arguments, ", "), isempty(keywords) ? "" : "; " * join(keywords, ", "), ")")
end

# Whether a line defines the name: a type's default constructors have the line of its first field.
defines(file, line, name) = isfile(file) && occursin(Regex("\\b$(name)\\b"), lines_of(file)[line])

function methods_of(name, value)
    found = [(; signature = signature(name, m), keywords = sort(string.(Base.kwarg_decl(m))),
              doc = defines(string(m.file), m.line, name) ? comment_above(string(m.file), m.line) : "")
             for m in methods(value) if ours(m)]
    return sort(unique(found); by = m -> m.signature)
end

function entry(name)
    value = getfield(PACKAGE, name)
    k = kind(value, name)
    doc, fields, supertype_ = docstring(name), [], ""
    if value isa Type
        where_ = definition(name)
        isempty(doc) && where_ !== nothing && (doc = comment_above(where_...))
        type = Base.unwrap_unionall(value)
        supertype_ = string(supertype(type))
        if !isabstracttype(type) && isstructtype(type)
            notes = where_ === nothing ? Dict{String, String}() : field_notes(where_...)
            fields = [(; name = string(f), type = string(t), note = get(notes, string(f), ""))
                      for (f, t) in zip(fieldnames(type), fieldtypes(type))]
        end
    end
    found = value isa Union{Function, Type} ? methods_of(name, value) : []
    # A function without a docstring has the comment above its first method
    isempty(doc) && !isempty(found) && value isa Function &&
        (doc = something(findfirst(!isempty, [m.doc for m in found]) |> k -> k === nothing ? nothing : found[k].doc, ""))
    return (; name = string(name), kind = k, doc, supertype = supertype_, fields, methods = found)
end

exported() = sort([n for n in names(PACKAGE) if n !== nameof(PACKAGE)]; by = string)

# ── JSON, written by hand: the project needs no package for it ───────────────

escape(s) = replace(s, '\\' => "\\\\", '"' => "\\\"", '\n' => "\\n", '\t' => "\\t", '\r' => "\\r",
                    r"[\x00-\x1f]" => c -> "\\u" * string(Int(c[1]), base = 16, pad = 4))
json(x::AbstractString, _) = string('"', escape(x), '"')
json(x::Real, _) = string(x)
function json(x::NamedTuple, depth)
    pad, inner = "  "^depth, "  "^(depth + 1)
    isempty(x) && return "{}"
    return "{\n" * join(("$inner\"$k\": $(json(v, depth + 1))" for (k, v) in pairs(x)), ",\n") * "\n$pad}"
end
function json(x::AbstractVector, depth)
    isempty(x) && return "[]"
    pad, inner = "  "^depth, "  "^(depth + 1)
    return "[\n" * join((inner * json(v, depth + 1) for v in x), ",\n") * "\n$pad]"
end

dump_api() = json((; package = "IncompressibleCFD", version = string(pkgversion(PACKAGE)),
                   names = [entry(n) for n in exported()]), 0) * "\n"

# ── the command ──────────────────────────────────────────────────────────────

if !isempty(ARGS) && ARGS[1] == "check"
    path = length(ARGS) > 1 ? abspath(ARGS[2]) : OUT
    if isfile(path) && read(path, String) == dump_api()
        println("$path is current: ", length(exported()), " names")
    else
        println("$path is not what julia/dump_api.jl writes for the package as installed; run it again")
        exit(1)
    end
else
    write(OUT, dump_api())
    println("Wrote ", OUT, ": ", length(exported()), " names")
end
