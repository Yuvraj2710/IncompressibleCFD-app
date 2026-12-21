# Runs each Julia script in the folder given, each in a module of its own, so that each
# may define its own problem type; exits with 1 when one fails. Run in the app's Julia
# project, after python julia/write_scripts.py scripts:
#   julia --project=julia julia/run_scripts.jl scripts
failed = String[]
for file in sort(filter(endswith(".jl"), readdir(ARGS[1]; join = true)))
    print(basename(file), "  ")
    try
        Base.include_string(Module(), read(file, String), file)
    catch error
        println("FAILED: ", sprint(showerror, error))
        push!(failed, file)
    end
end
if !isempty(failed)
    println(length(failed), " scripts failed: ", join(basename.(failed), ", "))
    exit(1)
end
