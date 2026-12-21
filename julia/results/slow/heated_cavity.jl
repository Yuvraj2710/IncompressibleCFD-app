# The differentially heated cavity of de Vahl Davis (1983) at Ra = 10³ to 10⁶, as the package's
# example differentially_heated_cavity/benchmark.jl runs it: MAC2 with central convection and RK3CN,
# from rest at θ = 0 to a residual of 1e-7, on three grids each twice as fine as the last, the
# grids growing with Ra as the boundary layers thin (about 10 minutes in all). The example's
# Ra = 10⁷ and 10⁸ take some two hours.
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "differentially_heated_cavity", "helpers.jl"))

const RAS = (1e3, 1e4, 1e5, 1e6)
grids(Ra) = Ra <= 1e5 ? (32, 64, 128) : (64, 128, 256)
#: The quantities, as the tables name them
const NAMES = Dict(:ψmid => "psi_mid", :ψmax => "psi_max", :xψ => "psi_max_x", :yψ => "psi_max_y",
                   :umax => "u_max", :yu => "u_max_y", :vmax => "v_max", :xv => "v_max_x", :nu => "Nu",
                   :numax => "Nu_max", :ynu => "Nu_max_y")
const ORDER = first.(QUANTITIES)

ras, solutions, quantities, values = Float64[], String[], String[], Float64[]
fields = (ra = Float64[], x = Float64[], y = Float64[], θ = Float64[])
for Ra in RAS
    for N in grids(Ra)
        s = solve(Ra, N)
        r = analyse(s, Ra)
        for k in ORDER
            push!(ras, Ra); push!(solutions, "MAC2 N=$N"); push!(quantities, NAMES[k]); push!(values, getfield(r, k))
        end
        if N == last(grids(Ra))       # the temperature on the finest grid, at 32 × 32 of its cells
            g, n = s.state.grid, N ÷ 32
            for j in n÷2+1:n:g.Ny, i in n÷2+1:n:g.Nx
                push!(fields.ra, Ra); push!(fields.x, (i - 0.5) * g.dx); push!(fields.y, (j - 0.5) * g.dy)
                push!(fields.θ, s.state.C.T[i+1, j+1])
            end
        end
    end
end
write_csv(joinpath(OUT, "heated_cavity.csv"),
          ["The differentially heated cavity in kappa/L units, MAC2 on N x N cells: psi at the centre and its",
           "largest magnitude with where it lies, the largest u on x = 0.5 and v on y = 0.5 with where, and the",
           "hot wall's average and largest Nusselt numbers"],
          ["Ra", "solution", "quantity", "value"], ras, solutions, quantities, values)
write_csv(joinpath(OUT, "heated_cavity_temperature.csv"),
          ["The temperature on the finest grid of each Ra, at 32 x 32 of its cells: +1/2 on the hot west wall,",
           "-1/2 on the cold east wall"],
          ["Ra", "x", "y", "theta"], fields.ra, fields.x, fields.y, fields.θ)

refs = [(Ra, name, NAMES[k], getfield(ref[Ra], k)) for (name, ref) in REFERENCES for Ra in RAS
        if haskey(ref, Ra) for k in ORDER if !isnan(getfield(ref[Ra], k))]
write_csv(joinpath(OUT, "heated_cavity_references.csv"),
          ["de Vahl Davis (1983), Int. J. Numer. Methods Fluids 3, 249-264, Table V; Hortmann, Perić &",
           "Scheuerer (1990), Int. J. Numer. Methods Fluids 11, 189-207; Le Quéré (1991), Comput. Fluids 20,",
           "29-41; as the package's example quotes them"],
          ["Ra", "source", "quantity", "value"], getindex.(refs, 1), getindex.(refs, 2), getindex.(refs, 3),
          getindex.(refs, 4))
