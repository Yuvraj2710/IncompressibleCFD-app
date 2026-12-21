# The onset of Rayleigh–Bénard convection, as the package's example rayleigh_benard/onset.jl finds
# it: in a layer one critical wavelength long, periodic along it, the Rayleigh number at which the
# critical mode neither grows nor decays, against the linear theory's 1707.762. MAC2 on 2N × N
# cells, N = 16, 32 and 64, and the DGSEM on 2 × 1 elements of degree 5 to 8 (about a minute and a
# half in all; the example's N = 128 takes a quarter of an hour).
include(joinpath(@__DIR__, "..", "common.jl"))
include(joinpath(EXAMPLES, "rayleigh_benard", "helpers.jl"))

const NS = (16, 32, 64)
const DEGREES = (5, 6, 7, 8)

names = [["MAC2 N=$N" for N in NS]; ["DGSEM 2x1 p=$p" for p in DEGREES]]
rcs = [[critical_rayleigh(N) for N in NS]; [critical_rayleigh(DGSEM(2, 1, p)) for p in DEGREES]]
write_csv(joinpath(OUT, "rayleigh_benard_onset.csv"),
          ["The critical Rayleigh number of a layer between rigid plates, one critical wavelength 2pi/3.117",
           "long: MAC2 on 2N x N cells and the DGSEM on 2 x 1 elements of degree p. Linear theory: 1707.762",
           "(Chandrasekhar 1961, section 15)"],
          ["solution", "Ra_c"], names, rcs)
