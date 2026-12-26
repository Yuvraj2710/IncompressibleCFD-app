# Changelog

All notable changes to the app are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

Each pull request adds its changes under Unreleased. A release is a pull request that moves
those entries under a heading for the new version, with the date. Once it is merged and CI
passes on `main`, the Release workflow tags the commit and publishes the section as the
release notes.

## [Unreleased]

### Added

- The **Two-phase flows** page of the validation gallery, opening with surface tension: a drop
  at rest with a phase field, a volume fraction and a conservative level set, its pressure
  jump against Laplace's law and its spurious currents, and a capillary wave's amplitude
  against Prosperetti's (1981) solution on four grids.
- The **Turbulent flows** page of the validation gallery, opening with the turbulent
  channel: U⁺ with the k-ε model's wall functions at Re_τ ≈ 1000 to 5200 against Lee &
  Moser (2015), the log law and Dean's (1978) correlation, and with the models that resolve
  the viscous sublayer at Re_τ ≈ 180 to 590 against Moser, Kim & Mansour (1999) and Lee &
  Moser, with the bulk velocities on three grids.
- The turbulent backward-facing step on the **Turbulent flows** page: Driver &
  Seegmiller's (1985) step with the k-ε model on three grids against their measurements, as
  NASA's Turbulence Modeling Resource gives them: the boundary layer ahead of the step, the
  profiles of u and −u'v', the skin friction and the reattachment.
- The free shear flows on the **Turbulent flows** page: the self-similar plane mixing layer
  and plane jet with the k-ε model, k-ω, SST and Spalart–Allmaras, their spreading rates on
  four grids and with the free streams' eddy viscosity, and their profiles, against the
  rates NASA TM 110446 recommends (Liepmann & Laufer 1947, Bradbury 1965) and its own
  similarity solutions.
- The turbulent tall cavity on the **Turbulent flows** page: Betts & Bokhari's (2000)
  cavity at Ra = 0.86 × 10⁶ and 1.43 × 10⁶ with the models that resolve the sublayer, their
  profiles of v and θ and the hot plate's Nusselt number, with the measured peaks and the
  runs' largest deviations from ERCOFTAC's case 79, whose profiles, licensed CC BY-NC-SA
  4.0, the app does not store.
- The **Verification** page's orders with each turbulence model: MAC2's errors and orders in
  the velocity, the pressure and each of the model's fields against the package's
  manufactured turbulence, without a scalar and with a buoyant one.
- Phase fields on the **Model equations** page: the static drop, walled or periodic, of the
  fluid around it or of two fluids of their own density and viscosity, the capillary wave,
  Hysing et al.'s (2009) rising bubble and the Rayleigh–Taylor instability, with the
  Cahn–Hilliard equation, the capillary force, TwoFluids' density, viscosity and Dong &
  Shen's (2012) mass flux, and their scripts.
- Volumes of fluid on the **Model equations** page: the static drop and the rising bubble
  told apart by a volume fraction rather than a phase field, and Martin & Moyce's (1952)
  dam break, with the sharp interface's PLIC reconstruction and geometric sweeps, the
  balanced-force surface tension from height functions, two fluids' smoothed density and
  harmonic viscosity, and their scripts.
- Conservative level sets on the **Model equations** page: the static drop, the rising bubble
  and the dam break told apart by Olsson & Kreiss's (2005) level set, with its advection in
  flux form, its reinitialization, the curvature of its inverted profile, two fluids' density
  and harmonic viscosity in the clamped level set, and their scripts.
- The run page maps a run's fields: its speed, with arrows along the velocity, its pressure
  and each scalar, on the run's cells, or on equal cells at whose centres the DGSEM's
  polynomials are taken.
- The run page charts a run's residual after each step, with the tolerance a run to a
  steady state stops below.
- The run page runs a convergence study of the verification page on coarser grids, with a
  time scheme to choose, and sets its errors and observed orders beside the page's.
- The run page charts a run's quantities along the sides: each scalar's derivative along
  their outward normal, a Nusselt number in the units of the package's heated cavities,
  with its mean along each side, and the shear stress on the walls, as the package's
  `wall_gradient` and `wall_shear_stress` work them out.
- The run page runs two of the gallery's benchmarks, the differentially heated cavity and
  the backward-facing step, on grids no finer than the gallery's coarsest, by the calls of
  its scripts, and sets their quantities beside the gallery's and the references'.
- A daily workflow writes the API dump and the fast results again where the package's
  newest master has changed them, and opens a pull request with them, with CI run on it.
- The model equations page takes a second scalar, T, beside the first, c, with
  conditions, a diffusivity and a buoyancy of its own, in its equations, its symbols and
  its Julia script, and an example of a cavity heated from the side that carries both.
- The model equations page sets out the package's own problems, the backward-facing step,
  with an inlet channel ahead of it or without, the differentially heated cavity and
  Rayleigh–Bénard convection, in a box or periodic, with the equations, symbols and Julia
  scripts of their types; CI runs their scripts.
- The model equations page takes a turbulent flow in the cavity, without a scalar, closed
  by the package's k-ε model with wall functions: its eddy viscosity in the stress, the
  equations of k and ε, the log law in the cells next to a no-slip wall, the conditions
  and initial values of k and ε, and how MAC2 steps them, with their symbols and Julia
  scripts; CI runs them.
- The model equations page takes the package's turbulent channel and backward-facing step,
  `TurbulentChannel` and `TurbulentBackwardStep`, which the k-ε model with wall functions
  closes, with their equations, symbols and Julia scripts; CI runs their scripts.
- The model equations page takes the package's low-Reynolds-number k-ε models,
  `LaunderSharmaKEpsilon` and `ChienKEpsilon`, in the cavity and the turbulent channel:
  the equations of k and ε̃, zero on a no-slip wall, each model's damping functions and
  near-wall terms, and how MAC2 steps them, with their symbols and Julia scripts; CI runs
  their scripts.
- The model equations page takes the package's k-ω models and Spalart–Allmaras, `KOmega`,
  `KOmegaSST` and `SpalartAllmaras`, in the cavity and the turbulent channel: the equations
  of their fields, ω held at its sublayer value next to a no-slip wall, SST's blending
  functions and Spalart–Allmaras's, which read the distance to the nearest wall, and how
  MAC2 steps them, with their symbols and Julia scripts; CI runs their scripts. An inflow
  leaves SST out, its flow from an inflow to an outflow never settling.
- The model equations page takes turbulent natural convection: the differentially heated
  cavity closed by a model that resolves the viscous sublayer is Betts & Bokhari's tall
  cavity, as the package's example sets it up, where the turbulence carries heat, with
  κ + ν_t/σ_t, and the stratification produces or destroys k, with the matching term in ε's
  or ω's equation; and the cavity's floor and ceiling may conduct heat,
  `DifferentiallyHeatedCavity(ends = :conducting)`. CI runs its scripts.

### Changed

- A slow result keeps the package's version it ran while its script does not change: CI holds
  only the fast results to the package's current version, so that a release no longer asks
  for hours of slow runs before a pull request can pass.
- CI runs the tests in parallel, a worker for each of the runner's cores, and measures
  their coverage through Python's sys.monitoring, which takes the Tests job from over an
  hour and a half to minutes.
- The API reference lists the names the package's k-ε models add, `KEpsilon`,
  `ChienKEpsilon`, `LaunderSharmaKEpsilon`, `TurbulenceModel`, `TurbulentChannel`,
  `TurbulentBackwardStep`, `manufactured_turbulence` and `wall_shear_stress`, those of its
  solid blocks, `SolidBlock`, `WithSolids` and `solids`, those of its k-ω models and
  Spalart–Allmaras, `KOmega`, `KOmegaSST` and `SpalartAllmaras`, those of its phase
  fields, `PhaseField`, `CahnHilliard`, `chemical_potential`, `manufactured_phase_field`,
  `StaticDrop` and `CapillaryWave`, those of its two fluids, `TwoFluids`, `RisingBubble`
  and `RayleighTaylor`, those of its volumes of fluid and level sets, `VolumeOfFluid`,
  `ConservativeLevelSet`, `VolumeTracking`, `PLIC`, `LevelSet`, `DamBreak`,
  `advect_fraction`, `interface_segments` and `interface_curvature`, and those of its
  immersed bodies, `ImmersedBody`, `Cylinder`, `WithBodies`, `CylinderInChannel`, `bodies`
  and `body_force`: 107 names in all.
- CI's Julia job installs juliacall and runs the run page's tests in Julia, which ran only
  locally.
- The site starts without matplotlib, which the model equations page installs when a PDF
  is first asked for: a first visit fetches 8 MB less, a quarter of what it did.
- The model equations page calls the DGSEM's polynomial degree q rather than k, the letter
  of the turbulent kinetic energy.

### Fixed

- A run takes the package's newest master, as the scripts and the API reference do: the
  first run after the app starts updates the package where juliacall's environment holds
  an older commit, on which a script that used a name added since failed.
- The meaning of the convected value on side f, in the symbol table, names θ, which read
  "heta" on the page, in the LaTeX and in the PDF.
- Runs work with the package's newest master, whose state now also holds its immersed
  bodies' forces: the run page rebuilt the state from the fields it knew, and every run
  failed.

## [0.1.0] - 2026-12-21

First release: the app of IncompressibleCFD.jl 0.6.0, which runs in the browser at
https://yuvraj2710.github.io/IncompressibleCFD-app/. It sets out the equations the package
solves for a setup of one's own, with the Julia script that runs it, the package's API, its
verification and its validation; where the app runs locally, it runs the setup too.

### Added

- The **Getting started** page: what the package solves, and how to install and run it.
- The **Model equations** page: the equations the package solves for a setup picked in the
  sidebar, a lid-driven cavity with a condition on each side (a wall at rest, moving or
  free-slip, periodic, an inflow or an outflow), of a constant viscosity or one prescribed, of
  a power-law fluid, a Bingham plastic or a Carreau fluid, of a constant density, one prescribed
  or one the scalar carries, that may carry a scalar, passive or buoyant, on uniform or
  stretched cells, discretized by MAC2, with central, blended or TVD-limited convection, by MAC4
  or by the DGSEM, and stepped in time by Euler, AB2, RK3 or RK3CN. Each symbol comes with its
  Julia keyword, field or method. The page starts from an example setup, the setup of its
  address, which it shares as a link, or a JSON file it saves; it downloads the equations as
  LaTeX or as a PDF that the browser makes, and the Julia script that runs the setup.
- The **API reference**: each name the package exports, with its documentation, the signatures
  and keywords of its methods and a type's fields, which it searches; each Julia name of the
  model equations' symbols opens its entry.
- The **Verification** page: the observed orders of MAC2, MAC4 and the DGSEM in space, and of
  each time scheme on each of them, against the package's manufactured solutions, and of MAC2
  and the DGSEM on seven flows with exact solutions, with the errors in L∞.
- The validation gallery. The **Lid-driven cavity** against Ghia, Ghia & Shin (1982) at
  Re = 100 and Botella & Peyret (1998) at Re = 1000; the **Backward-facing step** of Gartling
  (1990) at Re = 800, on MAC2 and the DGSEM, against his and three independent studies and
  Erturk's (2008) profiles; **Natural and mixed convection**: the differentially heated cavity
  against de Vahl Davis (1983), Hortmann et al. (1990) and Le Quéré (1991), the onset of
  Rayleigh–Bénard convection against the linear theory, the box heated from below against
  Ouertatani et al. (2008), the cavity with a hot lid against Iwatsu et al. (1993) and two later
  studies, and the 8:1 tall cavity against Christon, Gresho & Sutton (2002); **Non-Newtonian
  fluids**: a Bingham plastic against Syrakos, Georgiou & Alexandrou (2013, 2014), and power-law
  fluids against Neofytou (2005) and Li et al. (2014).
- The **Run a simulation** page, where the app runs locally: it runs the setup of the model
  equations page with the package through juliacall (`requirements-local.txt`), on a coarse
  grid, and sets the cavity's centreline profiles against their references. The site leaves it
  out.
- A bug report or a new issue from the sidebar of every page; the bug report names the page,
  the app's commit and the setup.
- The site, which `build_site.py` builds to run the app in the browser with stlite, and which
  a push to `main` publishes to GitHub Pages.
- The precomputed results the gallery and the verification show, worked out by the app's Julia
  project (`julia/`) with the package and recorded in `data/manifest.toml`. CI runs the fast
  ones again and checks that every one is current. It checks too that each symbol's Julia
  reference names something in the package, that the scripts of the example setups, and
  enough others to hold every line a script may have, run on a coarse grid, and that the dump
  of the package's API (`data/api.json`) is current.

[Unreleased]: https://github.com/Yuvraj2710/IncompressibleCFD-app/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/Yuvraj2710/IncompressibleCFD-app/releases/tag/v0.1.0
