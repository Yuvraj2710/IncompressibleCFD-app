"""The validation gallery's results, read by validation.py without Streamlit."""

import pytest

import validation as va


def test_a_table_holds_its_comments_header_and_typed_rows(tmp_path):
    (tmp_path / "t.csv").write_text("# first\n# second\nsolution,N,e\nMAC2 N=16,16,0.5\n")
    table = va.read("t.csv", tmp_path)
    assert table.comments == ("first", "second")
    assert table.header == ("solution", "N", "e")
    assert table.rows == (("MAC2 N=16", 16, 0.5),)
    assert table.column("N") == [16] and isinstance(table.column("N")[0], int)


def test_a_reference_cites_its_source():
    assert va.source(va.read("ghia_re100_u.csv")) == (
        "Ghia, Ghia & Shin (1982), J. Comput. Phys. 48, 387-411, Table I")


def test_the_observed_order_of_errors_that_fall_by_four_on_each_halving_is_two():
    assert va.orders([16, 32, 64], [1.0, 0.25, 0.0625]) == [None, 2.0, 2.0]
    assert va.orders([10, 30], [9.0, 1.0])[1] == pytest.approx(2.0)


def test_interpolation_is_linear_between_the_samples_and_exact_at_them():
    xs, ys = [0.0, 0.5, 1.0], [0.0, 1.0, 3.0]
    assert [va.interpolate(xs, ys, x) for x in xs] == ys
    assert va.interpolate(xs, ys, 0.25) == 0.5 and va.interpolate(xs, ys, 0.75) == 2.0


@pytest.mark.parametrize("re, reference, points", [(100, "Ghia", 17), (1000, "Botella", 17)])
def test_the_cavity_profiles_run_wall_to_wall_against_a_reference(re, reference, points):
    found = va.cavity_profiles(re)
    assert found.source.startswith(reference)
    assert len(found.reference_y) == len(found.reference_x) == points
    assert found.y == sorted(found.y) and found.x == sorted(found.x)
    assert (found.y[0], found.y[-1], found.u[0], found.u[-1]) == (0.0, 1.0, 0.0, 1.0)  # the lid
    assert (found.x[0], found.x[-1], found.v[0], found.v[-1]) == (0.0, 1.0, 0.0, 0.0)


def test_the_profiles_scored_again_give_the_errors_julia_wrote():
    # The finest MAC2 solution of each Reynolds number, scored here as the scripts score it
    deviations = va.read("cavity_re100_deviations.csv")
    expected = dict(zip(deviations.column("solution"), zip(deviations.column("u"),
                                                            deviations.column("v"))))["MAC2 N=128"]
    errors = va.read("cavity_re1000_errors.csv")
    for re, (eu, ev) in [(100, expected), (1000, (errors.column("u")[-1], errors.column("v")[-1]))]:
        du, dv = va.deviations(va.cavity_profiles(re))
        assert max(map(abs, du)) == pytest.approx(eu, rel=1e-6)
        assert max(map(abs, dv)) == pytest.approx(ev, rel=1e-6)


def test_mac2_converges_at_second_order_at_re_1000():
    errors = va.read("cavity_re1000_errors.csv")
    for column in ("u", "v"):
        found = va.orders(errors.column("N"), errors.column(column))
        assert all(1.7 < order < 2.2 for order in found[1:])


def test_the_extrema_approach_the_benchmark_as_the_grid_is_refined():
    errors, reference = va.read("cavity_re1000_errors.csv"), va.read("cavity_re1000_extrema.csv")
    for name, value in zip(reference.header, reference.rows[0]):
        gaps = [abs(found - value) for found in errors.column(name)]
        assert gaps == sorted(gaps, reverse=True) and gaps[-1] < 5e-3


def test_each_result_names_the_script_and_version_that_wrote_it():
    script, version = va.provenance("cavity_re1000_u.csv")
    assert script == "julia/results/slow/cavity_re1000.jl"
    assert all(part.isdigit() for part in version.split("."))


def test_richardson_finds_the_order_and_limit_of_a_quantity_converging_at_second_order():
    # f(h) = 3 + 4h² on h = 1/16, 1/32 and 1/64
    order, limit = va.richardson(*(3 + 4 / N ** 2 for N in (16, 32, 64)))
    assert order == pytest.approx(2.0) and limit == pytest.approx(3.0)


@pytest.mark.parametrize("x, table", [(3, 2), (7, 3), (15, 4)])
def test_the_step_profiles_span_the_channel_against_erturk(x, table):
    found = va.step_profiles(x)
    assert found.source == f"Erturk (2008), Comput. Fluids 37, 633-655, Table {table}"
    assert len(found.reference_y) == 21
    for y, values in [(found.y_u, found.u), (found.y_v, found.v)]:
        assert y == sorted(y) and (y[0], y[-1]) == (-0.5, 0.5)
    assert found.u[0] == found.u[-1] == 0               # the walls at rest


def test_the_step_carries_the_inflow_across_every_station():
    # The flux of the inflow's parabola of mean 1 through the upper half is 1/2
    for x in (3, 7, 15):
        found = va.step_profiles(x)
        flux = sum((b - a) * (u + w) / 2 for a, b, u, w in
                   zip(found.y_u, found.y_u[1:], found.u, found.u[1:]))
        assert flux == pytest.approx(0.5, abs=2e-3)


def test_the_step_eddies_approach_gartlings_as_the_grid_is_refined():
    points = va.read("step_re800_points.csv")
    gartling = dict(zip(*[va.read("step_re800_references.csv").header,
                          va.read("step_re800_references.csv").rows[0]]))
    for name in ("x1", "x2", "x3"):
        gaps = [abs(value - gartling[name]) for value in points.column(name)]
        assert gaps == sorted(gaps, reverse=True)
    dgsem = dict(zip(*[va.read("step_re800_dgsem_points.csv").header,
                       va.read("step_re800_dgsem_points.csv").rows[-1]]))
    assert abs(dgsem["x1"] - 6.10) < 5e-3 and abs(dgsem["x3"] - 10.48) < 5e-3
    assert dgsem["omega_gartling_lower"] == pytest.approx(-2.283, abs=1e-3)


# ── natural and mixed convection ─────────────────────────────────────────────

def test_rows_and_value_pick_out_rows_by_their_columns():
    table = va.Table((), ("Ra", "quantity", "value"),
                     ((1000.0, "Nu", 1.1), (1000.0, "psi_mid", 1.2), (10000.0, "Nu", 2.2)))
    assert va.rows(table, quantity="Nu") == [{"Ra": 1000.0, "quantity": "Nu", "value": 1.1},
                                             {"Ra": 10000.0, "quantity": "Nu", "value": 2.2}]
    assert va.value(table, Ra=1e4, quantity="Nu") == 2.2
    with pytest.raises(KeyError):
        va.value(table, Ra=1e3)
    assert va.relative(1.01, -1.0) == pytest.approx(2.01)


def test_extrapolation_gives_no_order_where_the_grids_do_not_converge_monotonically():
    limit, order = va.extrapolate(*(3 + 4 / N ** 2 for N in (16, 32, 64)))
    assert order == pytest.approx(2.0) and limit == pytest.approx(3.0)
    assert va.extrapolate(1.0, 2.0, 1.5) == (pytest.approx(1.5 - 0.5 / 3), None)
    assert va.extrapolate(0.5, 0.5, 0.5) == (0.5, None)


def test_the_best_reference_is_the_most_accurate_source_that_gives_one():
    references = va.read("heated_cavity_references.csv")
    assert va.best_reference(references, 1e3, "Nu")[0] == "de Vahl Davis (1983)"
    assert va.best_reference(references, 1e5, "Nu")[0] == "Hortmann et al. (1990)"
    assert va.best_reference(references, 1e6, "Nu") == ("Le Quéré (1991)", 8.825)
    assert va.best_reference(references, 1e3, "no such quantity") is None


def test_the_convection_tables_show_values_positions_and_differences_to_their_digits():
    assert va.shown_value(1.1199427777) == "1.11994"
    assert va.shown_value(0.09234567, "Nu_max_y") == "0.0923"
    assert va.shown_value(None) == va.shown_value(float("nan")) == "–"
    assert (va.signed(0.0123456, 4), va.signed(-0.00004, 4)) == ("+0.0123", "0.0000")
    assert (va.percent(-0.0012345), va.percent(None)) == ("-0.12%", "–")
    assert [va.power(ra) for ra in (1e3, 1e6)] == ["10³", "10⁶"]


def heated(table, ra, quantity):
    grids = list(dict.fromkeys(row["solution"] for row in va.rows(table, Ra=ra)))
    return [va.value(table, Ra=ra, solution=grid, quantity=quantity) for grid in grids]


@pytest.mark.parametrize("ra", [1e4, 1e5, 1e6])
def test_the_heated_cavity_extrapolates_to_hortmanns_nusselt_numbers(ra):
    # The package's README: to four or five digits, on MAC2 and on the DGSEM's degree 8
    references = va.read("heated_cavity_references.csv")
    for quantity in ("Nu", "Nu_max"):
        hortmann = va.value(references, Ra=ra, source="Hortmann et al. (1990)", quantity=quantity)
        limit, order = va.extrapolate(*heated(va.read("heated_cavity.csv"), ra, quantity))
        assert abs(va.relative(limit, hortmann)) < 1e-4 and 1.7 < order < 2.1
        dgsem = heated(va.read("heated_cavity_dgsem.csv"), ra, quantity)[-1]
        assert abs(va.relative(dgsem, hortmann)) < 1e-4


def test_the_heated_cavity_temperature_runs_from_the_hot_wall_to_the_cold():
    table = va.read("heated_cavity_temperature.csv")
    for ra in (1e3, 1e4, 1e5, 1e6):
        found = va.rows(table, Ra=ra)
        assert len(found) == 32 * 32
        assert all(-0.5 <= row["theta"] <= 0.5 for row in found)
        west = [row["theta"] for row in found if row["x"] < 1 / 32]
        east = [row["theta"] for row in found if row["x"] > 31 / 32]
        assert min(west) > max(east)


def test_the_onset_of_convection_converges_to_the_linear_theory():
    found = {row["solution"]: row["Ra_c"] for row in va.rows(va.read("rayleigh_benard_onset.csv"))}
    mac2 = [value for name, value in found.items() if name.startswith("MAC2")]
    errors = [va.RA_C - value for value in mac2]
    assert all(error > 0 for error in errors)        # below the theory on every grid
    assert all(3.5 < a / b < 4.5 for a, b in zip(errors, errors[1:]))
    assert abs(found["DGSEM 2x1 p=7"] - va.RA_C) < 0.005
    assert abs(found["DGSEM 2x1 p=8"] - va.RA_C) < 0.005


@pytest.mark.parametrize("ra, within", [(1e4, 2e-4), (1e5, 2e-4), (1e6, 1e-3)])
def test_the_box_heated_from_below_carries_ouertatanis_heat(ra, within):
    box, references = va.read("rayleigh_benard_box.csv"), va.read("rayleigh_benard_box_references.csv")
    finest = va.rows(box, Ra=ra)[-1]["solution"]
    for quantity in ("Nu_floor", "Nu_ceiling"):
        found = va.value(box, Ra=ra, solution=finest, quantity=quantity)
        assert abs(va.relative(found, va.value(references, Ra=ra, quantity=quantity))) < within


def test_the_cavity_with_a_hot_lid_agrees_with_the_later_studies():
    mixed, references = va.read("mixed_convection.csv"), va.read("mixed_convection_references.csv")
    grids = list(dict.fromkeys(mixed.column("solution")))
    for row in va.rows(references, source="Sharif (2007)"):
        values = [va.value(mixed, "Nu", Re=row["Re"], Gr=row["Gr"], solution=g) for g in grids]
        limit, _ = va.extrapolate(*values)
        thinnest = (row["Re"], row["Gr"]) == (1000, 1e6)
        assert abs(va.relative(limit, row["Nu"])) < (0.02 if thinnest else 0.013)
    dgsem = va.read("mixed_convection_dgsem.csv")
    finest = dgsem.rows[-1][dgsem.header.index("solution")]
    for re, gr in [(100, 1e2), (100, 1e4), (100, 1e6)]:
        values = [va.value(mixed, "Nu", Re=re, Gr=gr, solution=g) for g in grids]
        found = va.value(dgsem, "Nu", Re=re, Gr=gr, solution=finest)
        assert abs(va.relative(found, va.extrapolate(*values)[0])) < 1e-4


def test_the_tall_cavity_oscillates_with_xin_and_le_queres_period():
    tall, references = va.read("tall_cavity.csv"), va.read("tall_cavity_references.csv")
    theta = va.rows(tall, quantity="theta1")[0]
    assert abs(va.relative(theta["period"], va.TALL_CAVITY_PERIOD)) < 5e-3
    for quantity in ("theta1", "Nu"):
        found = va.rows(tall, quantity=quantity)[0]
        reference = va.rows(references, quantity=quantity)[0]
        assert abs(va.relative(found["mean"], reference["mean"])) < 1e-3
        assert 0.8 < found["amplitude"] / reference["amplitude"] <= 1
    history = va.read("tall_cavity_history.csv")
    times = [row["t"] for row in va.rows(history, series="run")]
    assert times == sorted(times) and times[0] < 1 and times[-1] == pytest.approx(1200, abs=1)
    last = [row["t"] for row in va.rows(history, series="last 20")]
    assert last[0] == pytest.approx(1180, abs=0.1)


# ── non-Newtonian fluids ─────────────────────────────────────────────────────

def test_the_largest_difference_is_the_l_infinity_distance():
    assert va.largest_difference([1.0, 2.0, 3.0], [1.5, 2.0, 2.0]) == 1.0
    with pytest.raises(ValueError):
        va.largest_difference([1.0], [1.0, 2.0])
    assert va.offset(0.5, 0.7, 0.52, 0.69) == pytest.approx(0.02)


def test_a_reference_is_read_at_the_heights_of_a_solution_and_their_errors_from_percentages():
    table = va.Table((), ("y", "u", "err256", "err512", "err1024"),
                     ((1.0, 1.0, 0.0, 0.0, 0.0), (0.9, 0.5, 2.0, 1.0, 0.5),
                      (0.5, -0.2, 10.0, 1.0, 0.0), (0.0, 0.0, 0.0, 0.0, 0.0)))
    assert va.at_heights(table, [0.5, 0.9])["u"] == [-0.2, 0.5]
    assert va.their_errors(table, [0.9, 0.5]) == pytest.approx({256: 0.02, 512: 0.005, 1024: 0.0025})


def test_the_creeping_bingham_flow_closes_on_syrakos_grid_by_grid():
    # The package's README: at most 6.5e-3 on 64², 2.5e-3 on 128² and 9.7e-4 on 256²
    found = va.read("bingham_creeping.csv")
    theirs = va.at_heights(va.read("syrakos2013_bn2.csv"), found.column("y"))
    gaps = [va.largest_difference(found.column(f"u{N}"), theirs[f"u{N}"]) for N in (64, 128, 256)]
    assert gaps == sorted(gaps, reverse=True) and gaps[-1] < 1e-3


def test_the_bingham_flow_at_re_1000_beats_syrakos_finer_grid():
    found, reference = va.read("bingham_re1000.csv"), va.read("syrakos2014_re1000_bn10.csv")
    ys = found.column("y")
    errors = [va.largest_difference(found.column(f"u{N}"), va.at_heights(reference, ys)["u"])
              for N in (64, 128, 256)]
    assert errors == sorted(errors, reverse=True)
    theirs = va.their_errors(reference, ys)
    assert errors[1] < 1.2 * theirs[256] and errors[2] < theirs[512]
    norms = va.rows(va.read("bingham_re1000_norms.csv"), N=256)[0]
    for name in ("u", "v"):
        assert abs(va.relative(norms[name], va.SYRAKOS_NORMS[name])) < 4e-3


def test_the_power_law_vortices_lie_where_neofytou_and_li_put_them():
    found, references = va.read("power_law.csv"), va.read("power_law_references.csv")
    finest = va.rows(found, N=256)
    assert len(finest) == 7
    for row in finest:
        for source, within in (("Neofytou (2005)", 0.007), ("Li et al. (2014)", 0.004)):
            given, = va.rows(references, Re=row["Re"], n=row["n"], source=source)
            assert va.offset(row["x"], row["y"], given["x"], given["y"]) < within
        li, = va.rows(references, Re=row["Re"], n=row["n"], source="Li et al. (2014)")
        if li["psi"] == li["psi"]:                       # NaN where they give none
            assert 0.01 < va.relative(row["psi"], li["psi"]) * -1 < 0.025


# ── verification ─────────────────────────────────────────────────────────────

def test_observed_orders_skip_errors_at_rounding_level():
    assert va.observed([16, 32, 64], [4e-2, 1e-2, 2.5e-3]) == pytest.approx([2.0, 2.0])
    assert va.observed([4, 8, 16], [1e-3, 1e-14, 2e-15]) == [None, None]
    assert va.observed([4, 8], [float("nan"), float("nan")]) == [None]
    table = va.Table((), ("solution", "n", "velocity"), (("a", 8, 1.0), ("b", 8, 2.0), ("a", 16, 0.25)))
    assert va.series(table, "n", "velocity", solution="a") == ([8, 16], [1.0, 0.25])


@pytest.mark.parametrize("solution, flow, order", [
    ("MAC2 central", "default", 2), ("MAC2 central", "generic", 2), ("MAC4", "generic", 4),
    ("DGSEM p=2", "generic", 3), ("DGSEM p=3", "generic", 4), ("DGSEM p=4", "generic", 5)])
def test_each_discretization_reaches_its_order_in_space(solution, flow, order):
    space = va.read("mms_space.csv")
    for quantity in ("velocity", "pressure"):
        ns, errors = va.series(space, "n", quantity, solution=solution, flow=flow)
        assert va.observed(ns, errors)[-1] > order - 0.1


@pytest.mark.parametrize("solution, scheme, order", [
    ("MAC2 N=16", "Euler", 1), ("MAC2 N=16", "AB2", 2), ("MAC2 N=16", "RK3", 3),
    ("MAC2 N=32", "RK3CN", 2), ("MAC4 N=16", "Euler", 1), ("MAC4 N=16", "AB2", 2),
    ("MAC4 N=16", "RK3", 3), ("MAC4 N=16", "RK3CN", 2), ("DGSEM K=4 p=3", "Euler", 1),
    ("DGSEM K=4 p=3", "AB2", 2), ("DGSEM K=4 p=3", "RK3", 3), ("DGSEM K=8 p=3", "RK3CN", 2)])
def test_each_time_scheme_keeps_its_order_on_each_discretization(solution, scheme, order):
    ns, errors = va.series(va.read("mms_time.csv"), "n", "velocity", solution=solution, scheme=scheme)
    assert abs(va.observed(ns, errors)[-1] - order) < 0.1


def test_the_exact_flows_converge_at_second_order_on_mac2_and_p_plus_1_on_the_dgsem():
    exact = va.read("exact_solutions.csv")
    for flow in dict.fromkeys(exact.column("flow")):
        ns, errors = va.series(exact, "n", "velocity", solution="MAC2 central", flow=flow)
        if not flow.startswith("Poiseuille (periodic)"):
            assert va.observed(ns, errors)[-1] > 1.85
        for p in (3, 4):
            ns, errors = va.series(exact, "n", "velocity", solution=f"DGSEM p={p}", flow=flow)
            if flow.startswith("Poiseuille"):
                assert errors[-1] < 1e-12       # a polynomial of degree 2, to rounding
            else:
                assert va.observed(ns, errors)[-1] > p + 0.5   # the periodic vortex 4.62 at p = 4
    # With an inflow MAC2's pressure is first order at the corners and second away from them
    ns, errors = va.series(exact, "n", "pressure", solution="MAC2 central", flow="Kovasznay (Re = 40)")
    _, away = va.series(exact, "n", "pressure_away", solution="MAC2 central", flow="Kovasznay (Re = 40)")
    assert va.observed(ns, errors)[-1] < 1.1 and va.observed(ns, away)[-1] > 1.85


# ── turbulent flows ──────────────────────────────────────────────────────────

def test_the_log_law_and_the_deviation_of_a_profile_resolved_to_the_wall():
    assert va.log_law(1 / 9.8) == pytest.approx(0, abs=1e-12)
    assert va.log_law(100) == pytest.approx(16.7989, abs=1e-4)
    # Linear between the wall and the cells' centres: a profile on u⁺ = y⁺ deviates by nothing
    # from the sublayer's, and one 2% higher by 2%
    ys = [1.0, 10.0, 100.0]
    assert va.channel_deviation(ys, ys, [0.5, 5.0, 50.0], [0.5, 5.0, 50.0]) == pytest.approx(0)
    assert va.channel_deviation(ys, [1.02 * y for y in ys], [0.5, 5.0], [0.5, 5.0]) == \
        pytest.approx(0.02)


@pytest.mark.parametrize("re_tau", sorted(va.CHANNEL_DNS))
def test_each_dns_profile_runs_from_the_sublayer_to_the_centreline(re_tau):
    dns = va.read(va.CHANNEL_DNS[re_tau])
    assert va.source(dns).endswith(("(2015), J. Fluid Mech. 774, 395-415",
                                    "(1999), Phys. Fluids 11, 943-945"))
    assert f"Re_tau = {re_tau}" in dns.comments[0]
    y, u = dns.column("y_plus"), dns.column("U_plus")
    assert len(y) >= 20 and y[0] < 1.2 and u[0] == pytest.approx(y[0], rel=0.01)
    assert dns.column("y_delta")[-1] > 0.99 and y == sorted(y)
    assert abs(va.nominal(re_tau) / re_tau - 1) < 0.02
    # The low-Re_τ runs carry k⁺, which peaks between 4 and 5 in the buffer layer
    if re_tau < 1000:
        k = dns.column("k_plus")
        assert 4 < max(k) < 5 and 12 < y[k.index(max(k))] < 20


def test_the_wall_functions_put_the_bulk_velocity_above_the_dns_whatever_the_grid():
    runs = va.read("turbulent_channel_wall.csv")
    references = va.read("turbulent_channel_wall_references.csv")
    for re_tau in references.column("Re_tau"):
        found = va.rows(runs, Re_tau=re_tau)
        assert [row["Ny"] * row["y_plus_p"] for row in found] == pytest.approx([re_tau] * 3)
        dns = va.value(references, "Ub_dns", Re_tau=re_tau)
        assert all(0.015 < va.relative(row["Ub"], dns) < 0.035 for row in found)
        assert all(row["max_deviation"] < 0.04 for row in found)
        # Moving the first centres from y⁺ ≈ 100 to 30 changes the bulk velocity by under 0.3%
        ub = [row["Ub"] for row in found]
        assert (max(ub) - min(ub)) / min(ub) < 0.003
    # Dean's correlation lies below the DNS at the two lower Re_τ, above it at the highest
    dean = [va.relative(a, b) for a, b in zip(references.column("Ub_dean"),
                                               references.column("Ub_dns"))]
    assert dean[0] < 0 and dean[1] < 0 and dean[2] > 0
    profiles = va.read("turbulent_channel_wall_profiles.csv")
    for re_tau in references.column("Re_tau"):
        first = va.rows(profiles, Re_tau=re_tau)[0]
        # The first cell lies on the log law, near y⁺ = 50
        assert first["y_plus"] == pytest.approx(50, rel=0.01)
        assert first["U_plus"] == pytest.approx(va.log_law(first["y_plus"]), rel=0.02)


def test_the_models_that_resolve_the_sublayer_bracket_the_dns_s_bulk_velocity():
    runs = va.read("turbulent_channel_low_re.csv")
    references = va.read("turbulent_channel_low_re_references.csv")
    profiles = va.read("turbulent_channel_low_re_profiles.csv")
    assert sorted({row["model"] for row in va.rows(runs)}) == sorted(va.CHANNEL_MODELS)
    for re_tau in references.column("Re_tau"):
        dns = va.value(references, "Ub_dns", Re_tau=re_tau)
        reference = va.read(va.CHANNEL_DNS[re_tau])
        for model in va.CHANNEL_MODELS:
            found = va.rows(runs, Re_tau=re_tau, model=model)
            assert [row["Ny"] for row in found] == [64, 128, 256]
            # The first centres lie in the sublayer, ever closer to the wall
            assert all(row["y_plus_1"] < 1 for row in found)
            bias = va.relative(found[-1]["Ub"], dns)
            # The k-ε models over-predict the bulk velocity; the others come within 3.5%
            if model in ("Chien", "Launder-Sharma"):
                assert 0.03 < bias < 0.08
            else:
                assert abs(bias) < 0.035
            profile = va.rows(profiles, Re_tau=re_tau, model=model)
            ys, us = [row["y_plus"] for row in profile], [row["U_plus"] for row in profile]
            assert len(profile) == 128 and us[0] == pytest.approx(ys[0], rel=1e-3)
            assert va.channel_deviation(ys, us, reference.column("y_plus"),
                                        reference.column("U_plus")) < 0.09
        # Chien's model converges at second order
        ub = [row["Ub"] for row in va.rows(runs, Re_tau=re_tau, model="Chien")]
        assert va.richardson(*ub)[0] == pytest.approx(2, abs=0.15)


def test_the_step_s_boundary_layer_is_the_experiment_s_and_its_reattachment_falls_short():
    runs = va.read("turbulent_step.csv")
    references = va.read("turbulent_step_references.csv")
    measured_cf = va.read("driver_seegmiller_cf.csv")
    assert va.source(measured_cf) == "Driver & Seegmiller (1985), AIAA J. 23, 163-171"
    x_r = va.value(references, "value", quantity="x_r")
    assert x_r == 6.26 and va.value(references, "error", quantity="x_r") == 0.1
    found = va.rows(runs)
    # Each level halves the cells of the one before, and each run is steady
    assert [row["Ny"] for row in found] == [30, 60, 120]
    assert all(row["residual"] <= 1e-5 for row in found)
    for row in found:
        assert abs(va.relative(row["Re_theta"], 5000)) < 0.03
        assert abs(va.relative(row["Re_H"], 36000)) < 0.005
        # Within the measured skin friction's uncertainty of 7%
        assert 0 < va.relative(row["cf"], measured_cf.column("cf")[0]) < 0.07
        assert row["dev_m4"] < 0.05
    # The reattachment moves downstream with the grid, and stays short of the measured
    x = [row["x_r"] for row in found]
    assert x == sorted(x) and 4.6 < x[0] and x[-1] < x_r - 0.1
    assert x[2] - x[1] < x[1] - x[0]
    # The skin friction is positive ahead of the step and reverses behind it
    for level in (0, 1, 2):
        cf = va.rows(va.read("turbulent_step_cf.csv"), level=level)
        assert all(row["cf"] > 0 for row in cf if row["x_H"] < 0)
        assert min(row["cf"] for row in cf if 0 < row["x_H"] < x[level]) < 0
    # Behind the step the model's shear layer carries more stress than the measured
    for row in va.rows(va.read("turbulent_step_peaks.csv"), level=2):
        if row["x_H"] > 1:
            assert row["uv"] > row["measured"]


def test_the_free_shear_flows_reproduce_the_tm_s_solutions_and_spread_the_mixing_layer_slowly():
    rates = va.read("free_shear_flows.csv")
    references = va.read("free_shear_flows_references.csv")
    assert all(row["residual"] < 1e-10 for row in va.rows(rates))
    tm = {"k-epsilon": "TM k-epsilon", "SST": "TM SST", "Spalart-Allmaras": "TM Spalart-Allmaras"}
    for flow in ("mixing layer", "plane jet"):
        for model in ("k-epsilon", "k-omega", "SST", "Spalart-Allmaras"):
            found = [row["rate"] for row in va.rows(rates, flow=flow, model=model)]
            assert len(found) == 4
            # The grids barely matter: the last change in the fifth digit at most
            assert abs(found[-1] - found[-2]) < 1e-4
            if model in tm:
                reference = va.value(references, "low", flow=flow, source=tm[model])
                within = 0.02 if model == "SST" else 0.005
                assert abs(va.relative(found[-1], reference)) < within
    measured = va.value(references, "low", flow="mixing layer", source="measured") / 0.9
    # Every model spreads the mixing layer too slowly, k-ω by over 40%; Spalart–Allmaras
    # spreads the jet over 25% too fast
    finest = {(row["flow"], row["model"]): row["rate"] for row in va.rows(rates, n=6401)}
    assert all(finest["mixing layer", m] < measured
               for m in ("k-epsilon", "k-omega", "SST", "Spalart-Allmaras"))
    assert finest["mixing layer", "k-omega"] < 0.6 * measured
    assert finest["plane jet", "Spalart-Allmaras"] > 1.25 * va.value(
        references, "high", flow="plane jet", source="measured")
    # The k-ε model and SST ignore the free streams; Wilcox's k-ω does not
    free = va.read("free_shear_flows_freestream.csv")
    for model, most in (("k-epsilon", 1e-4), ("SST", 1e-4), ("k-omega", 1)):
        found = [row["rate"] for row in va.rows(free, flow="mixing layer", model=model)]
        assert max(found) - min(found) < most
    found = [row["rate"] for row in va.rows(free, flow="mixing layer", model="k-omega")]
    assert found == sorted(found) and found[-1] - found[0] > 0.02


def test_the_tall_cavity_settles_with_each_model_whose_peaks_bracket_the_measured():
    runs = va.read("turbulent_tall_cavity.csv")
    heights = va.read("turbulent_tall_cavity_heights.csv")
    peaks = va.read("turbulent_tall_cavity_measured_peaks.csv")
    assert peaks.comments[0].startswith("Betts & Bokhari (2000)")
    assert "CC BY-NC-SA 4.0" in peaks.comments[0]
    for case in ("lo", "hi"):
        found = va.rows(runs, case=case)
        assert sorted(row["model"] for row in found) == sorted(va.CHANNEL_MODELS)
        # Every run settles, its first cells in the viscous sublayer
        assert all(row["residual"] <= 1e-5 and row["y_plus"] < 1 for row in found)
        nu = {row["model"]: row["Nu"] for row in found}
        assert min(nu, key=nu.get) == "Spalart-Allmaras" and max(nu, key=nu.get) == "Launder-Sharma"
        measured = va.rows(peaks, case=case, y_H=0.5)[0]
        assert 0.6 < measured["up"] < 0.64 and -0.62 < measured["down"] < -0.6
        mid = {row["model"]: row for row in va.rows(heights, case=case, y_H=0.5)}
        # The k-ε models put the peaks at mid-height too low, the others too high
        for model, row in mid.items():
            assert row["up"] == pytest.approx(-row["down"])
            assert (row["up"] < measured["up"]) == (model in ("Launder-Sharma", "Chien"))
            assert abs(row["theta_mid"]) < 1e-6
        # The flow is anti-symmetric about the centre: θ at mid-width changes sign
        for model in va.CHANNEL_MODELS:
            low = va.rows(heights, case=case, model=model, y_H=0.1)[0]
            high = va.rows(heights, case=case, model=model, y_H=0.9)[0]
            assert low["theta_mid"] == pytest.approx(-high["theta_mid"], abs=1e-6)
            assert low["up"] == pytest.approx(-high["down"], abs=1e-6)


def test_mac2_is_second_order_for_every_field_of_every_turbulence_model():
    turbulence = va.read("mms_turbulence.csv")
    own = {"k-epsilon": "epsilon", "Launder-Sharma": "epsilon", "Chien": "epsilon",
           "k-omega": "omega", "SST": "omega", "Spalart-Allmaras": "nu_tilde"}
    assert list(dict.fromkeys(turbulence.column("model"))) == list(va.TURBULENCE_MODELS)
    for model, field in own.items():
        for scalar in ("none", "buoyant"):
            fields = list(dict.fromkeys(row["field"] for row in va.rows(
                turbulence, model=model, scalar=scalar)))
            expected = ["velocity", "pressure", *(["k"] if field != "nu_tilde" else []), field]
            assert fields == expected + (["c"] if scalar == "buoyant" else [])
            for name in fields:
                ns, e = va.series(turbulence, "n", "error", model=model, scalar=scalar,
                                  field=name)
                assert ns == [16, 32, 64] and e == sorted(e, reverse=True)
                assert va.observed(ns, e)[-1] > 1.8


# ── two-phase flows ──────────────────────────────────────────────────────────

def test_the_drop_s_pressure_jump_converges_to_laplace_s():
    runs = va.read("static_drop.csv")
    pairs = dict.fromkeys(zip(runs.column("method"), runs.column("density")))
    assert list(pairs) == [("phase field", 1.0), ("volume of fluid", 1.0), ("volume of fluid", 0.1),
                           ("level set", 1.0), ("level set", 0.1)]
    for method, density in pairs:
        found = va.rows(runs, method=method, density=density)
        assert [row["N"] for row in found] == [32, 64, 128]
        errors = [va.laplace_error(row) for row in found]
        assert min(va.observed([32, 64, 128], errors)) > 1.9
        assert all(row["laplace"] == pytest.approx(1 / row["radius"]) for row in found)
        # The currents: at rounding but the level set's, which the finest grid brings under 1e-6
        assert all(row["velocity_end"] < (1e-12 if method != "level set" else 1e-3) for row in found)
        assert found[-1]["velocity_end"] < 1e-6
    # The level set comes nearest to Laplace's jump
    finest = {method: va.laplace_error(va.rows(runs, method=method, density=1.0, N=128)[0])
              for method, _ in pairs}
    assert finest["level set"] < finest["volume of fluid"] < finest["phase field"] < 0.0011


def test_the_pressure_through_the_drop_steps_by_its_jump():
    pressure, runs = va.read("static_drop_pressure.csv"), va.read("static_drop.csv")
    for method in ("phase field", "volume of fluid", "level set"):
        found = va.rows(pressure, method=method)
        assert len(found) == 128
        middle = found[64]["p"]
        assert middle == pytest.approx(va.value(runs, "jump", method=method, density=1.0, N=128),
                                       rel=1e-3)
        assert abs(found[0]["p"]) < 1e-3


def test_the_capillary_wave_converges_to_prosperetti_s():
    runs, history = va.read("capillary_wave.csv"), va.read("capillary_wave_history.csv")
    exact = va.read("prosperetti1981.csv")
    errors = runs.column("error")
    assert errors == sorted(errors, reverse=True) and errors[-1] < 0.01
    taus, amplitudes = exact.column("tau"), exact.column("amplitude")
    assert (taus[0], taus[-1]) == (0, 25) and amplitudes[0] == pytest.approx(1)
    for n, error in zip(runs.column("N"), errors):
        found = va.rows(history, N=n)
        assert found[-1]["tau"] == pytest.approx(25)
        # The kept steps' largest difference is the run's, or a little less
        largest = max(abs(row["amplitude"] - va.interpolate(taus, amplitudes, row["tau"]))
                      for row in found)
        assert 0.9 * error < largest < error + 1e-3
