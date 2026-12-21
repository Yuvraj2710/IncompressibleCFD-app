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
