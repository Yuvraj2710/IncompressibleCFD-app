"""The model equations, checked without Streamlit.

model_equations.py turns a flow setup into its equations and a symbol table. These
tests go through every setup the page offers.
"""

import sys
from functools import lru_cache
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parent.parent
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

import model_equations as me


@lru_cache(maxsize=None)
def setups():
    return tuple(me.all_options())


# ── the choices ──────────────────────────────────────────────────────────────

def test_every_setup_is_distinct_and_normalised():
    found = setups()
    assert len(set(found)) == len(found)
    assert all(me.normalise(options) == options for options in found)
    for side in me.SIDES:
        assert {options.condition(side) for options in found} == set(me.CONDITIONS)


def test_the_setups_are_every_pairing_of_the_sides():
    # A pair of opposite sides is periodic together, or each side is one of the other
    # five conditions: 26 pairs. A moving north wall is the lid, with or without a ramp.
    pairs = 1 + 5 * 5
    lids = 1 * 5 * 26       # north moving, south one of the five others, east-west any pair
    assert len(setups()) == pairs * pairs + lids


def test_periodic_sides_come_in_opposite_pairs():
    for options in setups():
        for side, opposite in me.OPPOSITE.items():
            assert (options.condition(side) == "periodic") == (
                options.condition(opposite) == "periodic")


@pytest.mark.parametrize("given, expected", [
    (dict(south="periodic"), dict(north="periodic", ramp=False)),
    (dict(east="periodic", west="outflow"), dict(west="periodic")),
    (dict(north="periodic"), dict(north="no_slip")),
    (dict(west="periodic"), dict(west="no_slip")),
    (dict(north="free_slip", ramp=True), dict(ramp=False)),
    (dict(north="moving", ramp=True), dict(ramp=True)),
])
def test_a_choice_that_does_not_apply_goes_back_to_one_that_does(given, expected):
    options = me.normalise(me.Options(**given))
    assert {name: getattr(options, name) for name in expected} == expected


def test_an_unknown_option_is_refused():
    with pytest.raises(ValueError, match="speed"):
        me.choices("speed", me.Options())


def test_only_the_default_sides_are_the_cavity_walls():
    assert me.Options().cavity_walls
    assert me.Options(ramp=True).cavity_walls
    assert sum(options.cavity_walls for options in setups()) == 2


# ── the address ──────────────────────────────────────────────────────────────

def test_every_setup_comes_back_from_its_address():
    for options in setups():
        assert me.normalise(me.Options(**me.from_query(me.to_query(options)))) == options


def test_the_default_setup_has_an_address_without_a_query():
    assert me.to_query(me.Options()) == {}


def test_an_address_names_only_the_choices_that_differ_from_the_defaults():
    assert me.to_query(me.Options(west="inflow", east="outflow")) == {
        "east": "outflow", "west": "inflow"}
    assert me.to_query(me.Options(ramp=True)) == {"ramp": "yes"}


def test_an_address_with_unknown_names_or_values_opens_what_it_can():
    query = {"south": "free_slip", "north": "lid", "ramp": "maybe", "colour": "blue"}
    assert me.from_query(query) == {"south": "free_slip"}


def test_each_example_is_a_distinct_setup_the_page_offers():
    examples = list(me.EXAMPLES.values())
    assert len(set(examples)) == len(examples)
    assert all(options in setups() for options in examples)
