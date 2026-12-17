"""Checks on small made-up data, so they run without the Kaggle files."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import data
import export
import groups
import model


@pytest.fixture
def shop():
    """Twelve places in two groups: group 0 buys mostly style group 0, group 1 mostly style group 1."""
    rng = np.random.default_rng(0)
    rows = [(week, area, style, rng.poisson(30 if style == area % 2 else 5)) for week in range(8) for area in range(12) for style in (0, 1)]
    sales = pd.DataFrame(rows, columns=["week", "area_id", "style_group", "units"])
    place = pd.Series(np.arange(12) % 2, index=range(12))
    areas = pd.DataFrame({"area_id": range(12), "population": 1000, "online_homes": 100, **{c: rng.random(12) for c in groups.PLACE}})
    return sales.assign(location_group=sales["area_id"].map(place)), areas, place


def test_place_names_are_matched_within_their_state():
    reference = pd.DataFrame({"state": ["karnataka", "karnataka", "bihar"], "district": ["bangalore", "mysore", "aurangabad"]})
    states = pd.Series(["karnataka", "karnataka", "maharashtra"])
    names = pd.Series(["bengaluru urban", "mysoore", "aurangabad"])
    assert data.match_districts(states, names, reference, "district") == ["bangalore", "mysore", None]
    assert data.state(" ORISSA ") == "odisha" and data.state("NCT of Delhi") == "delhi"


def test_choose_k_finds_clear_groups():
    rng = np.random.default_rng(0)
    points = np.vstack([rng.normal(centre, 0.1, (40, 2)) for centre in ((0, 0), (5, 0), (0, 5))])
    assert groups.choose_k(points, range(2, 6))[0] == 3


def test_vectors_multiply_back_to_the_lift_table(shop):
    sales, _, _ = shop
    lift, styles, places = groups.match(sales)
    np.testing.assert_allclose(styles @ places.T, lift, atol=1e-9)
    assert lift.loc[0, 0] > 0 > lift.loc[0, 1]


def test_shares_add_up_and_ignore_the_future(shop):
    sales, areas, place = shop
    before = model.build_cells(sales, areas, place, 2, start=4)
    np.testing.assert_allclose(before.groupby("area_id")["matched_share"].sum(), 1)
    changed = sales.assign(units=sales["units"].where(sales["week"] < 4, 999))
    pd.testing.assert_frame_equal(before, model.build_cells(changed, areas, place, 2, start=4))


def test_matching_beats_one_mix_for_all(shop):
    sales, areas, place = shop
    test = model.add_sold(model.build_cells(sales, areas, place, 2, start=4), sales, 4, 8)
    assert model.error(test["sold"], test["level"] * test["matched_share"]) < model.error(test["sold"], test["level"] * test["overall_share"])


def test_arrow_becomes_the_same_excel_table(tmp_path):
    table = pd.DataFrame({"location": ["Patna", "Pune"], "recommended_units": [60.4, 12.5]})
    table.to_feather(tmp_path / "sales.arrow")
    pd.testing.assert_frame_equal(pd.read_excel(export.arrow_to_excel(tmp_path / "sales.arrow")), table)
