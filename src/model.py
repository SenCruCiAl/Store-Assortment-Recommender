"""Predict how many units of each article group a location will sell in the next four weeks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from groups import PLACE, match

WEEKS_AHEAD = 4
MIX = ["style_group_code", *PLACE, "matched_share"]
NEW_PLACE = ["style_group_code", "population", "online_homes", *PLACE]


def build_cells(sales: pd.DataFrame, areas: pd.DataFrame, location_group: pd.Series, style_groups: int, start: int) -> pd.DataFrame:
    """One row per location and article group, using only sales from before week `start`."""
    past = sales[sales["week"] < start]
    table = pd.MultiIndex.from_product([location_group.index, range(style_groups)], names=["area_id", "style_group"]).to_frame(index=False)
    table["location_group"] = table["area_id"].map(location_group)
    table["style_group_code"] = pd.Categorical(table["style_group"], range(style_groups))
    places = areas.set_index("area_id")
    for column in [*PLACE, "population", "online_homes"]:
        table[column] = table["area_id"].map(places[column])

    own = units_for(table, past)
    total = table["area_id"].map(past.groupby("area_id")["units"].sum()).fillna(0)
    table["level"] = total / start * WEEKS_AHEAD
    table["overall_share"] = table["style_group"].map(past.groupby("style_group")["units"].sum() / past["units"].sum())
    _, style_vectors, place_vectors = match(past)
    table["match_score"] = (style_vectors[table["style_group"]] * place_vectors[table["location_group"]]).sum(axis=1)
    # what this kind of place buys; then move towards the location's own mix as its sales build up
    group_share = within_location(table, table["overall_share"] * np.exp(table["match_score"]))
    table["matched_share"] = (own + 100 * group_share) / (total + 100)
    table["local_share"] = (own + 100 * table["overall_share"]) / (total + 100)
    return table


def units_for(table: pd.DataFrame, sales: pd.DataFrame) -> np.ndarray:
    sold = sales.groupby(["area_id", "style_group"])["units"].sum()
    return sold.reindex(pd.MultiIndex.from_frame(table[["area_id", "style_group"]])).fillna(0).to_numpy(float)


def within_location(table: pd.DataFrame, values) -> np.ndarray:
    """Scale values so that each location's shares add up to 1."""
    values = np.asarray(values, dtype=float)
    return values / pd.Series(values).groupby(table["area_id"].to_numpy()).transform("sum").to_numpy()


def add_sold(table: pd.DataFrame, sales: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    """Add what was really sold from week `start` up to, but not including, week `end`."""
    table = table.assign(sold=units_for(table, sales[(sales["week"] >= start) & (sales["week"] < end)]))
    return table.assign(location_sold=table.groupby("area_id")["sold"].transform("sum"))


def regressor(**settings) -> XGBRegressor:
    return XGBRegressor(objective="count:poisson", learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, reg_lambda=10,
                        enable_categorical=True, random_state=0, n_jobs=4, **settings)


def fit_mix(train: pd.DataFrame) -> XGBRegressor:
    """Learn corrections to the matched mix. Tested, but not used for recommendations: it did not beat the match.

    The location's real total is the offset, so only the mix is learned.
    """
    train = train[train["location_sold"] > 0]
    return regressor(n_estimators=80, max_depth=3, min_child_weight=50).fit(
        train[MIX], train["sold"], base_margin=np.log(train["location_sold"] * train["matched_share"]))


def predict_mix(model: XGBRegressor, table: pd.DataFrame) -> np.ndarray:
    return within_location(table, model.predict(table[MIX], base_margin=np.log(table["matched_share"])))


def census_cells(sales: pd.DataFrame, areas: pd.DataFrame, style_groups: int) -> pd.DataFrame:
    """Every district, with or without sales, and what it really sold in the weeks given."""
    table = areas.merge(pd.DataFrame({"style_group": range(style_groups)}), how="cross")
    table["style_group_code"] = pd.Categorical(table["style_group"], range(style_groups))
    return table.assign(sold=units_for(table, sales))


def fit_new_place(train: pd.DataFrame) -> XGBRegressor:
    """Predict units from census facts alone, for places with no sales history."""
    return regressor(n_estimators=250, max_depth=4, min_child_weight=20).fit(train[NEW_PLACE], train["sold"])


def error(sold: pd.Series, predicted) -> float:
    """Total miss as a share of all units sold. Lower is better."""
    return float(np.abs(np.asarray(sold) - np.asarray(predicted)).sum() / np.sum(sold))


def test_next_weeks(train: pd.DataFrame, test: pd.DataFrame, last_weeks: np.ndarray) -> pd.DataFrame:
    """Score forecasts for later weeks. `mix` gives every method the right total, so it shows the mix alone."""
    shares = {
        "Same mix everywhere": test["overall_share"],
        "Each location's own past mix": test["local_share"],
        "Cluster match": test["matched_share"],
        "Cluster match + XGBoost (not used)": predict_mix(fit_mix(train), test),
    }
    rows = [{"method": name, "forecast": error(test["sold"], test["level"] * share), "mix": error(test["sold"], test["location_sold"] * share)}
            for name, share in shares.items()]
    return pd.DataFrame([{"method": "Repeat the last four weeks", "forecast": error(test["sold"], last_weeks), "mix": np.nan}, *rows])


def test_new_places(table: pd.DataFrame) -> pd.DataFrame:
    """Hide a fifth of the locations at a time and predict them as if no store had opened there."""
    guesses = {name: np.zeros(len(table)) for name in ("Average per person", "Average per home with internet", "XGBoost on census facts")}
    for fit, hold in GroupKFold(5).split(table, groups=table["area_id"]):
        known, hidden = table.iloc[fit], table.iloc[hold]
        for name, size in (("Average per person", "population"), ("Average per home with internet", "online_homes")):
            rate = known.groupby("style_group")["sold"].sum() / known.groupby("style_group")[size].sum()
            guesses[name][hold] = hidden[size] * hidden["style_group"].map(rate)
        guesses["XGBoost on census facts"][hold] = fit_new_place(known).predict(hidden[NEW_PLACE])
    return pd.DataFrame([{"method": name, "forecast": error(table["sold"], guess)} for name, guess in guesses.items()])
