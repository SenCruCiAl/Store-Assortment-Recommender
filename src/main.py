"""Run everything: clean, group, match, test, predict, then save Arrow, Excel and the data behind the web page."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import data
import groups
import model
from export import save

TEST_START = 9  # weeks 9 to 12 are kept for the test
MIN_UNITS = 20  # a location needs this many units before the test weeks to be grouped


def run() -> dict:
    """Return every result as plain tables."""
    sales, areas, log = data.load()
    sales["week"] = (sales["date"] - sales["date"].min()).dt.days // 7
    weeks = int(sales["week"].max()) + 1

    # groups come from the first nine weeks only, so the test weeks stay unseen
    early = sales[sales["week"] < TEST_START]
    units = early.groupby("area_id")["units"].sum()
    early = early[early["area_id"].isin(units[units >= MIN_UNITS].index)]
    location_group, location_k = groups.group_locations(early, areas)
    styles, style_k, style_check = groups.group_styles(early, location_group)

    all_sales = sales[sales["style"].isin(styles.index)].copy()  # leaves out the few styles first seen in the test weeks
    all_sales["style_group"] = all_sales["style"].map(styles["style_group"])
    used = all_sales[all_sales["area_id"].isin(location_group.index)].copy()
    used["location_group"] = used["area_id"].map(location_group)
    count = int(styles["style_group"].max()) + 1

    def table(start: int, end: int) -> pd.DataFrame:
        return model.add_sold(model.build_cells(used, areas, location_group, count, start), used, start, end)

    train = pd.concat([table(start, TEST_START) for start in (3, 4, 5)], ignore_index=True)
    test = table(TEST_START, weeks)
    last_weeks = model.units_for(test, used[(used["week"] >= TEST_START - 4) & (used["week"] < TEST_START)])
    next_weeks = model.test_next_weeks(train, test, last_weeks)
    # every district counts here, so places that sell almost nothing are learned too
    census = model.census_cells(all_sales[all_sales["week"] >= TEST_START], areas, count)
    new_places = model.test_new_places(census)

    # the recommendation itself may use all the data
    ahead = model.build_cells(used, areas, location_group, count, weeks)
    ahead["share"] = ahead["matched_share"]
    ahead["recommended_units"] = ahead["level"] * ahead["share"]
    ahead["against_average"] = ahead["share"] / ahead["overall_share"]
    ahead["basis"] = "past sales"

    new = census[~census["area_id"].isin(location_group.index)].reset_index(drop=True)
    new["recommended_units"] = model.fit_new_place(census).predict(new[model.NEW_PLACE])
    new["share"] = model.within_location(new, new["recommended_units"])
    new["against_average"] = new["share"] / new["style_group"].map(ahead.groupby("style_group")["overall_share"].first())
    new["basis"] = "census facts only"
    new["location_group"] = -1

    place_names, style_names = groups.name_locations(areas, location_group), groups.name_styles(styles)
    place_names[-1] = "Too few sales to group"
    columns = ["area_id", "location_group", "style_group", "recommended_units", "share", "against_average", "basis"]
    result = pd.concat([ahead[columns], new[columns]], ignore_index=True).merge(areas[["area_id", "name", "state"]], on="area_id")
    result = pd.DataFrame({
        "area_id": result["area_id"], "location": result["name"].str.title(), "state": result["state"].map(data.state_label),
        "location_group": result["location_group"].map(place_names), "article_group": result["style_group"].map(style_names),
        "recommended_units": result["recommended_units"].round(1), "share_of_stock": result["share"].round(4),
        "against_average": result["against_average"].round(3), "basis": result["basis"],
    }).sort_values(["location", "area_id", "recommended_units"], ascending=[True, True, False], ignore_index=True)

    lift, style_vectors, place_vectors = groups.match(used)
    best = used.groupby(["location_group", "style_group", "style"])["units"].sum().reset_index()
    best = best.sort_values("units", ascending=False).groupby(["location_group", "style_group"]).head(5)
    return {
        "log": log, "recommendations": result, "lift": np.exp(lift), "style_vectors": style_vectors[:, :2], "place_vectors": place_vectors[:, :2],
        "place_names": place_names, "style_names": style_names, "styles": styles, "location_group": location_group, "areas": areas,
        "best_styles": best, "next_weeks": next_weeks, "new_places": new_places, "style_check": style_check,
        "location_k": location_k, "style_k": style_k, "test_units": int(test["sold"].sum()),
        "garment_share": used.pivot_table(index="location_group", columns="garment", values="units", aggfunc="sum", fill_value=0),
    }


if __name__ == "__main__":
    data.download()
    results = run()
    print(json.dumps(results["log"], indent=2))
    print(results["lift"].rename(index=results["style_names"], columns=results["place_names"]).round(2).to_string())
    print(results["next_weeks"].round(3).to_string(index=False))
    print(results["new_places"].round(3).to_string(index=False))
    for path in save(results):
        print("Saved", path)
