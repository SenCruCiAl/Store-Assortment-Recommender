"""Save the recommendations as Arrow, Excel and the JSON behind the web page.

Run `python src/export.py file.arrow` to turn any Arrow file into Excel.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.feather as feather
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from data import state_label

ROOT = Path(__file__).resolve().parents[1]
OUTPUT, WEB = ROOT / "output", ROOT / "web"


def arrow_to_excel(arrow: Path, extra: dict[str, pd.DataFrame] | None = None) -> Path:
    """Write an Arrow file as an Excel workbook with a frozen, filterable header."""
    sheets = {"Recommendations": feather.read_table(arrow).to_pandas(), **(extra or {})}
    target = arrow.with_suffix(".xlsx")
    with pd.ExcelWriter(target, engine="openpyxl") as writer:
        for name, table in sheets.items():
            table.to_excel(writer, sheet_name=name, index=False)
    book = load_workbook(target)
    for sheet in book:
        sheet.freeze_panes, sheet.auto_filter.ref = "A2", sheet.dimensions
        for number, column in enumerate(sheet.iter_cols(max_row=200, values_only=True), start=1):
            sheet.column_dimensions[get_column_letter(number)].width = max(len(str(v)) for v in column if v is not None) + 3
        for cell in sheet[1]:
            cell.font = Font(bold=True)
    book.save(target)
    return target


def web_data(r: dict) -> dict:
    """Keep only what the page draws."""
    groups, articles = r["place_names"], r["style_names"]
    table = r["recommendations"]
    units = table.pivot_table(index="area_id", columns="article_group", values="recommended_units")[list(articles.values())]
    against = table.pivot_table(index="area_id", columns="article_group", values="against_average")[list(articles.values())]
    places = []
    for area in r["areas"].itertuples():
        places.append({
            "name": area.name.title(), "state": state_label(area.state),
            "group": int(r["location_group"].get(area.area_id, -1)),
            "at": None if np.isnan(area.latitude) else [round(area.latitude, 2), round(area.longitude, 2)],
            "units": units.loc[area.area_id].round(1).tolist(), "against": against.loc[area.area_id].round(2).tolist(),
            "facts": [round(area.density), *(round(float(v) * 100, 1) for v in (area.urban_share, area.road_access, area.cars, area.two_wheelers, area.internet))],
        })
    styles = r["styles"]
    best: dict = {}
    for row in r["best_styles"].itertuples():
        style = styles.loc[row.style]
        best.setdefault(f"{row.location_group}-{row.style_group}", []).append([row.style, style.garment, style.tone, round(float(style.price)), int(row.units)])
    return {
        "locationGroups": [groups[i] for i in range(len(groups) - 1)], "articleGroups": [articles[i] for i in range(len(articles))],
        "lift": r["lift"].round(2).to_numpy().tolist(), "places": places, "best": best,
        "nextWeeks": r["next_weeks"].round(4).replace({np.nan: None}).to_dict("records"),
        "newPlaces": r["new_places"].round(4).to_dict("records"), "log": r["log"], "testUnits": r["test_units"],
    }


def save(r: dict) -> list[Path]:
    OUTPUT.mkdir(exist_ok=True)
    arrow = OUTPUT / "recommendations.arrow"
    table = r["recommendations"].drop(columns="area_id")
    feather.write_feather(pa.Table.from_pandas(table, preserve_index=False), arrow, compression="uncompressed")
    match = r["lift"].rename(index=r["style_names"], columns=r["place_names"]).round(2).rename_axis("article_group").reset_index()
    styles = r["styles"].assign(style_group=r["styles"]["style_group"].map(r["style_names"])).reset_index()
    excel = arrow_to_excel(arrow, {"Cluster match": match, "Article groups": styles, "Forecast test": r["next_weeks"], "New place test": r["new_places"]})
    page = WEB / "data.json"
    page.write_text(json.dumps(web_data(r), separators=(",", ":"), allow_nan=False), encoding="utf-8")
    return [arrow, excel, page]


if __name__ == "__main__":
    print("Saved", arrow_to_excel(Path(sys.argv[1])))
