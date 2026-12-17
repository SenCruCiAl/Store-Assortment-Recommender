"""Download, clean and join the sales, PIN code and census files."""

from __future__ import annotations

import difflib
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
SALES, CENSUS, PINS = "unlock-profits-with-e-commerce-sales-data", "all-census-data", "all-india-pincode-directory-aug21"
SOURCES = [f"thedevastator/{SALES}", f"webaccess/{CENSUS}", f"mascarenhasneil/{PINS}"]

# names that changed, or that the census and the post office spell too differently for fuzzy matching
DISTRICT_ALIASES = {
    "bengaluru urban": "bangalore", "bengaluru": "bangalore", "bengaluru rural": "bangalore rural",
    "gurugram": "gurgaon", "nuh": "mewat", "mumbai": "mumbai", "mysuru": "mysore", "belagavi": "belgaum", "ballari": "bellary",
    "kalaburagi": "gulbarga", "vijayapura": "bijapur", "shivamogga": "shimoga", "tumakuru": "tumkur",
    "vijayanagara": "bellary", "prayagraj": "allahabad", "ayodhya": "faizabad", "amroha": "jyotiba phule nagar",
    "hathras": "mahamaya nagar", "kasganj": "kanshiram nagar", "sambhal": "moradabad", "shamli": "muzaffarnagar",
    "hapur": "ghaziabad", "amethi": "sultanpur", "bhadohi": "sant ravidas nagar", "lakhimpur kheri": "kheri",
    "palghar": "thane", "nilgiris": "the nilgiris", "tiruchirappalli": "tiruchirappalli", "kallakurichi": "viluppuram",
    "chengalpattu": "kancheepuram", "ranipet": "vellore", "tirupathur": "vellore", "tenkasi": "tirunelveli",
    "mayiladuthurai": "nagapattinam", "visakhapatanam": "visakhapatnam", "spsr nellore": "sri potti sriramulu nellore",
    "nellore": "sri potti sriramulu nellore", "kadapa": "y s r", "y s r kadapa": "y s r", "purba bardhaman": "barddhaman",
    "paschim bardhaman": "barddhaman", "jhargram": "paschim medinipur", "kalimpong": "darjiling",
    "alipurduar": "jalpaiguri", "howrah": "haora", "hooghly": "hugli", "24 paraganas north": "north twenty four parganas",
    "24 paraganas south": "south twenty four parganas", "north 24 parganas": "north twenty four parganas",
    "south 24 parganas": "south twenty four parganas", "medinipur west": "paschim medinipur",
    "medinipur east": "purba medinipur", "kamrup metro": "kamrup metropolitan", "khordha": "khordha",
    "east singhbum": "purbi singhbhum", "west singhbhum": "pashchimi singhbhum", "boudh": "baudh",
    "charki dadri": "bhiwani", "fazilka": "firozpur", "pathankot": "gurdaspur", "s a s nagar": "sahibzada ajit singh nagar",
    "ropar": "rupnagar", "morbi": "rajkot", "botad": "bhavnagar", "gir somnath": "junagadh", "arvalli": "sabar kantha",
    "mahisagar": "panch mahals", "devbhumi dwarka": "jamnagar", "chhotaudepur": "vadodara", "agar malwa": "shajapur",
    "niwari": "tikamgarh", "leh ladakh": "leh", "shahdara": "east", "south east": "south", "east nimar": "khandwa",
    "west nimar": "khargone", "narsinghpur": "narsimhapur", "baloda bazar": "raipur", "balod": "durg",
    "bemetara": "durg", "gariyaband": "raipur", "mungeli": "bilaspur", "surajpur": "surguja", "balrampur": "balrampur",
    "kondagaon": "bastar", "sukma": "dakshin bastar dantewada", "dantewada": "dakshin bastar dantewada",
    "kanker": "uttar bastar kanker", "pondicherry": "puducherry", "raigad": "raigarh", "beed": "bid",
    "tuticorin": "thoothukkudi", "pauri garhwal": "garhwal", "coochbehar": "koch bihar", "hojai": "nagaon",
    "dinajpur uttar": "uttar dinajpur", "dinajpur dakshin": "dakshin dinajpur", "sonepur": "subarnapur",
    "sri muktsar sahib": "muktsar", "biswanath": "sonitpur", "jangoan": "warangal", "korea": "koriya", "koriya": "korea",
    # Telangana split its 10 census districts into 33
    "medchal malkajgiri": "rangareddy", "vikarabad": "rangareddy", "sangareddy": "medak", "siddipet": "medak",
    "peddapalli": "karimnagar", "jagitial": "karimnagar", "jagtial": "karimnagar", "rajanna sircilla": "karimnagar",
    "mancherial": "adilabad", "nirmal": "adilabad", "kumuram bheem asifabad": "adilabad", "komaram bheem": "adilabad",
    "kamareddy": "nizamabad", "suryapet": "nalgonda", "yadadri bhuvanagiri": "nalgonda", "hanumakonda": "warangal",
    "warangal urban": "warangal", "warangal rural": "warangal", "jangaon": "warangal", "mahabubabad": "warangal",
    "jayashankar bhupalapally": "warangal", "jayashankar": "warangal", "mulugu": "warangal",
    "bhadradri kothagudem": "khammam", "nagarkurnool": "mahbubnagar", "wanaparthy": "mahbubnagar",
    "jogulamba gadwal": "mahbubnagar", "narayanpet": "mahbubnagar",
}
STATE_ALIASES = {
    "orissa": "odisha", "pondicherry": "puducherry", "nct of delhi": "delhi", "telangana": "andhra pradesh",
    "ladakh": "jammu and kashmir", "uttaranchal": "uttarakhand", "chattisgarh": "chhattisgarh",
    "chhatisgarh": "chhattisgarh", "dadra and nagar haveli": "dadra and nagar haveli and daman and diu",
    "daman and diu": "dadra and nagar haveli and daman and diu", "andaman and nicobar islands": "andaman and nicobar",
    "the dadra and nagar haveli and daman and diu": "dadra and nagar haveli and daman and diu",
    "a and n islands": "andaman and nicobar", "d and n haveli": "dadra and nagar haveli and daman and diu",
}
# the schools file lists wrong or no land areas for these districts, so use Census 2011 people per km²
CENSUS_DENSITY = {
    ("maharashtra", "mumbai suburban"): 20980, ("maharashtra", "mumbai"): 19652, ("karnataka", "bangalore"): 4381,
    ("delhi", "north west"): 8254, ("delhi", "north"): 14557, ("delhi", "north east"): 36155, ("delhi", "east"): 27132,
    ("delhi", "new delhi"): 4057, ("delhi", "central"): 27730, ("delhi", "west"): 19563, ("delhi", "south west"): 5446,
    ("delhi", "south"): 11060, ("assam", "kamrup metropolitan"): 1313,
}
COLOURS = {
    "dark": "black|navy|maroon|wine|burgundy|brown|dark|indigo|charcoal|purple|olive|teal|grey",
    "bright": "red|yellow|mustard|orange|pink|magenta|turquoise|green|blue|rust|coral|lemon|lime|gold",
    "light": "white|cream|beige|peach|light|off white|sky|powder|mint|mauve|khaki|nude",
}


def download() -> None:
    """Fetch the public Kaggle files that are not here yet."""
    for source in SOURCES:
        folder = RAW / source.split("/")[1]
        if list(folder.glob("*.csv")):
            continue
        print(f"Downloading {source}")
        with urllib.request.urlopen(f"https://www.kaggle.com/api/v1/datasets/download/{source}") as reply:
            archive = zipfile.ZipFile(io.BytesIO(reply.read()))
        folder.mkdir(parents=True, exist_ok=True)
        for name in archive.namelist():
            if name.endswith(".csv"):
                (folder / Path(name).name).write_bytes(archive.read(name))


def plain(name: object) -> str:
    """Lower-case a place name and drop punctuation, so spellings can be compared."""
    text = re.sub(r"\(.*?\)", " ", str(name).lower().replace("&", " and "))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text)).strip()


def state(name: object) -> str:
    return STATE_ALIASES.get(plain(name), plain(name))


def state_label(name: str) -> str:
    """Spell a state for display. The 2011 census still counts Telangana in Andhra Pradesh."""
    return "Andhra Pradesh and Telangana" if name == "andhra pradesh" else name.title().replace(" And ", " and ")


def load_sales(log: dict) -> pd.DataFrame:
    """Return one clean row per article sold, and record every correction in log."""
    folder = RAW / SALES
    sales = pd.read_csv(folder / "Amazon Sale Report.csv", low_memory=False)
    log["raw_rows"] = len(sales)
    log["state_spellings"] = int(sales["ship-state"].nunique())
    log["city_spellings"] = int(sales["ship-city"].nunique())
    log["rows_without_amount"] = int(sales["Amount"].isna().sum())

    sales = sales.drop_duplicates(["Order ID", "SKU"])
    log["duplicate_rows"] = log["raw_rows"] - len(sales)
    lost = sales["Status"].str.contains("Cancelled|Returned|Returning|Rejected|Lost|Damaged") | (sales["Qty"] <= 0)
    log["cancelled_or_returned_rows"] = int(lost.sum())
    sales = sales[~lost]

    pin = pd.to_numeric(sales["ship-postal-code"], errors="coerce")
    sales = sales.assign(
        date=pd.to_datetime(sales["Date"], format="%m-%d-%y"),
        pin=pin,
        sku=sales["SKU"].str.strip().str.upper(),
        style=sales["Style"].str.strip().str.upper(),
        units=sales["Qty"],
        amount=sales["Amount"].where(sales["Amount"] > 0) / sales["Qty"],
    )
    log["sales_without_usable_price"] = int(sales["amount"].isna().sum())

    stock = pd.read_csv(folder / "Sale Report.csv").dropna(subset=["SKU Code"])
    stock = stock.assign(sku=stock["SKU Code"].str.strip().str.upper()).drop_duplicates("sku")
    sales = sales.merge(stock[["sku", "Category", "Color"]].add_suffix("_s"), left_on="sku", right_on="sku_s", how="left")
    # the stock file has the detailed garment type; other sizes of the same style fill the gaps
    for column, fallback in (("Category_s", "Category"), ("Color_s", None)):
        value = sales[column].str.strip().str.lower()
        log[f"{column[:-2].lower()}_missing_before_filling"] = int(value.isna().sum())
        by_style = value.groupby(sales["style"]).agg(lambda v: v.mode().iat[0] if v.notna().any() else np.nan)
        value = value.fillna(sales["style"].map(by_style))
        sales[column] = value.fillna(sales[fallback].str.strip().str.lower() if fallback else "unknown")
    sales["garment"] = sales["Category_s"].str.replace("an : ", "", regex=False).replace({"kurti": "kurta"})
    sales["tone"] = "unknown"
    for tone, words in COLOURS.items():
        sales.loc[(sales["tone"] == "unknown") & sales["Color_s"].str.contains(words), "tone"] = tone
    return sales[["date", "pin", "style", "garment", "tone", "units", "amount", "Size"]].rename(columns={"Size": "size"})


def load_areas() -> pd.DataFrame:
    """Return one row per census district with population, transport and development measures."""
    folder = RAW / CENSUS
    census = pd.read_csv(folder / "india-districts-census-2011.csv")
    schools = pd.read_csv(folder / "elementary_2015_16.csv")
    homes = census["Urban_Households"] + census["Rural_Households"]
    areas = pd.DataFrame({
        "state": census["State Name"].map(state),
        "district": census["District name"].map(plain),
        "name": census["District name"].str.strip(),
        "population": census["Population"],
        "urban_share": census["Urban_Households"] / homes,
        "literacy": census["Literate"] / census["Population"],
        "graduates": census["Graduate_Education"] / census["Population"],
        "farm_workers": (census["Cultivator_Workers"] + census["Agricultural_Workers"]) / census["Workers"],
        "electricity": census["Housholds_with_Electric_Lighting"] / homes,
        "internet": census["Households_with_Internet"] / homes,
        "online_homes": census["Households_with_Internet"],
        "cooking_gas": census["LPG_or_PNG_Households"] / homes,
        "cars": census["Households_with_Car_Jeep_Van"] / homes,
        "two_wheelers": census["Households_with_Scooter_Motorcycle_Moped"] / homes,
    })
    schools = pd.DataFrame({
        "state": schools["STATE NAME"].map(state),
        "school_district": schools["DISTRICT NAME"].map(plain),
        "land_km2": pd.to_numeric(schools["AREA (SQ. KM) (AREA SQKM)"], errors="coerce"),
        "road_access": pd.to_numeric(schools["TOTAL (ROADTOT)"], errors="coerce")
        / pd.to_numeric(schools["TOTAL (SCHTOT)"], errors="coerce"),
    })
    areas["school_district"] = match_districts(areas["state"], areas["district"], schools, "school_district")
    areas = areas.merge(schools.drop_duplicates(["state", "school_district"]), on=["state", "school_district"], how="left")
    areas["density"] = areas["population"] / areas["land_km2"].where(areas["land_km2"] > 0)
    known = [CENSUS_DENSITY.get(key) for key in zip(areas["state"], areas["district"])]
    areas["density"] = pd.Series(known, dtype=float).fillna(areas["density"])
    areas["area_id"] = np.arange(len(areas))
    return areas.drop(columns=["school_district", "land_km2"])


def match_districts(states: pd.Series, names: pd.Series, reference: pd.DataFrame, column: str) -> list:
    """Match each name to the closest reference name in the same state, or None."""
    choices = reference.groupby("state")[column].agg(lambda v: sorted(set(v))).to_dict()
    found = []
    for place, name in zip(states, names):
        options = choices.get(place, [])
        name = DISTRICT_ALIASES.get(name, name) if DISTRICT_ALIASES.get(name, name) in options else name
        close = [name] if name in options else difflib.get_close_matches(name, options, 1, 0.8)
        found.append(close[0] if close else None)
    return found


def pin_to_area(areas: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """Map each PIN code to a census district, and find the middle of each district for the map."""
    pins = pd.read_csv(next((RAW / PINS).glob("*.csv")), low_memory=False, encoding_errors="replace")
    pins = pins.assign(state=pins["StateName"].map(state), district=pins["District"].map(plain))
    spots = pins[["Pincode", "Latitude", "Longitude"]].apply(pd.to_numeric, errors="coerce")
    spots = spots[spots["Latitude"].between(6, 38) & spots["Longitude"].between(68, 98)]
    pins = pins.groupby("Pincode")[["state", "district"]].agg(lambda v: v.mode().iat[0]).reset_index()
    pairs = pins[["state", "district"]].drop_duplicates()
    pairs["match"] = match_districts(pairs["state"], pairs["district"], areas, "district")
    pins = pins.merge(pairs, on=["state", "district"])
    pins = pins.merge(areas[["state", "district", "area_id"]], left_on=["state", "match"], right_on=["state", "district"], how="left")
    lookup = pins.set_index("Pincode")["area_id"]
    middle = spots.groupby(spots["Pincode"].map(lookup))[["Latitude", "Longitude"]].median()
    return lookup, middle.rename(columns={"Latitude": "latitude", "Longitude": "longitude"})


def load() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Return clean sales with an area_id, the areas, and the cleaning log."""
    log: dict = {}
    sales, areas = load_sales(log), load_areas()
    lookup, middle = pin_to_area(areas)
    sales["area_id"] = sales["pin"].map(lookup)
    # an unknown PIN shares its first three digits with its sorting district
    prefix = lookup.dropna().groupby(lambda p: p // 1000).agg(lambda v: v.mode().iat[0])
    log["pins_placed_by_first_three_digits"] = int(sales["area_id"].isna().sum())
    sales["area_id"] = sales["area_id"].fillna((sales["pin"] // 1000).map(prefix))
    log["rows_without_a_district"] = int(sales["area_id"].isna().sum())
    sales = sales.dropna(subset=["area_id"]).astype({"area_id": int})

    measures = areas.select_dtypes("number").columns.drop(["area_id", "population", "online_homes"])
    log["area_values_filled"] = int(areas[measures].isna().sum().sum())
    areas[measures] = areas.groupby("state")[measures].transform(lambda v: v.fillna(v.median()))
    areas[measures] = areas[measures].fillna(areas[measures].median())
    areas = areas.merge(middle, left_on="area_id", right_index=True, how="left")
    log["clean_rows"] = len(sales)
    log["districts_with_sales"] = int(sales["area_id"].nunique())
    log["styles"] = int(sales["style"].nunique())
    return sales, areas, log
