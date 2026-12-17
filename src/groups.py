"""Group locations and articles, then score how well each article group suits each location group."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, log_loss, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

PLACE = ["density", "urban_share", "graduates", "literacy", "farm_workers", "electricity", "internet", "cooking_gas",
         "cars", "two_wheelers", "road_access"]
GARMENTS = ["kurta", "kurta set", "set", "dress", "top", "night wear", "tunic", "blouse"]


def choose_k(points: np.ndarray, options: range, smallest: float = 0.04) -> tuple[int, pd.DataFrame]:
    """Pick the number of groups that is well separated and comes out the same on resampled data."""
    rng, rows = np.random.default_rng(0), []
    for k in options:
        labels = KMeans(k, n_init=20, random_state=0).fit_predict(points)
        repeats = []
        for _ in range(10):
            sample = rng.choice(len(points), int(0.8 * len(points)), replace=False)
            again = KMeans(k, n_init=10, random_state=0).fit(points[sample]).predict(points)
            repeats.append(adjusted_rand_score(labels, again))
        rows.append({"k": k, "separation": silhouette_score(points, labels), "stability": np.mean(repeats),
                     "smallest_share": np.bincount(labels).min() / len(points)})
    table = pd.DataFrame(rows)
    usable = table[table["smallest_share"] >= smallest]
    usable = table if usable.empty else usable
    return int(usable.loc[(usable["separation"] + usable["stability"]).idxmax(), "k"]), table


def garment_mix(sales: pd.DataFrame, strength: float = 50) -> pd.DataFrame:
    """Share of each garment sold per location, pulled towards the overall mix where sales are few."""
    counts = sales.pivot_table(index="area_id", columns="garment", values="units", aggfunc="sum", fill_value=0)
    overall = counts.sum() / counts.to_numpy().sum()
    shares = counts.add(strength * overall).div(counts.sum(axis=1) + strength, axis=0)
    return np.log(shares / overall)[[g for g in GARMENTS if g in shares]]


def group_locations(sales: pd.DataFrame, areas: pd.DataFrame, options: range = range(4, 9)):
    """k-means on population, transport, development and past clothing mix."""
    places = areas.set_index("area_id").loc[sorted(sales["area_id"].unique())]
    place = places[PLACE].assign(density=np.log(places["density"]))
    mix = garment_mix(sales).loc[places.index]
    # each half gets the same say, however many columns it has
    points = np.hstack([StandardScaler().fit_transform(part) / np.sqrt(part.shape[1]) for part in (place, mix)])
    k, table = choose_k(points, options)
    labels = KMeans(k, n_init=50, random_state=0).fit_predict(points)
    order = places["urban_share"].groupby(labels).mean().sort_values(ascending=False).index  # 0 is the most urban
    return pd.Series(pd.Series(range(k), index=order)[labels].to_numpy(), index=places.index, name="location_group"), table


def describe_styles(sales: pd.DataFrame) -> pd.DataFrame:
    """One row per style with what a buyer knows before launch: garment, price and colour tone."""
    styles = sales.groupby("style").agg(garment=("garment", lambda v: v.mode().iat[0]), tone=("tone", lambda v: v.mode().iat[0]),
                                        price=("amount", "median"), units=("units", "sum"))
    styles["price"] = styles["price"].fillna(styles.groupby("garment")["price"].transform("median")).fillna(styles["price"].median())
    return styles


def style_features(styles: pd.DataFrame) -> pd.DataFrame:
    garment = styles["garment"].where(styles["garment"].isin(GARMENTS), "other")
    return pd.DataFrame({
        "log_price": np.log(styles["price"]),
        "garment": pd.Categorical(garment, [*GARMENTS, "other"]),
        "tone": pd.Categorical(styles["tone"], ["dark", "bright", "light", "unknown"]),
    }, index=styles.index)


def group_styles(sales: pd.DataFrame, location_group: pd.Series, options: range = range(5, 11)):
    """Learn with XGBoost which location groups buy a style, then k-means the learned profiles.

    Styles that sell in the same kinds of places land together, and a new style gets a group from its attributes alone.
    """
    styles = describe_styles(sales)
    sold = sales.assign(location_group=sales["area_id"].map(location_group)).dropna(subset=["location_group"])
    sold = sold.groupby(["style", "location_group"], as_index=False)["units"].sum()
    x, y, weight = style_features(styles.loc[sold["style"]]), sold["location_group"].astype(int), sold["units"]

    def model():
        return XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, min_child_weight=200, reg_lambda=10,
                             subsample=0.8, enable_categorical=True, random_state=0, n_jobs=4)

    unseen = np.zeros((len(x), y.nunique()))
    guess = np.zeros_like(unseen)
    for train, test in GroupKFold(5).split(x, y, sold["style"]):
        unseen[test] = model().fit(x.iloc[train], y.iloc[train], sample_weight=weight.iloc[train]).predict_proba(x.iloc[test])
        guess[test] = weight.iloc[train].groupby(y.iloc[train]).sum() / weight.iloc[train].sum()
    unseen /= unseen.sum(axis=1, keepdims=True)
    check = {"log_loss_unseen_styles": log_loss(y, unseen, sample_weight=weight), "log_loss_guessing": log_loss(y, guess, sample_weight=weight)}

    profile = model().fit(x, y, sample_weight=weight).predict_proba(style_features(styles))
    profile = np.log(profile / (weight.groupby(y).sum() / weight.sum()).to_numpy())
    price = StandardScaler().fit_transform(np.log(styles[["price"]]))
    points = np.hstack([StandardScaler().fit_transform(profile) / np.sqrt(profile.shape[1]), price * 0.5])
    k, table = choose_k(points, options)
    labels = KMeans(k, n_init=50, random_state=0).fit_predict(points)
    order = styles["units"].groupby(labels).sum().sort_values(ascending=False).index
    styles["style_group"] = pd.Series(range(k), index=order)[labels].to_numpy()
    return styles, table, check


def match(sales: pd.DataFrame, strength: float = 100) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Compare the two sets of groups as vectors.

    The table holds log(actual / expected) sales, where expected means every location buys the same mix. Splitting it
    with SVD gives each article group and each location group a vector; their dot product is the match score.
    """
    units = sales.pivot_table(index="style_group", columns="location_group", values="units", aggfunc="sum", fill_value=0)
    expected = np.outer(units.sum(axis=1), units.sum()) / units.to_numpy().sum()
    lift = np.log((units + strength) / (expected + strength))
    u, size, v = np.linalg.svd(lift.to_numpy(), full_matrices=False)
    return lift, u * np.sqrt(size), v.T * np.sqrt(size)


SOUTH = {"andhra pradesh", "karnataka", "kerala", "tamil nadu", "puducherry", "goa"}


def name_locations(areas: pd.DataFrame, location_group: pd.Series) -> dict[int, str]:
    """Name each location group from how urban and how southern it is."""
    places = areas.set_index("area_id").loc[location_group.index]
    names: dict[int, str] = {}
    for group, part in places.groupby(location_group):
        urban, south = part["urban_share"].median(), part["state"].isin(SOUTH).mean()
        name = "Metros" if urban > 0.6 else "Towns" if urban > 0.25 else "Rural districts"
        name = f"Southern {name.lower()}" if south > 0.6 else "Towns outside the south" if name == "Towns" else name
        names[int(group)] = f"{name} {group}" if name in names.values() else name
    return names


def name_styles(styles: pd.DataFrame) -> dict[int, str]:
    """Name each article group from its best-selling garments and its price level."""
    low, high = styles["price"].quantile([0.35, 0.8])
    names: dict[int, str] = {}
    for group, part in styles.groupby("style_group"):
        share = part.groupby("garment")["units"].sum().sort_values(ascending=False) / part["units"].sum()
        kinds = [("sarees" if g == "saree" else "dresses" if g == "dress" else "other sets" if g == "set" else g if g == "night wear" else f"{g}s") for g in share.index[:2]]
        price = np.average(part["price"], weights=part["units"])
        level = "Budget" if price < low else "Premium" if price > high else "Mid-price"
        name = f"{level} {kinds[0]}" + (f" and {kinds[1]}" if share.iloc[1:2].sum() > 0.12 else "")
        names[int(group)] = f"{name} {group}" if name in names.values() else name
    return names
