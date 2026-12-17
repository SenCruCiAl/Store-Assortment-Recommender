# Store Assortment Recommender

Predicts how many units of each type of clothing a place will sell in the next four weeks, so each store gets stock that suits it.

It groups clothing styles, groups locations, works out which clothing groups do best in which location groups, and turns that into a number of units for 640 districts in India.

**[Open the live map](https://sencrucial.github.io/Store-Assortment-Recommender/)**

![Map of India showing where mid-price dresses sell best, beside the recommended stock for Patna](docs/app.png)

This is a demonstration built only on public data. It contains no company data or code.

## What it found

Each number compares real sales with what you'd expect if every place bought the same mix. 1.44 means 44% more than expected.

| Type of clothing | Metros | Towns outside the south | Southern towns | Rural districts |
|---|---|---|---|---|
| Premium kurta sets and other sets | 0.92 | 1.33 | 0.83 | **1.44** |
| Budget kurtas | 0.96 | 0.80 | **1.35** | 0.83 |
| Mid-price tops and tunics | **1.18** | 0.93 | 0.58 | 0.72 |
| Mid-price dresses | **1.13** | 0.76 | 0.92 | 0.61 |

Four of the eight clothing groups are shown. The web page and the Excel file have all of them.

## The data

All of it is public data from Kaggle.

| Source | Used for |
|---|---|
| [E-commerce sales data](https://www.kaggle.com/datasets/thedevastator/unlock-profits-with-e-commerce-sales-data) | 128,975 real order rows from an Indian clothing seller on Amazon, April to June 2022 |
| [Census of India 2011 and school data](https://www.kaggle.com/datasets/webaccess/all-census-data) | Population, transport and development of each district |
| [All India PIN code directory](https://www.kaggle.com/datasets/mascarenhasneil/all-india-pincode-directory-aug21) | Linking an order's PIN code to a district |

The sales data is messy, and `src/data.py` deals with it:

- Cities are spelled 8,955 ways and states 69 ways, so places come from PIN codes instead.
- 20,547 cancelled, returned or lost orders are removed, along with 7 duplicates.
- 6,434 rows have no detailed garment type or colour. Other sizes of the same style fill most of the gaps.
- 2,411 sales have no usable price, so the style's usual price is used.
- The census uses 2011 district names. Renamed and newly split districts, including all of Telangana, are mapped back to them.
- The school data gives wrong or missing land areas for Mumbai, Bangalore and Delhi, which made them look rural. Their census densities are used instead.

That leaves 108,398 clean rows.

## How it works

```mermaid
flowchart TD
    A[Amazon clothing orders] --> D[Clean the orders and<br>link each one to a district]
    B[PIN code directory] --> D
    C[Census and school data] --> D
    D --> E[Group locations<br>k-means: 352 districts, 4 groups]
    D --> F[Group clothing<br>XGBoost + k-means: 1,304 styles, 8 groups]
    E --> F
    E --> G[Match the groups as vectors<br>what sells best where]
    F --> G
    G --> H[Predict units for the<br>next four weeks]
    D --> I[Estimate 288 districts with few sales<br>XGBoost on census facts]
    H --> J[Arrow file]
    I --> J
    J --> K[Excel workbook]
    H --> L[Web map]
    I --> L
```

1. **Group the locations.** k-means groups 352 districts by population density, transport (road access, cars, two-wheelers), development (literacy, graduates, internet, electricity, cooking gas, farm work) and what they bought before. The number of groups is the one that is well separated and stays the same on resampled data.
2. **Group the clothing.** XGBoost learns which location groups buy a style from its garment, price and colour tone. k-means then groups styles with similar learned profiles and prices. This also gives a brand new style a likely profile.
3. **Match the two.** A table compares actual with expected sales for every pair of groups. SVD turns it into one vector per clothing group and one per location group. Their dot product is the match score.
4. **Predict units.** Each district's expected mix starts from its group's match and moves towards its own past mix as its sales build up. That mix is multiplied by the district's usual sales.
5. **Estimate new places.** For the 288 districts with too few sales to group, XGBoost predicts from census facts alone.

## How well it works

The last four weeks (29,468 units) were kept out of training. The error is the total miss as a share of units sold, so lower is better.

| Method | Error |
|---|---|
| Repeat the last four weeks | 35.2% |
| Same mix everywhere | 35.2% |
| Each location's own past mix | 31.8% |
| **Cluster match** | **31.6%** |
| Cluster match + XGBoost correction | 33.1% |

Matching groups beats repeating last month's sales. It is about level with each location's own past mix, so the groups mostly help explain the pattern and fill in for places with few sales. The XGBoost correction made predictions worse, so it isn't used.

For places with no sales history, tested by hiding a fifth of the districts at a time:

| Method | Error |
|---|---|
| Average per person | 118.1% |
| Average per home with internet | 54.6% |
| **XGBoost on census facts** | **51.3%** |

These estimates are rough. Use them to compare places, not to order stock.

## Run it

```
pip install -r requirements.txt
python src/main.py
python -m http.server 8070 -d web
```

`main.py` downloads the data the first time, then takes about a minute. Open http://127.0.0.1:8070 for the web page.

It saves:

- `output/recommendations.arrow`: one row per district and clothing group
- `output/recommendations.xlsx`: the same table in Excel, plus the match table, every style's group and the test results
- `web/data.json`: the data behind the web page

To update the live map after a new run, commit `web/` and run `git subtree push --prefix web origin gh-pages`.

To turn any other Arrow file into Excel, run `python src/export.py file.arrow`.

Run the tests with `python -m pytest tests`. They use small made-up data, so they don't need the download.

## Limits

- These are online orders from one seller. Each district stands in for a store.
- The data doesn't record fabric, so styles are described by garment, price and colour.
- Three months of sales can't show seasons or festivals.
- The census is from 2011, so newer growth is missing.
- An early version was also scored on the last four weeks and did worse, and the XGBoost correction was dropped after seeing its score there. Treat the error as slightly optimistic.
- XGBoost predicts where an unseen style sells only a little better than guessing the overall split (log loss 1.054 against 1.064).
