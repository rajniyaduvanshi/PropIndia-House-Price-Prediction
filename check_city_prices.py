import pandas as pd

# Dataset load
df = pd.read_csv("dataset/train.csv")

# Address se City aur Locality nikalna
df["ADDRESS"] = df["ADDRESS"].fillna("").astype(str).str.strip()

df["CITY"] = df["ADDRESS"].str.rsplit(",", n=1).str[-1].str.strip()
df["LOCALITY"] = df["ADDRESS"].str.rsplit(",", n=1).str[0].str.strip()

# Sirf Bhopal aur Indore
df = df[df["CITY"].str.lower().isin(["bhopal", "indore"])].copy()

# Price aur area ko numeric banana
df["PRICE_LAKHS"] = pd.to_numeric(
    df["TARGET(PRICE_IN_LACS)"], errors="coerce"
)

df["SQUARE_FT"] = pd.to_numeric(
    df["SQUARE_FT"], errors="coerce"
)

# Invalid records remove
df = df[
    (df["PRICE_LAKHS"] > 0) &
    (df["SQUARE_FT"] > 0) &
    (df["LOCALITY"] != "")
]

# Locality-wise summary
summary = df.groupby(["CITY", "LOCALITY"]).agg(
    RECORDS=("PRICE_LAKHS", "count"),
    MIN_PRICE=("PRICE_LAKHS", "min"),
    MAX_PRICE=("PRICE_LAKHS", "max"),
    AVG_PRICE=("PRICE_LAKHS", "mean")
).reset_index()

summary = summary.sort_values(["CITY", "RECORDS"], ascending=[True, False])

summary.to_csv("dataset/city_locality_price_summary.csv", index=False)

print("\nLOCALITY-WISE PRICE DATA CHECK")
print("--------------------------------")

for city in ["Bhopal", "Indore"]:
    city_data = summary[summary["CITY"].str.lower() == city.lower()]

    print(f"\n{city.upper()}")
    print("Total localities:", len(city_data))
    print("Total valid records:", city_data["RECORDS"].sum())
    print("\nTop 15 localities:")
    print(city_data.head(15).to_string(index=False))

print("\nFile created: dataset/city_locality_price_summary.csv")