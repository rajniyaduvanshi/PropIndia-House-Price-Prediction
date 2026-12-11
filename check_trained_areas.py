import pandas as pd

# Original training dataset load
df = pd.read_csv("dataset/train.csv")

# Address se Locality aur City alag karna
df["ADDRESS"] = df["ADDRESS"].fillna("").astype(str).str.strip()

df["CITY"] = df["ADDRESS"].str.rsplit(",", n=1).str[-1].str.strip()
df["LOCALITY"] = df["ADDRESS"].str.rsplit(",", n=1).str[0].str.strip()

# Sirf Bhopal aur Indore ka data
for city in ["Bhopal"]:

    city_data = df[df["CITY"].str.lower() == city.lower()]

    areas = (
        city_data["LOCALITY"]
        .dropna()
        .str.strip()
    )

    areas = sorted(
        area for area in areas.unique()
        if area and area.lower() != "nan"
    )

    print("\n" + "=" * 45)
    print(city.upper())
    print("=" * 45)

    print("Total training records:", len(city_data))
    print("Total unique areas:", len(areas))

    for i, area in enumerate(areas, start=1):
        print(f"{i}. {area}")