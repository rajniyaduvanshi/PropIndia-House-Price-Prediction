import pandas as pd
import os

# Dataset folder
DATASET_DIR = "dataset"

# Read original dataset
file_path = os.path.join(DATASET_DIR, "train.csv")
df = pd.read_csv(file_path)

# City to State mapping
city_to_state = {
    "Agra": "Uttar Pradesh",
    "Amritsar": "Punjab",
    "Aurangabad": "Maharashtra",
    "Bangalore": "Karnataka",
    "Bhopal": "Madhya Pradesh",
    "Bhubaneswar": "Odisha",
    "Chandigarh": "Chandigarh",
    "Chennai": "Tamil Nadu",
    "Coimbatore": "Tamil Nadu",
    "Cuttack": "Odisha",
    "Dehradun": "Uttarakhand",
    "Ernakulam": "Kerala",
    "Faridabad": "Haryana",
    "Ghaziabad": "Uttar Pradesh",
    "Gurgaon": "Haryana",
    "Guwahati": "Assam",
    "Gwalior": "Madhya Pradesh",
    "Indore": "Madhya Pradesh",
    "Jabalpur": "Madhya Pradesh",
    "Jaipur": "Rajasthan",
    "Jodhpur": "Rajasthan",
    "Kanpur": "Uttar Pradesh",
    "Kochi": "Kerala",
    "Kolhapur": "Maharashtra",
    "Kolkata": "West Bengal",
    "Lalitpur": "Uttar Pradesh",
    "Lucknow": "Uttar Pradesh",
    "Ludhiana": "Punjab",
    "Madurai": "Tamil Nadu",
    "Mangalore": "Karnataka",
    "Mohali": "Punjab",
    "Mumbai": "Maharashtra",
    "Mysore": "Karnataka",
    "Nagpur": "Maharashtra",
    "Noida": "Uttar Pradesh",
    "Panchkula": "Haryana",
    "Patna": "Bihar",
    "Puducherry": "Puducherry",
    "Pune": "Maharashtra",
    "Raipur": "Chhattisgarh",
    "Rajkot": "Gujarat",
    "Ranchi": "Jharkhand",
    "Secunderabad": "Telangana",
    "Surat": "Gujarat",
    "Udaipur": "Rajasthan",
    "Vadodara": "Gujarat",
    "Vijayawada": "Andhra Pradesh",
    "Visakhapatnam": "Andhra Pradesh"
}

# Check required columns
required_columns = [
    "ADDRESS", "LONGITUDE", "LATITUDE"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

# Extract Locality and City from ADDRESS
address_parts = (
    df["ADDRESS"].fillna("").astype(str).str.rsplit(",", n=1)
)

df["LOCALITY"] = address_parts.str[0].str.strip()
df["CITY"] = address_parts.str[-1].str.strip().str.title()

# Correct city name aliases
city_aliases = {
    "Bengaluru": "Bangalore",
    "Mysuru": "Mysore",
    "Gurugram": "Gurgaon",
    "Pondicherry": "Puducherry"
}

df["CITY"] = df["CITY"].replace(city_aliases)

# Assign State
df["STATE"] = df["CITY"].map(city_to_state)

# Convert coordinates to numbers
x = pd.to_numeric(df["LONGITUDE"], errors="coerce")
y = pd.to_numeric(df["LATITUDE"], errors="coerce")

# Detect coordinate order
# Case 1: Latitude and Longitude are swapped
swapped = (
    x.between(5, 40) &
    y.between(60, 100)
)

# Case 2: Coordinates are already in correct order
normal = (
    x.between(60, 100) &
    y.between(5, 40)
)

# Correct coordinates
df["CORRECT_LONGITUDE"] = y.where(swapped, x)
df["CORRECT_LATITUDE"] = x.where(swapped, y)

# Validate corrected coordinates within broad India bounds
valid_coordinates = (
    df["CORRECT_LONGITUDE"].between(68, 98) &
    df["CORRECT_LATITUDE"].between(6, 38)
)

# Identify invalid records
reasons = []

for i in df.index:
    reason = ""

    if not df.loc[i, "LOCALITY"] or not df.loc[i, "CITY"]:
        reason = "Missing locality or city"

    elif df.loc[i, "CITY"] not in city_to_state:
        reason = "City not supported by trained model"

    elif not (swapped.loc[i] or normal.loc[i]):
        reason = "Invalid coordinates"

    elif not valid_coordinates.loc[i]:
        reason = "Coordinates outside India bounds"

    reasons.append(reason)

df["INVALID_REASON"] = reasons

# Separate valid and invalid records
valid_df = df[df["INVALID_REASON"] == ""].copy()
invalid_df = df[df["INVALID_REASON"] != ""].copy()

# Create final location mapping
location_mapping = (
    valid_df.groupby(
        ["STATE", "CITY", "LOCALITY"],
        as_index=False
    )
    .agg({
        "CORRECT_LONGITUDE": "median",
        "CORRECT_LATITUDE": "median"
    })
)

location_mapping = location_mapping.rename(columns={
    "CORRECT_LONGITUDE": "LONGITUDE",
    "CORRECT_LATITUDE": "LATITUDE"
})

# Save files
location_mapping.to_csv(
    os.path.join(DATASET_DIR, "location_mapping.csv"),
    index=False
)

invalid_df.to_csv(
    os.path.join(DATASET_DIR, "invalid_locations.csv"),
    index=False
)

# Display results
print("\nLOCATION MAPPING CREATED SUCCESSFULLY!")
print("--------------------------------------")

print("Total valid locations:", len(location_mapping))
print("Total cities:", location_mapping["CITY"].nunique())
print("Total states:", location_mapping["STATE"].nunique())
print("Rejected records:", len(invalid_df))

print("\nBhopal Sample:")
print(
    location_mapping[
        location_mapping["CITY"] == "Bhopal"
    ].head(5).to_string(index=False)
)

print("\nIndore Sample:")
print(
    location_mapping[
        location_mapping["CITY"] == "Indore"
    ].head(5).to_string(index=False)
)

print("\nFiles saved:")
print("dataset/location_mapping.csv")
print("dataset/invalid_locations.csv")