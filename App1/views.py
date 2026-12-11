from django.shortcuts import render, redirect
from django.contrib.auth.models import User
from django.contrib import messages
from django.core.validators import validate_email
from django.core.exceptions import ValidationError
from django.contrib.auth import login as auth_login
from django.db.models import Q
from django.contrib.auth import logout as auth_logout
from django.contrib.auth.decorators import login_required

import os
import csv
import joblib
import pandas as pd
import plotly.express as px
import json

from django.conf import settings


LOCATION_FILE = os.path.join(
    settings.BASE_DIR, 'dataset', 'location_mapping.csv'
)


def get_location_data():

    locations = []

    with open(LOCATION_FILE, 'r', encoding='utf-8') as file:
        reader = csv.DictReader(file)

        for row in reader:

            if row['STATE'] and row['CITY'] and row['LOCALITY']:

                locations.append({
                    'state': row['STATE'].strip(),
                    'city': row['CITY'].strip(),
                    'locality': row['LOCALITY'].strip(),
                    'latitude': float(row['LATITUDE']),
                    'longitude': float(row['LONGITUDE'])
                })

    return locations


# ML Model Folder Path
MODEL_DIR = os.path.join(settings.BASE_DIR, 'ml_models')

# Load Trained Model
model = joblib.load(
    os.path.join(MODEL_DIR, 'house_price_model.pkl')
)

# Load Preprocessor
preprocessor = joblib.load(
    os.path.join(MODEL_DIR, 'preprocessor.pkl')
)

# Load Feature Columns
feature_columns = joblib.load(
    os.path.join(MODEL_DIR, 'feature_columns.pkl')
)

# Load Model Metrics
model_metrics = joblib.load(
    os.path.join(MODEL_DIR, 'model_metrics.pkl')
)


# Home Page
def home(request):
    return render(request, 'home.html')


# Login Page
def login(request):

    error_message = None

    if request.method == 'POST':

        username = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')

        user = User.objects.filter(
            Q(username__iexact=username) |
            Q(email__iexact=username)
        ).first()

        if not user:
            error_message = "Please enter a registered email or username."

        elif not user.check_password(password):
            error_message = "Please enter the correct password."

        else:
            auth_login(request, user)
            return redirect('user_home')

    return render(request, 'login.html', {
        'error_message': error_message
    })


# Register Page
def register(request):

    error_message = None
    entered_name = ''
    entered_email = ''

    if request.method == 'POST':

        name = request.POST.get('name', '').strip()
        email = request.POST.get('email', '').strip()
        password = request.POST.get('password', '')
        confirm_password = request.POST.get('confirm_password', '')

        entered_name = name
        entered_email = email

        if not name or not email or not password or not confirm_password:
            error_message = "Please fill all fields."

        else:
            try:
                validate_email(email)

                if User.objects.filter(email__iexact=email).exists():
                    error_message = "This email is already registered."

                elif password != confirm_password:
                    error_message = "Passwords do not match. Please enter the correct password."

                elif len(password) < 8:
                    error_message = "Password must contain at least 8 characters."

                elif not any(c.isupper() for c in password):
                    error_message = "Password must contain an uppercase letter."

                elif not any(c.islower() for c in password):
                    error_message = "Password must contain a lowercase letter."

                elif not any(c.isdigit() for c in password):
                    error_message = "Password must contain a number."

                elif not any(not c.isalnum() for c in password):
                    error_message = "Password must contain a special character."

                else:
                    User.objects.create_user(
                        username=email,
                        email=email,
                        password=password,
                        first_name=name
                    )

                    messages.success(
                        request,
                        "Registration successful! Please login."
                    )

                    return redirect('login')

            except ValidationError:
                error_message = "Please enter a valid email address."

    return render(request, 'register.html', {
        'error_message': error_message,
        'entered_name': entered_name,
        'entered_email': entered_email
    })


# Dashboard Page
def dashboard(request):

    file_path = settings.BASE_DIR / "dataset" / "train.csv"
    data = pd.read_csv(file_path)

    data["TARGET(PRICE_IN_LACS)"] = pd.to_numeric(
        data["TARGET(PRICE_IN_LACS)"], errors="coerce"
    )

    data["BHK_NO."] = pd.to_numeric(
        data["BHK_NO."], errors="coerce"
    )

    data["SQUARE_FT"] = pd.to_numeric(
        data["SQUARE_FT"], errors="coerce"
    )

    data = data.dropna(subset=["TARGET(PRICE_IN_LACS)"])
    data = data[data["TARGET(PRICE_IN_LACS)"] > 0]

    data["ADDRESS"] = data["ADDRESS"].fillna("Unknown")
    data["POSTED_BY"] = data["POSTED_BY"].fillna("Unknown")

    total_properties = len(data)

    average_price = round(
        data["TARGET(PRICE_IN_LACS)"].mean(), 2
    )

    average_bhk = round(
        data["BHK_NO."].mean(), 1
    )

    average_area = round(
        data["SQUARE_FT"].mean(), 2
    )

    # Chart 1: BHK Distribution
    bhk_data = data["BHK_NO."].value_counts().sort_index().reset_index()
    bhk_data.columns = ["BHK", "Properties"]

    fig1 = px.bar(
        bhk_data,
        x="BHK",
        y="Properties",
        title="Properties by BHK",
        labels={
            "BHK": "Bedrooms",
            "Properties": "Total Properties"
        },
        color_discrete_sequence=["#8064A2"]
    )

    chart1 = fig1.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    # Chart 2: Seller Distribution
    seller_data = data["POSTED_BY"].value_counts().reset_index()
    seller_data.columns = ["Seller", "Properties"]

    fig2 = px.pie(
        seller_data,
        names="Seller",
        values="Properties",
        title="Seller Distribution",
        hole=0.4
    )

    chart2 = fig2.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    # Chart 3: Top 10 Locations by Average Price
    address_data = (
        data.groupby("ADDRESS")["TARGET(PRICE_IN_LACS)"]
        .mean()
        .nlargest(10)
        .reset_index()
    )

    fig3 = px.bar(
        address_data,
        x="ADDRESS",
        y="TARGET(PRICE_IN_LACS)",
        title="Top 10 Locations by Average Price",
        labels={
            "ADDRESS": "Location",
            "TARGET(PRICE_IN_LACS)": "Average Price (Lakhs)"
        },
        color_discrete_sequence=["#A58BC4"]
    )

    chart3 = fig3.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    # Chart 4: Construction Status
    construction_data = (
        data["UNDER_CONSTRUCTION"].value_counts().reset_index()
    )

    construction_data.columns = ["Status", "Properties"]

    construction_data["Status"] = construction_data["Status"].map({
        0: "Ready / Not Under Construction",
        1: "Under Construction"
    }).fillna("Other")

    fig4 = px.bar(
        construction_data,
        x="Status",
        y="Properties",
        title="Construction Status",
        labels={
            "Status": "Property Status",
            "Properties": "Total Properties"
        },
        color_discrete_sequence=["#8064A2"]
    )

    chart4 = fig4.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    context = {
        "total_properties": total_properties,
        "average_price": average_price,
        "average_bhk": average_bhk,
        "average_area": average_area,
        "chart1": chart1,
        "chart2": chart2,
        "chart3": chart3,
        "chart4": chart4,
    }

    return render(request, "dashboard.html", context)


# Prediction Page
def predict(request):

    locations = get_location_data()

    if request.method == 'POST':

        try:

            state = request.POST.get('state', '').strip()
            city = request.POST.get('city', '').strip()
            locality = request.POST.get('locality', '').strip()

            selected_location = next(
                (
                    item for item in locations
                    if item['state'].casefold() == state.casefold()
                    and item['city'].casefold() == city.casefold()
                    and item['locality'].casefold() == locality.casefold()
                ),
                None
            )

            if selected_location is None:
                raise ValueError("Please select a valid location.")

            under_construction = int(
                request.POST.get('under_construction')
            )

            input_data = {
                'POSTED_BY': request.POST.get('posted_by'),
                'UNDER_CONSTRUCTION': under_construction,
                'RERA': int(request.POST.get('rera')),
                'BHK_NO.': int(request.POST.get('bhk')),
                'BHK_OR_RK': request.POST.get('bhk_or_rk'),
                'SQUARE_FT': float(request.POST.get('square_ft')),
                'READY_TO_MOVE': 1 - under_construction,
                'RESALE': int(request.POST.get('resale')),
                'LOCALITY': locality,
                'CITY': city,
                'STATE': state,
                'LONGITUDE': selected_location['longitude'],
                'LATITUDE': selected_location['latitude']
            }

            input_df = pd.DataFrame(
                [input_data],
                columns=feature_columns
            )

            transformed_data = preprocessor.transform(input_df)

            predicted_price = float(
                model.predict(transformed_data)[0]
            )

            return render(request, 'result.html', {
                'predicted_price': round(predicted_price, 2),
                'state': state,
                'city': city,
                'locality': locality,
                'square_ft': input_data['SQUARE_FT'],
                'bhk': input_data['BHK_NO.'],
                'bhk_or_rk': input_data['BHK_OR_RK']
            })

        except (ValueError, TypeError, KeyError, StopIteration) as e:

            return render(request, 'predict.html', {
                'locations': locations,
                'error_message': str(e)
            })

        except Exception as e:

            return render(request, 'predict.html', {
                'locations': locations,
                'error_message': (
                    "Prediction could not be completed: " + str(e)
                )
            })

    return render(request, 'predict.html', {
        'locations': locations
    })


# User Home Page
@login_required
def user_home(request):

    return render(request, 'user_home.html', {
        'user': request.user
    })


# Logout Page
def logout_view(request):

    auth_logout(request)

    return redirect('home')


# Area Wise Dashboard
def area_dashboard(request):

    state = request.GET.get('state', '').strip()
    city = request.GET.get('city', '').strip()
    locality = request.GET.get('locality', '').strip()

    selected_location = next(
        (
            item for item in get_location_data()
            if item['state'].casefold() == state.casefold()
            and item['city'].casefold() == city.casefold()
            and item['locality'].casefold() == locality.casefold()
        ),
        None
    )

    file_path = settings.BASE_DIR / "dataset" / "train.csv"

    if selected_location is None:

        return render(request, "area_dashboard.html", {
            "state": state,
            "city": city,
            "locality": locality,
            "data_available": False
        })

    data = pd.read_csv(file_path)

    data["ADDRESS"] = data["ADDRESS"].fillna("").str.strip()

    data["TARGET(PRICE_IN_LACS)"] = pd.to_numeric(
        data["TARGET(PRICE_IN_LACS)"], errors="coerce"
    )

    data["BHK_NO."] = pd.to_numeric(
        data["BHK_NO."], errors="coerce"
    )

    data["SQUARE_FT"] = pd.to_numeric(
        data["SQUARE_FT"], errors="coerce"
    )

    address = data["ADDRESS"].str.split(",", n=1, expand=True)

    if address.shape[1] < 2:

        filtered_data = data.iloc[0:0]

    else:

        data["LOCALITY_NAME"] = address[0].str.strip()
        data["CITY_NAME"] = address[1].str.strip()

        filtered_data = data[
            (data["CITY_NAME"].str.casefold() == city.casefold()) &
            (data["LOCALITY_NAME"].str.casefold() == locality.casefold())
        ].copy()

    filtered_data = filtered_data.dropna(
        subset=["TARGET(PRICE_IN_LACS)"]
    )

    filtered_data = filtered_data[
        filtered_data["TARGET(PRICE_IN_LACS)"] > 0
    ]

    if filtered_data.empty:

        return render(request, "area_dashboard.html", {
            "state": state,
            "city": city,
            "locality": locality,
            "data_available": False
        })

    total_properties = len(filtered_data)

    average_price = round(
        filtered_data["TARGET(PRICE_IN_LACS)"].mean(), 2
    )

    average_bhk = round(
        filtered_data["BHK_NO."].mean(), 1
    )

    # Price Distribution
    fig1 = px.histogram(
        filtered_data,
        x="TARGET(PRICE_IN_LACS)",
        title="Price Distribution",
        labels={
            "TARGET(PRICE_IN_LACS)": "Price (Lakhs)"
        },
        color_discrete_sequence=["#8064A2"]
    )

    chart1 = fig1.to_html(
        full_html=False,
        include_plotlyjs='cdn'
    )

    # BHK Distribution
    bhk_data = (
        filtered_data["BHK_NO."].value_counts()
        .sort_index().reset_index()
    )

    bhk_data.columns = ["BHK", "Properties"]

    fig2 = px.bar(
        bhk_data,
        x="BHK",
        y="Properties",
        title="BHK Distribution",
        color_discrete_sequence=["#A58BC4"]
    )

    chart2 = fig2.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    # Area vs Price
    fig3 = px.scatter(
        filtered_data,
        x="SQUARE_FT",
        y="TARGET(PRICE_IN_LACS)",
        title="Area vs Price",
        labels={
            "SQUARE_FT": "Area (Sq. Ft.)",
            "TARGET(PRICE_IN_LACS)": "Price (Lakhs)"
        },
        color_discrete_sequence=["#8064A2"]
    )

    chart3 = fig3.to_html(
        full_html=False,
        include_plotlyjs=False
    )

    return render(request, "area_dashboard.html", {
        "state": state,
        "city": city,
        "locality": locality,
        "data_available": True,
        "total_properties": total_properties,
        "average_price": average_price,
        "average_bhk": average_bhk,
        "chart1": chart1,
        "chart2": chart2,
        "chart3": chart3
    })


# House Page
def house(request):

    property_id = request.GET.get('property')

    properties = {
        '1': {
            'name': 'Affordable Flat',
            'price': '₹20 Lakh',
            'bhk': '1 BHK',
            'area': '650 sq.ft.',
            'city': 'Bhopal',
            'type': 'Flat',
            'budget': 'Low Budget'
        },

        '2': {
            'name': 'Family House',
            'price': '₹40 Lakh',
            'bhk': '2 BHK',
            'area': '1100 sq.ft.',
            'city': 'Indore',
            'type': 'House',
            'budget': 'Medium Budget'
        },

        '3': {
            'name': 'Premium Home',
            'price': '₹65 Lakh',
            'bhk': '3 BHK',
            'area': '1500 sq.ft.',
            'city': 'Bhopal',
            'type': 'House',
            'budget': 'Premium Budget'
        }
    }

    selected_property = properties.get(property_id)

    return render(request, 'house.html', {
        'property': selected_property
    })


# Explore Properties Page
def explore(request):

    file_path = settings.BASE_DIR / "dataset" / "train.csv"

    df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()

    # Get selected location from URL
    state = request.GET.get('state', '').strip()
    city = request.GET.get('city', '').strip()
    locality = request.GET.get('locality', '').strip()

    price_col = 'TARGET(PRICE_IN_LACS)'

    if price_col not in df.columns and 'TARGET' in df.columns:
        price_col = 'TARGET'

    # Empty result by default.
    # Location missing or invalid ho toh all India data nahi dikhayenge.
    df['ADDRESS'] = df['ADDRESS'].fillna('').astype(str).str.strip()

    df['LOCALITY_NAME'] = ''
    df['CITY_NAME'] = ''

    address_parts = df['ADDRESS'].str.split(',', n=1, expand=True)

    if address_parts.shape[1] >= 2:

        df['LOCALITY_NAME'] = address_parts[0].str.strip()
        df['CITY_NAME'] = address_parts[1].str.strip()

    # Verify selected State, City and Locality using location_mapping.csv
    selected_location = None

    if state and city and locality:

        selected_location = next(
            (
                item for item in get_location_data()
                if item['state'].casefold() == state.casefold()
                and item['city'].casefold() == city.casefold()
                and item['locality'].casefold() == locality.casefold()
            ),
            None
        )

    # Filter only when the complete location is valid
    if selected_location is not None:

        df = df[
            (df['CITY_NAME'].str.casefold() == city.casefold()) &
            (df['LOCALITY_NAME'].str.casefold() == locality.casefold())
        ].copy()

    else:

        df = df.iloc[0:0].copy()

    # Clean Price
    df[price_col] = pd.to_numeric(
        df[price_col], errors='coerce'
    )

    df = df.dropna(subset=[price_col])

    df = df[df[price_col] > 0]

    # Budget Filter
    min_budget = request.GET.get('min_budget', '').strip()
    max_budget = request.GET.get('max_budget', '').strip()

    try:

        if min_budget:
            df = df[df[price_col] >= float(min_budget)]

        if max_budget:
            df = df[df[price_col] <= float(max_budget)]

    except ValueError:

        min_budget = ''
        max_budget = ''

    # Lowest Price First
    df = df.sort_values(by=price_col)

    properties = []

    # Prepare matching property details
    for _, row in df.iterrows():

        if row.get('UNDER_CONSTRUCTION', 0) == 1:
            status = 'Under Construction'

        elif row.get('READY_TO_MOVE', 0) == 1:
            status = 'Ready to Move'

        elif row.get('RESALE', 0) == 1:
            status = 'Resale'

        else:
            status = 'Not Specified'

        area = pd.to_numeric(
            row.get('SQUARE_FT'), errors='coerce'
        )

        properties.append({

            'price': round(float(row[price_col]), 2),

            'bhk': row.get('BHK_NO.', ''),

            'area': round(float(area), 2) if pd.notna(area) else '',

            'bhk_type': row.get('BHK_OR_RK', ''),

            'address': row.get('ADDRESS', ''),

            'posted_by': row.get('POSTED_BY', ''),

            'status': status

        })

    return render(request, 'explore.html', {

        'properties': properties,

        'city': city,

        'locality': locality,

        'state': state,

        'min_budget': min_budget,

        'max_budget': max_budget

    })