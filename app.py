import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pydeck as pdk

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from xgboost import XGBRegressor
import folium
from streamlit_folium import st_folium


# ------------------------------------
# Page config
# ------------------------------------
st.set_page_config(page_title="Airbnb Price Prediction", layout="wide")
st.title("🏠 Airbnb Price Prediction")

# ------------------------------------
# Upload dataset
# ------------------------------------
uploaded_file = st.file_uploader("📂 Upload Airbnb Dataset (CSV)", type=["csv"])

if uploaded_file is None:
    st.info("Please upload a dataset to start.")
    st.stop()

df_raw = pd.read_csv(uploaded_file)

# ------------------------------------
# Show RAW dataset
# ------------------------------------
st.subheader("📄 Dataset BEFORE preprocessing")
st.dataframe(df_raw.head())

df = df_raw.copy()

# ------------------------------------
# DATA CLEANING
# ------------------------------------
st.subheader("🛠 Data Preprocessing")

df.last_review.fillna(method="ffill", inplace=True)
df.first_review.fillna(method="ffill", inplace=True)
df.host_since.fillna(method="ffill", inplace=True)

df["bathrooms"].fillna(round(df["bathrooms"].median()), inplace=True)
df["review_scores_rating"].fillna(0, inplace=True)
df["bedrooms"].fillna(df["bathrooms"].median(), inplace=True)
df["beds"].fillna(df["bathrooms"].median(), inplace=True)
df["cleaning_fee"] = df["cleaning_fee"].astype(bool)
df["amenities"] = df["amenities"].apply(lambda x: len(x))

# Encode categorical variables
categorical_cols = [
    col for col in df.select_dtypes(include="object").columns
    if col != "cleaning_fee"
]
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    encoders[col] = le

st.success("Preprocessing completed successfully ✅")

# ------------------------------------
# Show CLEANED dataset
# ------------------------------------
st.subheader("📄 Dataset AFTER preprocessing")
st.dataframe(df.head())

# ------------------------------------
# DATA VISUALIZATION
# ------------------------------------
st.subheader("📊 Data Visualization")

col1, col2 = st.columns(2)

with col1:
    fig, ax = plt.subplots()
    sns.histplot(df["log_price"], bins=30, ax=ax)
    ax.set_title("Log Price Distribution")
    st.pyplot(fig)

with col2:
    fig, ax = plt.subplots()
    sns.countplot(x=df["room_type"], ax=ax)
    ax.set_title("Room Type Distribution")
    st.pyplot(fig)

# ------------------------------------
# CORRELATION HEATMAP
# ------------------------------------
st.subheader("🔗 Correlation Heatmap")
fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(df.corr(), cmap="coolwarm", ax=ax)
st.pyplot(fig)

# ------------------------------------
# MAP 1 — DATASET MAP (KEEP THIS)
# ------------------------------------
st.subheader("🗺 Airbnb Listings Map (Dataset Overview)")

map_df = df_raw[["latitude", "longitude"]].dropna()
map_df = map_df.rename(columns={"latitude": "lat", "longitude": "lon"})
st.map(map_df)
# ------------------------------------
# MODEL TRAINING
# ------------------------------------
st.subheader("🤖 Model Training")

X = df.drop([
    "id", "name", "log_price", "description", "first_review",
    "host_since", "last_review", "neighbourhood",
    "thumbnail_url", "zipcode"
], axis=1)

y = df["log_price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=101
)

model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=300,
    random_state=101
)

model.fit(X_train, y_train)
r2 = r2_score(y_test, model.predict(X_test))
st.success(f"Model trained successfully ✅ | R² Score: {r2:.3f}")


# ------------------------------------
# MAP 2 — CLICKABLE MAP (USER LOCATION)
# ------------------------------------
st.subheader("📍 Click on the Map to Select Location")

center_lat = df_raw["latitude"].mean()
center_lon = df_raw["longitude"].mean()

m = folium.Map(location=[center_lat, center_lon], zoom_start=11)

folium.CircleMarker(
    location=[center_lat, center_lon],
    radius=5,
    popup="Center",
    color="blue",
    fill=True,
).add_to(m)

map_data = st_folium(m, height=500, width=800)

# Extract clicked location
lat, lon = None, None

if map_data and map_data["last_clicked"]:
    lat = map_data["last_clicked"]["lat"]
    lon = map_data["last_clicked"]["lng"]

    st.success(f"📌 Selected Location → Latitude: {lat:.6f}, Longitude: {lon:.6f}")


# ------------------------------------
# USER PREDICTION
# ------------------------------------
st.subheader("💰 Predict Airbnb Price")

user_input = {}

for col in X.columns:
    if col == "latitude":
        if lat is None:
            st.warning("Please click on the map to select latitude")
            st.stop()
        user_input[col] = lat

    elif col == "longitude":
        if lon is None:
            st.warning("Please click on the map to select longitude")
            st.stop()
        user_input[col] = lon

    elif col == "cleaning_fee":
        user_input[col] = st.selectbox("Cleaning fee", [True, False])

    elif col in encoders:
        value = st.selectbox(col, encoders[col].classes_)
        user_input[col] = encoders[col].transform([value])[0]

    else:
        user_input[col] = st.number_input(
            col,
            float(df[col].min()),
            float(df[col].max()),
            float(df[col].mean())
        )


input_df = pd.DataFrame([user_input])

if st.button("Predict Price"):
    log_price_pred = model.predict(input_df)[0]
    real_price = np.exp(log_price_pred)

    st.metric("Estimated Price ($)", f"{real_price:.2f}")

    st.subheader("📍 Selected Location")
    st.map(pd.DataFrame({"lat": [lat], "lon": [lon]}))
