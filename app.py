"""Interactive Streamlit dashboard for generated resale analytics."""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from yamaha_resale.modeling import CATEGORICAL_FEATURES, FEATURES, MODEL_PATH, TARGET
from yamaha_resale.paths import DATA_PATH, REPORTS_DIR

st.set_page_config(page_title="Yamaha Resale Intelligence", page_icon="🏍️", layout="wide")
st.title("Yamaha Resale Intelligence")
st.caption("A data science portfolio demonstration using simulated listings — not Yamaha company data.")


@st.cache_data
def load_data(path: str) -> pd.DataFrame:
    data = pd.read_csv(path, parse_dates=["listing_date"])
    data["listing_month"] = data["listing_date"].dt.strftime("%b")
    data["listing_year"] = data["listing_date"].dt.year
    return data


@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


if not DATA_PATH.exists():
    st.error("Dataset not found. Run `python scripts/run_pipeline.py` from the project directory first.")
    st.stop()

data = load_data(str(DATA_PATH))
st.sidebar.header("Explore listings")
models = st.sidebar.multiselect("Model labels", sorted(data["model"].unique()), default=sorted(data["model"].unique()))
states = st.sidebar.multiselect("States", sorted(data["state"].unique()), default=sorted(data["state"].unique()))
years = sorted(data["listing_year"].unique())
selected_years = st.sidebar.slider("Listing year", int(min(years)), int(max(years)), (int(min(years)), int(max(years))))

view = data[
    data["model"].isin(models)
    & data["state"].isin(states)
    & data["listing_year"].between(selected_years[0], selected_years[1])
]

if view.empty:
    st.warning("No rows match these filters. Choose a wider selection.")
    st.stop()

first, second, third, fourth = st.columns(4)
first.metric("Simulated listings", f"{len(view):,}")
second.metric("Median resale price", f"₹{view[TARGET].median():,.0f}")
third.metric("Median bike age", f"{view['bike_age_years'].median():.1f} years")
fourth.metric("Median retention", f"{(view[TARGET] / view['original_price_inr']).median():.0%}")

left, right = st.columns(2)
with left:
    st.subheader("Resale price by model label")
    model_prices = view.groupby("model", as_index=False)[TARGET].median().sort_values(TARGET)
    st.bar_chart(model_prices.set_index("model"))
with right:
    st.subheader("Condition and resale price")
    st.scatter_chart(view, x="condition_score", y=TARGET, color="segment", size="engine_cc")

left, right = st.columns(2)
with left:
    st.subheader("Median price by city tier")
    tier_prices = view.groupby("city_tier", as_index=False)[TARGET].median().sort_values(TARGET)
    st.bar_chart(tier_prices.set_index("city_tier"))
with right:
    st.subheader("Age and value retention")
    age_view = view.assign(retention=view[TARGET] / view["original_price_inr"])
    age_curve = age_view.groupby(pd.cut(age_view["bike_age_years"], bins=10, duplicates="drop"), observed=True)["retention"].median()
    age_curve.index = age_curve.index.astype(str)
    st.line_chart(age_curve)

st.divider()
st.subheader("Resale price estimate")
st.write("Enter a simulated profile to see the model output. This is not a real-world valuation.")
if not MODEL_PATH.exists():
    st.info("Model artifact is missing. Run `python scripts/run_pipeline.py` to train it.")
else:
    model = load_model(str(MODEL_PATH))
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        chosen_model = a.selectbox("Model", sorted(data["model"].unique()))
        chosen_state = b.selectbox("State", sorted(data["state"].unique()))
        chosen_tier = c.selectbox("City tier", ["Tier 1", "Tier 2", "Tier 3"])
        d, e, f = st.columns(3)
        chosen_year = d.slider("Model year", 2014, int(data["model_year"].max()), 2022)
        chosen_odo = e.number_input("Odometer (km)", min_value=500, max_value=180_000, value=24_000, step=500)
        chosen_owner = f.selectbox("Owner count", [1, 2, 3, 4])
        g, h, i = st.columns(3)
        chosen_condition = g.slider("Condition score", 1.0, 5.0, 4.0, 0.1)
        chosen_insurance = h.selectbox("Insurance", ["active", "expired"])
        chosen_service = i.selectbox("Service history", ["documented", "partial", "unknown"])
        submitted = st.form_submit_button("Estimate resale price")

    if submitted:
        row = data[data["model"] == chosen_model].iloc[0]
        model_year = min(chosen_year, pd.Timestamp.now().year)
        profile = {
            "engine_cc": int(row["engine_cc"]), "model_year": model_year,
            "bike_age_years": max(0.2, 2026 - model_year), "odometer_km": chosen_odo,
            "owner_count": chosen_owner, "claimed_mileage_kmpl": float(row["claimed_mileage_kmpl"]),
            "condition_score": chosen_condition, "original_price_inr": int(row["original_price_inr"]),
            "model": chosen_model, "segment": row["segment"], "state": chosen_state,
            "city_tier": chosen_tier, "insurance_status": chosen_insurance,
            "service_history": chosen_service, "seller_type": "individual", "listing_month": "Jun",
        }
        estimate = max(0, float(model.predict(pd.DataFrame([profile])[FEATURES])[0]))
        st.success(f"Simulated model estimate: ₹{estimate:,.0f}")

metrics_file = REPORTS_DIR / "metrics.json"
if metrics_file.exists():
    with st.expander("Model evaluation details"):
        metrics = pd.read_json(metrics_file, typ="series")
        st.json(metrics.to_dict())
        st.caption("The holdout and score are synthetic-data diagnostics only.")

with st.expander("Data sample"):
    st.dataframe(view.head(100), use_container_width=True)
