import glob
import os
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
from streamlit_shap import st_shap
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, RobustScaler, StandardScaler
import streamlit as st
from xgboost import XGBRegressor

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="AutoScope | UK Used Car Market Intelligence",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Update this path to the folder containing your UK used car CSV files
DATA_PATH = r"C:\AIML Course\Data\Project_03\combined_finalcarsoutput.csv"


# ==========================================
# CACHED DATA PIPELINE & MODEL TRAINING
# ==========================================
@st.cache_resource(show_spinner="Loading UK market data & training models...")
def load_and_train_autoscope(data_path: str):
    all_files = glob.glob(data_path)
    if not all_files:
        rng = np.random.default_rng(42)
        n_synth = 4000
        brands = [
            "Ford",
            "Bmw",
            "Audi",
            "Mercedes",
            "Vw",
            "Toyota",
            "Vauxhall",
            "Hyundai",
        ]
        trans = ["Manual", "Automatic", "Semi-Auto"]
        fuels = ["Petrol", "Diesel", "Hybrid"]

        df = pd.DataFrame({
            "brand": rng.choice(brands, n_synth),
            "model": "Sample Model",
            "year": rng.integers(2013, 2021, n_synth),
            "transmission": rng.choice(trans, n_synth, p=[0.55, 0.25, 0.20]),
            "mileage": rng.integers(2000, 110000, n_synth),
            "fuelType": rng.choice(fuels, n_synth, p=[0.52, 0.40, 0.08]),
            "tax": rng.choice([0, 20, 30, 145, 150, 200], n_synth),
            "mpg": rng.uniform(32.0, 72.0, n_synth).round(1),
            "engineSize": rng.choice(
                [1.0, 1.2, 1.4, 1.5, 1.6, 2.0, 2.5, 3.0], n_synth
            ),
        })
        # Realistic synthetic pricing formula
        brand_prem = df["brand"].map({
            "Mercedes": 7500,
            "Bmw": 6800,
            "Audi": 6500,
            "Vw": 2000,
            "Toyota": 1500,
            "Hyundai": 800,
            "Ford": 0,
            "Vauxhall": -500,
        })
        df["price"] = (
            18000
            + brand_prem
            - (2020 - df["year"]) * 1450
            - df["mileage"] * 0.06
            + (df["engineSize"] - 1.5) * 4500
            + np.where(df["transmission"] != "Manual", 2200, 0)
            + rng.normal(0, 1200, n_synth)
        ).clip(2500, 75000)
        is_synthetic = True
    else:
        df_list = []
        for file in all_files:
            fname = os.path.basename(file).lower()
            if "unclean" in fname or "focus" in fname or "cclass" in fname:
                continue
            temp = pd.read_csv(file)
            temp.columns = temp.columns.str.strip().str.replace(
                "tax(£)", "tax", regex=False
            )
            # Only extract brand from filename if 'brand' column doesn't already exist
            if "brand" not in temp.columns:
                temp["brand"] = os.path.splitext(fname)[0].capitalize()
            df_list.append(temp)
        df = pd.concat(df_list, ignore_index=True)
        is_synthetic = False

    # --- Cleaning ---
    for col in ["brand", "transmission", "fuelType"]:
        df[col] = df[col].astype(str).str.strip()
    if "model" not in df.columns:
        df["model"] = "Unknown"
    df["model"] = df["model"].astype(str).str.strip()

    df = df.dropna(
        subset=[
            "price",
            "year",
            "mileage",
            "transmission",
            "fuelType",
            "tax",
            "mpg",
            "engineSize",
        ]
    ).drop_duplicates()
    snapshot_year = int(df["year"].max())

    valid = (
        (df["year"] >= 1998)
        & (df["year"] <= snapshot_year)
        & (df["price"] > 500)
        & (df["price"] < 200000)
        & (df["mileage"] >= 0)
        & (df["mileage"] < 400000)
        & (df["mpg"] > 5)
        & (df["mpg"] < 450)
        & (df["tax"] >= 0)
        & (
            (df["fuelType"] == "Electric")
            | ((df["engineSize"] >= 0.6) & (df["engineSize"] <= 7.0))
        )
    )
    df = df[valid].copy()

    # --- Feature Engineering ---
    def add_engineered_features(data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        out["car_age"] = (snapshot_year - out["year"]).clip(lower=0)
        out["mileage_per_year"] = out["mileage"] / (out["car_age"] + 1)
        out["engine_to_mpg_ratio"] = out["engineSize"] / (out["mpg"] + 1e-5)
        return out

    df = add_engineered_features(df)

    # --- 1. Supervised Price Regression (XGBoost) ---
    reg_num = [
        "car_age",
        "mileage",
        "mileage_per_year",
        "tax",
        "mpg",
        "engineSize",
        "engine_to_mpg_ratio",
    ]
    reg_cat = ["brand", "transmission", "fuelType"]

    reg_pre = ColumnTransformer([
        ("num", StandardScaler(), reg_num),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            reg_cat,
        ),
    ])

    xgb_pipe = Pipeline([
        ("pre", reg_pre),
        (
            "model",
            XGBRegressor(
                n_estimators=250,
                learning_rate=0.08,
                max_depth=7,
                subsample=0.8,
                colsample_bytree=0.8,
                n_jobs=-1,
                random_state=42,
            ),
        ),
    ])
    xgb_pipe.fit(df[reg_num + reg_cat], df["price"])

    # --- 2. Unsupervised PCA & Clustering ---
    clust_num = [
        "price",
        "car_age",
        "mileage",
        "mileage_per_year",
        "tax",
        "mpg",
        "engineSize",
        "engine_to_mpg_ratio",
    ]
    clust_cat = ["transmission", "fuelType"]

    clust_pre = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("power", PowerTransformer(method="yeo-johnson", standardize=False)),
                ("scaler", RobustScaler()),
            ]),
            clust_num,
        ),
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            clust_cat,
        ),
    ])


    # Sample up to 6,000 cars for responsive t-SNE + Agglomerative rendering
    sample_df = df.sample(min(6000, len(df)), random_state=42).copy()
    X_clust_all = clust_pre.fit_transform(df)
    X_clust_sub = clust_pre.transform(sample_df)

    pca = PCA(n_components=5, random_state=42)
    pca.fit(X_clust_all)
    X_pca_all = pca.transform(X_clust_all)
    X_pca_sub = pca.transform(X_clust_sub)

    # Fit K-Means on full data, then rank clusters 0..4 by Median Price (Budget -> Luxury)
    km_raw = KMeans(n_clusters=5, random_state=42, n_init=10)
    raw_labels_all = km_raw.fit_predict(X_pca_all)

    price_order = (
        pd.Series(df["price"].values)
        .groupby(raw_labels_all)
        .median()
        .sort_values()
        .index.tolist()
    )
    rank_map = {old_id: new_id for new_id, old_id in enumerate(price_order)}

    df["K-Means"] = [rank_map[lbl] for lbl in raw_labels_all]
    sample_df["K-Means"] = [
        rank_map[lbl] for lbl in km_raw.predict(X_pca_sub)
    ]

    # Fit Hierarchical (Agglomerative) on sample
    agg = AgglomerativeClustering(n_clusters=5, linkage="ward")
    sample_df["Hierarchical"] = agg.fit_predict(X_pca_sub)

    # Fit DBSCAN on sample
    db = DBSCAN(eps=0.60, min_samples=20)
    sample_df["DBSCAN"] = db.fit_predict(X_pca_sub)

    # Compute 2D t-SNE coordinates for sample
    tsne = TSNE(
        n_components=2,
        perplexity=35,
        random_state=42,
        init="pca",
        learning_rate="auto",
    )
    X_tsne_sub = tsne.fit_transform(X_pca_sub)

    sample_df["PC1"] = X_pca_sub[:, 0]
    sample_df["PC2"] = X_pca_sub[:, 1]
    sample_df["tSNE1"] = X_tsne_sub[:, 0]
    sample_df["tSNE2"] = X_tsne_sub[:, 1]

    # Build K-Means business segment metadata & profiles
    segment_names = {
        0: "Tier 1: Budget City Runarounds",
        1: "Tier 2: Near-New Compact Commuters",
        2: "Tier 3: High-Mileage Motorway Cruisers",
        3: "Tier 4: Modern Family SUVs & Crossovers",
        4: "Tier 5: Executive & Performance Flagships",
    }
    segment_descriptions = {
        0: "Older, high-mileage manual hatchbacks with small petrol engines and low purchase prices—ideal for first-time drivers and short urban commutes.",
        1: "Late-model, low-wear everyday hatchbacks offering high fuel economy (50+ MPG) and modern reliability at accessible mid-tier pricing.",
        2: "Former fleet saloons and estates with 2.0L diesel engines built for high annual motorway mileage, offering premium badges at mid-market prices.",
        3: "Spacious, automatic family vehicles balancing low-to-moderate mileage, modern cabin comfort, and versatile daily usability.",
        4: "Low-mileage luxury saloons, large SUVs, and performance models with large 2.5L–4.0L+ engines and premium price tags.",
    }

    profiles = {}
    for cid in range(5):
        sub = df[df["K-Means"] == cid]
        profiles[cid] = {
            "name": segment_names[cid],
            "desc": segment_descriptions[cid],
            "count": len(sub),
            "price_range": f"£{sub['price'].quantile(0.25):,.0f} – £{sub['price'].quantile(0.75):,.0f}",
            "median_price": f"£{sub['price'].median():,.0f}",
            "median_age": f"{sub['car_age'].median():.0f} yrs",
            "median_mileage": f"{sub['mileage'].median():,.0f} mi",
            "median_engine": f"{sub['engineSize'].median():.1f}L",
            "top_fuel": sub["fuelType"].mode()[0],
            "top_trans": sub["transmission"].mode()[0],
            "top_brands": ", ".join(sub["brand"].value_counts().head(3).index),
}
    return {
            "df": df,
            "sample_df": sample_df,
            "xgb_pipe": xgb_pipe,
            "clust_pre": clust_pre,
            "pca": pca,
            "km_raw": km_raw,
            "rank_map": rank_map,
            "profiles": profiles,
            "snapshot_year": snapshot_year,
            "is_synthetic": is_synthetic,
            "add_features_fn": add_engineered_features,
            }
artifacts = load_and_train_autoscope(DATA_PATH)
df_full = artifacts["df"]
sample_df = artifacts["sample_df"]

# HEADER & SIDEBAR CAR INPUTS


st.title("🚗 AutoScope: UK Used Car Market Intelligence")
st.markdown(
"Predict vehicle valuation using XGBoost, identify its market segment, "
"and explore the UK automotive landscape across PCA and t-SNE projections."
)
if artifacts["is_synthetic"]:
    st.info(
"ℹ️ Running in demo mode with synthetic UK market data. "
"Update DATA_PATH at the top of app.py to point to your local CSV folder."
)
st.sidebar.header("🔧 Enter Vehicle Specifications")
brands_list = sorted(df_full["brand"].unique().tolist())
trans_list = sorted(df_full["transmission"].unique().tolist())
fuel_list = sorted(df_full["fuelType"].unique().tolist())
in_brand = st.sidebar.selectbox(
"Brand",
brands_list,
index=brands_list.index("Bmw") if "Bmw" in brands_list else 0,
)
in_year = st.sidebar.slider(
"Registration Year", 2005, artifacts["snapshot_year"], 2018
)
in_mileage = st.sidebar.number_input(
"Mileage (miles)", min_value=0, max_value=300000, value=32000, step=1000
)
in_trans = st.sidebar.selectbox("Transmission", trans_list)
in_fuel = st.sidebar.selectbox("Fuel Type", fuel_list)
in_engine = st.sidebar.slider("Engine Size (Litres)", 0.0, 6.0, 2.0, step=0.1)
in_mpg = st.sidebar.slider("Fuel Economy (MPG)", 15.0, 150.0, 48.5, step=0.5)
in_tax = st.sidebar.number_input(
"Annual Road Tax (£)", min_value=0, max_value=600, value=145, step=5
)

# LIVE PREDICTION & SEGMENT ASSIGNMENT

input_raw = pd.DataFrame([{
"brand": in_brand,
"year": in_year,
"mileage": in_mileage,
"transmission": in_trans,
"fuelType": in_fuel,
"tax": in_tax,
"mpg": in_mpg,
"engineSize": in_engine,
}])
input_feat = artifacts["add_features_fn"](input_raw)

# Predict Price via XGBoost

predicted_price = float(artifacts["xgb_pipe"].predict(input_feat)[0])
input_feat["price"] = predicted_price

# Project into PCA space & assign K-Means market segment

input_clust_vec = artifacts["clust_pre"].transform(input_feat)
input_pca_vec = artifacts["pca"].transform(input_clust_vec)
raw_cluster_id = int(artifacts["km_raw"].predict(input_pca_vec)[0])
assigned_segment_id = artifacts["rank_map"][raw_cluster_id]
seg_profile = artifacts["profiles"][assigned_segment_id]

# Display Prediction & Segment Cards

st.subheader("1. Valuation & Market Segment Assignment")
col1, col2, col3 = st.columns([1.1, 1.4, 1.5])
with col1:
    st.metric(
label="Predicted Market Price (XGBoost)",
value=f"£{predicted_price:,.0f}",
delta=f"Segment Median: {seg_profile['median_price']}",
)
st.caption(
f"Typical Segment IQR: {seg_profile['price_range']}"
)
with col2:
    st.markdown(f"### {seg_profile['name']}")
st.write(seg_profile["desc"])
with col3:
    st.markdown("#### 📊 Typical Segment Benchmarks")
st.markdown(
f"- Top Brands: {seg_profile['top_brands']}\n"
f"- Median Age / Mileage: {seg_profile['median_age']} | {seg_profile['median_mileage']}\n"
f"- Dominant Powertrain: {seg_profile['median_engine']} {seg_profile['top_fuel']} ({seg_profile['top_trans']})\n"
f"- Market Share: {seg_profile['count']:,} listings"
)
st.divider()

# SHAP EXPLAINABILITY (LOCAL & GLOBAL)
# ==========================================
st.subheader("2. XGBoost Price Drivers (SHAP Explainability)")

@st.cache_resource
def get_shap_explainer(_xgb_pipe):
    # Extract the preprocessing step and final XGBoost model from the pipeline
    preprocessor = _xgb_pipe[:-1]
    model = _xgb_pipe[-1]
    explainer = shap.TreeExplainer(model)
    return preprocessor, explainer

preprocessor, explainer = get_shap_explainer(artifacts["xgb_pipe"])

# Helper to transform data & clean feature names (strips 'num__' / 'cat__' prefixes)
def transform_with_names(df):
    X_trans = preprocessor.transform(df)
    if hasattr(X_trans, "toarray"):
        X_trans = X_trans.toarray()
    try:
        raw_names = preprocessor.get_feature_names_out()
        clean_names = [name.split("__")[-1] for name in raw_names]
    except Exception:
        clean_names = [f"Feature {i}" for i in range(X_trans.shape[1])]
    return X_trans, clean_names

shap_col1, shap_col2 = st.columns(2)

# Left Plot: Local SHAP Waterfall for the User's Configured Car
with shap_col1:
    st.markdown("#### 🔍 Individual Valuation Breakdown (Your Car)")
    st.caption("How each feature pushes your car's price above or below the market baseline.")
    xgb_input = input_feat.drop(columns=["price"], errors="ignore")
    X_single, feat_names = transform_with_names(xgb_input)
    local_exp = explainer(X_single)
    local_exp.feature_names = feat_names

    fig_local, ax_local = plt.subplots(figsize=(7, 4.5))
    shap.plots.waterfall(local_exp[0], max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig_local, clear_figure=True)

# Right Plot: Global SHAP Summary across Market Sample
with shap_col2:
    st.markdown("#### 🌍 Overall Market Price Drivers (Global SHAP)")
    st.caption("Feature impact across the broader UK used car sample (red = high feature value, blue = low).")
    # Drop target/projection columns from sample_df so columns match xgb_input
    X_bg_raw = sample_df[xgb_input.columns]
    X_bg, _ = transform_with_names(X_bg_raw)
    global_shap_vals = explainer.shap_values(X_bg)

    fig_global, ax_global = plt.subplots(figsize=(7, 4.5))
    shap.summary_plot(global_shap_vals, X_bg, feature_names=feat_names, max_display=10, show=False)
    plt.tight_layout()
    st.pyplot(fig_global, clear_figure=True)
    
# INTERACTIVE PCA & t-SNE MARKET EXPLORER

st.subheader("2. Interactive Market Map: PCA & t-SNE Projections")
ctrl_col1, ctrl_col2 = st.columns([1, 2])
with ctrl_col1:
    algo_choice = st.selectbox(
"Select Clustering Algorithm",
options=["K-Means", "Hierarchical", "DBSCAN"],
index=0,
help="Switch segment labels across both PCA and t-SNE maps.",
)

# Format cluster labels cleanly for legend display

plot_df = sample_df.copy()
if algo_choice == "K-Means":
    plot_df["Segment"] = plot_df["K-Means"].map(
lambda x: artifacts["profiles"][x]["name"]
)
elif algo_choice == "Hierarchical":
    plot_df["Segment"] = plot_df["Hierarchical"].apply(
lambda x: f"Hierarchical Cluster {x}"
)
else:
    plot_df["Segment"] = plot_df["DBSCAN"].apply(
lambda x: "Noise / Outlier (-1)" if x == -1 else f"DBSCAN Cluster {x}"
)
plot_df = plot_df.sort_values("Segment")
chart_col1, chart_col2 = st.columns(2)

#Left Plot: PCA (PC1 vs PC2) with user's car highlighted as a star

with chart_col1:
    fig_pca = px.scatter(
plot_df,
x="PC1",
y="PC2",
color="Segment",
hover_data=["brand", "model", "year", "price", "mileage", "fuelType", "engineSize"],
title=f"PCA Projection (PC1 vs PC2) — {algo_choice}",
opacity=0.65,
height=520,
)
# Overlay the user's configured car onto the PCA map
fig_pca.add_trace(
go.Scatter(
x=[input_pca_vec[0, 0]],
y=[input_pca_vec[0, 1]],
mode="markers+text",
marker=dict(
size=18,
color="red",
symbol="star",
line=dict(width=2, color="black"),
),
name="Your Configured Car",
text=["Your Car"],
textposition="top center",
)
)
fig_pca.update_layout(
xaxis_title="PC1 (Age, Mileage & Depreciation)",
yaxis_title="PC2 (Engine Power vs. Fuel Economy)",
legend=dict(orientation="h", yanchor="bottom", y=-0.35),
)
st.plotly_chart(fig_pca, use_container_width=True)

#Right Plot: t-SNE Projection

with chart_col2:
    fig_tsne = px.scatter(
plot_df,
x="tSNE1",
y="tSNE2",
color="Segment",
hover_data=["brand", "model", "year", "price", "mileage", "fuelType", "engineSize"],
title=f"t-SNE Non-Linear Projection — {algo_choice}",
opacity=0.65,
height=520,
)
fig_tsne.update_layout(
xaxis_title="t-SNE Dimension 1",
yaxis_title="t-SNE Dimension 2",
legend=dict(orientation="h", yanchor="bottom", y=-0.35),
)
st.plotly_chart(fig_tsne, use_container_width=True)

#Expandable Full Segment Comparison Table

with st.expander("📋 View Full Business Segment Comparison Table (K-Means)"):
    summary_rows = []
for cid in range(5):
    p = artifacts["profiles"][cid]
summary_rows.append({
"Segment": p["name"],
"Listings": f"{p['count']:,}",
"Median Price": p["median_price"],
"Price IQR": p["price_range"],
"Median Age": p["median_age"],
"Median Mileage": p["median_mileage"],
"Typical Engine": p["median_engine"],
"Dominant Fuel": p["top_fuel"],
"Dominant Gearbox": p["top_trans"],
"Top Brands": p["top_brands"],
})
st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
