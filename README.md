# AutoScope-Mapping-the-UK-Used-Car-Market-using-Clustering-and-Dimensionality-Reduction
🚗 AutoScope: UK Used Car Market Intelligence
Interactive used-car valuation, market segmentation, and explainable machine learning with Streamlit.
AutoScope combines an XGBoost price-regression model with PCA-based clustering to explore structure in UK used-car listings. A browser-based dashboard lets users configure a vehicle, see an estimated price and assigned market tier, inspect SHAP explanations, and compare clustering algorithms on interactive PCA and t-SNE maps.
> **Implementation note:** This README documents the supplied `auto_scope_uk.py` source. The application has not been end-to-end tested here, and no market-wide performance metrics or empirical findings are being claimed.
Features
Vehicle valuation: Predict an indicative GBP price using an `XGBRegressor` pipeline.
Five price-ordered market tiers: Assign the configured car to a K-Means cluster and rank the five clusters by observed median price.
Segment profiles: Show median price, interquartile price range, age, mileage, engine size, common fuel/transmission types, and top brands.
Explainable predictions: Local SHAP waterfall and global SHAP summary plots for the fitted XGBoost model.
Interactive market explorer: Switch between K-Means, agglomerative hierarchical clustering, and DBSCAN labels on Plotly PCA and t-SNE scatterplots.
Configured-car marker: Highlight the user's vehicle on the PCA map.
Demo mode: Automatically generate 4,000 synthetic sample listings if the configured CSV path finds no files.
Technology
Area	Libraries / methods
Web app	Streamlit
Data handling	pandas, NumPy
Regression	XGBoost (`XGBRegressor`)
Preprocessing	`ColumnTransformer`, `Pipeline`, `StandardScaler`, `RobustScaler`, `PowerTransformer`, `OneHotEncoder`
Clustering	K-Means, agglomerative clustering (Ward linkage), DBSCAN
Dimensionality reduction	PCA (5 components), t-SNE (2 components)
Explainability	SHAP (`TreeExplainer`)
Charts	Plotly, Matplotlib
How it works
1. Load and clean listings
At startup, AutoScope reads the file(s) matching `DATA_PATH`. If no files match, it falls back to a reproducible synthetic dataset (`seed=42`) with 4,000 rows. For CSV inputs, the code normalizes the `tax(£)` column to `tax`, adds a brand derived from the filename only if needed, removes duplicates and records missing required fields, and filters implausible numeric values. If a `model` column is absent, it fills in `Unknown`.
Required dataset columns:
`price`, `year`, `mileage`, `transmission`, `fuelType`, `tax` (or `tax(£)`), `mpg`, `engineSize`.
For real data, `brand` can be included in the CSV or derived from the file name. `model` is optional.
The app derives:
`car_age = max(snapshot_year - year, 0)` where `snapshot_year` is the maximum registration year in the loaded data.
`mileage_per_year = mileage / (car_age + 1)`.
`engine_to_mpg_ratio = engineSize / (mpg + 1e-5)`.
2. Train the valuation model
The XGBoost pipeline standardizes numeric predictors and one-hot encodes `brand`, `transmission`, and `fuelType`. The label is `price`.
Configured XGBoost settings include 250 estimators, learning rate 0.08, maximum depth 7, subsampling 0.8, and random seed 42.
Important: The provided code fits on all available cleaned rows. It does not implement a train/test split, cross-validation, or report MAE/RMSE/R². Treat valuations as exploratory, not validated market appraisals.
3. Build clusters and projections
The clustering feature set includes price, vehicle age, mileage, annualized mileage, tax, MPG, engine size, engine-to-MPG ratio, transmission, and fuel type. Numeric features undergo Yeo-Johnson power transformation and robust scaling; categorical features are one-hot encoded.
PCA: Reduces the transformed dataset to 5 components.
K-Means: Fits 5 clusters on the full PCA-transformed dataset (`n_init=10`, `random_state=42`).
Hierarchical: Fits 5 Ward-linkage clusters on a sample of at most 6,000 records.
DBSCAN: Fits on that same sample with `eps=0.60`, `min_samples=20`; label `-1` means noise/outlier.
t-SNE: Creates a two-dimensional visualization of the sample (`perplexity=35`, `init="pca"`, `learning_rate="auto"`).
The K-Means IDs are sorted by median price to produce five ordered tiers. Hierarchical and DBSCAN labels are shown as alternative exploratory views, not mapped to the same business-tier names.
4. Predict and interpret a configured car
Sidebar selections create a single sample record. AutoScope engineers the same features, predicts a price with XGBoost, inserts that predicted price into the clustering feature set, transforms through the fitted PCA, and assigns the nearest trained K-Means cluster. SHAP visualizations help show how the model's transformed features relate to its predicted price.
Five display tiers
The source assigns the following predefined business-facing names to the five K-Means clusters after sorting them by median price:
Tier 1: Budget City Runarounds
Tier 2: Near-New Compact Commuters
Tier 3: High-Mileage Motorway Cruisers
Tier 4: Modern Family SUVs & Crossovers
Tier 5: Executive & Performance Flagships
These names and their longer descriptions are hard-coded in the application. The segment statistics themselves are calculated from the loaded dataset. The descriptions should be checked against actual cluster profiles rather than assumed to hold for every dataset.
Run locally
Prerequisites
Python with support for the imported libraries below
A terminal and a browser
Optionally, a CSV dataset with the required schema
1. Clone the repository
```bash
git clone https://github.com/akamit1980/AutoScope-Mapping-the-UK-Used-Car-Market-using-Clustering-and-Dimensionality-Reduction.git
cd AutoScope-Mapping-the-UK-Used-Car-Market-using-Clustering-and-Dimensionality-Reduction
```
2. Create a virtual environment
```bash
python -m venv .venv
```
Activate on Windows PowerShell:
```powershell
.\.venv\Scripts\Activate.ps1
```
Or on macOS/Linux:
```bash
source .venv/bin/activate
```
3. Install required packages
If a maintained `requirements.txt` is added to this repository, prefer it. Otherwise, the following covers the application's direct imports (versions are not pinned or verified):
```bash
python -m pip install numpy pandas shap matplotlib streamlit-shap plotly scikit-learn streamlit xgboost
```
4. Configure the dataset
The uploaded script currently sets a machine-specific Windows path:
```python
DATA_PATH = r"C:\AIML Course\Data\Project_03\combined_finalcarsoutput.csv"
```
Change this to your actual CSV file before running against real listings, for example:
```python
DATA_PATH = "data/combined_finalcarsoutput.csv"
```
You may also use a file glob such as `data/*.csv` if the files share the expected schema. Files with `unclean`, `focus`, or `cclass` in their filenames are skipped by the existing loading logic.
If the path matches no files, the app generates synthetic demonstration data instead. This fallback is not evidence about real UK prices.
5. Start Streamlit
Run this from the folder containing `auto_scope_uk.py`:
```bash
streamlit run auto_scope_uk.py
```
Streamlit will provide a local address for the dashboard.
Dashboard guide
Use the sidebar to set brand, registration year, mileage, transmission, fuel type, engine size, MPG, and road tax.
Review the predicted price and assigned K-Means market tier.
Examine the local SHAP waterfall and global SHAP summary to understand modeled price drivers.
Compare PCA and t-SNE projections; change the clustering-algorithm dropdown to examine different group assignments.
Open the segment comparison section to compare typical statistics across the five K-Means tiers.
Project files
`auto_scope_uk.py`: Streamlit app, preprocessing, model fitting, explainability, and visualizations.
`README.md`: Project overview and setup instructions.
> Other repository files, datasets, and deployed assets were not available for verification. Add them to this section as appropriate.
Current limitations and known code issues
A model evaluation holdout and numerical regression/clustering metrics are not implemented in the provided script.
All models are trained during cached application startup; larger datasets or SHAP plots can be computationally intensive.
The synthetic fallback is a demo, not a substitute for licensed and representative market data.
Five clusters are requested for K-Means and hierarchical clustering; their business relevance is not independently validated.
`snapshot_year` comes from the data's maximum vehicle year, not the current calendar year.
Review the segment comparison block: In the provided file, the append operation is outside the `for cid in range(5)` loop, so it collects only the final tier, and the dataframe is displayed outside the intended expander.
Depending on installed package versions and source-file layout, additional compatibility or formatting adjustments may be needed. The code has not been run end to end here.
Suggested improvements
Add a reproducible, pinned dependency file and specify a tested Python version.
Make `DATA_PATH` configurable from the UI or an environment variable.
Evaluate regression on held-out real listings and report MAE/RMSE/R².
Quantify cluster quality and inspect cluster stability across seeds and hyperparameters.
Derive segment explanations from computed profiles rather than relying on fixed descriptions.
Save representative dashboard screenshots and document actual analytical findings.
Author - Abhinav Kumar Amit
Developed by akamit1980.
License and data usage
Add a `LICENSE` file to define reuse permissions. Confirm the original data provider's licence and redistribution rules before publishing any real listings.
