# %% [markdown]
# # MIA 5100 Machine Learning — Assignment 2
# ## Predicting Road Traffic Accident Severity
#
# **Goal.** Analyse the road-accident dataset and predict `Accident_Severity` (*Slight*, *Serious*, *Fatal*)
# with a Multi-Layer Perceptron (MLP), tune it, combine models into ensembles, and evaluate everything with
# accuracy, precision, recall, F1-score and ROC-AUC.
#
# The notebook follows the structure of the assignment brief:
#
# | Section | Brief item |
# |---|---|
# | **1. Feature Engineering** | |
# | 1.1 | Prepare data for downstream analysis |
# | 1.2 | Feature importance plots and feature selection (redundant / irrelevant features) |
# | 1.3 | Feature scaling (standardisation of numerical features) |
# | 1.4 | Encoding of categorical variables (one-hot / label encoding) |
# | **2. Modelling & Evaluation** | |
# | 2.1 | 80/20 train–test split and an MLP model |
# | 2.2 | Hyperparameter tuning with Random Search and Grid Search |
# | 2.3 | Ensemble methods |
# | 2.4 | Evaluation with accuracy, precision, recall, F1-score and ROC-AUC |
#
# **Data:** `data/Road Accident Data.xlsx` — one row per recorded accident (307,973 rows, 21 columns, accidents
# dated 2021–2022). The records follow the format of the UK Department for Transport's STATS19 road-safety data.

# %% [markdown]
# ### Setup
# All libraries are standard parts of the scientific Python stack. A single random seed (`SEED`) is used
# everywhere so the whole notebook is reproducible.

# %%
# --- Standard library ---
import time        # measure training times
import warnings    # silence noisy convergence warnings

# --- Data handling and plotting ---
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display                      # show DataFrames from inside a cell
from scipy.stats import chi2_contingency, loguniform      # chi² test (Cramér's V) and log-uniform sampling

# --- scikit-learn: preprocessing, models, tuning and metrics ---
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (BaggingClassifier, HistGradientBoostingClassifier, RandomForestClassifier,
                              StackingClassifier, VotingClassifier)
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve, balanced_accuracy_score)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

# Early-stopped MLPs can hit max_iter during the search; the warning adds nothing useful
warnings.filterwarnings("ignore", category=ConvergenceWarning)

# Display settings for wide tables and a clean plot style
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 160)
sns.set_theme(style="whitegrid")

# Global constants: random seed for reproducibility and the dataset location
SEED = 42
DATA_PATH = "data/Road Accident Data.xlsx"

# %% [markdown]
# ---
# # 1. Feature Engineering
# ## 1.1 Prepare data for downstream analysis
#
# ### 1.1.1 Load and inspect the raw data

# %%
# Read the Excel sheet into a DataFrame (takes about a minute for ~300k rows)
raw = pd.read_excel(DATA_PATH)
print("Shape:", raw.shape)

# Preview the first rows
raw.head()

# %%
# One row per column: data type, number/share of missing values and number of distinct values
overview = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "missing": raw.isna().sum(),
    "missing_%": (raw.isna().mean() * 100).round(2),
    "n_unique": raw.nunique(),
})

overview

# %%
# Frequency of each severity level as recorded in the raw file
raw["Accident_Severity"].value_counts()

# %% [markdown]
# **Observations from the inspection**
#
# * **Target typo.** `Accident_Severity` has a fourth level, `Fetal` (49 rows), which is a misspelling of `Fatal`.
# * **Category typo.** `Junction_Control` contains both `Auto traffic signal` and `Auto traffic sigl`.
# * **Missing values.**
#   * `Carriageway_Hazards` is ~98% empty. In STATS19 an empty value means *no hazard*, so it is information, not noise.
#   * `Weather_Conditions`, `Road_Type`, `Road_Surface_Conditions` and `Time` have a small number of gaps.
# * **`Accident_Index` is not a usable identifier.** It was damaged when the file was saved in Excel (see below).
# * **Date/Time.** `Accident Date` and `Time` are not directly usable by a model. Hour of day and month are extracted from them.
# * **Strong class imbalance.** Roughly 85% *Slight*, 13% *Serious*, 1.3% *Fatal*. This drives several decisions later on.

# %%
# Count how many IDs are text vs. numbers: Excel converted many IDs to numbers,
# so different accidents now share the same "ID"
print(raw["Accident_Index"].map(type).value_counts(), "\n")

# Size of the largest group of rows sharing one ID value
print("Rows sharing the single most frequent index value:",
      raw["Accident_Index"].value_counts().iloc[0])

# %%
# Compare the recorded Day_of_Week with the weekday computed from Accident Date
match = (raw["Accident Date"].dt.day_name() == raw["Day_of_Week"]).mean()

print(f"Share of rows where Day_of_Week equals the weekday of Accident Date: {match:.1%}")

# %% [markdown]
# * About 110k `Accident_Index` values were stored as integers (e.g. `201000000`), so one "ID" covers more than
#   100k unrelated accidents. The column carries no information about the accident and cannot be trusted to
#   group rows, so it is dropped. Each row is treated as an independent accident record.
# * The year in `Accident Date` was shifted in this version of the data, so the recorded `Day_of_Week` never
#   matches the calendar weekday of the date. We therefore **keep the recorded `Day_of_Week`** and do not
#   derive a weekday from the date. Only **month** (seasonality) and **year** are taken from the date.

# %% [markdown]
# ### 1.1.2 Cleaning
# Approach:
# 1. Fix the two spelling errors.
# 2. Missing `Carriageway_Hazards` → explicit category `"None"`, since an empty value means no hazard was present.
# 3. Missing `Road_Surface_Conditions`, `Road_Type`, `Weather_Conditions` (< 2% each) → the most frequent category
#    (mode). The share is small, so mode imputation barely changes the distributions and keeps every row.
#    To avoid leakage, the mode is computed from the training data only (see 1.1.4).
# 4. Rows with missing `Time` (17 rows, 0.006%) are dropped, because hour of day cannot be imputed meaningfully.
# 5. Exact duplicate rows are dropped.

# %%
# Work on a copy so the raw data stays untouched
df = raw.copy()

# 1. Fix spelling errors in the target and in Junction_Control
df["Accident_Severity"] = df["Accident_Severity"].replace({"Fetal": "Fatal"})
df["Junction_Control"] = df["Junction_Control"].replace({"Auto traffic sigl": "Auto traffic signal"})

# 2. An empty hazard field means "no hazard" -> make it an explicit category
df["Carriageway_Hazards"] = df["Carriageway_Hazards"].fillna("None")

# 4. Drop the 17 rows that have no time (hour cannot be derived)
df = df.dropna(subset=["Time"])

# Drop the corrupted identifier, then 5. remove exact duplicate rows
df = df.drop(columns=["Accident_Index"]).drop_duplicates().reset_index(drop=True)

# Check the result: new shape and the cleaned target (now 3 classes)
print("Shape after cleaning:", df.shape)
df["Accident_Severity"].value_counts()

# %% [markdown]
# ### 1.1.3 Derived features
# * `Hour` (0–23) from `Time`: risk varies strongly over the day (night-time driving, rush hours).
# * `Month` (1–12) from `Accident Date`: seasonality (daylight hours, weather).
# * `Year` from `Accident Date`: captures any level shift between the two years.
#
# After extraction, the raw `Accident Date` and `Time` columns are dropped.

# %%
# Extract hour of day from the time object, and month/year from the date
df["Hour"] = df["Time"].map(lambda t: t.hour)
df["Month"] = df["Accident Date"].dt.month
df["Year"] = df["Accident Date"].dt.year

# The raw date/time columns are no longer needed
df = df.drop(columns=["Accident Date", "Time"])

# Name the target and group the candidate features by type
TARGET = "Accident_Severity"

NUM_COLS = ["Latitude", "Longitude", "Number_of_Casualties", "Number_of_Vehicles", "Speed_limit",
            "Hour", "Month", "Year"]

CAT_COLS = ["Day_of_Week", "Junction_Control", "Junction_Detail", "Light_Conditions", "Carriageway_Hazards",
            "Local_Authority_(District)", "Police_Force", "Road_Surface_Conditions", "Road_Type",
            "Urban_or_Rural_Area", "Weather_Conditions", "Vehicle_Type"]

print(len(NUM_COLS), "numerical +", len(CAT_COLS), "categorical candidate features")

# Summary statistics of the numerical features
df[NUM_COLS].describe().T

# %% [markdown]
# ### 1.1.4 Hold-out split (80/20, stratified)
# The split required in 2.1 is created **here**, before any data-driven step (imputation, feature selection,
# scaling, encoding). This way every one of those steps is learned from the training data only, and the
# 20% test set stays unseen until the final evaluation. Section 2.1 reuses exactly this split.
#
# * `stratify=y` keeps the rare *Fatal* class at the same proportion in both sets.
# * After the split, the missing categorical values from 1.1.2 are filled with the **training** mode.

# %%
# Separate the input features (X) from the target (y)
X = df.drop(columns=[TARGET])
y = df[TARGET]

# 80/20 split; stratify keeps the class proportions equal in both sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=SEED)

# Most frequent category of each column, learned from the training set only
MODE_IMPUTE_COLS = ["Road_Surface_Conditions", "Road_Type", "Weather_Conditions"]
train_modes = X_train[MODE_IMPUTE_COLS].mode().iloc[0]

# Fill the gaps in both sets with the training modes
X_train = X_train.fillna(train_modes)
X_test = X_test.fillna(train_modes)

# Confirm the imputation and the split sizes
print("Training modes used for imputation:\n", train_modes.to_string(), "\n")
print("Remaining missing values — train:", X_train.isna().sum().sum(), "| test:", X_test.isna().sum().sum())
print(f"Train: {len(X_train):,} rows ({len(X_train)/len(X):.0%}) | Test: {len(X_test):,} rows ({len(X_test)/len(X):.0%})")

# %% [markdown]
# ### 1.1.5 Exploratory view of the target
# The bar chart shows the class imbalance. The line chart shows how the share of severe outcomes changes with
# two intuitive risk factors (speed limit, urban/rural). This confirms that the features carry *some* signal,
# although each one only modestly.

# %%
# Three side-by-side panels
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))

# Panel 1: number of accidents per severity class, labelled with its percentage
y_train.value_counts().plot.bar(ax=axes[0], color=["#4C72B0", "#DD8452", "#C44E52"])
axes[0].set_title("Class distribution (training set)")
axes[0].set_ylabel("Number of accidents")

for p in axes[0].patches:
    axes[0].annotate(f"{p.get_height()/len(y_train):.1%}", (p.get_x() + p.get_width() / 2, p.get_height()),
                     ha="center", va="bottom")

# Panel 2: share of Serious/Fatal accidents at each speed limit
sev_by_speed = pd.crosstab(X_train["Speed_limit"], y_train, normalize="index")[["Serious", "Fatal"]] * 100
sev_by_speed.plot(marker="o", ax=axes[1])
axes[1].set_title("% Serious / Fatal by speed limit")
axes[1].set_ylabel("% of accidents")

# Panel 3: share of Serious/Fatal accidents in urban vs. rural areas
sev_by_area = pd.crosstab(X_train["Urban_or_Rural_Area"], y_train, normalize="index")[["Serious", "Fatal"]] * 100
sev_by_area.plot.bar(ax=axes[2], rot=0)
axes[2].set_title("% Serious / Fatal by area type")

plt.tight_layout()
plt.show()

# %% [markdown]
# ## 1.2 Feature importance and feature selection
#
# The feature set is reduced in two steps:
#
# 1. **Redundant features:** pairs of features that carry the same information.
#    * Numerical: Pearson correlation.
#    * Categorical: **Cramér's V**, an association measure in [0, 1] based on the χ² statistic (Cramér, 1946).
# 2. **Irrelevant features:** features that do not help predict severity. Three complementary techniques are used:
#    * **Random-forest impurity importance** (Breiman, 2001): fast, but biased towards continuous and high-cardinality features.
#    * **Permutation importance** on a validation set: the drop in ROC-AUC when one feature is shuffled. It is
#      model-agnostic, is measured on unseen data, and is not affected by the cardinality bias above.
#    * **Mutual information** between each feature and the target: model-free and captures non-linear dependence.
#
# All of this is computed on the **training set only**, split once more into a fitting part (75%) and a
# validation part (25%).

# %% [markdown]
# ### 1.2.1 Redundancy — correlation and Cramér's V

# %%
def cramers_v(a, b):
    """Cramér's V association between two categorical series (0 = independent, 1 = perfectly associated)."""
    table = pd.crosstab(a, b)                             # contingency table of the two features
    chi2 = chi2_contingency(table, correction=False)[0]   # chi-squared statistic
    n = table.values.sum()                                # number of observations
    r, k = table.shape                                    # number of levels of each feature
    return np.sqrt(chi2 / (n * (min(r, k) - 1)))          # normalise chi² to the [0, 1] range


# Symmetric matrix of Cramér's V for every pair of categorical features (diagonal = 1)
cramers = pd.DataFrame(np.eye(len(CAT_COLS)), index=CAT_COLS, columns=CAT_COLS)

for i, a in enumerate(CAT_COLS):
    for b in CAT_COLS[i + 1:]:
        cramers.loc[a, b] = cramers.loc[b, a] = cramers_v(X_train[a], X_train[b])

# Left: Cramér's V heatmap; right: Pearson correlation heatmap of the numerical features
fig, axes = plt.subplots(1, 2, figsize=(19, 7.5), gridspec_kw={"width_ratios": [1.35, 1]})

sns.heatmap(cramers, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=axes[0], cbar=False)
axes[0].set_title("Cramér's V between categorical features")

sns.heatmap(X_train[NUM_COLS].corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=axes[1])
axes[1].set_title("Pearson correlation between numerical features")

plt.tight_layout()
plt.show()

# %%
# Keep only the upper triangle (each pair once), flatten it and sort by strength of association
pairs = (cramers.where(np.triu(np.ones(cramers.shape, dtype=bool), k=1)).stack()
         .sort_values(ascending=False).rename("cramers_v"))

# The six most strongly associated categorical pairs
pairs.head(6).to_frame()

# %% [markdown]
# **Redundancy findings**
#
# * `Local_Authority_(District)` and `Police_Force` have **Cramér's V = 1.00**. Every local authority belongs to
#   exactly one police force, so the two columns describe the same geography at two levels of detail.
#   We drop `Local_Authority_(District)`:
#   * With 422 levels it would add ~420 sparse one-hot columns, a large increase in model complexity.
#   * Its geographic information is already covered by `Police_Force` (51 levels) and the continuous
#     `Latitude`/`Longitude`.
# * The other pairs (e.g. `Junction_Control`–`Junction_Detail`, `Road_Surface_Conditions`–`Weather_Conditions`, ≈0.49)
#   are only moderately associated. Each still carries some information of its own, so they are judged on
#   relevance in the next step.
# * The numerical features are only weakly correlated (|r| ≤ 0.37, Latitude vs. Longitude), so none is redundant.

# %%
# Features judged redundant in the analysis above
REDUNDANT = ["Local_Authority_(District)"]

# %% [markdown]
# ### 1.2.2 Relevance — feature importance plots
# Tree models need numbers but not one-hot columns, so categories are mapped to integer codes with an
# `OrdinalEncoder` for this analysis only. A random forest splits on ranges of these codes, so an arbitrary
# order does not matter here. That is not true for the MLP, which gets one-hot encoding in 1.4.
#
# `class_weight="balanced"` makes the forest pay attention to the rare *Serious*/*Fatal* classes instead of
# optimising for *Slight* only.

# %%
# Split the training set again: 75% to fit the forest, 25% to validate importance on unseen rows
X_fit, X_val, y_fit, y_val = train_test_split(X_train, y_train, test_size=0.25, stratify=y_train,
                                              random_state=SEED)

# Map each category to an integer code (for the tree model only)
ord_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

X_fit_ord = X_fit[NUM_COLS + CAT_COLS].copy()
X_val_ord = X_val[NUM_COLS + CAT_COLS].copy()

X_fit_ord[CAT_COLS] = ord_enc.fit_transform(X_fit[CAT_COLS])   # learn the codes on the fitting part
X_val_ord[CAT_COLS] = ord_enc.transform(X_val[CAT_COLS])       # apply the same codes to validation

# Class-weighted random forest used to measure importance
rf_imp = RandomForestClassifier(n_estimators=200, min_samples_leaf=20, class_weight="balanced",
                                n_jobs=-1, random_state=SEED)
rf_imp.fit(X_fit_ord, y_fit)

# (a) Impurity-based importance: how much each feature reduces impurity across all tree splits
imp_impurity = pd.Series(rf_imp.feature_importances_, index=X_fit_ord.columns)

# (b) Permutation importance: drop in validation ROC-AUC when a feature is shuffled (5 repeats)
perm = permutation_importance(rf_imp, X_val_ord, y_val, scoring="roc_auc_ovr", n_repeats=5,
                              random_state=SEED, n_jobs=-1)

imp_perm = pd.Series(perm.importances_mean, index=X_fit_ord.columns)
imp_perm_std = pd.Series(perm.importances_std, index=X_fit_ord.columns)

# (c) Mutual information with the target, on a 60k-row sample for speed
mi_sample = X_fit_ord.sample(60_000, random_state=SEED)

imp_mi = pd.Series(
    mutual_info_classif(mi_sample, y_fit.loc[mi_sample.index],
                        discrete_features=[c in CAT_COLS for c in mi_sample.columns], random_state=SEED),
    index=X_fit_ord.columns)

# Gather the three measures in one table, sorted by permutation importance
importance = pd.DataFrame({"RF impurity": imp_impurity, "Permutation (ΔAUC)": imp_perm,
                           "Permutation std": imp_perm_std, "Mutual information": imp_mi})

importance.sort_values("Permutation (ΔAUC)", ascending=False).round(4)

# %%
# Three horizontal bar charts, one per importance measure, sharing the same feature order
fig, axes = plt.subplots(1, 3, figsize=(19, 6.5), sharey=False)

order = imp_perm.sort_values().index                                     # order by permutation importance
colors = ["#C44E52" if f in REDUNDANT else "#4C72B0" for f in order]     # redundant feature in red

# Impurity importance
axes[0].barh(order, imp_impurity[order], color=colors)
axes[0].set_title("Random-forest impurity importance")

# Permutation importance with its standard deviation as error bars
axes[1].barh(order, imp_perm[order], xerr=imp_perm_std[order], color=colors)
axes[1].axvline(0, color="black", lw=0.8)
axes[1].set_title("Permutation importance (drop in ROC-AUC)")

# Mutual information
axes[2].barh(order, imp_mi[order], color=colors)
axes[2].set_title("Mutual information with severity")

# Feature names are only shown on the first panel
for ax in axes[1:]:
    ax.set_yticklabels([])

fig.suptitle("Feature importance for predicting accident severity (red = redundant feature)", y=1.01)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Reading the plots**
#
# * **Permutation importance**, the most reliable of the three, ranks first:
#   * `Number_of_Vehicles` (single-vehicle crashes are more often severe), clearly the strongest
#   * `Speed_limit`
#   * `Number_of_Casualties`
#   * `Urban_or_Rural_Area`
#   * `Longitude` and `Hour`
#
#   This matches the domain view that speed and crash configuration drive severity.
# * **Impurity importance** puts `Longitude`, `Latitude` and `Local_Authority_(District)` on top. This is the
#   known bias of impurity importance towards continuous and high-cardinality features, which offer many split
#   points. The permutation scores show that much less of that "importance" carries over to unseen data.
#   **Mutual information** has a similar upward bias for the 422-level `Local_Authority_(District)`.
#   That feature is already removed as redundant.
# * `Vehicle_Type` and `Carriageway_Hazards` score **≈ 0 on both permutation importance and mutual information**:
#   shuffling them does not hurt the model, and they share almost no information with the target. These are
#   irrelevant.
# * `Junction_Control` has a **negative** permutation importance: shuffling it slightly *improves* validation AUC.
#   Its small mutual information is largely shared with `Junction_Detail` (Cramér's V ≈ 0.49). About a third of
#   its values are also *"Data missing or out of range"*.
#
# **Selection rule.** A feature is removed as irrelevant if
# * its permutation importance is ≤ 0 (shuffling it does not hurt at all), **or**
# * its permutation importance is < 0.001 ΔAUC **and** its mutual information is < 0.001 nats.
#
# Requiring two independent techniques to agree avoids dropping a feature because of noise in a single estimate.

# %%
# Thresholds of the selection rule (ΔAUC for permutation, nats for mutual information)
PERM_THR, MI_THR = 0.001, 0.001

# Irrelevant = shuffling does not hurt, or both measures are below their thresholds
irrelevant_mask = (imp_perm <= 0) | ((imp_perm < PERM_THR) & (imp_mi < MI_THR))
IRRELEVANT = [f for f in imp_perm[irrelevant_mask].index if f not in REDUNDANT]

print("Redundant features removed :", REDUNDANT)
print("Irrelevant features removed:", IRRELEVANT)

# Final list of selected numerical and categorical features
DROP = REDUNDANT + IRRELEVANT
SEL_NUM = [c for c in NUM_COLS if c not in DROP]
SEL_CAT = [c for c in CAT_COLS if c not in DROP]

print(f"\nKept {len(SEL_NUM) + len(SEL_CAT)} of {len(NUM_COLS) + len(CAT_COLS)} features")
print("Numerical  :", SEL_NUM)
print("Categorical:", SEL_CAT)

# %% [markdown]
# ### 1.2.3 Checking the selection
# Feature selection should reduce complexity **without** hurting predictive power. To check this, the same random
# forest is refitted on the reduced feature set and both versions are compared on the validation part.

# %%
# Same forest settings, refitted on the selected features only
rf_sel = clone(rf_imp).fit(X_fit_ord[SEL_NUM + SEL_CAT], y_fit)

# Validation ROC-AUC and macro-F1 of the full vs. the reduced feature set
check = pd.DataFrame({
    "n_features": [X_fit_ord.shape[1], len(SEL_NUM + SEL_CAT)],
    "val ROC-AUC (OvR)": [roc_auc_score(y_val, rf_imp.predict_proba(X_val_ord), multi_class="ovr"),
                          roc_auc_score(y_val, rf_sel.predict_proba(X_val_ord[SEL_NUM + SEL_CAT]),
                                        multi_class="ovr")],
    "val macro-F1": [f1_score(y_val, rf_imp.predict(X_val_ord), average="macro"),
                     f1_score(y_val, rf_sel.predict(X_val_ord[SEL_NUM + SEL_CAT]), average="macro")],
}, index=["All features", "Selected features"])

check.round(4)

# %% [markdown]
# Validation ROC-AUC and macro-F1 with 16 features are within ≈0.003 of the full 20-feature model, which is
# within the noise of a single validation split. The removed features added complexity but practically no
# predictive value. The selection also shrinks the one-hot design matrix used by the MLP from roughly 550
# columns (422 local authorities alone) to about 100 (see 1.4). From here on only the selected features are used.

# %%
# Keep only the selected features in both sets
X_train = X_train[SEL_NUM + SEL_CAT]
X_test = X_test[SEL_NUM + SEL_CAT]

# %% [markdown]
# ## 1.3 Feature scaling
#
# MLPs are trained by gradient descent and are sensitive to input scale. A feature measured in large units
# would dominate the weighted sums in the first layer and slow down or distort training. Each numerical
# feature therefore gets a transformation suited to its distribution, followed by **standardisation**
# (z-score: mean 0, standard deviation 1). The scalers are fitted on the training set only.
#
# | Feature(s) | Distribution | Treatment |
# |---|---|---|
# | `Number_of_Casualties`, `Number_of_Vehicles` | heavy right skew (max 48 and 32, median 1–2) | `log1p` then standardise, so the rare extreme values do not dominate |
# | `Hour`, `Month` | cyclical (23 h is next to 0 h; December is next to January) | sine/cosine encoding then standardise |
# | `Latitude`, `Longitude`, `Speed_limit`, `Year` | bounded, roughly symmetric or discrete | standardise |
#
# Standardisation (rather than min–max normalisation) is used because it is less affected by outliers and puts
# all features on a comparable unit-variance scale, which suits the MLP's default weight initialisation.
#
# (Only numerical features that survived selection in 1.2 are handled here.)

# %%
def cyclical_encode(X, periods={"Hour": 24, "Month": 12}):
    """Map cyclical integer features to (sin, cos) pairs so that e.g. hour 23 is close to hour 0."""
    X = pd.DataFrame(X)
    out = {}

    for col in X.columns:
        angle = 2 * np.pi * X[col] / periods[col]   # position on the circle, in radians
        out[f"{col}_sin"] = np.sin(angle)
        out[f"{col}_cos"] = np.cos(angle)

    return pd.DataFrame(out, index=X.index)


def cyclical_names(transformer, input_features):
    """Output column names for cyclical_encode, e.g. Hour -> Hour_sin, Hour_cos."""
    return [f"{c}_{f}" for c in input_features for f in ("sin", "cos")]


# Assign each selected numerical feature to its treatment group
LOG_COLS = [c for c in ["Number_of_Casualties", "Number_of_Vehicles"] if c in SEL_NUM]   # skewed counts
CYC_COLS = [c for c in ["Hour", "Month"] if c in SEL_NUM]                                # cyclical
STD_COLS = [c for c in SEL_NUM if c not in LOG_COLS + CYC_COLS]                          # everything else

# Skewed counts: log(1 + x), then z-score
log_scaler = Pipeline([("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                       ("scale", StandardScaler())])

# Cyclical features: sine/cosine, then z-score
cyc_scaler = Pipeline([("cyclical", FunctionTransformer(cyclical_encode, feature_names_out=cyclical_names)),
                       ("scale", StandardScaler())])

# (name, transformer, columns) triples, reused in the full preprocessor in 1.4
numeric_transformers = [("log_std", log_scaler, LOG_COLS),
                        ("cyc_std", cyc_scaler, CYC_COLS),
                        ("std", StandardScaler(), STD_COLS)]

# Fit the numerical scalers on the training data to show their effect
num_scaler = ColumnTransformer(numeric_transformers, verbose_feature_names_out=False).set_output(transform="pandas")
X_train_num_scaled = num_scaler.fit_transform(X_train[SEL_NUM])

# Compare mean / std / range before and after scaling
print("Before scaling (training set):")
display(X_train[SEL_NUM].describe().T[["mean", "std", "min", "max"]].round(2))

print("After transformation + standardisation (training set):")
display(X_train_num_scaled.describe().T[["mean", "std", "min", "max"]].round(2))

# %%
# Box plots of the numerical features before (left) and after (right) scaling
fig, axes = plt.subplots(1, 2, figsize=(17, 4.5))

X_train[SEL_NUM].plot.box(ax=axes[0], rot=30)
axes[0].set_title("Numerical features — original scale")

X_train_num_scaled.plot.box(ax=axes[1], rot=30)
axes[1].set_title("After log / cyclical transform + standardisation")

plt.tight_layout()
plt.show()

# %% [markdown]
# Before scaling, `Longitude`/`Latitude`/`Year` live on scales that differ by orders of magnitude (Year ≈ 2021,
# Longitude ≈ −1). After scaling, every column has mean 0 and standard deviation 1, so no feature dominates
# because of its units. The log transform also compresses the long tail of the casualty and vehicle counts.

# %% [markdown]
# ## 1.4 Encoding categorical variables
#
# Two encodings are used, each where it fits:
#
# * **One-hot encoding** for the nominal input features (`Police_Force`, `Junction_Detail`, `Road_Type`,
#   `Weather_Conditions`, …).
#   * These categories have no natural order, e.g. *Roundabout* is not "greater than" *Slip road*.
#   * Label/ordinal codes would make the MLP treat them as a numeric scale and learn spurious "distances".
#   * One-hot creates one binary indicator per category, so no order is implied.
#   * `drop="if_binary"` stores the two-level `Urban_or_Rural_Area` as a single 0/1 column, avoiding a redundant column.
#   * `handle_unknown="ignore"` makes the encoder robust to a category that appears only in the test set.
# * **Label encoding** for the **target** `Accident_Severity`. scikit-learn's `LabelEncoder` maps the three
#   classes to 0/1/2. The integer is only a class identifier for the classifier, so no order is implied.
#
# Scaling (1.3) and encoding are combined in one `ColumnTransformer` that is part of every model pipeline.
# Inside cross-validation it is re-fitted on each training fold, which prevents information from the
# validation fold leaking into preprocessing.

# %%
# Label-encode the target: class names -> integers 0/1/2 (fitted on train, applied to test)
label_enc = LabelEncoder()
y_train_enc = label_enc.fit_transform(y_train)
y_test_enc = label_enc.transform(y_test)

CLASSES = list(label_enc.classes_)   # class names in encoded order
print("Target label encoding:", {c: i for i, c in enumerate(CLASSES)})

# One-hot encoder for the nominal features (binary features become a single 0/1 column)
categorical_transformer = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)

# Full preprocessor = numerical scalers from 1.3 + one-hot encoding
preprocessor = ColumnTransformer(numeric_transformers + [("onehot", categorical_transformer, SEL_CAT)],
                                 verbose_feature_names_out=False)

# Fit on the training data to inspect the resulting design matrix
X_train_prep = preprocessor.fit_transform(X_train)
feature_names = preprocessor.get_feature_names_out()

print(f"\nDesign matrix after scaling + encoding: {X_train_prep.shape[0]:,} rows x {X_train_prep.shape[1]} columns")

# Number of one-hot columns created for each categorical feature
print("Columns per original categorical feature:",
      {c: int(np.sum([n.startswith(c + "_") for n in feature_names])) for c in SEL_CAT})

# First five rows of the model-ready matrix
pd.DataFrame(X_train_prep[:5], columns=feature_names).round(2)

# %% [markdown]
# ---
# # 2. Modelling & Evaluation
#
# ## 2.1 Train/test split (80/20) and the MLP model
#
# The 80/20 stratified split was made in 1.1.4, before feature engineering, to prevent leakage. The table below
# confirms the proportions and shows that stratification kept the class mix identical in both sets.

# %%
# Class counts in each set
split_summary = pd.DataFrame({
    "Train": y_train.value_counts(),
    "Test": y_test.value_counts(),
}).loc[["Slight", "Serious", "Fatal"]]

# Class percentages in each set, plus a total row
split_summary["Train %"] = (split_summary["Train"] / split_summary["Train"].sum() * 100).round(2)
split_summary["Test %"] = (split_summary["Test"] / split_summary["Test"].sum() * 100).round(2)
split_summary.loc["Total"] = [split_summary["Train"].sum(), split_summary["Test"].sum(), 100, 100]

# Overall train/test proportion
print(f"Split: {len(y_train)/(len(y_train)+len(y_test)):.1%} train / {len(y_test)/(len(y_train)+len(y_test)):.1%} test")

split_summary

# %% [markdown]
# ### Handling the class imbalance
# With 85% *Slight* accidents, a model that **always predicts "Slight"** is 85% accurate but useless, since it
# never flags a serious or fatal accident. Accuracy alone is therefore misleading here. The models are trained
# with **balanced sample weights**: each sample gets weight `n_samples / (n_classes * n_samples_in_its_class)`,
# so the rare *Fatal* class counts as much as *Slight* in the loss. This trades some overall accuracy for much
# better recall on the classes that matter most. A trivial majority-class baseline (`DummyClassifier`) is kept as
# a reference point.
#
# ### Baseline MLP
# A first MLP with scikit-learn's default architecture (one hidden layer of 100 ReLU units, Adam optimiser):
# * `early_stopping=True` holds out 10% of the training data and stops when the validation score stops
#   improving, which prevents over-fitting and keeps training time manageable.
# * The model is a `Pipeline` (preprocessor → MLP), so the test data goes through exactly the same
#   transformations as the training data.

# %%
# One weight per training row: rare classes get proportionally larger weights
sample_weight = compute_sample_weight(class_weight="balanced", y=y_train_enc)

print("Sample weight per class:",
      {c: round(float(sample_weight[y_train_enc == i][0]), 2) for i, c in enumerate(CLASSES)})


def make_mlp(**params):
    """MLP with shared defaults (early stopping, fixed seed); keyword arguments override them."""
    base = dict(hidden_layer_sizes=(100,), early_stopping=True, n_iter_no_change=10, max_iter=200,
                random_state=SEED)
    base.update(params)
    return MLPClassifier(**base)


# Pipeline: fresh copy of the preprocessor followed by the default MLP
baseline_mlp = Pipeline([("prep", clone(preprocessor)), ("mlp", make_mlp())])

# Train with the balanced sample weights (routed to the MLP step) and time it
t0 = time.time()
baseline_mlp.fit(X_train, y_train_enc, mlp__sample_weight=sample_weight)
print(f"Baseline MLP trained in {time.time() - t0:.0f}s, {baseline_mlp['mlp'].n_iter_} epochs")

# First look at test performance (full evaluation follows in 2.4)
y_pred_base = baseline_mlp.predict(X_test)

print(f"\nTest accuracy {accuracy_score(y_test_enc, y_pred_base):.3f} | "
      f"macro-F1 {f1_score(y_test_enc, y_pred_base, average='macro'):.3f} | "
      f"ROC-AUC {roc_auc_score(y_test_enc, baseline_mlp.predict_proba(X_test), multi_class='ovr'):.3f}")

# %% [markdown]
# For reference, the same MLP **without** class weighting and the majority-class baseline are also trained.
# They show the accuracy trap described above.

# %%
# Same MLP trained without sample weights
unweighted_mlp = Pipeline([("prep", clone(preprocessor)), ("mlp", make_mlp())])
unweighted_mlp.fit(X_train, y_train_enc)

# Baseline that always predicts the most frequent class ("Slight")
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train_enc)

# Compare accuracy, macro-recall and how often each class is predicted
for name, model in [("Majority class (Dummy)", dummy), ("MLP, unweighted", unweighted_mlp),
                    ("MLP, balanced weights", baseline_mlp)]:
    pred = model.predict(X_test)
    print(f"{name:<24} accuracy {accuracy_score(y_test_enc, pred):.3f} | macro-recall "
          f"{recall_score(y_test_enc, pred, average='macro'):.3f} | predicted class counts "
          f"{dict(zip(CLASSES, np.bincount(pred, minlength=3).tolist()))}")

# %% [markdown]
# The unweighted MLP almost always predicts *Slight*. Its accuracy is close to the Dummy's, but it rarely
# identifies a severe accident. The weighted MLP has lower raw accuracy but actually detects *Serious* and
# *Fatal* accidents. Balanced weighting is therefore kept for all further models.

# %% [markdown]
# ## 2.2 Hyperparameter tuning — Random Search followed by Grid Search
#
# A two-stage strategy is used:
# 1. **Randomized search** (`RandomizedSearchCV`, 20 candidates) over a wide space. This includes architecture
#    (depth and width), activation function, L2 penalty `alpha`, initial learning rate and mini-batch size.
#    Random search covers large spaces far more efficiently than an exhaustive grid (Bergstra & Bengio, 2012).
#    The continuous parameters `alpha` and `learning_rate_init` are drawn on a log scale.
# 2. **Grid search** (`GridSearchCV`) on a fine grid around the best `alpha` and `learning_rate_init` from stage 1,
#    with the best architecture fixed.
#
# Setup common to both stages:
# * **3-fold stratified cross-validation** on the training set only.
# * The preprocessor is inside the pipeline, so it is re-fitted on each fold.
# * Balanced sample weights are passed to the MLP and sliced per fold automatically.
# * **Selection metric: macro-F1**, which weighs all three classes equally. Plain accuracy would favour
#   models that ignore the minority classes. ROC-AUC and balanced accuracy are recorded as well.

# %%
# Pipeline to tune; "mlp__" prefixes below address the MLP step's parameters
mlp_pipe = Pipeline([("prep", clone(preprocessor)), ("mlp", make_mlp())])

# 3-fold stratified CV and the metrics recorded for every candidate
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
SCORING = {"f1_macro": "f1_macro", "roc_auc_ovr": "roc_auc_ovr", "balanced_accuracy": "balanced_accuracy"}

# Search space: lists are sampled uniformly, loguniform draws values on a log scale
param_dist = {
    "mlp__hidden_layer_sizes": [(64,), (128,), (256,), (64, 32), (128, 64), (256, 128), (128, 64, 32)],
    "mlp__activation": ["relu", "tanh"],
    "mlp__alpha": loguniform(1e-5, 1e-1),
    "mlp__learning_rate_init": loguniform(1e-4, 1e-2),
    "mlp__batch_size": [128, 256, 512],
}

# 20 random candidates x 3 folds, run in parallel; the best one (by macro-F1) is refitted on all training data
random_search = RandomizedSearchCV(mlp_pipe, param_dist, n_iter=20, scoring=SCORING, refit="f1_macro",
                                   cv=cv, n_jobs=-1, random_state=SEED, verbose=0)

t0 = time.time()
random_search.fit(X_train, y_train_enc, mlp__sample_weight=sample_weight)

print(f"Random search: {len(random_search.cv_results_['params']) * cv.n_splits} fits in {time.time() - t0:.0f}s")
print("Best parameters:", random_search.best_params_)
print(f"Best CV macro-F1: {random_search.best_score_:.4f}")

# %%
def cv_table(search, top=10):
    """Top candidates of a search, sorted by mean CV macro-F1."""
    res = pd.DataFrame(search.cv_results_)

    # Hyperparameter columns plus the main CV scores and fit time
    cols = [c for c in res.columns if c.startswith("param_")]
    out = res[cols + ["mean_test_f1_macro", "std_test_f1_macro", "mean_test_roc_auc_ovr",
                      "mean_test_balanced_accuracy", "mean_fit_time"]]

    out.columns = [c.replace("param_mlp__", "") for c in out.columns]   # shorter column names
    return out.sort_values("mean_test_f1_macro", ascending=False).head(top).reset_index(drop=True)


cv_table(random_search).round(4)

# %%
# CV results of all random-search candidates
res = pd.DataFrame(random_search.cv_results_)

# Scatter macro-F1 against alpha (left) and learning rate (right), coloured by activation function
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))

for act, grp in res.groupby("param_mlp__activation"):
    axes[0].scatter(grp["param_mlp__alpha"].astype(float), grp["mean_test_f1_macro"], label=act, s=50)
    axes[1].scatter(grp["param_mlp__learning_rate_init"].astype(float), grp["mean_test_f1_macro"], label=act, s=50)

# Log-scaled x axes, matching how the values were sampled
axes[0].set_xscale("log"); axes[0].set_xlabel("alpha (L2 penalty)"); axes[0].set_ylabel("CV macro-F1")
axes[1].set_xscale("log"); axes[1].set_xlabel("learning_rate_init")

for ax in axes:
    ax.legend(title="activation")

fig.suptitle("Random search: CV macro-F1 of each sampled configuration")
plt.tight_layout()
plt.show()

# %% [markdown]
# **Stage 2 — Grid search refinement.** The best architecture, activation and batch size are fixed. Then
# `alpha` and `learning_rate_init` are searched on a 3 × 3 grid around the random-search optimum.

# %%
# Best values from the random search
best_rs = random_search.best_params_
a0, lr0 = best_rs["mlp__alpha"], best_rs["mlp__learning_rate_init"]

# Architecture, activation and batch size fixed; alpha and learning rate on a 3 x 3 grid around the optimum
param_grid = {
    "mlp__hidden_layer_sizes": [best_rs["mlp__hidden_layer_sizes"]],
    "mlp__activation": [best_rs["mlp__activation"]],
    "mlp__batch_size": [best_rs["mlp__batch_size"]],
    "mlp__alpha": [a0 / 3, a0, a0 * 3],
    "mlp__learning_rate_init": [lr0 / 2, lr0, lr0 * 2],
}

# Exhaustive search over the 9 combinations with the same CV and metrics
grid_search = GridSearchCV(mlp_pipe, param_grid, scoring=SCORING, refit="f1_macro", cv=cv, n_jobs=-1)

t0 = time.time()
grid_search.fit(X_train, y_train_enc, mlp__sample_weight=sample_weight)

print(f"Grid search: {len(grid_search.cv_results_['params']) * cv.n_splits} fits in {time.time() - t0:.0f}s")
print("Best parameters:", grid_search.best_params_)
print(f"Best CV macro-F1: {grid_search.best_score_:.4f}  (random search best: {random_search.best_score_:.4f})")

# %%
# Reshape the grid results into an alpha x learning-rate table of mean CV macro-F1
grid_res = pd.DataFrame(grid_search.cv_results_)

heat = grid_res.pivot_table(index="param_mlp__alpha", columns="param_mlp__learning_rate_init",
                            values="mean_test_f1_macro")

# Readable axis labels in scientific notation
heat.index = [f"{v:.2e}" for v in heat.index]
heat.columns = [f"{v:.2e}" for v in heat.columns]

# Heatmap of the grid
plt.figure(figsize=(6.5, 4.5))
sns.heatmap(heat, annot=True, fmt=".4f", cmap="viridis")
plt.xlabel("learning_rate_init"); plt.ylabel("alpha")
plt.title("Grid search: CV macro-F1")
plt.show()

# %%
# Final tuned MLP: GridSearchCV has already refitted the best configuration on the full training set
tuned_mlp = grid_search.best_estimator_

# Best hyperparameters without the "mlp__" prefix, reused to build the ensembles
BEST_MLP_PARAMS = {k.replace("mlp__", ""): v for k, v in grid_search.best_params_.items()}
print("Tuned MLP hyperparameters:", BEST_MLP_PARAMS)

# %% [markdown]
# ## 2.3 Ensemble methods
#
# Ensembles combine several models so that their individual errors partly cancel out. Three families are explored:
#
# 1. **Bagging of MLPs** (`BaggingClassifier`, Breiman 1996): 5 tuned MLPs, each trained on a different
#    bootstrap sample (80% of rows), with their predicted probabilities averaged. Bagging reduces **variance**.
#    This is useful for MLPs, whose result depends on random weight initialisation and data order.
# 2. **Soft voting** (`VotingClassifier`): a *heterogeneous* ensemble that averages the class probabilities of
#    four different learners. Their different inductive biases make their errors less correlated:
#    * the tuned **MLP**
#    * a **Random Forest** (Breiman 2001)
#    * **Histogram Gradient Boosting**
#    * multinomial **Logistic Regression**
# 3. **Stacking** (`StackingClassifier`, Wolpert 1992): the same four base learners. Instead of a plain average,
#    a Logistic-Regression *meta-learner* is trained on their out-of-fold predicted probabilities (3-fold), so
#    it learns how much to trust each model for each class.
#
# Every ensemble is wrapped in the same preprocessing pipeline and trained with the balanced sample weights.

# %%
def base_learners():
    """Fresh, unfitted base models for the heterogeneous ensembles."""
    return [
        ("mlp", make_mlp(**BEST_MLP_PARAMS)),                                       # tuned neural network
        ("rf", RandomForestClassifier(n_estimators=300, min_samples_leaf=10, max_features="sqrt",
                                      n_jobs=-1, random_state=SEED)),               # bagged decision trees
        ("hgb", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, early_stopping=True,
                                               random_state=SEED)),                 # boosted decision trees
        ("lr", LogisticRegression(max_iter=2000, C=1.0)),                           # linear model
    ]


# Each ensemble sits behind its own copy of the preprocessor
ensembles = {
    # 5 tuned MLPs, each trained on a different 80% bootstrap sample; probabilities are averaged
    "Bagging (5 x tuned MLP)": Pipeline([("prep", clone(preprocessor)), ("ens", BaggingClassifier(
        estimator=make_mlp(**BEST_MLP_PARAMS), n_estimators=5, max_samples=0.8, n_jobs=5, random_state=SEED))]),

    # Average of the predicted class probabilities of the four base learners
    "Soft Voting (MLP+RF+HGB+LR)": Pipeline([("prep", clone(preprocessor)), ("ens", VotingClassifier(
        estimators=base_learners(), voting="soft", n_jobs=4))]),

    # Logistic-regression meta-learner trained on the base learners' out-of-fold probabilities (3-fold)
    "Stacking (MLP+RF+HGB+LR -> LR)": Pipeline([("prep", clone(preprocessor)), ("ens", StackingClassifier(
        estimators=base_learners(), final_estimator=LogisticRegression(max_iter=2000),
        stack_method="predict_proba", cv=StratifiedKFold(3, shuffle=True, random_state=SEED), n_jobs=4))]),
}

# Train each ensemble with the balanced sample weights and time it
for name, model in ensembles.items():
    t0 = time.time()
    model.fit(X_train, y_train_enc, ens__sample_weight=sample_weight)
    print(f"{name:<32} trained in {time.time() - t0:.0f}s")

# %% [markdown]
# The soft-voting ensemble holds its fitted base learners, so each component can also be scored on its own.
# This shows whether combining them actually helps.

# %%
# The voting ensemble's fitted preprocessor and base learners
voting = ensembles["Soft Voting (MLP+RF+HGB+LR)"]
fitted_prep = voting["prep"]

# Wrap each fitted base learner with that preprocessor so it can be scored on its own
# (the MLP is skipped: it is identical to the tuned MLP evaluated separately)
components = {
    f"Component: {n.upper()}": Pipeline([("prep", fitted_prep), ("m", est)])
    for n, est in voting["ens"].named_estimators_.items() if n != "mlp"
}

# Stacking meta-learner weights: one row per output class, one column per base-model probability
stack_meta = ensembles["Stacking (MLP+RF+HGB+LR -> LR)"]["ens"].final_estimator_

meta_coef = pd.DataFrame(stack_meta.coef_, index=[f"meta → {c}" for c in CLASSES],
                         columns=[f"{m}:P({c})" for m, _ in base_learners() for c in CLASSES])

print("Stacking meta-learner coefficients (how much each base model's probability is trusted):")
meta_coef.round(2)

# %% [markdown]
# ## 2.4 Model evaluation
#
# All models are evaluated **once** on the untouched 20% test set with these metrics:
#
# * **Accuracy:** share of correct predictions. Reported, but misleading under imbalance (see the Dummy row).
# * **Precision (macro):** for each class, the share of predictions of that class that are correct, averaged
#   over classes.
# * **Recall (macro):** for each class, the share of true cases that are found, averaged over classes. Recall of
#   *Fatal*/*Serious* is the most important quantity for road-safety use.
# * **F1-score (macro and weighted):**
#   * F1 is the harmonic mean of precision and recall.
#   * Macro averages over classes equally; weighted averages by class frequency.
# * **ROC-AUC (one-vs-rest, macro):** threshold-independent ranking quality of the predicted probabilities.
#   0.5 = random, 1.0 = perfect.
# * **Balanced accuracy:** mean per-class recall.
#
# Macro-averages are emphasised because they give the rare *Fatal* class the same weight as *Slight*.

# %%
# Every model to compare, in display order
models = {
    "Majority class (Dummy)": dummy,
    "MLP unweighted (reference)": unweighted_mlp,
    "MLP baseline": baseline_mlp,
    "MLP tuned (Random+Grid search)": tuned_mlp,
    **components,
    **ensembles,
}


def evaluate(model, X, y):
    """All evaluation metrics of one model on (X, y)."""
    proba = model.predict_proba(X)   # class probabilities, used for ROC-AUC
    pred = proba.argmax(axis=1)      # predicted class = most probable class

    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision (macro)": precision_score(y, pred, average="macro", zero_division=0),
        "Recall (macro)": recall_score(y, pred, average="macro"),
        "F1 (macro)": f1_score(y, pred, average="macro"),
        "F1 (weighted)": f1_score(y, pred, average="weighted"),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "ROC-AUC (OvR macro)": roc_auc_score(y, proba, multi_class="ovr", average="macro"),
    }



# Score every model on the test set (one row per model)
results = pd.DataFrame({name: evaluate(m, X_test, y_test_enc) for name, m in models.items()}).T

# Shade each metric column green from worst to best (accuracy is left unshaded)
results.style.format("{:.4f}").background_gradient(cmap="Greens", subset=results.columns[1:])

# %%
# Main metrics per model, without the trivial Dummy baseline
plot_df = results.drop(index=["Majority class (Dummy)"])[
    ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)", "ROC-AUC (OvR macro)"]]

# Grouped horizontal bar chart, models listed top to bottom in table order
ax = plot_df.plot.barh(figsize=(12, 9), width=0.8)
ax.invert_yaxis()
ax.set_xlim(0, 1)
ax.set_title("Test-set metrics by model")
ax.legend(loc="lower right")

plt.tight_layout()
plt.show()

# %% [markdown]
# ### Per-class performance
# The macro scores hide how each severity level is handled. Below: the full classification report for the tuned MLP
# and for the best ensemble, and their confusion matrices normalised by true class, so each row shows the
# per-class recall. The "best ensemble" (highest test macro-F1) is picked only to choose which model to plot.
# No model is tuned on the test set; every model's test scores are in the table above.

# %%
# Pick the ensemble with the highest test macro-F1 (used only to decide which model to plot)
ensemble_names = list(ensembles)
best_ensemble_name = results.loc[ensemble_names, "F1 (macro)"].idxmax()
best_ensemble = models[best_ensemble_name]

print("Best ensemble by test macro-F1:", best_ensemble_name, "\n")

# Per-class precision, recall and F1 for the tuned MLP and the best ensemble
for name in ["MLP tuned (Random+Grid search)", best_ensemble_name]:
    print(f"=== {name} ===")
    print(classification_report(y_test_enc, models[name].predict(X_test), target_names=CLASSES, digits=3))

# %%
# Confusion matrices of three models side by side
fig, axes = plt.subplots(1, 3, figsize=(19, 5))

for ax, name in zip(axes, ["MLP unweighted (reference)", "MLP tuned (Random+Grid search)", best_ensemble_name]):
    # normalize="true": each row sums to 1, so the diagonal shows the recall of each class
    ConfusionMatrixDisplay.from_predictions(y_test_enc, models[name].predict(X_test), display_labels=CLASSES,
                                            normalize="true", values_format=".2f", cmap="Blues", ax=ax,
                                            colorbar=False)
    ax.set_title(name, fontsize=10)

fig.suptitle("Confusion matrices (rows normalised = recall per true class)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### ROC curves
# One-vs-rest ROC curve per severity class for the tuned MLP and the best ensemble. ROC-AUC does not depend on a
# decision threshold, so it shows how well each model *ranks* accidents by risk.

# %%
# One panel per severity class (that class vs. all others)
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))

for ax, (k, cls) in zip(axes, enumerate(CLASSES)):
    # One curve per model: baseline MLP (dotted), tuned MLP (dashed), best ensemble (solid)
    for name, style in [("MLP baseline", ":"), ("MLP tuned (Random+Grid search)", "--"), (best_ensemble_name, "-")]:
        proba = models[name].predict_proba(X_test)[:, k]    # probability of class k
        fpr, tpr, _ = roc_curve(y_test_enc == k, proba)     # false/true positive rates across thresholds
        ax.plot(fpr, tpr, style, label=f"{name} (AUC={roc_auc_score(y_test_enc == k, proba):.3f})")

    # Diagonal = random guessing
    ax.plot([0, 1], [0, 1], color="grey", lw=0.8)

    ax.set_title(f"ROC — {cls} vs rest")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8, loc="lower right")

plt.tight_layout()
plt.show()

# %%
# Key metrics of the MLPs and ensembles
summary = results.loc[["MLP baseline", "MLP tuned (Random+Grid search)", *ensemble_names],
                      ["Accuracy", "F1 (macro)", "Recall (macro)", "ROC-AUC (OvR macro)"]]

# Improvement of each model over the baseline MLP
summary["Δ macro-F1 vs baseline MLP"] = summary["F1 (macro)"] - summary.loc["MLP baseline", "F1 (macro)"]
summary["Δ AUC vs baseline MLP"] = summary["ROC-AUC (OvR macro)"] - summary.loc["MLP baseline", "ROC-AUC (OvR macro)"]

summary.round(4)

# %% [markdown]
# ## Conclusions
#
# (Figures quoted below come from the test-set results table in 2.4; the notebook is seeded, so a re-run
# reproduces them.)
#
# **Feature engineering**
# * Data preparation:
#   * fixed two spelling errors, including the `Fetal` target level
#   * made the meaning of missing hazards explicit and imputed the few remaining gaps with training modes
#   * removed the corrupted `Accident_Index`
#   * derived `Hour`, `Month` and `Year`
# * Feature selection removed 4 of 20 candidate features, cutting the one-hot design matrix from ≈550 to 101
#   columns with no measurable loss in validation performance:
#   * one redundant: `Local_Authority_(District)`, Cramér's V = 1.0 with `Police_Force`
#   * three irrelevant: `Junction_Control`, `Carriageway_Hazards`, `Vehicle_Type`, by permutation importance
#     and mutual information
# * The most informative features were `Number_of_Vehicles`, `Speed_limit`, `Number_of_Casualties` and
#   `Urban_or_Rural_Area`.
# * Scaling: log/cyclical transforms followed by standardisation. Encoding: one-hot for nominal inputs,
#   label encoding for the target.
#
# **Modelling & evaluation**
# 1. **Accuracy is the wrong yardstick here.**
#    * Always predicting *Slight* gives 85.5% accuracy, and the unweighted MLP gets the same 85.5% by doing
#      almost exactly that: macro-recall 0.336, only 9 *Fatal* predictions out of 61,591.
#    * Balanced sample weights lower accuracy but raise macro-recall to ≈0.50–0.52. Roughly 57% of fatal
#      accidents in the test set are now flagged.
# 2. **Hyperparameter tuning helped the MLP.**
#    * Random search (60 fits), then grid search (27 fits), chose a single hidden layer of 256 ReLU units,
#      α ≈ 0.015, learning rate ≈ 0.0018, batch size 512. Deeper networks did not do better.
#    * Compared with the baseline MLP on the test set:
#      * macro-F1 0.334 → 0.348
#      * accuracy 0.53 → 0.58
#      * ROC-AUC 0.664 → 0.671
# 3. **Ensembles:**
#    * **Soft voting** (MLP + RF + HGB + LR) is the strongest ensemble and beats the tuned MLP on every metric:
#      * macro-F1 0.357
#      * macro-recall 0.516
#      * ROC-AUC 0.680
#      * accuracy 0.586
#    * **Stacking** improves ROC-AUC over the MLP (0.676) but not macro-F1. Its meta-learner leans mostly on the
#      gradient-boosting probabilities.
#    * **Bagging** five MLPs did not help (macro-F1 0.342). The MLP's weakness is limited signal, not variance
#      between training runs.
#    * Scored on its own, the **random-forest** component has the highest macro-F1 (0.378) and accuracy among
#      the weighted models, while the voting ensemble has the best recall. Tree-based learners suit this
#      mostly-categorical tabular data better than the MLP.
# 4. **Overall ceiling.**
#    * The best ROC-AUC values are only ≈0.68–0.70. Fatal-class precision stays around 4%, so most "fatal"
#      alerts are false alarms.
#    * The variables available (road, weather, time, location, counts) explain only a small part of how severe
#      an accident is. This agrees with the low importance scores in 1.2. Severity depends heavily on factors
#      not recorded here, such as impact speed, seat-belt use, and the age and vulnerability of the casualties.
#    * Interestingly, the unweighted MLP has the highest ROC-AUC (0.698): it *ranks* risk well, but its default
#      decision threshold almost never selects the minority classes.
#
# **Possible next steps**
# * Tune per-class decision thresholds on the predicted probabilities, instead of re-weighting the training
#   data, to trade precision against recall explicitly.
# * Add richer features, such as vehicle- and casualty-level STATS19 tables and spatial aggregates.
# * Use a model with native categorical handling (e.g. gradient boosting with categorical splits).
#
# ## References
# * Bergstra, J., & Bengio, Y. (2012). Random search for hyper-parameter optimization. *Journal of Machine
#   Learning Research, 13*, 281–305.
# * Breiman, L. (1996). Bagging predictors. *Machine Learning, 24*(2), 123–140.
# * Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32.
# * Cramér, H. (1946). *Mathematical Methods of Statistics*. Princeton University Press.
# * Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research,
#   12*, 2825–2830. Documentation: https://scikit-learn.org/stable/
# * Wolpert, D. H. (1992). Stacked generalization. *Neural Networks, 5*(2), 241–259.
# * UK Department for Transport. *Road Safety Data (STATS19)*, the source format of the provided dataset.
