#!/usr/bin/env python
# coding: utf-8

# # Telco Customer Churn Prediction
# ## Step 1: Loading the data and first look

# In[1]:


# Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option('display.max_columns', None)


# In[2]:


# Make sure we're in the project folder
import os
from pathlib import Path

# If the kernel didn't start inside the project, move into it
PROJECT_ROOT = Path(r"D:\IIT\Year Two\Semester One\ML\CW\telco-churn-prediction")
if 'telco-churn-prediction' not in str(Path.cwd()):
    os.chdir(PROJECT_ROOT)
print("Working directory:", os.getcwd())


# In[3]:


# Load the dataset
DATA_FILE = 'WA_Fn-UseC_-Telco-Customer-Churn.csv'
data_path = Path('data') / DATA_FILE
if not data_path.exists():
    data_path = Path('..') / 'data' / DATA_FILE

df = pd.read_csv(data_path)
print(df.shape)
df.head()


# In[4]:


# Column types and non-null counts
df.info()


# In[5]:


# Target variable distribution
print(df['Churn'].value_counts())
print(df['Churn'].value_counts(normalize=True))


# ## Step 2: Data quality check and cleaning

# In[6]:


# Find why TotalCharges is text
# Find rows where TotalCharges can't be converted to a number
converted = pd.to_numeric(df['TotalCharges'], errors='coerce')
problem_rows = df[converted.isna()]
print("Rows that failed to convert:", len(problem_rows))
problem_rows[['tenure', 'MonthlyCharges', 'TotalCharges']]


# In[7]:


# Blank TotalCharges belong to new customers (tenure = 0) who haven't been billed yet -> 0
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
print(df['TotalCharges'].dtype, "| missing:", df['TotalCharges'].isna().sum())


# In[8]:


# Check for duplicate customers or rows
print("Duplicate IDs:", df['customerID'].duplicated().sum())
print("Duplicate rows:", df.duplicated().sum())


# In[9]:


# Show the distinct values of every text column to spot typos or odd categories
for col in df.select_dtypes(exclude='number').columns:
    if col != 'customerID':
        print(f"{col}: {df[col].unique()}")


# In[10]:


# customerID is a unique identifier with no predictive value
df = df.drop(columns=['customerID'])
print(df.shape)


# In[11]:


# Summary statistics for the numeric columns
df[['tenure', 'MonthlyCharges', 'TotalCharges']].describe().round(2)


# In[12]:


# SeniorCitizen is stored as 0/1 while other yes/no columns use 'Yes'/'No'.
# Convert it so it's treated as a category like the others.
df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
df['SeniorCitizen'].value_counts()


# ### Step 2 summary
# - `TotalCharges` stored as text; 11 blank values, all for customers with tenure = 0 → filled with 0 (domain logic, no leakage).
# - No duplicate customers or rows.
# - `customerID` dropped (identifier, no predictive value).
# - `SeniorCitizen` converted from 0/1 to No/Yes for consistency.
# - "No internet service" / "No phone service" categories are redundant with InternetService/PhoneService → handled in feature engineering.
# - Numeric features on very different scales → scaling needed for KNN.

# ## Step 3: Exploratory Data Analysis
# ### 3A: Target and numeric features

# In[13]:


# Consistent style and colours for every plot
sns.set_theme(style='whitegrid')
CHURN_COLORS = {'No': '#257de0', 'Yes': '#f47230'}   # blue = stayed, orange = churned
FIG_DIR = Path('figures')
FIG_DIR.mkdir(exist_ok=True)

def save_fig(name):
    """Save the current figure to figures/ for the report."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f'{name}.png', dpi=150, bbox_inches='tight')


# In[14]:


# How many customers churned?
ax = sns.countplot(data=df, x='Churn', hue='Churn', palette=CHURN_COLORS, legend=False)
for container in ax.containers:
    ax.bar_label(container, fmt='%d')          # show counts on the bars
ax.set_title('Churn distribution (26.5% churned)')
ax.set_xlabel('Churn')
ax.set_ylabel('Number of customers')
save_fig('01_churn_distribution')
plt.show()


# In[15]:


# Distribution of each numeric feature, split by churn
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

for ax, col in zip(axes, num_cols):
    sns.histplot(data=df, x=col, hue='Churn', palette=CHURN_COLORS,
                 element='step', stat='density', common_norm=False, ax=ax)
    ax.set_title(f'{col} by churn')

save_fig('02_numeric_distributions')
plt.show()


# In[16]:


# Box plots: median, spread and outliers per churn group
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

for ax, col in zip(axes, num_cols):
    sns.boxplot(data=df, x='Churn', y=col, hue='Churn', palette=CHURN_COLORS,
                legend=False, ax=ax)
    ax.set_title(f'{col} by churn')

save_fig('03_numeric_boxplots')
plt.show()

# The numbers behind the box plots
df.groupby('Churn')[num_cols].median()


# ### 3A insights
# - **Imbalance:** 73.5% stayed vs 26.5% churned (~3:1) → stratified split; evaluate with recall, F1, ROC-AUC rather than accuracy.
# - **Tenure:** strongest separation — churners' median tenure is 10 months vs 38 for non-churners; churn is concentrated in the first months.
# - **MonthlyCharges:** churners pay more (median $80 vs $64); churn concentrates at $70–$105, while low-cost (~$20, mostly no-internet) customers rarely churn. Bimodal distribution.
# - **TotalCharges:** right-skewed; lower for churners mainly because of short tenure. TotalCharges ≈ tenure × MonthlyCharges → expected strong correlation (checked in 3C).
# - **Outliers:** high TotalCharges among churners are genuine long-term customers, not errors → kept.

# ### 3B: Categorical features

# In[17]:


# Churn rate (%) for each category of every categorical feature
cat_cols = [c for c in df.columns if c not in num_cols + ['Churn']]
overall_rate = (df['Churn'] == 'Yes').mean() * 100

fig, axes = plt.subplots(4, 4, figsize=(18, 16))
for ax, col in zip(axes.flat, cat_cols):
    rates = (df.groupby(col)['Churn']
               .apply(lambda s: (s == 'Yes').mean() * 100)
               .sort_values(ascending=False))
    bars = ax.bar(rates.index.astype(str), rates.values, color=CHURN_COLORS['Yes'])
    ax.bar_label(bars, fmt='%.0f%%', fontsize=9)
    ax.axhline(overall_rate, color='grey', linestyle='--', linewidth=1)   # overall 26.5%
    ax.set_title(col)
    ax.set_ylabel('Churn rate (%)')
    ax.set_ylim(0, 55)
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right')

save_fig('04_categorical_churn_rates')
plt.show()
print(f"Dashed line = overall churn rate ({overall_rate:.1f}%)")


# ### 3B insights
# - **Strongest:** Contract (month-to-month 43% vs two-year 3%), PaymentMethod (electronic check 45%), InternetService (fiber optic 42%), OnlineSecurity/TechSupport (no support ~42% vs ~15%).
# - **Moderate:** SeniorCitizen (42% vs 24%), Partner, Dependents, PaperlessBilling, OnlineBackup, DeviceProtection.
# - **Weak:** gender (27% vs 26%), PhoneService, MultipleLines, Streaming services.
# - **Fiber paradox:** premium service has the highest churn — consistent with higher MonthlyCharges among churners; possible price/quality issue.
# - **Redundancy confirmed:** "No internet service" = 7% in all six add-on features → same customer group repeated.
# - **Ethics:** gender is non-predictive and sensitive → candidate to drop. SeniorCitizen is predictive but age is protected → fairness consideration.
# - **Caveat:** univariate associations, not causation; features may be confounded (e.g. contract type and internet service).

# ### 3C: Correlation analysis

# In[18]:


# Correlation between numeric features and churn (churn encoded as 0/1)
corr_df = df[num_cols].copy()
corr_df['Churn'] = (df['Churn'] == 'Yes').astype(int)
corr = corr_df.corr()

plt.figure(figsize=(6, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1, center=0,
            square=True, linewidths=1)
plt.title('Correlation matrix (Pearson)')
save_fig('05_correlation_heatmap')
plt.show()


# ### 3C insights
# - **tenure ↔ TotalCharges = 0.83**, MonthlyCharges ↔ TotalCharges = 0.65 → TotalCharges ≈ tenure × MonthlyCharges; strong multicollinearity → candidate to drop (especially for Logistic Regression).
# - **Churn correlations:** tenure −0.35 (longer tenure → less churn), MonthlyCharges +0.19 (higher bill → more churn), TotalCharges −0.20.
# - **Limitation:** Pearson captures only linear relationships between numeric variables; the tenure–churn relationship is non-linear (sharp drop in early months), so its importance is understated. Categorical features were analysed via churn rates (3B).

# ## EDA summary (Task 1)
# 1. **Imbalanced target** (26.5% churn) → stratified splitting; evaluate with recall, precision, F1 and ROC-AUC rather than accuracy.
# 2. **Customer commitment is the dominant theme:** short tenure, month-to-month contracts and electronic-check payments are the highest-risk groups (43–45% churn), while two-year contracts churn at only 3%.
# 3. **Price and service:** churners pay more per month; fiber-optic customers churn most (42%) despite it being the premium service; customers without security/tech-support add-ons churn ~3× more.
# 4. **Demographics:** seniors and customers without partners/dependents churn more; gender has no effect.
# 5. **Data issues for modelling:** redundant "No internet/phone service" categories, multicollinearity (TotalCharges), very different numeric scales (KNN needs scaling), and sensitive attributes (gender, SeniorCitizen) requiring ethical consideration.

# ## Step 4: Feature engineering
# Rule-based transformations only (no statistics learned from the data).
# Scaling and one-hot encoding are done in Step 5 inside a pipeline, after the train/test split, to avoid data leakage.

# In[19]:


# Work on a copy so the cleaned df stays available for reference
df_model = df.copy()

# gender: no predictive value (27% vs 26% churn) and a sensitive attribute -> removed (ethics + simplicity)
# TotalCharges: ~ tenure x MonthlyCharges, r = 0.83 with tenure -> redundant, causes multicollinearity
df_model = df_model.drop(columns=['gender', 'TotalCharges'])
print(df_model.shape)


# In[20]:


# "No internet service" / "No phone service" repeat what InternetService / PhoneService already say
addon_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
              'TechSupport', 'StreamingTV', 'StreamingMovies']
df_model[addon_cols] = df_model[addon_cols].replace('No internet service', 'No')
df_model['MultipleLines'] = df_model['MultipleLines'].replace('No phone service', 'No')

for col in addon_cols + ['MultipleLines']:
    print(col, df_model[col].unique().tolist())


# In[21]:


# Engineered feature: how many of the 6 add-on services the customer has (0-6)
df_model['NumAddOns'] = (df_model[addon_cols] == 'Yes').sum(axis=1)

# Does it relate to churn? (internet customers only, since others can't have add-ons)
internet_customers = df_model[df_model['InternetService'] != 'No']
(internet_customers.groupby('NumAddOns')['Churn']
    .apply(lambda s: (s == 'Yes').mean() * 100)
    .round(1))


# In[22]:


# Binary Yes/No columns -> 1/0 (a fixed rule, no learning involved)
binary_cols = [c for c in df_model.columns
               if set(df_model[c].unique()) == {'Yes', 'No'}]
df_model[binary_cols] = df_model[binary_cols].replace({'Yes': 1, 'No': 0}).astype(int)

print("Converted:", binary_cols)


# In[23]:


# What's left as text needs one-hot encoding (done in Step 5's pipeline)
print(df_model.dtypes)
print("\nRemaining text columns:", df_model.select_dtypes(exclude='number').columns.tolist())
df_model.head()


# ### Step 4 summary
# - **Dropped `gender`:** no predictive value + sensitive attribute (fairness by design).
# - **Dropped `TotalCharges`:** redundant with tenure × MonthlyCharges (r = 0.83) → avoids multicollinearity.
# - **Kept `SeniorCitizen`:** predictive; model fairness across age groups checked during evaluation.
# - **Merged redundant categories:** "No internet/phone service" → "No" (information retained in InternetService/PhoneService).
# - **New feature `NumAddOns`** (0–6): internet customers' churn falls from ~52% with no add-ons to ~5% with all six.
# - **Binary Yes/No → 1/0** (including the target `Churn`).
# - **Remaining:** InternetService, Contract, PaymentMethod → one-hot encoded; numeric features scaled — both inside the Step 5 pipeline (fitted on training data only).

# ## Step 5: Train/test split and preprocessing pipeline

# In[24]:


# X = inputs the model learns from, y = what it predicts
X = df_model.drop(columns=['Churn'])
y = df_model['Churn']
print("X:", X.shape, "| y:", y.shape)


# In[25]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Train:", X_train.shape, "| Test:", X_test.shape)
print(f"Churn rate - train: {y_train.mean():.3f} | test: {y_test.mean():.3f}")


# In[26]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_cols = ['tenure', 'MonthlyCharges', 'NumAddOns']
categorical_cols = ['InternetService', 'Contract', 'PaymentMethod']
# all other columns are already 0/1 -> passed through unchanged

def build_preprocessor():
    """Scale numeric features, one-hot encode multi-category features, keep binary 0/1 as is."""
    return ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols),
        ],
        remainder='passthrough'
    )


# In[27]:


# Fit on TRAINING data only, then apply to both sets
prep = build_preprocessor()
X_train_prep = prep.fit_transform(X_train)
X_test_prep = prep.transform(X_test)

feature_names = prep.get_feature_names_out()
print("Features after preprocessing:", X_train_prep.shape[1])
print(feature_names)

# Check scaling: numeric features in the training set should have mean ~0 and std ~1
pd.DataFrame(X_train_prep[:, :3], columns=numeric_cols).describe().loc[['mean', 'std']].round(2)


# In[28]:


from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def build_pipeline(model):
    """Preprocessing + model in one object, so preprocessing is always fitted on training data only."""
    return Pipeline([
        ('prep', build_preprocessor()),
        ('model', model)
    ])

models = {
    'KNN': KNeighborsClassifier(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(random_state=42),
}
pipelines = {name: build_pipeline(m) for name, m in models.items()}
pipelines['KNN']


# ### Step 5 summary
# - **Split:** 80/20 stratified (random_state=42) → train 5,634 / test 1,409, both ~26.5% churn. Test set held out until final evaluation.
# - **Preprocessing (ColumnTransformer):** StandardScaler on tenure, MonthlyCharges, NumAddOns; OneHotEncoder on InternetService, Contract, PaymentMethod; binary features passed through.
# - **Pipelines** combine preprocessing + model so preprocessing is fitted on training data only (also within each cross-validation fold) → prevents data leakage.
# - Scaling is essential for KNN (distance-based) and helps Logistic Regression; Random Forest is scale-invariant but uses the same pipeline for a consistent comparison.

# ## Step 6: Baseline models (default hyperparameters)
# Evaluated with 5-fold stratified cross-validation on the training set. Test set not used.

# In[29]:


from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score
from sklearn.dummy import DummyClassifier

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    'accuracy': 'accuracy',
    'precision': make_scorer(precision_score, zero_division=0),
    'recall': 'recall',
    'f1': 'f1',
    'roc_auc': 'roc_auc',
}


# In[30]:


# Add a dummy model that always predicts the majority class ("stays")
baseline_models = {'Dummy (always "No")': DummyClassifier(strategy='most_frequent'), **models}

baseline_rows = []
for name, model in baseline_models.items():
    scores = cross_validate(build_pipeline(model), X_train, y_train,
                            cv=cv, scoring=scoring, return_train_score=True)
    row = {'Model': name}
    for metric in scoring:
        row[metric] = scores[f'test_{metric}'].mean()
    row['f1_std'] = scores['test_f1'].std()
    row['train_f1'] = scores['train_f1'].mean()
    baseline_rows.append(row)

baseline_results = pd.DataFrame(baseline_rows).set_index('Model').round(3)
baseline_results


# In[31]:


# Train each baseline on all training data; tested on the held-out test set in Step 8
for name, pipe in pipelines.items():
    pipe.fit(X_train, y_train)
print("Baseline models trained:", list(pipelines.keys()))


# ### Step 6 insights (baseline)
# - **Accuracy is misleading:** the dummy classifier reaches 73.5% accuracy with 0% recall.
# - **Logistic Regression is the best baseline** (F1 0.590, ROC-AUC 0.845) with no overfitting (train F1 0.600).
# - **Random Forest overfits severely** (train F1 0.995 vs CV 0.545): fully grown trees memorise the training data (high variance).
# - **KNN overfits moderately** (0.679 vs 0.538) with k = 5.
# - **Low recall (~0.5) for all models:** class imbalance biases predictions towards "No churn" → addressed in tuning with class weights.
# - Low F1 standard deviation (≤ 0.03) → stable estimates.

# ## Step 7: Hyperparameter tuning (GridSearchCV)
# Exhaustive grid search with the same 5-fold stratified CV; best model selected by F1. Test set still not used.

# In[32]:


param_grids = {
    'KNN': (
        KNeighborsClassifier(),
        {
            'model__n_neighbors': list(range(5, 52, 2)),   # k = 5, 7, ..., 51
            'model__weights': ['uniform', 'distance'],
            'model__p': [1, 2],                              # 1 = Manhattan, 2 = Euclidean distance
        }
    ),
    'Logistic Regression': (
        LogisticRegression(max_iter=1000, solver='liblinear', random_state=42),
        {
            'model__C': [0.01, 0.1, 1, 10, 100],             # inverse regularisation strength
            'model__l1_ratio': [0, 1],                       # 0 = L2 (Ridge), 1 = L1 (Lasso)                  # Lasso vs Ridge regularisation
            'model__class_weight': [None, 'balanced'],
        }
    ),
    'Random Forest': (
        RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1),
        {
            'model__max_depth': [None, 6, 10, 14],
            'model__min_samples_leaf': [1, 5, 10],
            'model__max_features': ['sqrt', 0.5],
            'model__class_weight': [None, 'balanced'],
        }
    ),
}


# In[33]:


from sklearn.model_selection import GridSearchCV
import time

searches, tuned_models, tuned_rows = {}, {}, []

for name, (model, grid) in param_grids.items():
    start = time.time()
    search = GridSearchCV(build_pipeline(model), grid, cv=cv, scoring=scoring,
                          refit='f1', n_jobs=-1, return_train_score=True)
    search.fit(X_train, y_train)

    searches[name] = search
    tuned_models[name] = search.best_estimator_
    i, res = search.best_index_, search.cv_results_
    row = {'Model': name}
    for metric in scoring:
        row[metric] = res[f'mean_test_{metric}'][i]
    row['f1_std'] = res['std_test_f1'][i]
    row['train_f1'] = res['mean_train_f1'][i]
    tuned_rows.append(row)

    print(f"{name}: {search.best_params_}")
    print(f"   CV F1 = {search.best_score_:.3f}  ({time.time() - start:.0f} s)\n")

tuned_results = pd.DataFrame(tuned_rows).set_index('Model').round(3)
tuned_results


# In[34]:


comparison = pd.concat(
    {'Baseline': baseline_results.drop(index='Dummy (always "No")'),
     'Tuned': tuned_results},
    names=['Setting']
)
comparison[['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'train_f1']]


# ### Step 7 insights (tuning)
# - **Best hyperparameters:** KNN k=37 (Euclidean, uniform); LR C=0.1, L2, balanced; RF max_depth=14, min_samples_leaf=5, max_features='sqrt', balanced.
# - **F1 improved for all models** (CV): KNN 0.538→0.603, LR 0.590→0.630, RF 0.545→0.635 (largest gain).
# - **Overfitting reduced:** RF train–CV gap 0.45→0.10 (depth/leaf limits); KNN 0.14→0.02 (larger k smooths the decision boundary).
# - **Class weighting** raised recall (LR 0.54→0.80, RF 0.48→0.77) at the cost of precision and accuracy — the intended precision–recall trade-off, since missing a churner is costlier than a false alarm.
# - KNN has no class-weight option → lower recall (0.59).

# ## Step 8: Final evaluation on the held-out test set

# In[35]:


from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, ConfusionMatrixDisplay)

def test_metrics(pipe):
    """Evaluate a trained pipeline on the held-out test set."""
    y_pred = pipe.predict(X_test)                 # class labels (0/1), using the 0.5 threshold
    y_prob = pipe.predict_proba(X_test)[:, 1]     # probability of churn, needed for ROC-AUC
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob),
    }

test_results = pd.concat({
    'Baseline': pd.DataFrame({n: test_metrics(p) for n, p in pipelines.items()}).T,
    'Tuned':    pd.DataFrame({n: test_metrics(p) for n, p in tuned_models.items()}).T,
}, names=['Setting', 'Model']).round(3)
test_results


# In[36]:


plot_df = test_results.reset_index()
setting_colors = {'Baseline': '#9dc8f7', 'Tuned': '#257de0'}   # light = before, dark = after

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), sharey=True)
for ax, metric in zip(axes, ['f1', 'recall', 'roc_auc']):
    sns.barplot(data=plot_df, x='Model', y=metric, hue='Setting',
                palette=setting_colors, ax=ax)
    for container in ax.containers:
        ax.bar_label(container, fmt='%.2f', fontsize=9)
    ax.set_title(f'Test {metric.upper()}')
    ax.set_ylim(0, 1)
    ax.set_xlabel('')
for ax in axes[1:]:
    ax.get_legend().remove()          # keep one legend only (on the first panel)
axes[0].legend(title='Setting', loc='upper left')
save_fig('06_baseline_vs_tuned')
plt.show()


# In[37]:


fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, pipe) in zip(axes, tuned_models.items()):
    ConfusionMatrixDisplay.from_estimator(pipe, X_test, y_test,
                                          display_labels=['Stays', 'Churns'],
                                          cmap='Blues', colorbar=False, ax=ax)
    ax.set_title(name)
save_fig('07_confusion_matrices')
plt.show()


# In[38]:


MODEL_COLORS = {'KNN': '#257de0', 'Logistic Regression': '#f47230', 'Random Forest': '#00b894'}

fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name, pipe in tuned_models.items():
    prob = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2,
            label=f'{name} (AUC = {roc_auc_score(y_test, prob):.3f})')
ax.plot([0, 1], [0, 1], color='grey', linestyle='--', linewidth=1, label='Random guess (AUC = 0.5)')
ax.set_xlabel('False positive rate (false alarms)')
ax.set_ylabel('True positive rate (recall)')
ax.set_title('ROC curves – tuned models (test set)')
ax.legend(loc='lower right')
save_fig('08_roc_curves')
plt.show()


# ### Step 8A insights (test set)
# - **Test scores match CV** (RF F1 0.632 vs 0.635; LR 0.619 vs 0.630; KNN 0.581 vs 0.603) → models generalise; no evidence of leakage.
# - **Tuning improved every model on the test set** (F1: KNN 0.524→0.581, LR 0.594→0.619, RF 0.531→0.632).
# - **Best:** Random Forest (F1 0.632, AUC 0.841), but the margin over Logistic Regression (F1 0.619, AUC 0.840, highest recall 0.783) is within CV variability; LR is a strong, interpretable alternative.
# - **Confusion matrices (374 churners):** RF catches 289 (misses 85, 252 false alarms); LR catches 293 (misses 81, 279 false alarms); KNN catches only 213 (no class weighting).
# - **ROC curves nearly identical** (AUC 0.83–0.84) → similar ranking ability; F1/recall differences come mainly from the decision threshold and class weighting.

# In[39]:


def clean_names(pipe):
    """Feature names without the 'num__' / 'cat__' / 'remainder__' prefixes."""
    return [n.split('__', 1)[1] for n in pipe.named_steps['prep'].get_feature_names_out()]

rf = tuned_models['Random Forest']
lr = tuned_models['Logistic Regression']
rf_imp = pd.Series(rf.named_steps['model'].feature_importances_, index=clean_names(rf)).sort_values()
lr_coef = pd.Series(lr.named_steps['model'].coef_[0], index=clean_names(lr)).sort_values()

fig, axes = plt.subplots(1, 2, figsize=(16, 8))

rf_imp.tail(12).plot.barh(ax=axes[0], color='#00b894')
axes[0].set_title('Random Forest – top 12 feature importances')
axes[0].set_xlabel('Mean decrease in impurity')

lr_colors = ['#f47230' if c > 0 else '#257de0' for c in lr_coef]
lr_coef.plot.barh(ax=axes[1], color=lr_colors)
axes[1].axvline(0, color='grey', linewidth=1)
axes[1].set_title('Logistic Regression – coefficients\n(orange = raises churn risk, blue = lowers it)')
axes[1].set_xlabel('Coefficient (log-odds)')

save_fig('09_feature_importance')
plt.show()


# In[40]:


from sklearn.metrics import confusion_matrix

y_pred_rf = rf.predict(X_test)
rows = []
for value, label in [(0, 'Not senior'), (1, 'Senior')]:
    mask = (X_test['SeniorCitizen'] == value).values
    tn, fp, fn, tp = confusion_matrix(y_test[mask], y_pred_rf[mask]).ravel()
    rows.append({
        'Group': label,
        'Customers': mask.sum(),
        'Actual churn rate': y_test[mask].mean(),
        'Flagged as churn': y_pred_rf[mask].mean(),
        'Recall': tp / (tp + fn),
        'False positive rate': fp / (fp + tn),
        'Precision': tp / (tp + fp),
    })
fairness = pd.DataFrame(rows).set_index('Group').round(3)
fairness


# ### Step 8B insights (interpretation and fairness)
# - **Consistent drivers across EDA, RF and LR:** tenure and contract type (commitment), MonthlyCharges and fiber optic (price), electronic-check payment. Engineered NumAddOns ranks in RF's top 7.
# - **LR coefficients are conditional:** PhoneService (−0.63) and streaming (+) differ from univariate EDA because MonthlyCharges is largely the sum of services (correlated features).
# - **Fairness (RF, test set):** seniors' false positive rate is ~2× that of non-seniors (0.427 vs 0.218); 63.5% of seniors flagged vs 44.1% actual churn → equalised odds not satisfied.
# - SeniorCitizen's own coefficient is small (+0.15) → disparity mostly driven by **proxy variables** (contract, fiber, payment method) — removing the attribute alone would not fix it.
# - Impact depends on use: acceptable for supportive retention offers, harmful if used for adverse treatment. Small senior sample (n = 222) → uncertain estimates.
