import os, re, sys, time, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay, classification_report)
from xgboost import XGBClassifier
import shap, joblib
from heart_transformers import IQRCapper, EpochMLP, add_risk_features, ordinal_map
try:
    from catboost import CatBoostClassifier; HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

pd.set_option('display.width', 220); pd.set_option('display.max_columns', 40)
sns.set_theme(style='whitegrid'); os.makedirs('figures', exist_ok=True)
SEED = 42
FAST = os.environ.get('FAST') == '1'
METRIC = os.environ.get('METRIC', 'f1').lower()          # what the cut-off and model choice optimise
def section(t): print('\n' + '=' * 72 + f'\n{t}\n' + '=' * 72)
def save(n): plt.savefig(f'figures/{n}.png', dpi=120, bbox_inches='tight'); plt.close()

def find_target(cols):
    norm = {c: re.sub(r'[^a-z]', '', c.lower()) for c in cols}
    for name in ['heartattack', 'hadheartattack', 'heartdisease', 'heartattackrisk', 'target', 'class', 'label',
                 'outcome', 'cardio', 'num', 'diagnosis', 'output']:
        for c, n in norm.items():
            if n == name: return c
    for c in cols:
        if re.search(r'heart[ _]?(attack|disease)|target|outcome', c, re.I) and not re.search(r'previous|history|family', c, re.I):
            return c
    return None

section('1. Load data')
path = sys.argv[1] if len(sys.argv) > 1 else 'heart_disease_prediction_2026.csv'
df = pd.read_csv(path)
TARGET = sys.argv[2] if len(sys.argv) > 2 else find_target(df.columns)
if TARGET is None: sys.exit(f'Target column not found. Columns: {list(df.columns)}')
df = df.dropna(subset=[TARGET])
if not pd.api.types.is_numeric_dtype(df[TARGET]):
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower().isin({'yes', 'presence', 'positive', 'true', '1', 'disease'}).astype(int)
print(f'{path}: {df.shape} | target: {TARGET} | classes: {df[TARGET].value_counts().to_dict()} | cut-off optimised for: {METRIC}')

section('2. Clean: duplicates, IDs, text placeholders, impossible values')
for c in df.columns:
    if c != TARGET and not pd.api.types.is_numeric_dtype(df[c]):
        s_ = df[c].astype('string').str.strip().str.lower()                      
        s_ = s_.where(~s_.isin(['', '?', 'na', 'n/a', 'none', 'null', 'nan', '-', 'unknown']), pd.NA)
        df[c] = s_.astype(object).where(s_.notna(), np.nan)
print('Text cleaned: spaces removed, lower case, placeholders (?, unknown, N/A, -) -> NaN')
before = len(df); df = df.drop_duplicates().reset_index(drop=True); print('Duplicates removed:', before - len(df))
ids = [c for c in df.columns if c != TARGET and ((df[c].nunique() == len(df) and not pd.api.types.is_float_dtype(df[c]))
       or re.fullmatch(r'(patient)?_?id|seqn', c, re.I))]
df = df.drop(columns=ids); print('ID columns dropped:', ids or 'none')
rules = [(r'^age$', 0, 110), (r'systolic|ap_hi|sysbp|pressurehigh|trestbps|resting_?bp|^bp$', 70, 250),
         (r'diastolic|ap_lo|diabp|pressurelow', 30, 150), (r'hdl', 10, 150), (r'ldl', 20, 400), (r'chol', 70, 700),
         (r'trigly', 20, 2000), (r'glucose|blood_sugar', 40, 600), (r'heart_?rate|pulse|impuls|max_?hr|thalach', 25, 230),
         (r'bmi', 12, 80), (r'weight', 25, 300), (r'sleep', 2, 16), (r'waist', 40, 200), (r'st_?depression|oldpeak', 0, 10)]
fixed = {}
for c in df.select_dtypes(include='number').columns.drop(TARGET):
    rule = next(((lo, hi) for p, lo, hi in rules if re.search(p, c, re.I)), None)
    if rule is None or df[c].nunique() <= 6: continue          
    bad = (df[c] < rule[0]) | (df[c] > rule[1])
    if bad.sum(): fixed[c] = int(bad.sum()); df.loc[bad, c] = np.nan
sys_c = next((c for c in df.columns if re.search(r'systolic|ap_hi|pressurehigh', c, re.I)), None)
dia_c = next((c for c in df.columns if re.search(r'diastolic|ap_lo|pressurelow', c, re.I)), None)
if sys_c and dia_c:
    bad = df[dia_c] > df[sys_c]; fixed[f'{dia_c} > {sys_c}'] = int(bad.sum()); df.loc[bad, [sys_c, dia_c]] = np.nan
print('Impossible values -> NaN:', fixed or 'none')

section('3. Encoding plan + feature engineering')
cat_cols = [c for c in df.columns if c != TARGET and (not pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique() <= 6)]
# (numeric scales with more levels, e.g. stress 1-10, stay numeric)
df, ordinal = ordinal_map(df, cat_cols)
print('Ordered categories -> numbers (keeps their order):'); [print(f'   {c}: {o}') for c, o in ordinal.items()]
cat_cols = [c for c in cat_cols if c not in ordinal]
miss = df.isna().mean().mul(100)
for c in [c for c in cat_cols if miss[c] > 40]:
    df[c] = df[c].fillna('Missing'); print(f'{c}: {miss[c]:.0f}% empty -> kept as its own "Missing" category')
df = add_risk_features(df)
new = [c for c in df.columns if c not in set(cat_cols) | set(ordinal) and c != TARGET and c not in pd.read_csv(path, nrows=1).columns]
print('New engineered features:', new)
num_cols = [c for c in df.columns if c not in cat_cols + [TARGET]]
print('Numeric (incl. ordinal + engineered):', num_cols); print('One-hot categorical:', cat_cols)

section('4. Split 70 / 15 / 15 (stratified) + preprocessing (fitted on train only)')
X, y = df.drop(columns=TARGET), df[TARGET].astype(int)
for c in cat_cols: X[c] = X[c].astype(object).where(X[c].notna(), np.nan).astype(str).replace('nan', np.nan)
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=.30, stratify=y, random_state=SEED)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=.50, stratify=y_tmp, random_state=SEED)
for n, a, b in [('Train', X_train, y_train), ('Validation', X_val, y_val), ('Test', X_test, y_test)]:
    print(f'{n:10s} {len(a):6d} rows | disease rate {b.mean():.3f}')
pre = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('cap', IQRCapper()), ('sc', StandardScaler())]), num_cols),
    ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                      ('ohe', OneHotEncoder(drop='if_binary', handle_unknown='ignore', sparse_output=False))]), cat_cols)])
Z_train = pre.fit_transform(X_train); Z_val, Z_test = pre.transform(X_val), pre.transform(X_test)
names = [n.split('__')[-1] for n in pre.get_feature_names_out()]
Z_train, Z_val, Z_test = (pd.DataFrame(z, columns=names) for z in (Z_train, Z_val, Z_test))
y_train, y_val, y_test = (s.reset_index(drop=True) for s in (y_train, y_val, y_test))
print(f'Features after encoding: {len(names)} | NaN left: {int(Z_train.isna().sum().sum())}')

section('4b. Preprocessing figures -> figures/preprocessing/')
P = 'figures/preprocessing'; os.makedirs(P, exist_ok=True)
def psave(n): plt.savefig(f'{P}/{n}.png', dpi=120, bbox_inches='tight'); plt.close(); print('  saved', f'{P}/{n}.png')
raw = pd.read_csv(path)
raw_num = [c for c in raw.select_dtypes(include='number').columns if c != TARGET and raw[c].nunique() > 6]
raw_cat = [c for c in raw.columns if c != TARGET and c not in raw_num]
lab = {0: 'No disease', 1: 'Disease'}

m = raw.isna().sum().sort_values(ascending=False)
plt.figure(figsize=(10, 4)); m.plot.bar(color='indianred')
plt.title(f'Missing values per column (raw data) - total: {int(m.sum()):,}'); plt.ylabel('missing cells')
if m.sum() == 0: plt.text(.5, .5, 'No missing values found', transform=plt.gca().transAxes, ha='center', fontsize=14)
psave('01_missing_values')

plt.figure(figsize=(5, 4)); vc = raw[TARGET].map(lab).value_counts()
ax = vc.plot.bar(color=['seagreen', 'indianred'], rot=0)
for i, v in enumerate(vc): ax.text(i, v, f'{v:,}\n({v / vc.sum():.1%})', ha='center', va='bottom')
plt.title('Target class balance'); plt.ylabel('patients'); plt.ylim(0, vc.max() * 1.18); psave('02_class_balance')

n = len(raw_num); cols = 3; rows_ = int(np.ceil(n / cols))
fig, axes = plt.subplots(rows_, cols, figsize=(15, 3.2 * rows_)); axes = np.ravel(axes)
for ax, c in zip(axes, raw_num):
    for k, col in [(0, 'seagreen'), (1, 'indianred')]:
        ax.hist(raw.loc[raw[TARGET] == k, c].dropna(), bins=40, alpha=.55, color=col, label=lab[k], density=True)
    ax.set_title(c); ax.legend(fontsize=7)
for ax in axes[n:]: ax.axis('off')
fig.suptitle('Numeric feature distributions: disease vs no disease', y=1.0); plt.tight_layout(); psave('03_numeric_distributions')

fig, axes = plt.subplots(rows_, cols, figsize=(15, 3 * rows_)); axes = np.ravel(axes)
for ax, c in zip(axes, raw_num):
    sns.boxplot(x=raw[TARGET].map(lab), y=raw[c], ax=ax, palette=['seagreen', 'indianred'], order=['No disease', 'Disease'])
    ax.set_xlabel(''); ax.set_title(c)
for ax in axes[n:]: ax.axis('off')
fig.suptitle('Outlier check (boxplots by class)', y=1.0); plt.tight_layout(); psave('04_outlier_boxplots')

n2 = len(raw_cat); rows2 = int(np.ceil(n2 / cols))
fig, axes = plt.subplots(rows2, cols, figsize=(15, 3.2 * rows2)); axes = np.ravel(axes)
for ax, c in zip(axes, raw_cat):
    r = raw.groupby(c)[TARGET].mean().sort_values()
    r.plot.barh(ax=ax, color='steelblue'); ax.axvline(raw[TARGET].mean(), ls='--', c='red', lw=1)
    ax.set_title(f'{c}: disease rate'); ax.set_xlabel(''); ax.set_ylabel('')
for ax in axes[n2:]: ax.axis('off')
fig.suptitle('Disease rate per category (red line = overall rate)', y=1.0); plt.tight_layout(); psave('05_categorical_vs_target')

corr = pd.concat([X_train[num_cols].reset_index(drop=True), y_train.rename(TARGET)], axis=1).corr()
plt.figure(figsize=(14, 11))
sns.heatmap(corr, cmap='coolwarm', center=0, annot=True, fmt='.2f', annot_kws={'size': 6}, cbar_kws={'shrink': .7})
plt.title('Correlation heatmap (training set)'); psave('06_correlation_heatmap')

ct = Z_train.apply(lambda s: np.corrcoef(s, y_train)[0, 1]).fillna(0).sort_values()
plt.figure(figsize=(8, max(6, len(ct) * .22)))
ct.plot.barh(color=np.where(ct > 0, 'indianred', 'seagreen'))
plt.title('Correlation of each processed feature with heart disease'); plt.xlabel('Pearson r'); psave('07_feature_target_correlation')

if new:
    fig, axes = plt.subplots(1, len(new), figsize=(3.2 * len(new), 3.5)); axes = np.atleast_1d(axes)
    for ax, c in zip(axes, new):
        sns.boxplot(x=y_train.map(lab).values, y=X_train[c].values, ax=ax, palette=['seagreen', 'indianred'],
                    order=['No disease', 'Disease'], showfliers=False)
        ax.set_title(c, fontsize=9)
    fig.suptitle('Engineered features: disease vs no disease'); plt.tight_layout(); psave('08_engineered_features')

show = [c for c in ('age', 'cholesterol', 'resting_bp', 'max_heart_rate') if c in num_cols] or num_cols[:4]
numpipe = pre.named_transformers_['num']
imp_cap = numpipe[:-1].transform(X_train[num_cols]); imp_cap = pd.DataFrame(imp_cap, columns=num_cols)
fig, axes = plt.subplots(3, len(show), figsize=(4 * len(show), 9))
for j, c in enumerate(show):
    axes[0, j].hist(X_train[c].dropna(), bins=40, color='gray'); axes[0, j].set_title(f'{c}\nraw')
    axes[1, j].hist(imp_cap[c], bins=40, color='orange'); axes[1, j].set_title('after imputation + IQR capping')
    axes[2, j].hist(Z_train[c], bins=40, color='steelblue'); axes[2, j].set_title('after StandardScaler (mean 0, sd 1)')
plt.tight_layout(); psave('09_before_after_preprocessing')

steps = [['1', 'Load + audit', f'{raw.shape[0]:,} rows x {raw.shape[1]} cols'],
         ['2', 'Text standardise', 'trim, lower-case, placeholders -> NaN'],
         ['3', 'Duplicates', f'{before - len(df) if "before" in dir() else 0} removed'],
         ['4', 'Range validation', f'{sum(fixed.values()) if fixed else 0} impossible values -> NaN'],
         ['5', 'Ordinal encoding', ', '.join(ordinal) or 'none'],
         ['6', 'Feature engineering', f'{len(new)} new: ' + ', '.join(new)],
         ['7', 'Split 70/15/15', f'{len(X_train):,} / {len(X_val):,} / {len(X_test):,} (stratified)'],
         ['8', 'Imputation', 'median (numeric), most frequent (categorical) - fit on train'],
         ['9', 'Outliers', 'IQR capping (1.5 x IQR) - fit on train'],
         ['10', 'Scaling', 'StandardScaler - fit on train'],
         ['11', 'One-hot encoding', f'{len(cat_cols)} columns -> {len(names)} features total']]
fig, ax = plt.subplots(figsize=(13, 4.5)); ax.axis('off')
t = ax.table(cellText=steps, colLabels=['#', 'Step', 'Result'], loc='center', cellLoc='left', colWidths=[.04, .2, .76])
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
plt.title('Preprocessing pipeline summary'); psave('10_pipeline_summary')

def best_threshold(y, p):
    """Cut-off on validation that maximises the chosen metric (accuracy by default)."""
    grid = np.linspace(.05, .95, 181)
    score = accuracy_score if METRIC == 'accuracy' else f1_score
    return float(grid[int(np.argmax([score(y, (p >= t).astype(int)) for t in grid]))])
def metrics(y, p, t):
    pred = (p >= t).astype(int)
    return [accuracy_score(y, pred), precision_score(y, pred, zero_division=0), recall_score(y, pred), f1_score(y, pred), roc_auc_score(y, p)]
def n_iter(k): return max(2, k // 4) if FAST else k
COLS = ['model', 'accuracy', 'precision', 'recall', 'F1', 'ROC-AUC', 'threshold']

TUNE_N = int(os.environ.get('TUNE_N', 30000))          # rows used for the hyper-parameter search (speed)
section(f'5. Heavy tuning (5-fold CV on {TUNE_N:,} training rows, scoring = {METRIC}); best settings refit on ALL training rows')
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
tune_idx = Z_train.sample(min(TUNE_N, len(Z_train)), random_state=SEED).index
scoring = 'accuracy' if METRIC == 'accuracy' else 'f1'
searches = {
    'Logistic Regression': (LogisticRegression(max_iter=4000), {'C': [0.01, 0.03, 0.1, 0.3, 1, 3]}, 6),
    'Random Forest': (RandomForestClassifier(n_jobs=-1, random_state=SEED), {
        'n_estimators': [500, 800, 1200], 'max_depth': [None, 12, 16, 20, 28], 'min_samples_leaf': [1, 2, 4, 8, 16],
        'min_samples_split': [2, 5, 10, 20], 'max_features': ['sqrt', 'log2', 0.3, 0.5], 'max_samples': [None, 0.7, 0.85]}, 25),
    'XGBoost': (XGBClassifier(tree_method='hist', eval_metric='logloss', n_jobs=-1, random_state=SEED), {
        'n_estimators': [400, 800, 1200, 2000], 'learning_rate': [0.005, 0.01, 0.02, 0.03, 0.05], 'max_depth': [2, 3, 4, 5, 6, 8],
        'subsample': [0.6, 0.7, 0.8, 0.9, 1.0], 'colsample_bytree': [0.3, 0.5, 0.7, 0.9], 'min_child_weight': [1, 3, 5, 10, 20],
        'gamma': [0, 0.1, 0.3, 1, 3], 'reg_lambda': [0.5, 1, 3, 5, 10, 20], 'reg_alpha': [0, 0.01, 0.1, 1, 5]}, 60),
    'SVM (RBF)': (SVC(kernel='rbf', random_state=SEED), {'C': [0.1, 0.3, 1, 3, 10, 30], 'gamma': ['scale', 0.001, 0.003, 0.01, 0.03]}, 12),
}
if HAS_CATBOOST:
    searches['CatBoost'] = (CatBoostClassifier(verbose=0, random_seed=SEED, thread_count=-1), {
        'iterations': [600, 1000, 1500], 'depth': [4, 5, 6, 7, 8], 'learning_rate': [0.02, 0.03, 0.05, 0.08],
        'l2_leaf_reg': [1, 3, 5, 9, 15], 'bagging_temperature': [0, 0.5, 1], 'border_count': [64, 128, 254]}, 20)
else:
    print('CatBoost not installed -> skipped')
try:
    from lightgbm import LGBMClassifier
    searches['LightGBM'] = (LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1), {
        'n_estimators': [400, 800, 1500, 2500], 'learning_rate': [0.005, 0.01, 0.02, 0.05], 'num_leaves': [7, 15, 31, 63, 127],
        'max_depth': [-1, 4, 6, 8, 12], 'min_child_samples': [10, 20, 50, 100], 'subsample': [0.6, 0.8, 1.0], 'subsample_freq': [1],
        'colsample_bytree': [0.3, 0.5, 0.7, 0.9], 'reg_lambda': [0, 1, 5, 10], 'reg_alpha': [0, 0.1, 1]}, 40)
except ImportError:
    print('LightGBM not installed -> skipped (optional: pip install lightgbm)')

fitted, val_rows, params = {}, [], {}
for name, (est, grid, k) in searches.items():
    t0 = time.time()
    idx = tune_idx if not name.startswith('SVM') else tune_idx[:min(8000, len(tune_idx))]   # SVM is O(n^2): smaller search
    rs = RandomizedSearchCV(est, grid, n_iter=n_iter(k), scoring=scoring, cv=cv, n_jobs=1 if name in ('CatBoost', 'LightGBM') else -1, random_state=SEED)
    rs.fit(Z_train.loc[idx], y_train.loc[idx]); params[name] = rs.best_params_
    if name.startswith('SVM'):                      # SVM cannot train on 70k+ rows in reasonable time -> 20k subset
        sidx = Z_train.sample(min(20000, len(Z_train)), random_state=SEED).index
        model = SVC(kernel='rbf', probability=True, random_state=SEED, **rs.best_params_).fit(Z_train.loc[sidx], y_train.loc[sidx])
    else:
        model = clone(est).set_params(**rs.best_params_).fit(Z_train, y_train)     # refit on ALL training rows
    p = model.predict_proba(Z_val)[:, 1]; t = best_threshold(y_val, p); fitted[name] = (model, t, p)
    val_rows.append([name] + metrics(y_val, p, t) + [t])
    print(f'  {name:20s} CV {scoring}={rs.best_score_:.4f} | val acc={val_rows[-1][1]:.4f} F1={val_rows[-1][4]:.4f} | {time.time() - t0:.0f}s')

t0 = time.time(); best_nn, best_s = None, -1
grid_nn = [(l, lr, a) for l in [(64, 32), (128, 64), (128, 64, 32), (256, 128, 64), (512, 256, 128)] for lr in [1e-3, 3e-4] for a in [1e-4, 1e-3, 1e-2]]
for layers, lr, alpha in (grid_nn[:2] if FAST else grid_nn):
    m = EpochMLP(layers=layers, lr=lr, alpha=alpha, max_epochs=500, patience=20).fit(Z_train, y_train, Z_val, y_val)
    p = m.predict_proba(Z_val)[:, 1]; s = metrics(y_val, p, best_threshold(y_val, p))[0 if METRIC == 'accuracy' else 3]
    if s > best_s: best_nn, best_s, cfg = m, s, (layers, lr, alpha)
p = best_nn.predict_proba(Z_val)[:, 1]; t = best_threshold(y_val, p); fitted['Neural Network'] = (best_nn, t, p)
params['Neural Network'] = {'layers': cfg[0], 'lr': cfg[1], 'alpha': cfg[2], 'epochs_run': best_nn.epochs_run, 'best_epoch': best_nn.best_epoch}
val_rows.append(['Neural Network'] + metrics(y_val, p, t) + [t])
print(f'  Neural Network       val acc={val_rows[-1][1]:.4f} F1={val_rows[-1][4]:.4f} | {time.time() - t0:.0f}s | {params["Neural Network"]}')
h = np.array(best_nn.history)
plt.figure(figsize=(8, 4)); plt.plot(h[:, 0], h[:, 1], label='training loss'); plt.plot(h[:, 0], h[:, 2], label='validation loss')
plt.axvline(best_nn.best_epoch, ls='--', c='gray', label='best epoch'); plt.legend(); plt.xlabel('epoch'); plt.title('Neural network learning curve'); save('nn_learning_curve')

top3 = [r[0] for r in sorted(val_rows, key=lambda r: -r[1 if METRIC == 'accuracy' else 4])[:3]]
p_ens = np.mean([fitted[n][2] for n in top3], axis=0); t = best_threshold(y_val, p_ens)
fitted['Ensemble (top 3)'] = (top3, t, p_ens); val_rows.append(['Ensemble (top 3)'] + metrics(y_val, p_ens, t) + [t])
print(f'  Ensemble of {top3}: val acc={val_rows[-1][1]:.4f} F1={val_rows[-1][4]:.4f}')

def predict(name, Z):
    m = fitted[name][0]
    return np.mean([fitted[n][0].predict_proba(Z)[:, 1] for n in m], axis=0) if isinstance(m, list) else m.predict_proba(Z)[:, 1]

key = 1 if METRIC == 'accuracy' else 4
val_tbl = pd.DataFrame(val_rows, columns=COLS).sort_values(COLS[key], ascending=False)
section('6. Validation results'); print(val_tbl.round(4).to_string(index=False)); val_tbl.round(4).to_csv('validation_results.csv', index=False)

section('7. PCA: does reducing the features help?')
pca_full = PCA().fit(Z_train); evr = pca_full.explained_variance_ratio_
k95 = int(np.argmax(np.cumsum(evr) >= .95) + 1); k90 = int(np.argmax(np.cumsum(evr) >= .90) + 1)
print(f'{len(names)} features -> {k90} components keep 90% of the variance, {k95} keep 95%')
fig, ax = plt.subplots(figsize=(10, 4)); ax.bar(range(1, len(evr) + 1), evr); ax.plot(range(1, len(evr) + 1), np.cumsum(evr), 'o-r', ms=3)
ax.axhline(.95, ls='--', c='gray'); ax.set_xlabel('component'); ax.set_title('PCA scree plot'); save('pca_scree')
p2 = PCA(2).fit_transform(Z_train)
plt.figure(figsize=(7, 5)); sns.scatterplot(x=p2[:, 0], y=p2[:, 1], hue=y_train.map({0: 'No', 1: 'Yes'}), alpha=.3, s=8); plt.title('Patients on PC1 / PC2'); save('pca_2d')
load = pd.DataFrame(pca_full.components_[:3].T, index=names, columns=['PC1', 'PC2', 'PC3'])
print('Top loadings of PC1:\n', load['PC1'].abs().sort_values(ascending=False).head(8).round(3).to_string())
pca = PCA(n_components=.95, random_state=SEED).fit(Z_train)
pidx = Z_train.sample(min(30000, len(Z_train)), random_state=SEED).index     # comparison on 30k rows for speed
P_train, P_val, P_test = pca.transform(Z_train.loc[pidx]), pca.transform(Z_val), pca.transform(Z_test)
y_ptrain = y_train.loc[pidx]
pca_rows = []
for name in [n for n in searches]:
    est = searches[name][0]
    m = SVC(kernel='rbf', probability=True, random_state=SEED, **params[name]) if name.startswith('SVM') else clone(est).set_params(**params[name])
    m.fit(P_train, y_ptrain); pv = m.predict_proba(P_val)[:, 1]; t = best_threshold(y_val, pv)
    pca_rows.append([name, val_tbl.set_index('model').loc[name, COLS[key]], metrics(y_val, pv, t)[key - 1]])
m = EpochMLP(layers=cfg[0], lr=cfg[1], alpha=cfg[2], patience=20).fit(P_train, y_ptrain, P_val, y_val)
pv = m.predict_proba(P_val)[:, 1]; pca_rows.append(['Neural Network', val_tbl.set_index('model').loc['Neural Network', COLS[key]], metrics(y_val, pv, best_threshold(y_val, pv))[key - 1]])
pca_tbl = pd.DataFrame(pca_rows, columns=['model', f'val {METRIC} (all features)', f'val {METRIC} (PCA {pca.n_components_} comps)'])
pca_tbl['change'] = pca_tbl.iloc[:, 2] - pca_tbl.iloc[:, 1]
print(pca_tbl.round(4).to_string(index=False)); pca_tbl.round(4).to_csv('pca_comparison.csv', index=False)
print('PCA mainly helps linear models / SVM when features overlap; tree models usually do better on the original features.')

section('8. Final test (used once)')
trows, probs = [], {}
for name in fitted:
    p = predict(name, Z_test); probs[name] = p; trows.append([name] + metrics(y_test, p, fitted[name][1]) + [fitted[name][1]])
test_tbl = pd.DataFrame(trows, columns=COLS).sort_values(COLS[key], ascending=False)
print(test_tbl.round(4).to_string(index=False)); test_tbl.round(4).to_csv('test_results.csv', index=False)
pd.Series({k: str(v) for k, v in params.items()}).to_csv('best_params.csv', header=['best parameters'])
plt.figure(figsize=(11, 5)); sns.barplot(data=test_tbl.melt(id_vars='model', value_vars=['accuracy', 'precision', 'recall', 'F1']), x='model', y='value', hue='variable')
plt.xticks(rotation=20); plt.ylim(.4, 1); plt.title('Test scores by model'); save('test_scores')
fig, ax = plt.subplots(figsize=(7, 6))
for n, p in probs.items(): RocCurveDisplay.from_predictions(y_test, p, ax=ax, name=n)
ax.plot([0, 1], [0, 1], '--k'); ax.set_title('ROC curves (test)'); save('test_roc')

best = val_tbl.iloc[0]['model']; bt = fitted[best][1]
section(f'9. Best model: {best} (chosen on validation {METRIC})')
pred = (probs[best] >= bt).astype(int)
print(classification_report(y_test, pred, target_names=['No disease', 'Disease'], digits=4))
ConfusionMatrixDisplay(confusion_matrix(y_test, pred), display_labels=['No', 'Yes']).plot(cmap='Blues'); plt.title(f'Confusion matrix - {best}'); save('confusion_matrix')

shap_name = best if best in ('Random Forest', 'XGBoost', 'CatBoost') else next(n for n in ['XGBoost', 'Random Forest'] if n in fitted)
section(f'10. SHAP ({shap_name}): which features matter, which to drop')
Xs = Z_test.sample(min(500, len(Z_test)), random_state=SEED)
sv = shap.TreeExplainer(fitted[shap_name][0]).shap_values(Xs)
sv = sv[1] if isinstance(sv, list) else (sv[:, :, 1] if np.ndim(sv) == 3 else sv)
imp = pd.Series(np.abs(sv).mean(0), index=names).sort_values(ascending=False)
print(imp.round(4).to_string())
shap.summary_plot(sv, Xs, show=False, max_display=20); plt.title(f'SHAP summary - {shap_name}'); save('shap_summary')
shap.summary_plot(sv, Xs, plot_type='bar', show=False, max_display=20); plt.title(f'SHAP importance - {shap_name}'); save('shap_bar')
weak = imp[imp < imp.max() * .02].index.tolist()
print('\nVery weak features (<2% of the top one) -> safe to drop:', weak or 'none')

joblib.dump({'preprocessor': pre, 'models': {n: fitted[n][0] for n in fitted if not isinstance(fitted[n][0], list)},
             'best': best, 'ensemble_members': fitted['Ensemble (top 3)'][0], 'threshold': bt, 'target': TARGET,
             'num_cols': num_cols, 'cat_cols': cat_cols, 'ordinal': ordinal}, 'heart_model.joblib')
print('\nSaved: heart_model.joblib, validation_results.csv, pca_comparison.csv, test_results.csv, best_params.csv, figures/')
