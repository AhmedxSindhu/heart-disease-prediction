
import sys, glob, os, re, warnings
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd

def find_target(cols):
    """Pick the target column: exact known names first, then a careful pattern match."""
    norm = {c: re.sub(r'[^a-z]', '', c.lower()) for c in cols}
    for name in ['heartattack', 'hadheartattack', 'heartdisease', 'heartattackrisk', 'target', 'class', 'label',
                 'outcome', 'cardio', 'num', 'diagnosis', 'output']:
        for c, n in norm.items():
            if n == name: return c
    for c in cols:
        if re.search(r'heart[ _]?(attack|disease)|target|outcome', c, re.I) and not re.search(r'previous|history|family|had_?angina', c, re.I):
            return c
    return None

import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy import stats

pd.set_option('display.width', 220); pd.set_option('display.max_columns', 50); pd.set_option('display.max_rows', 200)
path = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob('*.csv'))[0]
df = pd.read_csv(path)
os.makedirs('quality_figures', exist_ok=True)
todo = [] 
def section(t): print('\n' + '=' * 72 + f'\n{t}\n' + '=' * 72)

target = sys.argv[2] if len(sys.argv) > 2 else find_target(df.columns)

section(f'1. Overview: {path}')
print(f'Rows: {len(df):,} | Columns: {df.shape[1]} | Target guessed: {target}')
print(df.head())
num_cols = df.select_dtypes(include='number').columns.drop(target, errors='ignore').tolist()
txt_cols = df.select_dtypes(exclude='number').columns.drop(target, errors='ignore').tolist()
cat_like = [c for c in num_cols if df[c].nunique() <= 10]
cont_cols = [c for c in num_cols if c not in cat_like]
print(f'\nContinuous number columns ({len(cont_cols)}): {cont_cols}')
print(f'Number-coded categories   ({len(cat_like)}): {cat_like}')
print(f'Text columns              ({len(txt_cols)}): {txt_cols}')

section('2. Missing values')
miss = pd.DataFrame({'missing': df.isna().sum(), 'percent': (df.isna().mean() * 100).round(2)})
miss = miss[miss.missing > 0].sort_values('percent', ascending=False)
# hidden missing values written as text
hidden = {c: int(df[c].astype(str).str.strip().str.lower().isin(['', '?', 'na', 'n/a', 'none', 'null', 'unknown', '-', 'nan']).sum() - df[c].isna().sum())
          for c in txt_cols}
hidden = {c: n for c, n in hidden.items() if n > 0}
if len(miss):
    print(miss); todo.append(f'Impute missing values in {len(miss)} column(s)')
    rows = int(df.isna().any(axis=1).sum()); print(f'Rows with at least one NaN: {rows:,} ({rows / len(df) * 100:.1f}%)')
    plt.figure(figsize=(10, 4)); miss['percent'].plot(kind='bar', color='#e8604c'); plt.title('% missing per column')
    plt.savefig('quality_figures/missing.png', dpi=110, bbox_inches='tight'); plt.close()
else:
    print('No NaN values.')
if hidden: print('Hidden missing values written as text (?, NA, unknown, ...):', hidden); todo.append('Convert text placeholders (?, NA, unknown) to NaN')

section('3. Duplicates and useless columns')
d = int(df.duplicated().sum()); print('Exact duplicate rows:', d)
if d: todo.append(f'Remove {d} duplicate rows')
const = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
ids = [c for c in df.columns if df[c].nunique() == len(df) and c != target]
print('Constant columns (one value only):', const or 'none'); print('ID-like columns (all values unique):', ids or 'none')
if const: todo.append(f'Drop constant columns {const}')
if ids: todo.append(f'Drop ID columns {ids}')

section('4. Impossible / wrong values (medical ranges, matched by column name)')
rules = [(r'age', 0, 110), (r'systolic|ap_hi|sysbp|pressurehigh|trestbps|resting_?bp|^bp$', 70, 250),
         (r'diastolic|ap_lo|diabp|pressurelow', 30, 150), (r'hdl', 10, 150), (r'ldl', 20, 400),
         (r'chol', 70, 700), (r'trigly', 20, 2000), (r'glucose|blood_sugar|fasting', 40, 600),
         (r'heart_?rate|pulse|impuls|max_?hr|thalach', 25, 230), (r'bmi', 12, 80),
         (r'height', 1.0, 230), (r'weight', 25, 300), (r'sleep', 2, 16), (r'waist', 40, 200)]
wrong = []
for c in cont_cols:
    s = df[c].dropna()
    neg = int((s < 0).sum()); zero = int((s == 0).sum())
    rule = next(((lo, hi) for pat, lo, hi in rules if re.search(pat, c, re.I)), None)
    if 'height' in c.lower() and s.median() > 3: rule = (100, 230)      # cm instead of metres
    out = int(((s < rule[0]) | (s > rule[1])).sum()) if rule else 0
    if neg or out: wrong.append([c, f'{rule[0]}-{rule[1]}' if rule else '-', neg, zero, out])
pair = [(a, b) for a in cont_cols for b in cont_cols if re.search('systolic|ap_hi|hight', a, re.I) and re.search('diastolic|ap_lo|low', b, re.I)]
for a, b in pair:
    n = int((df[a] < df[b]).sum())
    if n: print(f'Diastolic higher than systolic ({b} > {a}): {n} rows -> impossible'); todo.append(f'Fix {n} rows where {b} > {a}')
if wrong:
    print(pd.DataFrame(wrong, columns=['column', 'plausible range', 'negative', 'zeros', 'outside range']).to_string(index=False))
    todo.append('Convert impossible values (negative / out-of-range) to NaN, then impute')
else:
    print('No negative or medically impossible values found in the recognised columns.')

section('5. Outliers (IQR rule and |z| > 3)')
out_rows = []
for c in cont_cols:
    s = df[c].dropna(); q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    out_rows.append([c, round(s.min(), 2), round(s.max(), 2), round(lo, 2), round(hi, 2),
                     int(((s < lo) | (s > hi)).sum()), round(((s < lo) | (s > hi)).mean() * 100, 2),
                     int((np.abs(stats.zscore(s)) > 3).sum()) if s.std() > 0 else 0])
ot = pd.DataFrame(out_rows, columns=['column', 'min', 'max', 'IQR low', 'IQR high', 'IQR outliers', '% outliers', '|z|>3'])
print(ot.to_string(index=False))
if (ot['IQR outliers'] > 0).any(): todo.append('Treat outliers (cap at IQR limits or check if data-entry errors)')
if cont_cols:
    n = len(cont_cols); cols = min(n, 6); rows_ = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows_, cols, figsize=(3.2 * cols, 3.5 * rows_)); axes = np.atleast_1d(axes).ravel()
    for a, c in zip(axes, cont_cols): sns.boxplot(y=df[c], ax=a, color='#4c9be8'); a.set_title(c, fontsize=9)
    for a in axes[n:]: a.axis('off')
    plt.tight_layout(); plt.savefig('quality_figures/boxplots.png', dpi=110, bbox_inches='tight'); plt.close()

section('6. Skewness')
sk = df[cont_cols].skew().round(2).sort_values(key=abs, ascending=False)
print(sk.to_string())
skewed = sk[sk.abs() > 1].index.tolist()
print('Strongly skewed (|skew| > 1):', skewed or 'none')
if skewed: todo.append(f'Consider log transform for skewed columns {skewed}')

section('7. Categorical columns (need encoding?)')
for c in txt_cols + cat_like:
    vc = df[c].value_counts(dropna=False)
    print(f'\n{c}: {df[c].nunique()} values -> {dict(vc.head(8))}{" ..." if len(vc) > 8 else ""}')
    # inconsistent spelling / spaces / case
    if df[c].dtype == object:
        norm = df[c].dropna().astype(str).str.strip().str.lower()
        if norm.nunique() < df[c].dropna().nunique(): print('   ! inconsistent spelling/case/spaces'); todo.append(f'Standardise text values in {c}')
        rare = vc[vc / len(df) < .005]
        if len(rare): print(f'   ! {len(rare)} rare value(s) (<0.5% of rows): {list(rare.index[:5])}')
if txt_cols: todo.append(f'Encode {len(txt_cols)} text column(s) (one-hot for unordered, ordinal for ordered)')

# 
section('8. Scaling needed?')
if cont_cols:
    rng = df[cont_cols].agg(['min', 'max']).T; rng['range'] = rng['max'] - rng['min']; print(rng.round(2))
    if rng['range'].max() / max(rng['range'].min(), 1e-9) > 10:
        print('Ranges differ a lot -> scale for Logistic Regression, SVM, KNN, neural networks, PCA')
        todo.append('Scale numeric features (StandardScaler) for LR / SVM / NN / PCA')

if target:
    section(f'9. Target: {target}')
    vc = df[target].value_counts(dropna=False); print(vc.to_string()); print((vc / len(df) * 100).round(1).to_string())
    if df[target].isna().any(): todo.append(f'Drop rows with missing target ({int(df[target].isna().sum())})')
    if vc.min() / vc.max() < .67: todo.append(f'Handle class imbalance (ratio {vc.max() / vc.min():.1f} : 1)')

section('VERDICT')
if todo:
    print('The data is NOT ready yet. Preprocessing still needed:')
    for i, t in enumerate(todo, 1): print(f'  {i}. {t}')
else:
    print('The data looks clean: no NaN, duplicates, impossible values or outliers found.')
print('\nCharts saved in quality_figures/')
