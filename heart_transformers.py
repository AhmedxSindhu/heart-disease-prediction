
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

class IQRCapper(BaseEstimator, TransformerMixin):
    """Caps values at Q1-1.5*IQR and Q3+1.5*IQR, learned on training data."""
    def __init__(self, k=1.5): self.k = k
    def fit(self, X, y=None):
        X = np.asarray(X, float); q1, q3 = np.nanpercentile(X, 25, 0), np.nanpercentile(X, 75, 0)
        self.lo_, self.hi_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1); return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.lo_, self.hi_)
    def get_feature_names_out(self, f=None): return f

class FunctionTransformerSafe(BaseEstimator, TransformerMixin):
    """log1p transform that never sees negative values."""
    def fit(self, X, y=None): return self
    def transform(self, X): return np.log1p(np.clip(np.asarray(X, float), 0, None))
    def get_feature_names_out(self, f=None): return f

def add_features(d):
    """Engineered features (also used by the app for a new patient)."""
    d = d.copy()
    predicted_max = 220 - d['age']                           
    d['hr_reserve_pct'] = d['max_hr'] / predicted_max         
    d['bp_chol_product'] = d['resting_bp'] * d['cholesterol'] / 1000   
    return d

class ScaledKNNImputer(BaseEstimator, TransformerMixin):
    """KNN imputation done on standardised data, returned in original units."""
    def __init__(self, n_neighbors=5): self.n_neighbors = n_neighbors
    def fit(self, X, y=None):
        from sklearn.impute import KNNImputer
        if hasattr(X, 'columns'): self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X = np.asarray(X, float)
        self.mu_, self.sd_ = np.nanmean(X, 0), np.nanstd(X, 0) + 1e-9
        self.knn_ = KNNImputer(n_neighbors=self.n_neighbors).fit((X - self.mu_) / self.sd_)
        self.n_features_in_ = X.shape[1]; return self
    def transform(self, X):
        X = np.asarray(X, float)
        return self.knn_.transform((X - self.mu_) / self.sd_) * self.sd_ + self.mu_
    def get_feature_names_out(self, f=None):
        return np.asarray(f if f is not None else self.feature_names_in_, dtype=object)


import copy
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import log_loss

class EpochMLP:
    """Neural network trained epoch by epoch with early stopping on the REAL validation set."""
    def __init__(self, layers=(64, 32, 16), max_epochs=500, patience=10, lr=1e-3, alpha=1e-3, seed=42):
        self.seed = seed
        self.layers, self.max_epochs, self.patience, self.lr, self.alpha = layers, max_epochs, patience, lr, alpha
    def fit(self, X, y, X_val, y_val):
        net = MLPClassifier(hidden_layer_sizes=self.layers, activation='relu', alpha=self.alpha,
                            learning_rate_init=self.lr, batch_size=64, random_state=self.seed)
        best, best_loss, wait, self.history = None, np.inf, 0, []
        rng = np.random.default_rng(self.seed)
        for epoch in range(1, self.max_epochs + 1):
            idx = rng.permutation(len(X))
            net.partial_fit(np.asarray(X)[idx], np.asarray(y)[idx], classes=[0, 1])
            tl = log_loss(y, net.predict_proba(X)[:, 1]); vl = log_loss(y_val, net.predict_proba(X_val)[:, 1])
            self.history.append((epoch, tl, vl))
            if vl < best_loss - 1e-4: best, best_loss, wait, self.best_epoch = copy.deepcopy(net), vl, 0, epoch
            else:
                wait += 1
                if wait >= self.patience: break
        self.epochs_run, self.net = epoch, best
        return self
    def predict_proba(self, X): return self.net.predict_proba(X)



import re as _re
import pandas as _pd
ORDER_SETS = [  
    ['low', 'middle', 'high'], ['low', 'moderate', 'high'], ['low', 'medium', 'high'],
    ['never', 'former', 'current'], ['never', 'past', 'current'],
    ['non-drinker', 'moderate', 'heavy'], ['none', 'moderate', 'heavy'],
    ['sedentary', 'light', 'active', 'very active'], ['sedentary', 'moderate', 'active'],
    ['upsloping', 'flat', 'downsloping'], ['normal', 'borderline', 'high']]

def _find(cols, pattern):
    return next((c for c in cols if _re.search(pattern, c, _re.I)), None)

def add_risk_features(d):
    """Clinically meaningful extra columns, built only if the needed columns exist."""
    d = d.copy(); cols = list(d.columns)
    sysc, diac = _find(cols, r'systolic|ap_hi|resting_?bp'), _find(cols, r'diastolic|ap_lo')
    hdl, ldl, tot = _find(cols, r'hdl'), _find(cols, r'ldl'), _find(cols, r'^cholesterol(_level)?$|total_?chol')
    tg, waist, age = _find(cols, r'trigly'), _find(cols, r'waist'), _find(cols, r'^age$')
    mhr = _find(cols, r'max_?heart_?rate|max_?hr|thalach')
    if mhr and age: d['hr_reserve_pct'] = d[mhr] / (220 - d[age]).clip(lower=100)
    stdep, slope = _find(cols, r'st_?depression|oldpeak'), _find(cols, r'st_?slope|^slope$')
    if stdep and slope and _pd.api.types.is_numeric_dtype(d[slope]): d['st_burden'] = d[stdep] * (d[slope] + 1)
    rhr, hrv = _find(cols, r'resting_?hr|avg_resting'), _find(cols, r'hrv')
    if rhr and hrv: d['autonomic_stress'] = d[rhr] / d[hrv].clip(lower=1)
    if age and tot: d['age_x_chol'] = d[age] * d[tot] / 1000
    if sysc and diac:
        d['pulse_pressure'] = d[sysc] - d[diac]
        d['mean_arterial_pressure'] = (d[sysc] + 2 * d[diac]) / 3
    if tot and hdl: d['total_hdl_ratio'] = d[tot] / d[hdl]
    if ldl and hdl: d['ldl_hdl_ratio'] = d[ldl] / d[hdl]
    if tg and hdl: d['tg_hdl_ratio'] = d[tg] / d[hdl]
    if age and sysc: d['age_x_systolic'] = d[age] * d[sysc] / 100
    flags = [c for c in cols if _re.search(r'hypertension|diabetes|obesity|family_history|previous_heart|smok|exercise_angina|fasting_blood_sugar', c, _re.I)]
    if flags:
        f = _pd.DataFrame(index=d.index)
        for c in flags:
            v = d[c]
            f[c] = (v.astype(str).str.lower().isin(['1', '1.0', 'yes', 'true', 'current', '2', '2.0'])).astype(int)
        d['risk_factor_count'] = f.sum(axis=1)
    return d

def ordinal_map(d, cat_cols):
    """Text categories with a natural order (Low < Middle < High ...) -> numbers 0, 1, 2 ..."""
    d = d.copy(); done = {}
    for c in cat_cols:
        vals = set(d[c].dropna().astype(str).str.strip().str.lower().unique())
        if len(vals) < 3: continue
        order = next((o for o in ORDER_SETS if vals <= set(o)), None)
        if order:
            d[c] = d[c].astype(str).str.strip().str.lower().map({v: i for i, v in enumerate(order)})
            done[c] = order
    return d, done
