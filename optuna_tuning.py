
import os, time, warnings
warnings.filterwarnings('ignore')

src = open('train_models.py', encoding='utf-8').read()
exec(src[:src.index('TUNE_N =')])               # load, clean, encode, engineer, split, impute, cap, scale

import optuna
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import cross_val_score
optuna.logging.set_verbosity(optuna.logging.WARNING)
try:
    from lightgbm import LGBMClassifier; HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

TRIALS = int(os.environ.get('OPTUNA_TRIALS', 60))
TUNE_N = int(os.environ.get('TUNE_N', 30000))
idx = np.random.RandomState(SEED).choice(len(Z_train), min(TUNE_N, len(Z_train)), replace=False)
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

section('A. Feature importance: 3 methods, fitted on the TRAINING set only')
xgb0 = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=.05, subsample=.8, colsample_bytree=.8,
                     eval_metric='logloss', n_jobs=-1, random_state=SEED).fit(Z_train, y_train)
shap_vals = shap.TreeExplainer(xgb0).shap_values(Z_train.iloc[idx[:5000]])
imp = pd.DataFrame(index=names)
imp['SHAP'] = np.abs(shap_vals).mean(0)
imp['mutual_info'] = mutual_info_classif(Z_train.iloc[idx[:15000]], y_train.iloc[idx[:15000]], random_state=SEED)
lr0 = LogisticRegression(max_iter=2000).fit(Z_train, y_train)
imp['LR_|weight|'] = np.abs(lr0.coef_[0])
for c in ['SHAP', 'mutual_info', 'LR_|weight|']:
    imp[c + '_rank'] = imp[c].rank(ascending=False)
imp['avg_rank'] = imp[[c for c in imp if c.endswith('_rank')]].mean(1)
imp = imp.sort_values('avg_rank')
print(imp[['SHAP', 'mutual_info', 'LR_|weight|', 'avg_rank']].round(4).to_string())
imp.to_csv('feature_importance.csv')

plt.figure(figsize=(8, max(6, len(imp) * .25)))
(imp['SHAP'] / imp['SHAP'].max()).iloc[::-1].plot.barh(color='steelblue')
plt.title('Feature importance (SHAP, scaled to the top feature)'); plt.xlabel('relative importance'); save('feature_importance_shap')

section('B. Drop weak features: validation F1 with only the top-k features')
order = imp.index.tolist()
ks = sorted(set([k for k in (8, 12, 16, 20, 24, 28, 32) if k < len(order)] + [len(order)]))
rows = []
for k in ks:
    f = order[:k]
    p_lr = LogisticRegression(max_iter=2000).fit(Z_train[f], y_train).predict_proba(Z_val[f])[:, 1]
    p_xg = clone(xgb0).fit(Z_train[f], y_train).predict_proba(Z_val[f])[:, 1]
    rows.append([k, f1_score(y_val, p_lr >= best_threshold(y_val, p_lr)), f1_score(y_val, p_xg >= best_threshold(y_val, p_xg))])
    print(f'  top {k:2d} features | val F1  LR={rows[-1][1]:.4f}  XGB={rows[-1][2]:.4f}')
sel = pd.DataFrame(rows, columns=['n_features', 'LR val F1', 'XGB val F1'])
sel['mean'] = sel[['LR val F1', 'XGB val F1']].mean(1)
best = sel['mean'].max()
K = int(sel.loc[sel['mean'] >= best - .002, 'n_features'].min())        # smallest set within 0.002 of the best
keep, dropped = order[:K], order[K:]
sel.to_csv('feature_selection.csv', index=False)
plt.figure(figsize=(7, 4))
plt.plot(sel['n_features'], sel['LR val F1'], 'o-', label='Logistic Regression')
plt.plot(sel['n_features'], sel['XGB val F1'], 's-', label='XGBoost')
plt.axvline(K, ls='--', c='gray', label=f'chosen: {K} features')
plt.xlabel('number of top features used'); plt.ylabel('validation F1'); plt.legend(); plt.title('Feature selection curve')
save('feature_selection_curve')
print(f'\nKept {K} of {len(order)} features (smallest set within 0.002 F1 of the best).')
print('Kept   :', keep)
print('Dropped:', dropped or 'none')
pd.Series(keep, name='feature').to_csv('selected_features.csv', index=False)
Ztr, Zva, Zte = Z_train[keep], Z_val[keep], Z_test[keep]

section(f'C. Optuna tuning ({TRIALS} trials per model, 5-fold CV ROC-AUC on {len(idx):,} training rows)')
Xs, ys = Ztr.iloc[idx], y_train.iloc[idx]
def cv_auc(m): return cross_val_score(m, Xs, ys, cv=cv, scoring='roc_auc', n_jobs=1).mean()

def make_lr(t):
    C, kind = t.suggest_float('C', 1e-3, 10, log=True), t.suggest_categorical('penalty', ['l1', 'l2'])
    try:                                    # older scikit-learn
        return LogisticRegression(C=C, penalty=kind, solver='liblinear', max_iter=3000)
    except TypeError:                       # newer scikit-learn: 'penalty' replaced by l1_ratio (1 = L1, 0 = L2)
        return LogisticRegression(C=C, l1_ratio=1.0 if kind == 'l1' else 0.0, solver='saga', max_iter=3000)
def make_xgb(t):
    return XGBClassifier(n_estimators=t.suggest_int('n_estimators', 200, 1200, step=100),
                         max_depth=t.suggest_int('max_depth', 2, 8),
                         learning_rate=t.suggest_float('learning_rate', .01, .2, log=True),
                         subsample=t.suggest_float('subsample', .6, 1.0),
                         colsample_bytree=t.suggest_float('colsample_bytree', .5, 1.0),
                         min_child_weight=t.suggest_int('min_child_weight', 1, 20),
                         gamma=t.suggest_float('gamma', 0, 5),
                         reg_lambda=t.suggest_float('reg_lambda', 1e-3, 20, log=True),
                         reg_alpha=t.suggest_float('reg_alpha', 1e-3, 10, log=True),
                         eval_metric='logloss', n_jobs=-1, random_state=SEED)
def make_lgbm(t):
    return LGBMClassifier(n_estimators=t.suggest_int('n_estimators', 200, 1200, step=100),
                          num_leaves=t.suggest_int('num_leaves', 8, 128, log=True),
                          max_depth=t.suggest_int('max_depth', 3, 10),
                          learning_rate=t.suggest_float('learning_rate', .01, .2, log=True),
                          subsample=t.suggest_float('subsample', .6, 1.0), subsample_freq=1,
                          colsample_bytree=t.suggest_float('colsample_bytree', .5, 1.0),
                          min_child_samples=t.suggest_int('min_child_samples', 10, 200, log=True),
                          reg_lambda=t.suggest_float('reg_lambda', 1e-3, 20, log=True),
                          reg_alpha=t.suggest_float('reg_alpha', 1e-3, 10, log=True),
                          n_jobs=-1, verbose=-1, random_state=SEED)

makers = {'Logistic Regression': (make_lr, max(10, TRIALS // 3)), 'XGBoost': (make_xgb, TRIALS)}
if HAS_LGBM: makers['LightGBM'] = (make_lgbm, TRIALS)

fitted, val_rows, params = {}, [], []
fig, axes = plt.subplots(1, len(makers), figsize=(5 * len(makers), 3.5))
for ax, (name, (maker, n)) in zip(np.atleast_1d(axes), makers.items()):
    t0 = time.time()
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(lambda t: cv_auc(maker(t)), n_trials=n,
                   callbacks=[lambda s, t: print(f'    {name}: trial {t.number + 1}/{n}  CV AUC={t.value:.4f}  best={s.best_value:.4f}', flush=True)
                              if (t.number + 1) % 10 == 0 else None])
    m = maker(optuna.trial.FixedTrial(study.best_params)).fit(Ztr, y_train)       # refit on ALL training rows
    p = m.predict_proba(Zva)[:, 1]; t = best_threshold(y_val, p)
    fitted[name] = (m, t); val_rows.append([name + ' (Optuna)', *metrics(y_val, p, t), t])
    params.append([name, round(study.best_value, 4), study.best_params])
    print(f'  {name:20s} best CV AUC={study.best_value:.4f} | val F1={val_rows[-1][4]:.4f} | {time.time() - t0:.0f}s | {study.best_params}')
    vals = [tr.value for tr in study.trials]
    ax.plot(vals, '.', alpha=.5); ax.plot(np.maximum.accumulate(vals), 'r-'); ax.set_title(f'{name}: Optuna trials')
    ax.set_xlabel('trial'); ax.set_ylabel('CV ROC-AUC')
save('optuna_history')
pd.DataFrame(params, columns=['model', 'best CV AUC', 'best params']).to_csv('optuna_best_params.csv', index=False)

p_ens = np.mean([m.predict_proba(Zva)[:, 1] for m, _ in fitted.values()], axis=0)
t_ens = best_threshold(y_val, p_ens)
val_rows.append(['Ensemble (Optuna)', *metrics(y_val, p_ens, t_ens), t_ens])

section('Validation results (selected features + Optuna)')
val_df = pd.DataFrame(val_rows, columns=COLS).sort_values('F1', ascending=False)
print(val_df.round(4).to_string(index=False))

section('D. Final test (used once)')
test_rows = []
for name, (m, t) in fitted.items():
    test_rows.append([name + ' (Optuna)', *metrics(y_test, m.predict_proba(Zte)[:, 1], t), t])
p_ens_te = np.mean([m.predict_proba(Zte)[:, 1] for m, _ in fitted.values()], axis=0)
test_rows.append(['Ensemble (Optuna)', *metrics(y_test, p_ens_te, t_ens), t_ens])
test_df = pd.DataFrame(test_rows, columns=COLS).sort_values('F1', ascending=False)
print(test_df.round(4).to_string(index=False))
test_df.to_csv('optuna_test_results.csv', index=False)

best_name = val_df.iloc[0]['model']
p_best = p_ens_te if best_name.startswith('Ensemble') else fitted[best_name.replace(' (Optuna)', '')][0].predict_proba(Zte)[:, 1]
t_best = val_df.iloc[0]['threshold']
ConfusionMatrixDisplay(confusion_matrix(y_test, (p_best >= t_best).astype(int)), display_labels=['No disease', 'Disease']).plot(cmap='Blues')
plt.title(f'Test confusion matrix: {best_name}'); save('optuna_confusion_matrix')

section('E. Before vs after')
if os.path.exists('test_results.csv'):
    before = pd.read_csv('test_results.csv').sort_values('F1', ascending=False).iloc[0]
    after = test_df.iloc[0]
    cmp = pd.DataFrame({'Before (train_models.py)': [before['model'], len(names), 'RandomizedSearchCV', before['F1'], before['ROC-AUC'], before['accuracy']],
                        'After (optuna_tuning.py)': [after['model'], K, 'Optuna (Bayesian TPE)', round(after['F1'], 4), round(after['ROC-AUC'], 4), round(after['accuracy'], 4)]},
                       index=['best model', 'features used', 'tuning', 'test F1', 'test ROC-AUC', 'test accuracy'])
    print(cmp.to_string())
    print(f'\nF1 change: {after["F1"] - before["F1"]:+.4f} using {len(names) - K} fewer features.')
    cmp.to_csv('before_vs_after.csv')
else:
    print('test_results.csv not found -> run train_models.py first to get the "before" numbers.')

joblib.dump({'preprocessor': pre, 'selected_features': keep, 'models': {n: m for n, (m, _) in fitted.items()},
             'thresholds': {n: t for n, (_, t) in fitted.items()}, 'ensemble_threshold': t_ens}, 'heart_model_optuna.joblib')
print('\nSaved: heart_model_optuna.joblib, feature_importance.csv, feature_selection.csv, selected_features.csv,')
print('       optuna_best_params.csv, optuna_test_results.csv, before_vs_after.csv, figures/')