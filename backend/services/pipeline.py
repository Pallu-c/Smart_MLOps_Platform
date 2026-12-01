import numpy as np
import pandas as pd
from .parsers import load_table
from .ml import infer_target, detect_target, train
from .basket import analyze_baskets
from collections import Counter
from .db import save_model, save_lifecycle, add_alert, next_model_version


def analyze_unlabeled(df):
    """Target-free profile plus bounded unsupervised clustering/anomaly detection."""
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    numeric = df.select_dtypes(include=np.number)
    categorical = [c for c in df.columns if c not in numeric.columns]
    top_categories = {}
    for col in categorical[:12]:
        vc = df[col].dropna().astype(str).value_counts().head(8)
        if len(vc):
            top_categories[str(col)] = [{"value": str(k)[:160], "count": int(v), "share": round(float(v/max(1,df[col].notna().sum())), 4)} for k,v in vc.items()]
    correlations = []
    # Bound expensive calculations for large tables; descriptive profile still uses the full dataset.
    corr_data = numeric.iloc[::max(1, int(np.ceil(len(numeric)/10000))), :30]
    if len(corr_data) >= 3 and len(corr_data.columns) >= 2:
        try:
            corr = corr_data.corr(numeric_only=True)
            cols = list(corr.columns)
            for i in range(len(cols)):
                for j in range(i+1, len(cols)):
                    val = corr.iloc[i,j]
                    if pd.notna(val): correlations.append({"feature_a":str(cols[i]),"feature_b":str(cols[j]),"correlation":round(float(val),4)})
            correlations.sort(key=lambda x: abs(x['correlation']), reverse=True)
            correlations = correlations[:15]
        except Exception: pass
    unsupervised = {"status":"skipped", "reason":"At least two usable numeric columns and 30 rows are needed for numeric clustering/anomaly detection."}
    if len(numeric.columns) >= 2 and len(df) >= 30:
        try:
            sample = numeric.iloc[::max(1, int(np.ceil(len(numeric)/5000))), :30].copy()
            sample = sample.replace([np.inf, -np.inf], np.nan)
            usable = [c for c in sample.columns if sample[c].notna().any() and sample[c].nunique(dropna=True)>1]
            sample = sample[usable]
            if len(usable) >= 2 and len(sample) >= 30:
                X = SimpleImputer(strategy="median").fit_transform(sample)
                X = StandardScaler().fit_transform(X)
                k = min(4, max(2, int(np.sqrt(len(X)/2))))
                labels = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X)
                counts = Counter(labels)
                iso = IsolationForest(contamination="auto", random_state=42, n_estimators=100, n_jobs=2)
                outliers = iso.fit_predict(X)
                unsupervised = {"status":"complete", "method":"K-Means clustering and Isolation Forest", "sample_rows":int(len(sample)),
                    "features_used":[str(c) for c in usable], "cluster_count":int(len(counts)),
                    "clusters":[{"cluster":int(k0),"rows":int(v)} for k0,v in sorted(counts.items())],
                    "anomaly_count":int((outliers==-1).sum()), "anomaly_share":round(float((outliers==-1).mean()),4),
                    "note":"Unsupervised results are fitted to a bounded sample of observed numeric values; no target labels or synthetic data are used."}
        except Exception as exc:
            unsupervised = {"status":"failed", "reason":f"Unsupervised analysis could not run: {exc}"}
    return {"analysis_type":"unsupervised_profile", "rows_analyzed":int(len(df)),
            "numeric_feature_count":int(len(numeric.columns)), "categorical_feature_count":int(len(categorical)),
            "top_categories":top_categories, "strongest_correlations":correlations, "unsupervised":unsupervised,
            "note":"No suitable target column was detected. Dataset profiling, category frequencies, correlations and applicable unsupervised methods were computed from observed data. No supervised model was trained."}

def build_profile_charts(df):
    """Compact chart data computed from the full observed dataset; no synthetic points."""
    numeric = df.select_dtypes(include=np.number)
    histograms = []
    for col in numeric.columns[:8]:
        vals = pd.to_numeric(numeric[col], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        if len(vals) == 0:
            continue
        counts, edges = np.histogram(vals, bins=min(10, max(1, int(np.sqrt(len(vals))))))
        histograms.append({"feature": str(col), "observed_values": int(len(vals)),
            "bins": [{"label": f"{edges[i]:.4g}–{edges[i+1]:.4g}", "count": int(counts[i]),
                      "start": float(edges[i]), "end": float(edges[i+1])} for i in range(len(counts))]})
    category_charts = []
    for col in [c for c in df.columns if c not in numeric.columns][:8]:
        values = df[col].dropna().astype(str)
        vc = values.value_counts().head(8)
        if len(vc):
            category_charts.append({"feature": str(col), "observed_values": int(len(values)),
                "items": [{"label": str(k)[:80], "count": int(v)} for k, v in vc.items()]})
    missing_by_column = [{"feature": str(c), "missing": int(df[c].isna().sum()),
                         "missing_pct": round(float(df[c].isna().mean() * 100), 2),
                         "recommendation": ("exclude from model training: all values missing" if df[c].isna().all() else
                                            "review: at least 90% missing" if df[c].isna().mean() >= 0.90 else
                                            "review: at least 50% missing" if df[c].isna().mean() >= 0.50 else
                                            "impute during training if this is a model feature" if df[c].isna().any() else "complete")}
                        for c in df.columns]
    return {"numeric_histograms": histograms, "category_frequencies": category_charts,
            "missing_by_column": missing_by_column,
            "profile_scope": "Full dataset for per-column counts and numeric histograms; chart display is limited to the first 8 eligible features."}


def data_contract_checks(df):
    """Observed schema and data-quality checks; recommendations never mutate the source."""
    warnings = []
    normalized = [str(c).strip().casefold() for c in df.columns]
    duplicates = sorted({name for name in normalized if normalized.count(name) > 1})
    if duplicates:
        warnings.append({"severity":"warning", "code":"DUPLICATE_COLUMN_NAMES", "message":"Column names are duplicated after trimming/case normalization: " + ", ".join(duplicates[:10])})
    blank_names = [str(c) for c in df.columns if not str(c).strip()]
    if blank_names:
        warnings.append({"severity":"warning", "code":"BLANK_COLUMN_NAMES", "message":f"{len(blank_names)} column(s) have blank names; rename them before production use."})
    all_missing = [str(c) for c in df.columns if df[c].isna().all()]
    if all_missing:
        warnings.append({"severity":"warning", "code":"ALL_MISSING_COLUMNS", "message":"Columns containing no observed values: " + ", ".join(all_missing[:10])})
    constants = [str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constants:
        warnings.append({"severity":"info", "code":"CONSTANT_COLUMNS", "message":"Constant or empty columns may add no predictive value: " + ", ".join(constants[:10])})
    high_missing = []
    for c in df.columns:
        rate = float(df[c].isna().mean())
        if rate >= 0.5:
            high_missing.append(f"{c} ({rate:.0%})")
    if high_missing:
        warnings.append({"severity":"warning", "code":"HIGH_MISSINGNESS", "message":"High missing-value rate in: " + ", ".join(high_missing[:10])})
    return warnings

def analyze(path, target=None, display_name=None, problem_type="auto"):
    df = load_table(path)
    if df.empty: raise ValueError('The uploaded file contains no data rows.')
    if len(df.columns) == 0: raise ValueError('The uploaded file does not contain any columns.')
    if df.attrs.get('data_mode') == 'market_basket':
        basket = analyze_baskets(df)
        missing = int(df.isna().sum().sum())
        quality = max(0, 100-(missing/max(1,df.size))*100)
        name = display_name or path.name
        result = {'source':'file', 'dataset_name':name,
          'profile':{'rows':int(len(df)), 'columns':int(len(df.columns)), 'shape':[int(x) for x in df.shape],
          'column_names':[str(c) for c in df.columns], 'dtypes':{str(c):str(df[c].dtype) for c in df.columns},
          'numeric_columns':[], 'categorical_columns':[str(c) for c in df.columns], 'missing_values':missing,
          'duplicate_rows':int(df.duplicated().sum()), 'quality_score':round(float(quality),2), 'numeric_stats':{}, **build_profile_charts(df)},
          'target_detection':{'column':None,'confidence':0}, 'target_used':None, 'analysis':basket, 'model':None,
          'training_note':basket['note'], 'contract_checks':data_contract_checks(df), 'lifecycle':{'data':'complete','preparation':'complete','eda':'complete','features':'complete','training':'not_required','evaluation':'complete','deployment':'not_applicable','monitoring':'ready','retraining':'not_applicable'}}
        save_lifecycle('file', name, result)
        return result
    missing = int(df.isna().sum().sum())
    duplicates = int(df.duplicated().sum())
    numeric = df.select_dtypes(include=np.number)
    stats = {}
    for c in numeric.columns[:50]:
        s = numeric[c].dropna()
        if len(s):
            stats[str(c)] = {'mean':float(s.mean()), 'median':float(s.median()),
                'std':float(s.std()) if len(s)>1 else 0.0, 'min':float(s.min()), 'max':float(s.max())}
    detection = detect_target(df)
    detected, conf = detection['column'], detection['confidence']
    target = target or detected
    quality = max(0, 100-(missing/max(1,df.size))*100-(duplicates/max(1,len(df)))*20)
    name = display_name or path.name
    result = {'source':'file', 'dataset_name':name,
      'profile':{'rows':int(len(df)), 'columns':int(len(df.columns)), 'shape':[int(x) for x in df.shape],
      'column_names':[str(x) for x in df.columns], 'dtypes':{str(c):str(df[c].dtype) for c in df.columns},
      'numeric_columns':[str(c) for c in numeric.columns],
      'categorical_columns':[str(c) for c in df.columns if c not in numeric],
      'missing_values':missing, 'duplicate_rows':duplicates, 'quality_score':round(float(quality),2), 'numeric_stats':stats, **build_profile_charts(df), 'missing_value_handling':{'target_missing_rows_dropped_for_supervised_training':True,'numeric_features':'median imputation inside training pipeline','categorical_features':'most-frequent imputation inside training pipeline','all_empty_columns':'excluded from model training','original_upload_modified':False,'very_high_missingness_feature_threshold_pct':90,'high_missingness_policy':'columns with 90% or more missing values are excluded from supervised model features; columns with lower missingness are imputed in the training pipeline and reported','target_missing_rows_dropped_from_model_training':True}},
      'target_detection':{**detection, 'column':str(detected) if detected is not None else None, 'confidence':conf, 'user_selected': bool(target and target != detected)}, 'target_used':str(target),
      'lifecycle':{'data':'complete','preparation':'complete','eda':'complete','features':'complete','training':'pending','evaluation':'pending','deployment':'pending','monitoring':'ready','retraining':'ready'},
      'model':None, 'training_note':None, 'contract_checks':data_contract_checks(df)}
    if target is None or str(target).strip() not in [str(c) for c in df.columns]:
        analysis = analyze_unlabeled(df)
        result['analysis'] = analysis
        result['target_used'] = None
        result['target_detection'] = {**detection, 'column':None, 'confidence':0, 'user_selected':False}
        result['training_note'] = analysis['note']
        result['lifecycle'].update(training='not_required', evaluation='complete', deployment='not_applicable', retraining='not_applicable')
        save_lifecycle('file', name, result)
        return result
    try:
        ml = train(df, target, problem_type=problem_type)
        version = next_model_version()
        mid = save_model(ml['model_name'], version, ml['target'], ml['problem_type'], ml['metric_name'], ml['metric_value'], ml['artifact'], ml.get('baseline'), ml.get('features'))
        ml['id'] = mid
        ml['version'] = version
        ml['status'] = 'ACTIVE'
        result['model'] = ml
        result['lifecycle'].update(training='complete', evaluation='complete', deployment='complete')
    except Exception as e:
        # Keep profiling/EDA useful for files that cannot be supervised-trained.
        result['training_note'] = str(e)
        result['lifecycle'].update(training='blocked', evaluation='blocked', deployment='blocked')
        add_alert('WARNING', 'TRAINING_SKIPPED', f'{name}: {e}', 'file')
    save_lifecycle('file', name, result)
    if missing: add_alert('INFO','DATA_QUALITY',f'{missing} missing values were detected; compatible model pipelines impute missing feature values before training.','file')
    return result
