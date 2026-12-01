from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder,StandardScaler,LabelEncoder,FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,r2_score,mean_absolute_error,mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,GradientBoostingClassifier,GradientBoostingRegressor
from sklearn.svm import SVC,SVR

ART=Path(__file__).resolve().parent.parent/"data"/"models"; ART.mkdir(parents=True,exist_ok=True)

def detect_target(df):
    """Suggest a target only when name-based evidence is unambiguous.

    This is a deterministic naming heuristic, not semantic target discovery.
    Multiple equally plausible columns are reported for user confirmation.
    """
    preferred = [
        "target", "label", "class", "output", "attrition", "churn", "survived",
        "species", "diagnosis", "outcome", "is_fraud", "fraud", "default",
        "purchased", "purchase_status", "exited", "left_company",
        "attrition_flag", "target_variable"
    ]
    lower = {str(c).strip().lower(): c for c in df.columns}
    matches = []
    for key in preferred:
        if key in lower:
            col = lower[key]
            if df[col].nunique(dropna=True) >= 2:
                matches.append((col, 0.90, f"recognized target-like column name: {key}"))
    # Suffix-based candidates are only considered if no preferred-name match exists.
    if not matches:
        for col in df.columns:
            name = str(col).strip().lower()
            if name.endswith(("_target", "_label", "_outcome", "_class")) and df[col].nunique(dropna=True) >= 2:
                matches.append((col, 0.80, "target-like column suffix"))
    # A single candidate is a suggestion; multiple candidates require user choice.
    unique = []
    seen = set()
    for col, score, reason in matches:
        if col not in seen:
            unique.append((col, score, reason))
            seen.add(col)
    if len(unique) == 1:
        col, score, reason = unique[0]
        return {"column": col, "confidence": score, "reason": reason,
                "candidates": [str(col)], "ambiguous": False}
    if len(unique) > 1:
        return {"column": None, "confidence": 0.0,
                "reason": "Multiple target-like columns were found. Choose the intended prediction target manually.",
                "candidates": [str(item[0]) for item in unique], "ambiguous": True}
    return {"column": None, "confidence": 0.0,
            "reason": "No recognized target-like column name was found. Select a target manually if this is a labelled dataset.",
            "candidates": [], "ambiguous": False}


def infer_target(df):
    """Backward-compatible wrapper: return the unambiguous target suggestion."""
    detection = detect_target(df)
    return detection["column"], detection["confidence"]

import re
def _is_leakage_column(column, target):
    """Conservative name-based guard for obvious target proxies and identifiers."""
    name = str(column).strip().lower()
    compact = "".join(ch for ch in name if ch.isalnum())
    target_name = "".join(ch for ch in str(target).strip().lower() if ch.isalnum())
    identifiers = {
        "id", "index", "rowid", "empno", "employeeid", "employeenumber",
        "customerid", "recordid", "uuid", "unnamed0"
    }
    if compact in identifiers:
        return True, "identifier"
    # Known leakage columns in the commonly used IBM HR Attrition dataset.
    if target_name == "attrition" and compact in {
        "cfattritionlabel", "cfcurrentemployee", "currentemployee",
        "attritionlabel", "attritionprediction", "attritionoutcome"
    }:
        return True, "possible target leakage"
    # Generic target-derived fields. Avoid removing ordinary feature names that
    # merely share a word with the target.
    target_tokens = [t for t in re.split(r"[^a-z0-9]+", str(target).lower()) if t]
    if target_tokens and any(t in compact for t in target_tokens):
        if any(token in compact for token in ("label", "target", "prediction", "predicted", "outcome", "groundtruth")):
            return True, "possible target leakage"
    return False, None


def _prepare_text_column(values):
    """Normalize a single free-text feature without leaking missing values downstream."""
    return pd.Series(np.asarray(values, dtype=object).reshape(-1)).fillna("").astype(str).to_numpy()


def _looks_like_free_text(series):
    """Identify likely review/comment text while leaving ordinary categorical columns encoded."""
    name = str(series.name).strip().casefold()
    text_name = any(token in name for token in ("review", "comment", "feedback", "description", "sentence", "text", "message", "summary", "content"))
    values = series.dropna().astype(str)
    if len(values) < 10:
        return False
    avg_words = float(values.str.split().str.len().mean())
    avg_chars = float(values.str.len().mean())
    unique_ratio = float(values.nunique() / max(1, len(values)))
    # A named text column can be short; otherwise require clear free-form/high-cardinality text.
    return bool(text_name and (avg_words >= 2 or avg_chars >= 12) or (avg_words >= 5 and avg_chars >= 30 and unique_ratio >= 0.20))


def _make_preprocessor(X):
    nums = list(X.select_dtypes(include=np.number).columns)
    text_cols = [c for c in X.columns if c not in nums and _looks_like_free_text(X[c])]
    cats = [c for c in X.columns if c not in nums and c not in text_cols]
    parts = []
    if nums:
        parts.append(("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), nums))
    for index, col in enumerate(text_cols):
        # TF-IDF avoids treating every distinct review as a separate category.
        parts.append((f"text_{index}", Pipeline([
            ("prepare", FunctionTransformer(_prepare_text_column, validate=False)),
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=1, sublinear_tf=True))
        ]), col))
    if cats:
        parts.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=2))
        ]), cats))
    if not parts:
        raise ValueError("No usable feature columns remain after removing identifiers and leakage-prone fields.")
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0.3)


def train(df, target, problem_type="auto"):
    """Train candidates with an explicit or safely inferred task type; test set is used once."""
    if target not in df.columns:
        raise ValueError(f"Target '{target}' not found.")

    df = df.drop_duplicates().dropna(axis=1, how="all").copy()
    if target not in df.columns:
        raise ValueError(f"Target '{target}' is empty or has no usable values.")
    target_missing_rows = int(df[target].isna().sum())
    original_feature_missing = {str(c): int(df[c].isna().sum()) for c in df.columns if c != target}
    original_feature_rows = max(1, len(df))
    df = df.loc[df[target].notna()].copy()
    if len(df) > 5000:
        df = df.sample(n=5000, random_state=42).sort_index()
    if len(df) < 20:
        raise ValueError(f"Only {len(df)} labelled rows remain; at least 20 are recommended.")

    y_raw = df[target]
    X = df.drop(columns=[target]).copy()
    excluded_features = []
    for col in list(X.columns):
        remove, reason = _is_leakage_column(col, target)
        if remove:
            excluded_features.append({"feature": str(col), "reason": reason})
            X.drop(columns=[col], inplace=True)

    # Exclude unusable columns and extremely sparse features; retain less sparse columns
    # and impute them within the training pipeline to avoid validation/test leakage.
    for col in list(X.columns):
        missing_rate = float(X[col].isna().mean())
        if X[col].isna().all() or X[col].nunique(dropna=True) <= 1:
            excluded_features.append({"feature": str(col), "reason": "empty or constant feature"})
            X.drop(columns=[col], inplace=True)
        elif missing_rate >= 0.90:
            excluded_features.append({"feature": str(col), "reason": "very high missingness (90% or more); excluded to avoid unreliable imputation"})
            X.drop(columns=[col], inplace=True)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after data-contract checks.")

    # Convert mostly numeric text columns without forcing genuinely categorical fields.
    for col in X.columns:
        if X[col].dtype == "object":
            converted = pd.to_numeric(X[col], errors="coerce")
            if converted.notna().mean() >= 0.90:
                X[col] = converted

    # Task inference: categorical targets and binary numeric targets are classification.
    # Numeric targets with >2 values default to regression; users can override this in the UI
    # when the numbers are category codes (for example, rating levels 1-5).
    requested_problem = str(problem_type or "auto").strip().lower()
    if requested_problem not in {"auto", "classification", "regression"}:
        raise ValueError("Task type must be Auto-detect, Classification, or Regression.")
    is_text_target = (y_raw.dtype == "object" or str(y_raw.dtype).startswith("category") or
                      str(y_raw.dtype) in {"bool", "string"})
    unique_target_values = int(y_raw.nunique(dropna=True))
    if requested_problem == "classification":
        classification = True
        task_reason = "user-selected classification"
        task_confidence = 1.0
    elif requested_problem == "regression":
        classification = False
        task_reason = "user-selected regression"
        task_confidence = 1.0
    elif is_text_target:
        classification = True
        task_reason = "target is text/categorical"
        task_confidence = 0.92
    elif unique_target_values == 2:
        classification = True
        task_reason = "numeric target has exactly two classes"
        task_confidence = 0.88
    else:
        classification = False
        task_reason = ("numeric target with more than two values; confirm regression if values are continuous" if unique_target_values <= 20
                       else "numeric target has many distinct values")
        task_confidence = 0.65 if unique_target_values <= 20 else 0.85
    problem = "classification" if classification else "regression"
    label_encoder = None
    if classification:
        label_encoder = LabelEncoder()
        y = pd.Series(label_encoder.fit_transform(y_raw.astype(str)), index=y_raw.index, name=target)
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
    if y.nunique(dropna=True) < 2:
        raise ValueError("The target has fewer than two distinct values; supervised training is not possible.")

    # Train / validation / test = approximately 60% / 20% / 20%.
    # Model selection uses validation only. The final test set is held back
    # until the champion is selected and is not used to rank candidates.
    stratify_first = None
    if classification and y.value_counts().min() >= 5:
        stratify_first = y
    try:
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=stratify_first
        )
    except ValueError:
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42
        )

    stratify_second = None
    if classification and y_trainval.value_counts().min() >= 2:
        stratify_second = y_trainval
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=0.25, random_state=43, stratify=stratify_second
        )
    except ValueError:
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=0.25, random_state=43
        )

    if len(X_train) < 5 or len(X_val) < 2 or len(X_test) < 2:
        raise ValueError("Not enough rows for separate training, validation, and test sets.")

    if classification:
        models = [
            ("Logistic Regression", LogisticRegression(max_iter=1500, class_weight="balanced")),
            ("Decision Tree", DecisionTreeClassifier(random_state=42, class_weight="balanced")),
            ("Random Forest", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=2, class_weight="balanced")),
            ("Gradient Boosting", GradientBoostingClassifier(n_estimators=70, random_state=42))
        ]
        if len(X_train) <= 3000:
            models.append(("SVM", SVC(class_weight="balanced", random_state=42)))
        try:
            from xgboost import XGBClassifier
            models.append(("XGBoost", XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.08,
                eval_metric="logloss", random_state=42, n_jobs=2
            )))
        except Exception:
            pass
        selection_metric = "Macro F1"
    else:
        models = [
            ("Linear Regression", LinearRegression()),
            ("Decision Tree", DecisionTreeRegressor(random_state=42)),
            ("Random Forest", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=2)),
            ("Gradient Boosting", GradientBoostingRegressor(n_estimators=70, random_state=42))
        ]
        if len(X_train) <= 3000:
            models.append(("SVM", SVR()))
        try:
            from xgboost import XGBRegressor
            models.append(("XGBoost", XGBRegressor(
                n_estimators=100, max_depth=4, learning_rate=0.08,
                objective="reg:squarederror", random_state=42, n_jobs=2
            )))
        except Exception:
            pass
        selection_metric = "R2"

    from sklearn.base import clone
    from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, average_precision_score
    candidates = []
    failures = []
    for name, estimator in models:
        try:
            candidate = Pipeline([("preprocess", _make_preprocessor(X_train)), ("model", clone(estimator))])
            candidate.fit(X_train, y_train)
            pred = candidate.predict(X_val)
            if classification:
                macro_f1 = float(f1_score(y_val, pred, average="macro", zero_division=0))
                selection_score = macro_f1
                val_metrics = {
                    "accuracy": float(accuracy_score(y_val, pred)),
                    "precision": float(precision_score(y_val, pred, average="macro", zero_division=0)),
                    "recall": float(recall_score(y_val, pred, average="macro", zero_division=0)),
                    "f1": macro_f1,
                    "weighted_f1": float(f1_score(y_val, pred, average="weighted", zero_division=0)),
                    "selection_score": selection_score,
                    "selection_metric": selection_metric,
                    "evaluation_split": "validation"
                }
            else:
                selection_score = float(r2_score(y_val, pred))
                val_metrics = {
                    "r2": selection_score,
                    "mae": float(mean_absolute_error(y_val, pred)),
                    "rmse": float(np.sqrt(mean_squared_error(y_val, pred))),
                    "selection_score": selection_score,
                    "selection_metric": selection_metric,
                    "evaluation_split": "validation"
                }
            candidates.append({
                "model": name, "estimator": estimator, "selection_score": selection_score,
                "validation_metrics": val_metrics
            })
        except Exception as exc:
            failures.append(f"{name}: {exc}")

    if not candidates:
        raise ValueError("All candidate models failed. " + " | ".join(failures[:3]))
    # Choose only using validation results. Test data has not been consulted.
    best = max(candidates, key=lambda item: item["selection_score"])
    selected_name = best["model"]
    selected_estimator = best["estimator"]

    # Refit the selected model on train + validation, then evaluate once on test.
    X_fit = pd.concat([X_train, X_val], axis=0).sort_index()
    y_fit = pd.concat([y_train, y_val], axis=0).loc[X_fit.index]
    final_pipe = Pipeline([("preprocess", _make_preprocessor(X_fit)), ("model", clone(selected_estimator))])
    final_pipe.fit(X_fit, y_fit)
    test_pred = final_pipe.predict(X_test)

    if classification:
        test_macro_f1 = float(f1_score(y_test, test_pred, average="macro", zero_division=0))
        metrics = {
            "accuracy": float(accuracy_score(y_test, test_pred)),
            "precision": float(precision_score(y_test, test_pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_test, test_pred, average="macro", zero_division=0)),
            "f1": test_macro_f1,
            "macro_f1": test_macro_f1,
            "weighted_f1": float(f1_score(y_test, test_pred, average="weighted", zero_division=0)),
            "evaluation_split": "untouched_test"
        }
        try:
            labels = list(range(len(label_encoder.classes_)))
            metrics["confusion_matrix"] = confusion_matrix(y_test, test_pred, labels=labels).tolist()
            metrics["class_labels"] = [str(v) for v in label_encoder.classes_]
        except Exception:
            pass
        try:
            if len(np.unique(y_test)) == 2 and hasattr(final_pipe, "predict_proba"):
                probabilities = final_pipe.predict_proba(X_test)[:, 1]
                metrics["roc_auc"] = float(roc_auc_score(y_test, probabilities))
                metrics["pr_auc"] = float(average_precision_score(y_test, probabilities))
        except Exception:
            pass
        metric_value = test_macro_f1
        metric = "Macro F1 (test)"
    else:
        metrics = {
            "r2": float(r2_score(y_test, test_pred)),
            "mae": float(mean_absolute_error(y_test, test_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, test_pred))),
            "evaluation_split": "untouched_test"
        }
        metric_value = metrics["r2"]
        metric = "R2 (test)"

    # Candidate comparison is explicitly validation-only; do not use test results
    # to choose or rank the champion.
    model_comparison = []
    for item in candidates:
        entry = {"model": item["model"], **item["validation_metrics"]}
        model_comparison.append(entry)
    model_comparison.sort(key=lambda item: item["selection_score"], reverse=True)
    ranking = [(item["model"], float(item["selection_score"])) for item in model_comparison]

    # Explainability is computed after selection. It does not affect model choice.
    explainability = []
    try:
        scoring = "f1_macro" if classification else "r2"
        explain_rows = min(250, len(X_test))
        explain_idx = X_test.index[:explain_rows]
        perm = permutation_importance(
            final_pipe, X_test.loc[explain_idx], y_test.loc[explain_idx],
            n_repeats=2, random_state=42, scoring=scoring, n_jobs=1
        )
        pairs = sorted(zip(X.columns, perm.importances_mean, perm.importances_std),
                       key=lambda x: abs(float(x[1])), reverse=True)
        explainability = [
            {"feature": str(f), "importance": round(float(v), 6), "std": round(float(s), 6)}
            for f, v, s in pairs[:12]
        ]
    except Exception:
        explainability = []

    # Numeric drift reference is calculated only from the training portion.
    baseline = {}
    for col in X_fit.select_dtypes(include=np.number).columns:
        values = pd.to_numeric(X_fit[col], errors="coerce").dropna()
        if len(values):
            baseline[str(col)] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=0) or 0),
                "min": float(values.min()),
                "max": float(values.max()),
                "q25": float(values.quantile(0.25)),
                "median": float(values.median()),
                "q75": float(values.quantile(0.75))
            }

    artifact = ART / f"model_{pd.Timestamp.utcnow().strftime('%Y%m%d%H%M%S%f')}.joblib"
    joblib.dump({
        "pipeline": final_pipe, "target": str(target), "problem_type": problem,
        "features": list(X.columns), "label_encoder": label_encoder,
        "selection_metric": selection_metric, "excluded_features": excluded_features
    }, artifact)

    runner_up = ranking[1] if len(ranking) > 1 else None
    reason = f"highest validation {selection_metric} among {len(ranking)} trained candidates; final metrics measured once on an untouched test split"
    if runner_up:
        reason += f"; validation margin over runner-up: {float(best['selection_score']) - float(runner_up[1]):.4f}"
    if excluded_features:
        reason += f"; excluded {len(excluded_features)} identifier/leakage/constant feature(s)"

    missing_value_report = []
    for col, count in original_feature_missing.items():
        if col not in df.columns or col == target:
            continue
        rate = count / original_feature_rows
        if col not in X.columns:
            action = "excluded from model features"
        elif count == 0:
            action = "no missing values; unchanged"
        elif pd.api.types.is_numeric_dtype(df[col]):
            action = "median imputation inside training pipeline"
        else:
            action = "most-frequent value imputation inside training pipeline"
        missing_value_report.append({"feature": col, "missing_count": count,
                                     "missing_pct": round(rate * 100, 2), "action": action})

    return {
        "trained": True,
        "missing_target_rows_dropped": target_missing_rows,
        "missing_value_report": missing_value_report,
        "model_name": selected_name,
        "problem_type": problem,
        "problem_detection": {
            "type": problem,
            "confidence": task_confidence,
            "reason": task_reason,
            "unique_target_values": unique_target_values,
            "user_override": requested_problem != "auto",
            "review_recommended": requested_problem == "auto" and not is_text_target and unique_target_values > 2 and unique_target_values <= 20
        },
        "metric_name": metric,
        "metric_value": float(metric_value),
        "metrics": {k: v for k, v in metrics.items()},
        "ranking": ranking,
        "model_comparison": model_comparison,
        "selection_reason": reason,
        "artifact": str(artifact),
        "target": str(target),
        "target_confidence": infer_target(df)[1],
        "training_rows": int(len(X_fit)),
        "validation_rows": int(len(X_val)),
        "testing_rows": int(len(X_test)),
        "features": [str(c) for c in X.columns],
        "excluded_features": excluded_features,
        "baseline": baseline,
        "explainability": explainability,
        "model_health": {
            "score": None, "status": "WAITING",
            "basis": "Offline test metrics are available; production health awaits compatible live data and labelled outcomes."
        }
    }
