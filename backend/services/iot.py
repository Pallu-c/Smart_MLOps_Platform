"""IoT ingestion with strict model-schema checks and guarded retraining.

Telemetry is stored independently from uploaded tabular datasets. It is only
used for predictions/retraining when its fields match the deployed model schema.
"""
from datetime import datetime, timezone
import math
import pandas as pd
import joblib
from sklearn.metrics import f1_score, r2_score, mean_absolute_error
from .db import (
    save_sensor, recent_sensors, latest_model, add_alert, save_model,
    save_retraining
)
from .ml import train


def _decode_target(bundle, values):
    encoder = bundle.get("label_encoder")
    if encoder is not None:
        return encoder.transform(pd.Series(values).astype(str))
    return pd.to_numeric(pd.Series(values), errors="coerce").to_numpy()


def _score_predictions(bundle, y_true, predictions):
    """Comparable score on a caller-provided common evaluation set."""
    if bundle.get("problem_type") == "classification":
        encoder = bundle.get("label_encoder")
        if encoder is not None:
            try:
                truth = encoder.transform(pd.Series(y_true).astype(str))
            except ValueError:
                return None
        else:
            truth = pd.Series(y_true).to_numpy()
        return float(f1_score(truth, predictions, average="macro", zero_division=0))
    try:
        truth = pd.to_numeric(pd.Series(y_true), errors="coerce").to_numpy()
        if not truth.size or pd.isna(truth).any():
            return None
        return float(r2_score(truth, predictions))
    except Exception:
        return None


def _auto_retrain_if_labelled(model):
    """Retrain only when compatible labelled telemetry is available.

    The newest 20% of labelled rows is held out for a like-for-like champion /
    candidate comparison. The held-out rows are never used to fit the candidate.
    """
    if not model:
        return None
    target = model.get("target")
    features = list(model.get("features") or [])
    if not target or not features:
        return None

    rows = list(reversed(recent_sensors(200)))  # oldest -> newest
    labelled = []
    for row in rows:
        payload = row.get("payload") or {}
        if target in payload and payload.get(target) is not None and all(f in payload for f in features):
            labelled.append(payload)
    # A small sample is not enough to safely automate production model changes.
    if len(labelled) < 60 or len(labelled) % 30 != 0:
        return None

    try:
        df = pd.DataFrame(labelled)
        # Require the same feature contract as the deployed model.
        if any(feature not in df.columns for feature in features):
            return None
        df = df[features + [target]].dropna(subset=[target])
        if len(df) < 60:
            return None
        split = max(1, int(len(df) * 0.80))
        train_df, eval_df = df.iloc[:split].copy(), df.iloc[split:].copy()
        if len(train_df) < 30 or len(eval_df) < 10:
            return None

        candidate = train(train_df, target)
        candidate_features = list(candidate.get("features") or [])
        if candidate_features != features:
            save_retraining(
                "iot", "candidate feature schema differs from deployed model",
                str(model.get("model_name")), str(candidate.get("model_name")),
                None, None, "REJECTED_SCHEMA"
            )
            add_alert("WARNING", "RETRAINING_SCHEMA",
                      "Candidate model was rejected because its feature schema differs from the deployed model.", "iot")
            return None

        old_bundle = joblib.load(model["artifact_path"])
        new_bundle = joblib.load(candidate["artifact"])
        # The class vocabulary must match; otherwise predictions are not comparable.
        old_enc, new_enc = old_bundle.get("label_encoder"), new_bundle.get("label_encoder")
        if old_enc is not None and new_enc is not None and list(old_enc.classes_) != list(new_enc.classes_):
            save_retraining("iot", "candidate class vocabulary differs from champion",
                            str(model.get("model_name")), str(candidate.get("model_name")),
                            None, None, "REJECTED_SCHEMA")
            return None

        X_eval = eval_df[features]
        y_eval = eval_df[target]
        old_pred = old_bundle["pipeline"].predict(X_eval)
        new_pred = new_bundle["pipeline"].predict(X_eval)
        old_score = _score_predictions(old_bundle, y_eval, old_pred)
        new_score = _score_predictions(new_bundle, y_eval, new_pred)
        if old_score is None or new_score is None:
            return None

        # Promote only when the candidate beats the champion on the exact same
        # held-out rows by a minimum margin. No comparison to stale offline scores.
        min_improvement = 0.02
        if new_score >= old_score + min_improvement:
            try:
                old_version = str(model.get("version") or "v1.0").lstrip("v")
                major = int(old_version.split(".")[0]) + 1
            except Exception:
                major = 2
            version = f"v{major}.0"
            mid = save_model(
                candidate["model_name"], version, candidate["target"],
                candidate["problem_type"], candidate["metric_name"], new_score,
                candidate["artifact"], candidate.get("baseline"), candidate.get("features")
            )
            save_retraining("iot", "candidate outperformed champion on the same labelled holdout",
                            str(model.get("model_name")), str(candidate.get("model_name")),
                            old_score, new_score, "COMPLETED")
            add_alert("INFO", "AUTO_RETRAIN",
                      f"Candidate promoted after improving macro-F1/R2 from {old_score:.3f} to {new_score:.3f} on the same held-out labelled telemetry.",
                      "iot")
            return {"retrained": True, "model_id": mid, "new_model": candidate["model_name"],
                    "old_score": old_score, "new_score": new_score}
        save_retraining("iot", "candidate did not improve champion on the common labelled holdout",
                        str(model.get("model_name")), str(candidate.get("model_name")),
                        old_score, new_score, "REJECTED")
    except Exception as exc:
        add_alert("WARNING", "RETRAINING", f"Automatic retraining was safely skipped: {exc}", "iot")
    return None


def ingest(data):
    if not isinstance(data, dict):
        raise ValueError("IoT payload must be a JSON object.")
    device = str(data.get("device_id", "unknown-device")).strip()[:128] or "unknown-device"
    ts = data.get("timestamp") or datetime.now(timezone.utc).isoformat()
    values = {k: v for k, v in data.items() if k not in {"device_id", "timestamp"}}
    if not values:
        raise ValueError("No sensor values supplied.")
    for key, value in values.items():
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError(f"Invalid non-finite value: {key}")
        if isinstance(value, (dict, list)):
            raise ValueError(f"Sensor field '{key}' must be a scalar value.")
    save_sensor(device, str(ts)[:80], data)

    model = latest_model()
    retraining = _auto_retrain_if_labelled(model)
    if retraining:
        model = latest_model()

    prediction = None
    prediction_reason = "No deployed model is available."
    if model:
        try:
            bundle = joblib.load(model["artifact_path"])
            features = list(bundle.get("features") or model.get("features") or [])
            target = bundle.get("target") or model.get("target")
            missing = [feature for feature in features if feature not in values]
            if missing:
                prediction_reason = (
                    "Telemetry stored, but prediction skipped: payload does not match the deployed "
                    f"model feature schema (missing: {', '.join(missing[:8])})."
                )
            else:
                X = pd.DataFrame([{feature: values[feature] for feature in features}])
                raw_prediction = bundle["pipeline"].predict(X)[0]
                encoder = bundle.get("label_encoder")
                if encoder is not None:
                    raw_prediction = encoder.inverse_transform([int(raw_prediction)])[0]
                if hasattr(raw_prediction, "item"):
                    raw_prediction = raw_prediction.item()
                prediction = raw_prediction
                prediction_reason = "Prediction generated using a schema-compatible payload."
        except Exception as exc:
            prediction_reason = f"Telemetry stored, but prediction failed schema/model validation: {exc}"
            add_alert("WARNING", "PREDICTION", prediction_reason, "iot")

    return {
        "accepted": True, "device_id": device, "timestamp": str(ts),
        "prediction": prediction, "prediction_reason": prediction_reason,
        "retraining": retraining, "model": model
    }
