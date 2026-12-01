"""Monitoring summaries that distinguish offline quality from production health."""
from .db import (
    latest_model, model_history, get_alerts, recent_sensors,
    lifecycle_history, retraining_history, add_alert
)
import numpy as np


def _model_health(model, drift):
    if not model:
        return {
            "score": None, "status": "WAITING",
            "reason": "No trained model is available. Train a model before monitoring."
        }
    drift_status = drift.get("status")
    if drift_status == "DRIFT":
        status = "DRIFT"
        reason = "Input drift was detected in compatible model features. Drift is a warning signal, not proof of reduced accuracy."
    elif drift_status == "WARNING":
        status = "WARNING"
        reason = "Some compatible model features show a distribution-shift warning."
    elif drift_status == "MONITORING":
        status = "MONITORING"
        reason = "Compatible live feature values are being checked. Production accuracy cannot be confirmed without labelled outcomes."
    else:
        status = "WAITING"
        reason = "No compatible live feature data is available. Offline test metrics are reported separately; production health is not yet measurable."
    # Do not convert offline accuracy/F1 into a fake production-health score.
    return {"score": None, "status": status, "reason": reason}


def _drift(model, readings):
    if not model:
        return {
            "status": "WAITING",
            "message": "Train a model to establish a reference baseline.",
            "features": {}, "drifted_features": []
        }
    baseline = model.get("baseline") or {}
    expected_features = set(model.get("features") or [])
    if not readings:
        return {
            "status": "WAITING",
            "message": "Waiting for real telemetry. No simulated sensor values are generated.",
            "features": {}, "drifted_features": []
        }

    # Only compare fields that were actual model inputs and have numeric
    # training baselines. Unrelated sensor fields must not be reported as drift.
    eligible = {key: value for key, value in baseline.items() if key in expected_features}
    features, drifted, warned = {}, [], []
    for key, reference in eligible.items():
        vals = []
        for reading in readings:
            value = (reading.get("payload") or {}).get(key)
            if isinstance(value, (int, float, np.number)) and np.isfinite(float(value)):
                vals.append(float(value))
        if len(vals) < 20:
            continue
        current = float(np.mean(vals))
        ref_mean = float(reference.get("mean", current))
        ref_std = float(reference.get("std", 0) or 0)
        # A floor avoids division by zero for constant or near-zero baselines.
        scale = max(abs(ref_std), abs(ref_mean) * 0.05, 1.0)
        shift = abs(current - ref_mean) / scale
        state = "DRIFT" if shift >= 3 else ("WARNING" if shift >= 2 else "STABLE")
        features[key] = {
            "reference_mean": ref_mean, "current_mean": current,
            "standardized_mean_shift": round(float(shift), 3),
            "status": state, "samples": len(vals)
        }
        if state == "DRIFT":
            drifted.append(key)
        elif state == "WARNING":
            warned.append(key)

    if drifted:
        status = "DRIFT"
        message = "Mean-shift drift signal detected in: " + ", ".join(drifted)
    elif warned:
        status = "WARNING"
        message = "Possible mean shift in: " + ", ".join(warned)
    elif features:
        status = "MONITORING"
        message = "Compatible numeric model features are being compared with the training baseline. This is a mean-shift screen, not a full drift test."
    else:
        status = "WAITING"
        message = "No compatible numeric model features with enough live samples. Telemetry is stored, but unrelated sensor fields are not treated as model drift."
    return {
        "status": status, "message": message, "features": features,
        "drifted_features": drifted, "warning_features": warned,
        "method": "absolute mean shift scaled by training standard deviation with a 1-unit floor",
        "minimum_samples": 20
    }


def status():
    model = latest_model()
    readings = recent_sensors(200)
    drift = _drift(model, readings)
    if drift.get("drifted_features") or drift.get("warning_features"):
        category = "DATA_DRIFT"
        msg = drift["message"]
        alerts = get_alerts(1)
        if not alerts or alerts[0].get("message") != msg:
            add_alert("HIGH" if drift.get("drifted_features") else "WARNING", category, msg, "iot")
    return {
        "model": model, "model_history": model_history(), "drift": drift,
        "model_health": _model_health(model, drift), "alerts": get_alerts(),
        "sensor": {
            "count": len(readings), "latest": readings[0] if readings else None,
            "readings": list(reversed(readings))
        },
        "lifecycle_history": lifecycle_history(),
        "retraining_history": retraining_history()
    }
