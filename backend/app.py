from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from pathlib import Path
from werkzeug.utils import secure_filename
import uuid, traceback, os, hashlib
import pandas as pd
import joblib
from services.pipeline import analyze
from services.parsers import SUPPORTED_EXTENSIONS
from services.iot import ingest
from services.monitoring import status
from services.db import activate_model, previous_model, latest_model

BASE = Path(__file__).resolve().parent
# Load optional local settings from backend/.env without overriding real environment variables.
try:
    from dotenv import load_dotenv
    load_dotenv(BASE / ".env", override=False)
except ImportError:
    pass

UPLOAD = BASE / "data" / "uploads"
UPLOAD.mkdir(parents=True, exist_ok=True)
app = Flask(__name__, static_folder="../frontend", static_url_path="")

# The bundled dashboard is same-origin. For a separately hosted frontend, list
# only trusted origins in CORS_ORIGINS (comma-separated).
allowed_origins = [
    item.strip() for item in os.getenv(
        "CORS_ORIGINS", "http://127.0.0.1:5000,http://localhost:5000"
    ).split(",") if item.strip()
]
CORS(app, resources={r"/api/*": {"origins": allowed_origins}})

try:
    max_upload_bytes = max(1, int(os.getenv("MAX_UPLOAD_MB", "300"))) * 1024 * 1024
except ValueError:
    max_upload_bytes = 300 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = max_upload_bytes


@app.errorhandler(413)
def too_large(_error):
    limit_mb = app.config["MAX_CONTENT_LENGTH"] // (1024 * 1024)
    return jsonify(
        error=(
            f"Upload exceeds the configured {limit_mb} MiB limit. "
            "Increase MAX_UPLOAD_MB in backend/.env (or the environment) and restart the backend. "
            "A reverse proxy may also enforce a smaller limit."
        )
    ), 413


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/health")
def health():
    import shutil
    usage = shutil.disk_usage(UPLOAD)
    return jsonify({
        "status": "ok",
        "upload_limit_bytes": app.config["MAX_CONTENT_LENGTH"],
        "upload_storage_free_bytes": usage.free,
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS)
    })


@app.post("/api/upload")
def upload():
    path = None
    try:
        f = request.files.get("file")
        if not f or not f.filename:
            return jsonify(error="Choose a file before starting the pipeline."), 400
        original_name = secure_filename(Path(f.filename).name)
        if not original_name:
            return jsonify(error="The uploaded filename is invalid."), 400
        ext = Path(original_name).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            return jsonify(error=f"Unsupported file type {ext or '(no extension)'}. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}."), 400

        path = UPLOAD / f"{uuid.uuid4().hex}_{original_name}"
        f.save(path)
        if path.stat().st_size == 0:
            path.unlink(missing_ok=True)
            return jsonify(error="The uploaded file is empty."), 400

        result = analyze(path, request.form.get("target") or None, display_name=original_name, problem_type=request.form.get("problem_type", "auto"))
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        result["file"] = {
            "name": original_name, "size_bytes": path.stat().st_size,
            "extension": ext, "sha256": digest.hexdigest()
        }
        return jsonify(result)
    except Exception as exc:
        traceback.print_exc()
        return jsonify(error=str(exc) or "Pipeline failed. Check the backend console for details."), 422


@app.post("/api/predict")
def predict():
    """Run inference against the active model using its exact feature contract."""
    model = latest_model()
    if not model:
        return jsonify(error="No active model is available. Upload a labelled dataset and train one first."), 503
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify(error="Send a JSON object containing model feature values."), 400
    values = payload.get("features", payload)
    if not isinstance(values, dict):
        return jsonify(error="'features' must be a JSON object."), 400
    try:
        bundle = joblib.load(model["artifact_path"])
        features = list(bundle.get("features") or model.get("features") or [])
        missing = [name for name in features if name not in values]
        if missing:
            return jsonify(error="Missing required model features: " + ", ".join(missing[:20]),
                           required_features=features), 400
        row = {name: values[name] for name in features}
        for name, value in row.items():
            if isinstance(value, (dict, list)):
                return jsonify(error=f"Feature '{name}' must be a scalar value."), 400
        prediction = bundle["pipeline"].predict(pd.DataFrame([row]))[0]
        encoder = bundle.get("label_encoder")
        probabilities = None
        if encoder is not None:
            prediction = encoder.inverse_transform([int(prediction)])[0]
            if hasattr(bundle["pipeline"], "predict_proba"):
                try:
                    raw_probs = bundle["pipeline"].predict_proba(pd.DataFrame([row]))[0]
                    probabilities = {str(label): float(prob) for label, prob in zip(encoder.classes_, raw_probs)}
                except Exception:
                    probabilities = None
        if hasattr(prediction, "item"):
            prediction = prediction.item()
        return jsonify({
            "prediction": prediction, "probabilities": probabilities,
            "model": model["model_name"], "version": model["version"],
            "target": model["target"], "feature_count": len(features)
        })
    except Exception:
        traceback.print_exc()
        return jsonify(error="Prediction failed. Verify the feature values and check the backend log."), 422


@app.post("/api/iot/ingest")
def iot_ingest():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="Send a valid JSON object with Content-Type: application/json."), 400
    try:
        return jsonify(ingest(payload))
    except Exception as exc:
        return jsonify(error=str(exc)), 400


@app.get("/api/iot/live")
def live():
    return jsonify(status()["sensor"])


@app.get("/api/status")
def monitoring():
    return jsonify(status())


@app.post("/api/models/<int:model_id>/activate")
def activate_model_route(model_id):
    """Explicitly activate a retained model artifact for recovery/rollback."""
    try:
        row = activate_model(model_id)
        return jsonify({
            "activated": True, "model_id": row["id"],
            "model_name": row["model_name"], "version": row["version"],
            "status": row["status"]
        })
    except ValueError as exc:
        return jsonify(error=str(exc)), 404
    except Exception:
        traceback.print_exc()
        return jsonify(error="Could not activate the requested model. Check the backend log."), 500


@app.post("/api/models/rollback")
def rollback_model_route():
    """Reactivate the most recently archived model version."""
    model_id = previous_model()
    if model_id is None:
        return jsonify(error="No previous model version is available for rollback."), 404
    try:
        row = activate_model(model_id)
        return jsonify({
            "activated": True, "rollback": True, "model_id": row["id"],
            "model_name": row["model_name"], "version": row["version"]
        })
    except ValueError as exc:
        return jsonify(error=str(exc)), 404
    except Exception:
        traceback.print_exc()
        return jsonify(error="Rollback failed. Check the backend log."), 500


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )
