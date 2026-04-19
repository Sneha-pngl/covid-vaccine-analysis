import os

from flask import Flask, jsonify, render_template, request

from src.pipeline import ensure_project_artifacts, load_project_artifacts, predict_total_vaccinations


app = Flask(__name__)
ensure_project_artifacts()


@app.route("/")
def home():
    artifacts = load_project_artifacts()
    return render_template(
        "index.html",
        stats=artifacts["stats"],
        analytics=artifacts["analytics"],
        plots=artifacts["plots"],
        comparison_records=artifacts["comparison_records"],
        sample_payload=artifacts["sample_payload"],
    )


@app.route("/stats", methods=["GET"])
def stats():
    artifacts = load_project_artifacts()
    return jsonify(artifacts["stats"])


@app.route("/analytics", methods=["GET"])
def analytics():
    artifacts = load_project_artifacts()
    return jsonify(artifacts["analytics"])


@app.route("/model-comparison", methods=["GET"])
def model_comparison():
    artifacts = load_project_artifacts()
    return jsonify(
        {
            "best_model": artifacts["best_model_name"],
            "results": artifacts["comparison_records"],
        }
    )


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}

    print("INPUT:", payload)

    try:
        prediction = predict_total_vaccinations(payload)
        return jsonify(prediction)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        print("PREDICTION_ERROR:", exc)
        return jsonify({"error": "Prediction request failed."}), 500


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=os.environ.get("FLASK_DEBUG", "false").lower() == "true",
    )
