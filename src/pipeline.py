import json
import pickle
from typing import Dict

from src.analytics import (
    build_analytics_payload,
    build_descriptive_statistics,
    save_model_comparison_plot,
    save_visualizations,
)
from src.config import (
    ARTIFACTS_PATH,
    MODEL_COMPARISON_CSV,
    MODELS_DIR,
    PLOTS_DIR,
    POSTMAN_COLLECTION_PATH,
    POSTMAN_SAMPLE_PATH,
    STATS_JSON_PATH,
)
from src.data_processing import cap_outliers_iqr, load_dataset, preprocess_dataset
from src.modeling import (
    build_prediction_input,
    build_sample_payload,
    load_best_model,
    train_and_compare_models,
)


def build_project_artifacts(force: bool = False) -> Dict[str, object]:
    if ARTIFACTS_PATH.exists() and not force:
        return load_project_artifacts()

    raw_df = load_dataset()
    clean_df, preprocessing_summary = preprocess_dataset(raw_df)

    outlier_columns = [
        "total_doses_administered",
        "first_dose_administered",
        "second_dose_administered",
        "total_individuals_vaccinated",
        "vaccination_ratio",
    ]
    processed_df, outlier_summary = cap_outliers_iqr(clean_df, outlier_columns)

    descriptive_columns = [
        "first_dose_administered",
        "second_dose_administered",
        "total_doses_administered",
        "total_individuals_vaccinated",
    ]
    descriptive_statistics = build_descriptive_statistics(processed_df, descriptive_columns)
    analytics_payload = build_analytics_payload(processed_df)
    plots = save_visualizations(processed_df, PLOTS_DIR)

    modeling_artifacts = train_and_compare_models(processed_df)
    comparison_df = modeling_artifacts["comparison_df"]
    comparison_df.to_csv(MODEL_COMPARISON_CSV, index=False)
    plots["model_comparison"] = save_model_comparison_plot(comparison_df)

    stats_payload = {
        "dataset_overview": analytics_payload["dataset_description"],
        "preprocessing_summary": preprocessing_summary,
        "descriptive_statistics": descriptive_statistics,
        "outlier_summary": outlier_summary,
        "model_comparison": comparison_df.to_dict(orient="records"),
    }

    sample_payload = build_sample_payload(
        modeling_artifacts["metadata"],
        _build_sample_source(processed_df),
    )
    _write_json(POSTMAN_SAMPLE_PATH, sample_payload)
    _write_json(STATS_JSON_PATH, stats_payload)
    _write_postman_collection(sample_payload)

    artifacts = {
        "stats": stats_payload,
        "analytics": analytics_payload,
        "plots": plots,
        "comparison_records": comparison_df.to_dict(orient="records"),
        "best_model_name": modeling_artifacts["best_model_name"],
        "metadata": modeling_artifacts["metadata"],
        "sample_payload": sample_payload,
    }

    ARTIFACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS_PATH, "wb") as artifact_file:
        pickle.dump(artifacts, artifact_file)

    return artifacts


def ensure_project_artifacts() -> Dict[str, object]:
    return build_project_artifacts(force=False)


def load_project_artifacts() -> Dict[str, object]:
    if not ARTIFACTS_PATH.exists():
        return build_project_artifacts(force=True)

    with open(ARTIFACTS_PATH, "rb") as artifact_file:
        return pickle.load(artifact_file)


def predict_total_vaccinations(payload: Dict[str, object]) -> Dict[str, object]:
    expected_features = [
        "first_dose_administered",
        "second_dose_administered",
    ]
    artifacts = load_project_artifacts()
    metadata = artifacts["metadata"]

    if metadata.get("feature_columns") != expected_features:
        artifacts = build_project_artifacts(force=True)
        metadata = artifacts["metadata"]

    model = load_best_model()
    input_frame = build_prediction_input(payload, metadata)
    print("PREDICTION_PAYLOAD:", payload)
    print("PREDICTION_INPUT_FRAME:", input_frame.to_dict(orient="records"))
    prediction = float(model.predict(input_frame)[0])
    prediction = max(round(prediction, 2), 0)

    return {
        "best_model": artifacts["best_model_name"],
        "predicted_total_vaccinations": prediction,
        "input_used": input_frame.to_dict(orient="records")[0],
    }


def _write_json(path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, indent=2)


def _build_sample_source(dataframe):
    sample_row = dataframe.sort_values("updated_on").iloc[-1].to_dict()
    sample_row["updated_on"] = sample_row["updated_on"].strftime("%Y-%m-%d")
    return sample_row


def _write_postman_collection(sample_payload: Dict[str, object]) -> None:
    collection = {
        "info": {
            "name": "COVID Vaccine API",
            "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json",
        },
        "item": [
            {
                "name": "Get Stats",
                "request": {
                    "method": "GET",
                    "url": {"raw": "http://127.0.0.1:5000/stats", "host": ["127.0.0.1"], "port": "5000", "path": ["stats"]},
                },
            },
            {
                "name": "Predict Vaccination",
                "request": {
                    "method": "POST",
                    "header": [{"key": "Content-Type", "value": "application/json"}],
                    "body": {
                        "mode": "raw",
                        "raw": json.dumps(sample_payload, indent=2),
                    },
                    "url": {
                        "raw": "http://127.0.0.1:5000/predict",
                        "host": ["127.0.0.1"],
                        "port": "5000",
                        "path": ["predict"],
                    },
                },
            },
        ],
    }
    _write_json(POSTMAN_COLLECTION_PATH, collection)
