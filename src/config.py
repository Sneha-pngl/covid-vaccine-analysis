from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
STATIC_DIR = BASE_DIR / "static"
PLOTS_DIR = STATIC_DIR / "plots"
POSTMAN_DIR = BASE_DIR / "postman"

DATASET_CANDIDATES = [
    DATA_DIR / "covid_vaccine_statewise.csv",
    BASE_DIR / "covid_vaccine_statewise.csv",
]

BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"
ARTIFACTS_PATH = MODELS_DIR / "project_artifacts.pkl"
MODEL_COMPARISON_CSV = MODELS_DIR / "model_comparison.csv"
MODEL_COMPARISON_PLOT = PLOTS_DIR / "model_comparison.png"
STATS_JSON_PATH = MODELS_DIR / "dataset_stats.json"
POSTMAN_SAMPLE_PATH = POSTMAN_DIR / "predict_request.json"
POSTMAN_COLLECTION_PATH = POSTMAN_DIR / "COVID_Vaccine_API.postman_collection.json"

PLOT_FILENAMES = {
    "first_dose_statewise": "plots/first_dose_statewise.png",
    "second_dose_statewise": "plots/second_dose_statewise.png",
    "gender_pie": "plots/gender_pie.png",
    "vaccination_trend": "plots/vaccination_trend.png",
    "correlation_heatmap": "plots/correlation_heatmap.png",
    "model_comparison": "plots/model_comparison.png",
}

TARGET_COLUMN = "total_individuals_vaccinated"
CATEGORICAL_FEATURES = ["state"]
NUMERIC_FEATURES = [
    "days_since_start",
    "sessions",
    "sites",
    "first_dose_administered",
    "second_dose_administered",
    "total_doses_administered",
    "covaxin_doses_administered",
    "covishield_doses_administered",
    "sputnik_v_doses_administered",
    "18_44_years_doses_administered",
    "45_60_years_doses_administered",
    "60_years_doses_administered",
    "total_vaccination",
    "vaccination_ratio",
]

MANDATORY_ANALYTICS_KEYS = [
    "dataset_description",
    "first_dose_statewise",
    "second_dose_statewise",
    "male_vaccinated",
    "female_vaccinated",
]
