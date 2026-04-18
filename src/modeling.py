import pickle
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

from src.config import BEST_MODEL_PATH, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN


def train_and_compare_models(dataframe: pd.DataFrame) -> Dict[str, object]:
    feature_columns = [column for column in CATEGORICAL_FEATURES + NUMERIC_FEATURES if column in dataframe.columns]
    if TARGET_COLUMN not in dataframe.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    modeling_df = dataframe[feature_columns + [TARGET_COLUMN, "updated_on"]].copy()
    X = modeling_df[feature_columns]
    y = modeling_df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    results: List[Dict[str, object]] = []
    trained_models: Dict[str, Pipeline] = {}

    linear_model = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(feature_columns)),
            ("model", LinearRegression()),
        ]
    )
    linear_model.fit(X_train, y_train)
    results.append(evaluate_model("Linear Regression", linear_model, X_test, y_test))
    trained_models["Linear Regression"] = linear_model

    decision_tree_search = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_columns)),
                ("model", DecisionTreeRegressor(random_state=42)),
            ]
        ),
        param_grid={
            "model__max_depth": [5, 10, 15, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1,
    )
    decision_tree_search.fit(X_train, y_train)
    best_decision_tree = decision_tree_search.best_estimator_
    results.append(
        evaluate_model(
            "Decision Tree Regressor",
            best_decision_tree,
            X_test,
            y_test,
            decision_tree_search.best_params_,
        )
    )
    trained_models["Decision Tree Regressor"] = best_decision_tree

    random_forest_search = GridSearchCV(
        estimator=Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(feature_columns)),
                (
                    "model",
                    RandomForestRegressor(random_state=42, n_estimators=150),
                ),
            ]
        ),
        param_grid={
            "model__n_estimators": [100, 150],
            "model__max_depth": [10, 18, None],
            "model__min_samples_split": [2, 5],
            "model__min_samples_leaf": [1, 2],
        },
        scoring="neg_root_mean_squared_error",
        cv=3,
        n_jobs=-1,
    )
    random_forest_search.fit(X_train, y_train)
    best_random_forest = random_forest_search.best_estimator_
    results.append(
        evaluate_model(
            "Random Forest Regressor",
            best_random_forest,
            X_test,
            y_test,
            random_forest_search.best_params_,
        )
    )
    trained_models["Random Forest Regressor"] = best_random_forest

    comparison_df = pd.DataFrame(results).sort_values("rmse").reset_index(drop=True)
    best_model_name = comparison_df.iloc[0]["model_name"]
    best_model = trained_models[best_model_name]

    feature_defaults = {}
    for column in feature_columns:
        if column in CATEGORICAL_FEATURES:
            feature_defaults[column] = str(modeling_df[column].mode().iloc[0])
        else:
            feature_defaults[column] = float(modeling_df[column].median())

    metadata = {
        "feature_columns": feature_columns,
        "categorical_features": [column for column in CATEGORICAL_FEATURES if column in feature_columns],
        "numeric_features": [column for column in NUMERIC_FEATURES if column in feature_columns],
        "feature_defaults": feature_defaults,
        "target_column": TARGET_COLUMN,
        "training_start_date": modeling_df["updated_on"].min().strftime("%Y-%m-%d"),
        "training_rows": int(len(modeling_df)),
        "test_rows": int(len(X_test)),
    }

    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BEST_MODEL_PATH, "wb") as model_file:
        pickle.dump(best_model, model_file)

    return {
        "best_model_name": best_model_name,
        "comparison_df": comparison_df,
        "metadata": metadata,
    }


def build_preprocessor(feature_columns: List[str]) -> ColumnTransformer:
    numeric_features = [column for column in NUMERIC_FEATURES if column in feature_columns]
    categorical_features = [column for column in CATEGORICAL_FEATURES if column in feature_columns]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", MinMaxScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def evaluate_model(
    model_name: str,
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    best_params: Dict[str, object] | None = None,
) -> Dict[str, object]:
    predictions = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, predictions)))
    mae = float(mean_absolute_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))

    return {
        "model_name": model_name,
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "r2_score": round(r2, 4),
        "best_params": best_params or {},
    }


def load_best_model() -> Pipeline:
    with open(BEST_MODEL_PATH, "rb") as model_file:
        return pickle.load(model_file)


def build_prediction_input(payload: Dict[str, object], metadata: Dict[str, object]) -> pd.DataFrame:
    feature_row = {}
    date_text = payload.get("updated_on")
    if date_text:
        date_value = pd.to_datetime(date_text, errors="coerce")
        if pd.isna(date_value):
            raise ValueError("Invalid 'updated_on' value. Use YYYY-MM-DD format.")
        start_date = pd.to_datetime(metadata["training_start_date"])
        feature_row["days_since_start"] = max(int((date_value - start_date).days), 0)
    else:
        feature_row["days_since_start"] = float(
            payload.get(
                "days_since_start",
                metadata["feature_defaults"].get("days_since_start", 0),
            )
        )

    for column in metadata["categorical_features"]:
        feature_row[column] = str(payload.get(column, metadata["feature_defaults"][column]))

    for column in metadata["numeric_features"]:
        if column == "days_since_start":
            continue
        feature_row[column] = float(
            payload.get(column, metadata["feature_defaults"].get(column, 0))
        )

    ordered_columns = metadata["categorical_features"] + metadata["numeric_features"]
    return pd.DataFrame([feature_row], columns=ordered_columns)


def build_sample_payload(metadata: Dict[str, object]) -> Dict[str, object]:
    defaults = metadata["feature_defaults"]
    return {
        "state": defaults.get("state", "Maharashtra"),
        "updated_on": "2021-08-31",
        "sessions": round(defaults.get("sessions", 0), 2),
        "sites": round(defaults.get("sites", 0), 2),
        "first_dose_administered": round(defaults.get("first_dose_administered", 0), 2),
        "second_dose_administered": round(defaults.get("second_dose_administered", 0), 2),
        "total_doses_administered": round(defaults.get("total_doses_administered", 0), 2),
        "covaxin_doses_administered": round(defaults.get("covaxin_doses_administered", 0), 2),
        "covishield_doses_administered": round(defaults.get("covishield_doses_administered", 0), 2),
        "sputnik_v_doses_administered": round(defaults.get("sputnik_v_doses_administered", 0), 2),
        "18_44_years_doses_administered": round(
            defaults.get("18_44_years_doses_administered", 0), 2
        ),
        "45_60_years_doses_administered": round(
            defaults.get("45_60_years_doses_administered", 0), 2
        ),
        "60_years_doses_administered": round(
            defaults.get("60_years_doses_administered", 0), 2
        ),
        "total_vaccination": round(defaults.get("total_vaccination", 0), 2),
        "vaccination_ratio": round(defaults.get("vaccination_ratio", 0), 4),
    }
