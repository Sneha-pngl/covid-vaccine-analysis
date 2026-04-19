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
    ordered_columns = metadata["feature_columns"]
    alias_map = {
        "first_dose_administered": ["first_dose_administered", "male"],
        "second_dose_administered": ["second_dose_administered", "female"],
    }

    feature_row = {}
    missing_columns = []

    for column in ordered_columns:
        candidate_keys = alias_map.get(column, [column])
        raw_value = next(
            (payload[key] for key in candidate_keys if key in payload and payload[key] not in (None, "")),
            None,
        )

        if raw_value is None:
            missing_columns.append(column)
            continue

        try:
            feature_row[column] = float(raw_value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid value for '{column}': {raw_value!r}") from exc

    if missing_columns:
        raise ValueError(
            "Missing required prediction inputs: "
            + ", ".join(missing_columns)
        )

    return pd.DataFrame([feature_row], columns=ordered_columns)


def build_sample_payload(
    metadata: Dict[str, object],
    sample_record: Dict[str, object] | None = None,
) -> Dict[str, object]:
    defaults = metadata["feature_defaults"]
    sample_record = sample_record or {}

    def sample_value(column: str, fallback: float = 0) -> float:
        if column in sample_record:
            return float(sample_record[column])
        return float(defaults.get(column, fallback))

    return {
        "state": sample_record.get("state", defaults.get("state", "Maharashtra")),
        "updated_on": sample_record.get("updated_on", "2021-08-31"),
        "sessions": round(sample_value("sessions"), 2),
        "sites": round(sample_value("sites"), 2),
        "first_dose_administered": round(sample_value("first_dose_administered"), 2),
        "second_dose_administered": round(sample_value("second_dose_administered"), 2),
        "total_doses_administered": round(sample_value("total_doses_administered"), 2),
        "covaxin_doses_administered": round(sample_value("covaxin_doses_administered"), 2),
        "covishield_doses_administered": round(sample_value("covishield_doses_administered"), 2),
        "sputnik_v_doses_administered": round(sample_value("sputnik_v_doses_administered"), 2),
        "18_44_years_doses_administered": round(
            sample_value("18_44_years_doses_administered"), 2
        ),
        "45_60_years_doses_administered": round(
            sample_value("45_60_years_doses_administered"), 2
        ),
        "60_years_doses_administered": round(
            sample_value("60_years_doses_administered"), 2
        ),
        "total_vaccination": round(sample_value("total_vaccination"), 2),
        "vaccination_ratio": round(sample_value("vaccination_ratio"), 4),
    }
