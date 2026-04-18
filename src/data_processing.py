import re
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd

from src.config import DATASET_CANDIDATES


def normalize_column_name(column_name: str) -> str:
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", column_name.strip().lower())
    return normalized.strip("_")


def find_dataset_path():
    for candidate in DATASET_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Dataset not found. Place covid_vaccine_statewise.csv in the data folder or project root."
    )


def load_dataset() -> pd.DataFrame:
    dataset_path = find_dataset_path()
    dataframe = pd.read_csv(dataset_path)
    dataframe.columns = [normalize_column_name(column) for column in dataframe.columns]
    return dataframe


def preprocess_dataset(dataframe: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    df = dataframe.copy()
    preprocessing_summary = {
        "rows_before": int(len(df)),
        "duplicates_removed": 0,
        "invalid_dates_removed": 0,
        "missing_values_before_fill": int(df.isna().sum().sum()),
    }

    df["updated_on"] = pd.to_datetime(df["updated_on"], dayfirst=True, errors="coerce")
    invalid_dates = int(df["updated_on"].isna().sum())
    preprocessing_summary["invalid_dates_removed"] = invalid_dates
    df = df.dropna(subset=["updated_on"]).copy()

    rows_after_date_cleanup = len(df)
    df = df.drop_duplicates().copy()
    preprocessing_summary["duplicates_removed"] = int(rows_after_date_cleanup - len(df))

    df["state"] = df["state"].astype(str).str.strip()

    numeric_columns = [column for column in df.columns if column not in {"state", "updated_on"}]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    medians = df[numeric_columns].median(numeric_only=True)
    df[numeric_columns] = df[numeric_columns].fillna(medians)

    df = df.sort_values(["state", "updated_on"]).reset_index(drop=True)

    start_date = df["updated_on"].min()
    df["days_since_start"] = (df["updated_on"] - start_date).dt.days.astype(int)
    df["year"] = df["updated_on"].dt.year
    df["month"] = df["updated_on"].dt.month
    df["day"] = df["updated_on"].dt.day
    df["total_vaccination"] = (
        df["first_dose_administered"] + df["second_dose_administered"]
    )
    df["vaccination_ratio"] = np.where(
        df["total_doses_administered"] > 0,
        df["total_individuals_vaccinated"] / df["total_doses_administered"],
        0.0,
    )
    df["vaccination_ratio"] = df["vaccination_ratio"].replace([np.inf, -np.inf], 0).clip(0, 1)

    preprocessing_summary["rows_after"] = int(len(df))
    preprocessing_summary["missing_values_after_fill"] = int(df.isna().sum().sum())
    return df, preprocessing_summary


def build_statewise_latest(dataframe: pd.DataFrame) -> pd.DataFrame:
    state_df = dataframe[dataframe["state"].str.lower() != "india"].copy()
    latest_state_df = (
        state_df.sort_values("updated_on")
        .groupby("state", as_index=False)
        .tail(1)
        .sort_values("state")
        .reset_index(drop=True)
    )
    return latest_state_df


def build_india_latest(dataframe: pd.DataFrame) -> pd.Series:
    india_df = dataframe[dataframe["state"].str.lower() == "india"].copy()
    if not india_df.empty:
        return india_df.sort_values("updated_on").iloc[-1]

    statewise_latest = build_statewise_latest(dataframe)
    synthetic_india = statewise_latest.select_dtypes(include=["number"]).sum(numeric_only=True)
    synthetic_india["state"] = "India"
    synthetic_india["updated_on"] = dataframe["updated_on"].max()
    return synthetic_india


def cap_outliers_iqr(
    dataframe: pd.DataFrame, columns: Iterable[str]
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    df = dataframe.copy()
    outlier_summary: Dict[str, Dict[str, float]] = {}

    for column in columns:
        if column not in df.columns:
            continue

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            outlier_summary[column] = {
                "lower_bound": float(q1 if pd.notna(q1) else 0),
                "upper_bound": float(q3 if pd.notna(q3) else 0),
                "outliers_capped": 0,
            }
            continue

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        mask = (df[column] < lower_bound) | (df[column] > upper_bound)
        outlier_summary[column] = {
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
            "outliers_capped": int(mask.sum()),
        }
        df[column] = df[column].clip(lower=lower_bound, upper=upper_bound)

    return df, outlier_summary
