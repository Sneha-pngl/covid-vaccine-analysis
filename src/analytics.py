import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import MODEL_COMPARISON_PLOT, PLOT_FILENAMES
from src.data_processing import build_india_latest, build_statewise_latest


sns.set_theme(style="whitegrid")


def build_dataset_description(dataframe: pd.DataFrame) -> Dict[str, object]:
    return {
        "rows": int(len(dataframe)),
        "columns": int(len(dataframe.columns)),
        "states": int(dataframe[dataframe["state"].str.lower() != "india"]["state"].nunique()),
        "start_date": dataframe["updated_on"].min().strftime("%Y-%m-%d"),
        "end_date": dataframe["updated_on"].max().strftime("%Y-%m-%d"),
    }


def build_descriptive_statistics(
    dataframe: pd.DataFrame, selected_columns: Iterable[str]
) -> Dict[str, Dict[str, object]]:
    available_columns = [column for column in selected_columns if column in dataframe.columns]
    statistics: Dict[str, Dict[str, object]] = {}
    for column in available_columns:
        mode_series = dataframe[column].mode(dropna=True)
        statistics[column] = {
            "mean": round(float(dataframe[column].mean()), 2),
            "median": round(float(dataframe[column].median()), 2),
            "mode": round(float(mode_series.iloc[0]), 2) if not mode_series.empty else None,
            "variance": round(float(dataframe[column].var()), 2),
            "standard_deviation": round(float(dataframe[column].std()), 2),
        }

    statistics["describe"] = json.loads(
        dataframe[available_columns].describe().round(2).to_json()
    )
    return statistics


def build_analytics_payload(dataframe: pd.DataFrame) -> Dict[str, object]:
    statewise_latest = build_statewise_latest(dataframe)
    india_latest = build_india_latest(dataframe)
    india_time_series = dataframe[dataframe["state"].str.lower() == "india"].copy()
    if india_time_series.empty:
        india_time_series = (
            dataframe.groupby("updated_on", as_index=False)["total_individuals_vaccinated"]
            .sum()
            .assign(state="India")
        )

    first_dose_statewise = (
        statewise_latest[["state", "first_dose_administered"]]
        .sort_values("first_dose_administered", ascending=False)
        .rename(columns={"first_dose_administered": "value"})
    )
    second_dose_statewise = (
        statewise_latest[["state", "second_dose_administered"]]
        .sort_values("second_dose_administered", ascending=False)
        .rename(columns={"second_dose_administered": "value"})
    )

    return {
        "dataset_description": build_dataset_description(dataframe),
        "first_dose_statewise": _records_from_frame(first_dose_statewise),
        "second_dose_statewise": _records_from_frame(second_dose_statewise),
        "male_vaccinated": int(india_latest.get("male_individuals_vaccinated", 0)),
        "female_vaccinated": int(india_latest.get("female_individuals_vaccinated", 0)),
        "time_series": [
            {
                "updated_on": row["updated_on"].strftime("%Y-%m-%d"),
                "total_individuals_vaccinated": int(row["total_individuals_vaccinated"]),
            }
            for _, row in india_time_series.sort_values("updated_on").iterrows()
        ],
        "available_states": sorted(statewise_latest["state"].unique().tolist()),
    }


def save_visualizations(dataframe: pd.DataFrame, plots_dir: Path) -> Dict[str, str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    statewise_latest = build_statewise_latest(dataframe)
    india_latest = build_india_latest(dataframe)
    india_series = dataframe[dataframe["state"].str.lower() == "india"].copy()
    if india_series.empty:
        india_series = (
            dataframe.groupby("updated_on", as_index=False)["total_individuals_vaccinated"].sum()
        )

    top_first = statewise_latest.nlargest(15, "first_dose_administered")
    top_second = statewise_latest.nlargest(15, "second_dose_administered")

    _save_bar_plot(
        top_first,
        x="state",
        y="first_dose_administered",
        title="Top States by First Dose Vaccination",
        y_label="First Dose Administered",
        output_path=plots_dir / "first_dose_statewise.png",
        color="#2563eb",
    )
    _save_bar_plot(
        top_second,
        x="state",
        y="second_dose_administered",
        title="Top States by Second Dose Vaccination",
        y_label="Second Dose Administered",
        output_path=plots_dir / "second_dose_statewise.png",
        color="#0f766e",
    )

    gender_values = [
        max(float(india_latest.get("male_individuals_vaccinated", 0)), 0),
        max(float(india_latest.get("female_individuals_vaccinated", 0)), 0),
    ]
    if sum(gender_values) == 0:
        gender_values = [1, 1]

    plt.figure(figsize=(6, 6))
    plt.pie(
        gender_values,
        labels=["Male", "Female"],
        autopct="%1.1f%%",
        colors=["#1d4ed8", "#ea580c"],
        startangle=90,
    )
    plt.title("Male vs Female Vaccination")
    plt.tight_layout()
    plt.savefig(plots_dir / "gender_pie.png", dpi=180)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.plot(
        india_series["updated_on"],
        india_series["total_individuals_vaccinated"],
        color="#7c3aed",
        linewidth=2.4,
    )
    plt.title("Vaccination Trend Over Time")
    plt.xlabel("Updated On")
    plt.ylabel("Total Individuals Vaccinated")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(plots_dir / "vaccination_trend.png", dpi=180)
    plt.close()

    heatmap_columns = [
        "total_doses_administered",
        "first_dose_administered",
        "second_dose_administered",
        "male_individuals_vaccinated",
        "female_individuals_vaccinated",
        "total_individuals_vaccinated",
        "vaccination_ratio",
    ]
    existing_heatmap_columns = [column for column in heatmap_columns if column in dataframe.columns]
    plt.figure(figsize=(9, 6))
    sns.heatmap(
        dataframe[existing_heatmap_columns].corr(numeric_only=True),
        annot=True,
        cmap="Blues",
        fmt=".2f",
    )
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(plots_dir / "correlation_heatmap.png", dpi=180)
    plt.close()

    return PLOT_FILENAMES.copy()


def save_model_comparison_plot(comparison_df: pd.DataFrame) -> str:
    MODEL_COMPARISON_PLOT.parent.mkdir(parents=True, exist_ok=True)

    melted_df = comparison_df.melt(
        id_vars="model_name",
        value_vars=["rmse", "mae", "r2_score"],
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted_df, x="model_name", y="value", hue="metric", palette="crest")
    plt.title("Model Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(MODEL_COMPARISON_PLOT, dpi=180)
    plt.close()
    return PLOT_FILENAMES["model_comparison"]


def _records_from_frame(dataframe: pd.DataFrame) -> List[Dict[str, object]]:
    records = []
    for _, row in dataframe.iterrows():
        records.append(
            {
                "state": row["state"],
                "value": int(row["value"]),
            }
        )
    return records


def _save_bar_plot(
    dataframe: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    y_label: str,
    output_path: Path,
    color: str,
) -> None:
    plt.figure(figsize=(12, 6))
    sns.barplot(data=dataframe, x=x, y=y, color=color)
    plt.title(title)
    plt.xlabel("State")
    plt.ylabel(y_label)
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
