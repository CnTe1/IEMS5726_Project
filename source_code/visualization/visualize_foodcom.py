"""Create EDA and modeling visualizations for the Food.com recipe project.

Run from the project root:
    python source_code/visualization/visualize_foodcom.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELING_DIR = PROJECT_ROOT / "data" / "modeling"
VISUALIZATION_DIR = PROJECT_ROOT / "data" / "visualization"
FIGURES_DIR = VISUALIZATION_DIR / "figures"
TABLES_DIR = VISUALIZATION_DIR / "tables"

PLOT_STYLE = "whitegrid"


def parse_json_list(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    parsed = json.loads(value)
    return parsed if isinstance(parsed, list) else []


def save_plot(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def plot_top_ingredients(recipes: pd.DataFrame, figures_dir: Path, tables_dir: Path, top_n: int = 25) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for values in recipes["normalized_ingredients_json"].apply(parse_json_list):
        counter.update(values)

    top = pd.DataFrame(counter.most_common(top_n), columns=["ingredient", "recipe_count"])
    top.to_csv(tables_dir / "top_ingredients.csv", index=False, encoding="utf-8")

    plt.figure(figsize=(10, 7))
    sns.barplot(data=top, y="ingredient", x="recipe_count", color="#4C78A8")
    plt.title("Top Ingredients by Recipe Count")
    plt.xlabel("Recipe count")
    plt.ylabel("Ingredient")
    save_plot(figures_dir / "top_ingredients.png")
    return top


def plot_cooking_time_distribution(recipes: pd.DataFrame, figures_dir: Path) -> None:
    clipped = recipes["minutes"].clip(upper=360)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), height_ratios=[3, 1])
    sns.histplot(clipped, binwidth=5, ax=axes[0], color="#59A14F")
    axes[0].set_title("Cooking Time Distribution")
    axes[0].set_xlabel("Minutes, clipped at 360")
    axes[0].set_ylabel("Recipe count")
    axes[0].set_xticks(range(0, 361, 30))
    axes[0].tick_params(axis="x", rotation=45)
    sns.boxplot(x=clipped, ax=axes[1], color="#8CD17D")
    axes[1].set_xlabel("Minutes, clipped at 360")
    axes[1].set_xticks(range(0, 361, 30))
    axes[1].tick_params(axis="x", rotation=45)
    save_plot(figures_dir / "cooking_time_distribution.png")

    plt.figure(figsize=(10, 5.5))
    sns.ecdfplot(data=recipes, x="minutes", color="#59A14F")
    plt.xlim(0, 360)
    plt.xticks(range(0, 361, 30), rotation=45)
    plt.title("Cooking Time Cumulative Distribution")
    plt.xlabel("Minutes, clipped view at 360")
    plt.ylabel("Recipe count")
    save_plot(figures_dir / "cooking_time_ecdf.png")


def plot_nutrition_distributions(recipes: pd.DataFrame, figures_dir: Path) -> None:
    fields = ["calories", "total_fat_pdv", "sugar_pdv", "sodium_pdv", "protein_pdv", "carbohydrates_pdv"]
    labels = ["Calories", "Total Fat %DV", "Sugar %DV", "Sodium %DV", "Protein %DV", "Carbohydrates %DV"]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, field, label in zip(axes.ravel(), fields, labels):
        values = recipes[field].dropna()
        upper = values.quantile(0.98)
        sns.histplot(values.clip(upper=upper), bins=80, ax=ax, color="#F28E2B")
        ax.set_title(label)
        ax.set_xlabel(f"{label}, clipped at 98th pct")
        ax.set_ylabel("Recipe count")
    plt.suptitle("Nutrition Field Distributions", y=1.02)
    save_plot(figures_dir / "nutrition_distributions.png")

    percentile_rows = []
    for field, label in zip(fields, labels):
        values = recipes[field].dropna()
        for percentile in [0.1, 0.25, 0.5, 0.75, 0.9, 0.95]:
            percentile_rows.append(
                {"field": label, "percentile": f"p{int(percentile * 100)}", "value": values.quantile(percentile)}
            )
    percentiles = pd.DataFrame(percentile_rows)
    plt.figure(figsize=(11, 6))
    sns.lineplot(data=percentiles, x="percentile", y="value", hue="field", marker="o")
    plt.title("Nutrition Percentile Profiles")
    plt.xlabel("Percentile")
    plt.ylabel("Value")
    plt.legend(title="Field", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(figures_dir / "nutrition_percentile_profiles.png")


def plot_rating_distribution(recipes: pd.DataFrame, figures_dir: Path) -> None:
    rated = recipes[recipes["rating_count"] > 0].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(rated["avg_rating"], binwidth=0.1, ax=axes[0], color="#E15759")
    axes[0].set_title("Average Rating Distribution")
    axes[0].set_xlabel("Average rating")
    axes[0].set_ylabel("Recipe count")
    axes[0].set_xticks([x / 2 for x in range(0, 11)])

    sns.histplot(rated["rating_count"].clip(upper=rated["rating_count"].quantile(0.99)), binwidth=1, ax=axes[1], color="#B07AA1")
    axes[1].set_title("Rating Count Distribution")
    axes[1].set_xlabel("Rating count, clipped at 99th pct")
    axes[1].set_ylabel("Recipe count")
    save_plot(figures_dir / "rating_distribution.png")


def plot_rating_by_time_bucket(recipes: pd.DataFrame, figures_dir: Path, tables_dir: Path) -> pd.DataFrame:
    rated = recipes[recipes["rating_count"] > 0].copy()
    bins = [0, 10, 20, 30, 45, 60, 90, 120, 180, 240, 360, float("inf")]
    labels = ["0-10", "11-20", "21-30", "31-45", "46-60", "61-90", "91-120", "121-180", "181-240", "241-360", "360+"]
    rated["time_bucket"] = pd.cut(rated["minutes"], bins=bins, labels=labels, include_lowest=True)
    summary = (
        rated.groupby("time_bucket", observed=True)
        .agg(avg_rating=("avg_rating", "mean"), recipe_count=("recipe_id", "size"))
        .reset_index()
    )
    summary.to_csv(tables_dir / "rating_by_time_bucket.csv", index=False, encoding="utf-8")

    plt.figure(figsize=(11, 5.5))
    sns.barplot(data=summary, x="time_bucket", y="avg_rating", color="#76B7B2")
    plt.ylim(0, 5)
    plt.title("Average Rating by Cooking Time Bucket")
    plt.xlabel("Cooking time bucket, minutes")
    plt.ylabel("Average rating")
    plt.xticks(rotation=35, ha="right")
    save_plot(figures_dir / "rating_by_time_bucket.png")
    return summary


def plot_ingredient_cooccurrence(recipes: pd.DataFrame, figures_dir: Path, tables_dir: Path, top_n: int = 25) -> pd.DataFrame:
    ingredient_counter: Counter[str] = Counter()
    ingredient_lists = recipes["normalized_ingredients_json"].apply(parse_json_list).tolist()
    for values in ingredient_lists:
        ingredient_counter.update(set(values))
    top_ingredients = {ingredient for ingredient, _ in ingredient_counter.most_common(top_n)}

    pair_counter: Counter[tuple[str, str]] = Counter()
    for values in ingredient_lists:
        filtered = sorted(set(values) & top_ingredients)
        pair_counter.update(combinations(filtered, 2))

    matrix = pd.DataFrame(0, index=sorted(top_ingredients), columns=sorted(top_ingredients), dtype=int)
    edges = []
    for (a, b), count in pair_counter.items():
        matrix.loc[a, b] = count
        matrix.loc[b, a] = count
        edges.append({"ingredient_a": a, "ingredient_b": b, "cooccurrence_count": count})

    matrix.to_csv(tables_dir / "ingredient_cooccurrence_matrix.csv", encoding="utf-8")
    pd.DataFrame(edges).sort_values("cooccurrence_count", ascending=False).to_csv(
        tables_dir / "ingredient_cooccurrence_edges.csv", index=False, encoding="utf-8"
    )

    plt.figure(figsize=(11, 9))
    sns.heatmap(matrix, cmap="YlGnBu", linewidths=0.2, linecolor="white")
    plt.title("Ingredient Co-occurrence Heatmap")
    plt.xlabel("Ingredient")
    plt.ylabel("Ingredient")
    save_plot(figures_dir / "ingredient_cooccurrence_heatmap.png")

    graph = nx.Graph()
    for edge in sorted(edges, key=lambda item: item["cooccurrence_count"], reverse=True)[:45]:
        graph.add_edge(edge["ingredient_a"], edge["ingredient_b"], weight=edge["cooccurrence_count"])

    plt.figure(figsize=(11, 8))
    positions = nx.spring_layout(graph, seed=42, k=0.55)
    weights = [graph[u][v]["weight"] for u, v in graph.edges()]
    max_weight = max(weights) if weights else 1
    widths = [0.5 + 4 * weight / max_weight for weight in weights]
    nx.draw_networkx_nodes(graph, positions, node_size=700, node_color="#9C755F", alpha=0.9)
    nx.draw_networkx_edges(graph, positions, width=widths, edge_color="#BAB0AC", alpha=0.75)
    nx.draw_networkx_labels(graph, positions, font_size=8)
    plt.title("Ingredient Co-occurrence Network")
    plt.axis("off")
    save_plot(figures_dir / "ingredient_cooccurrence_network.png")
    return matrix


def plot_tag_distribution(recipes: pd.DataFrame, figures_dir: Path, tables_dir: Path, top_n: int = 25) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for values in recipes["tags_json"].apply(parse_json_list):
        counter.update(values)
    top = pd.DataFrame(counter.most_common(top_n), columns=["tag", "recipe_count"])
    top.to_csv(tables_dir / "top_tags.csv", index=False, encoding="utf-8")

    plt.figure(figsize=(10, 7))
    sns.barplot(data=top, y="tag", x="recipe_count", color="#EDC948")
    plt.title("Top Food.com Tags")
    plt.xlabel("Recipe count")
    plt.ylabel("Tag")
    save_plot(figures_dir / "tag_distribution.png")
    return top


def plot_model_metrics(modeling_dir: Path, figures_dir: Path, tables_dir: Path) -> dict[str, Any]:
    metrics = json.loads((modeling_dir / "modeling_metrics.json").read_text(encoding="utf-8"))
    eval_df = pd.read_csv(modeling_dir / "retrieval_generation_eval.csv")

    retrieval_metrics = pd.DataFrame(
        [
            {"metric": "hit@1", "value": metrics["retrieval"]["hit_at_1"]},
            {"metric": "hit@5", "value": metrics["retrieval"]["hit_at_5"]},
            {"metric": "hit@10", "value": metrics["retrieval"]["hit_at_10"]},
        ]
    )
    retrieval_metrics.to_csv(tables_dir / "retrieval_metrics.csv", index=False, encoding="utf-8")
    plt.figure(figsize=(7, 5))
    sns.barplot(data=retrieval_metrics, x="metric", y="value", color="#4E79A7")
    plt.ylim(0, 1)
    plt.title("Retrieval Precision Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Score")
    save_plot(figures_dir / "retrieval_metrics.png")

    generation_metrics = pd.DataFrame(
        [
            {
                "metric": "Ingredient coverage",
                "value": metrics["generation_baseline"]["mean_ingredient_coverage"],
            },
            {
                "metric": "Extra ingredient rate",
                "value": metrics["generation_baseline"]["mean_extra_suggested_ingredient_rate"],
            },
            {
                "metric": "ROUGE-L F1",
                "value": metrics["generation_baseline"]["mean_rouge_l_f1"],
            },
        ]
    )
    generation_metrics.to_csv(tables_dir / "generation_metrics.csv", index=False, encoding="utf-8")
    plt.figure(figsize=(8, 5))
    sns.barplot(data=generation_metrics, x="metric", y="value", color="#F28E2B")
    plt.ylim(0, 1)
    plt.title("Generation Baseline Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Score")
    save_plot(figures_dir / "generation_metrics.png")

    grouped = (
        eval_df.groupby("hit_at_1")
        .agg(
            ingredient_coverage=("ingredient_coverage", "mean"),
            extra_ingredient_rate=("extra_suggested_ingredient_rate", "mean"),
            rouge_l_f1=("rouge_l_f1", "mean"),
        )
        .reset_index()
    )
    grouped["retrieval_group"] = grouped["hit_at_1"].map({0: "missed@1", 1: "hit@1"})
    grouped_melted = grouped.melt(
        id_vars=["retrieval_group"],
        value_vars=["ingredient_coverage", "extra_ingredient_rate", "rouge_l_f1"],
        var_name="metric",
        value_name="value",
    )
    grouped_melted.to_csv(tables_dir / "generation_metrics_by_hit_at_1.csv", index=False, encoding="utf-8")
    plt.figure(figsize=(10, 5.5))
    sns.barplot(data=grouped_melted, x="metric", y="value", hue="retrieval_group")
    plt.ylim(0, 1)
    plt.title("Generation Metrics Split by Retrieval Hit@1")
    plt.xlabel("Metric")
    plt.ylabel("Score")
    plt.legend(title="Retrieval group")
    save_plot(figures_dir / "generation_metrics_by_hit_at_1.png")

    distribution_fields = [
        ("top_final_score", "Final retrieval score"),
        ("top_ingredient_overlap", "Ingredient overlap"),
        ("top_tfidf_similarity", "TF-IDF similarity"),
        ("ingredient_coverage", "Ingredient coverage"),
        ("extra_suggested_ingredient_rate", "Extra suggested ingredient rate"),
        ("rouge_l_f1", "ROUGE-L F1"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, (field, label) in zip(axes.ravel(), distribution_fields):
        sns.histplot(eval_df[field], bins=40, ax=ax, color="#4E79A7")
        ax.set_title(label)
        ax.set_xlabel("Score")
        ax.set_ylabel("Sample count")
        ax.set_xlim(0, 1 if field != "top_final_score" else max(0.7, eval_df[field].max() * 1.05))
    plt.suptitle("Per-sample Modeling Metric Distributions", y=1.02)
    save_plot(figures_dir / "model_metric_distributions.png")

    percentile_rows = []
    for field, label in distribution_fields:
        values = eval_df[field]
        for percentile in [0.1, 0.25, 0.5, 0.75, 0.9]:
            percentile_rows.append(
                {"metric": label, "percentile": f"p{int(percentile * 100)}", "value": values.quantile(percentile)}
            )
    model_metric_percentiles = pd.DataFrame(percentile_rows)
    model_metric_percentiles.to_csv(tables_dir / "model_metric_percentiles.csv", index=False, encoding="utf-8")
    plt.figure(figsize=(11, 6))
    sns.lineplot(data=model_metric_percentiles, x="percentile", y="value", hue="metric", marker="o")
    plt.ylim(0, 1)
    plt.title("Model Metric Percentile Profiles")
    plt.xlabel("Percentile")
    plt.ylabel("Score")
    plt.legend(title="Metric", bbox_to_anchor=(1.02, 1), loc="upper left")
    save_plot(figures_dir / "model_metric_percentiles.png")

    return metrics


def write_visualization_summary(
    recipes: pd.DataFrame,
    top_ingredients: pd.DataFrame,
    top_tags: pd.DataFrame,
    metrics: dict[str, Any],
    output_dir: Path,
    figures_dir: Path,
    tables_dir: Path,
) -> None:
    summary = {
        "recipe_count": int(len(recipes)),
        "median_minutes": float(recipes["minutes"].median()),
        "median_calories": float(recipes["calories"].median()),
        "rated_recipe_count": int((recipes["rating_count"] > 0).sum()),
        "top_5_ingredients": top_ingredients.head(5).to_dict(orient="records"),
        "top_5_tags": top_tags.head(5).to_dict(orient="records"),
        "modeling_metrics": metrics,
        "figure_outputs": sorted(str(path.relative_to(PROJECT_ROOT)).replace("\\", "/") for path in figures_dir.glob("*.png")),
        "table_outputs": sorted(str(path.relative_to(PROJECT_ROOT)).replace("\\", "/") for path in tables_dir.glob("*.csv")),
    }
    (output_dir / "visualization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--modeling-dir", type=Path, default=MODELING_DIR)
    parser.add_argument("--output-dir", type=Path, default=VISUALIZATION_DIR)
    args = parser.parse_args()

    output_dir = args.output_dir
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"

    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style=PLOT_STYLE)

    recipes = pd.read_csv(args.processed_dir / "recipes_clean.csv")

    top_ingredients = plot_top_ingredients(recipes, figures_dir, tables_dir)
    plot_cooking_time_distribution(recipes, figures_dir)
    plot_nutrition_distributions(recipes, figures_dir)
    plot_rating_distribution(recipes, figures_dir)
    plot_rating_by_time_bucket(recipes, figures_dir, tables_dir)
    plot_ingredient_cooccurrence(recipes, figures_dir, tables_dir)
    top_tags = plot_tag_distribution(recipes, figures_dir, tables_dir)
    metrics = plot_model_metrics(args.modeling_dir, figures_dir, tables_dir)
    write_visualization_summary(recipes, top_ingredients, top_tags, metrics, output_dir, figures_dir, tables_dir)

    print(f"Figures written to: {figures_dir}")
    print(f"Tables written to: {tables_dir}")
    print(f"Summary written to: {output_dir / 'visualization_summary.json'}")


if __name__ == "__main__":
    main()
