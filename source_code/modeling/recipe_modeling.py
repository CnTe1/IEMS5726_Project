"""Build Food.com recipe retrieval and generation baselines.

Run from the project root:
    python source_code/modeling/recipe_modeling.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPRESENTATION_DIR = PROCESSED_DIR / "representations"
MODELING_DIR = PROJECT_ROOT / "data" / "modeling"

INGREDIENT_ALIASES = {
    "scallions": "green onion",
    "scallion": "green onion",
    "green onions": "green onion",
    "spring onions": "green onion",
    "spring onion": "green onion",
    "cilantro": "coriander",
    "caster sugar": "superfine sugar",
    "confectioners sugar": "powdered sugar",
    "icing sugar": "powdered sugar",
    "chilli powder": "chili powder",
    "chillies": "chili",
    "chilies": "chili",
    "garbanzo beans": "chickpeas",
    "garbanzo bean": "chickpeas",
    "chick peas": "chickpeas",
    "bell peppers": "bell pepper",
    "red bell peppers": "red bell pepper",
    "green bell peppers": "green bell pepper",
    "yellow bell peppers": "yellow bell pepper",
}


def normalize_ingredient(value: str) -> str:
    text = str(value).lower().strip()
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z0-9\s-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if text in INGREDIENT_ALIASES:
        return INGREDIENT_ALIASES[text]

    words = text.split()
    if len(words) == 1 and words[0].endswith("ies") and len(words[0]) > 4:
        text = words[0][:-3] + "y"
    elif len(words) == 1 and words[0].endswith("es") and len(words[0]) > 4:
        text = words[0][:-2]
    elif len(words) == 1 and words[0].endswith("s") and not words[0].endswith("ss") and len(words[0]) > 3:
        text = words[0][:-1]

    return INGREDIENT_ALIASES.get(text, text)


def parse_json_list(value: Any) -> list[str]:
    if pd.isna(value):
        return []
    parsed = json.loads(value)
    return parsed if isinstance(parsed, list) else []


def rouge_l_f1(reference: str, candidate: str) -> float:
    ref = reference.split()
    cand = candidate.split()
    if not ref or not cand:
        return 0.0
    previous = [0] * (len(cand) + 1)
    for ref_token in ref:
        current = [0]
        for j, cand_token in enumerate(cand, start=1):
            if ref_token == cand_token:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    lcs = previous[-1]
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


@dataclass
class RetrievalResult:
    row_index: int
    recipe_id: int
    name: str
    final_score: float
    ingredient_overlap: float
    tfidf_similarity: float
    rating_quality: float
    avg_rating: float
    rating_count: int
    matched_ingredients: list[str]
    missing_input_ingredients: list[str]


class RecipeRetriever:
    def __init__(self, processed_dir: Path = PROCESSED_DIR) -> None:
        self.processed_dir = processed_dir
        representation_dir = processed_dir / "representations"

        self.recipes = pd.read_csv(processed_dir / "recipes_clean.csv")
        self.ingredient_matrix = sparse.load_npz(representation_dir / "recipe_ingredient_matrix.npz").tocsr()
        self.tfidf_matrix = sparse.load_npz(representation_dir / "recipe_tfidf_matrix.npz").tocsr()
        self.mlb = joblib.load(representation_dir / "ingredient_multilabel_binarizer.joblib")
        self.tfidf = joblib.load(representation_dir / "tfidf_vectorizer.joblib")

        self.recipe_ingredients = self.recipes["normalized_ingredients_json"].apply(parse_json_list).tolist()
        self.recipe_ingredient_sets = [set(values) for values in self.recipe_ingredients]
        self.recipe_sizes = np.asarray(self.ingredient_matrix.sum(axis=1)).ravel()

        rating_count = self.recipes["rating_count"].to_numpy(dtype=float)
        max_log_count = max(float(np.log1p(rating_count).max()), 1.0)
        self.rating_quality = (
            (self.recipes["avg_rating"].to_numpy(dtype=float) / 5.0)
            * (np.log1p(rating_count) / max_log_count)
        )

    def normalize_query(self, ingredients: list[str]) -> list[str]:
        seen: set[str] = set()
        normalized: list[str] = []
        vocabulary = set(self.mlb.classes_)
        for ingredient in ingredients:
            item = normalize_ingredient(ingredient)
            if item and item in vocabulary and item not in seen:
                normalized.append(item)
                seen.add(item)
        return normalized

    def retrieve(
        self,
        ingredients: list[str],
        top_k: int = 10,
        exclude_recipe_id: int | None = None,
    ) -> list[RetrievalResult]:
        query_ingredients = self.normalize_query(ingredients)
        if not query_ingredients:
            raise ValueError("No query ingredients are present in the ingredient vocabulary.")

        query_set = set(query_ingredients)
        query_matrix = self.mlb.transform([query_ingredients]).astype("int8")
        intersection = self.ingredient_matrix.dot(query_matrix.T).toarray().ravel()
        union = self.recipe_sizes + len(query_ingredients) - intersection
        ingredient_overlap = np.divide(intersection, union, out=np.zeros_like(union, dtype=float), where=union > 0)

        query_text = " ".join(query_ingredients)
        query_tfidf = self.tfidf.transform([query_text])
        tfidf_similarity = self.tfidf_matrix.dot(query_tfidf.T).toarray().ravel()

        final_score = (
            0.55 * ingredient_overlap
            + 0.30 * tfidf_similarity
            + 0.15 * self.rating_quality
        )

        if exclude_recipe_id is not None:
            final_score = final_score.copy()
            final_score[self.recipes["recipe_id"].to_numpy() == exclude_recipe_id] = -1.0

        candidate_count = min(max(top_k * 5, top_k), len(final_score))
        candidate_indexes = np.argpartition(-final_score, candidate_count - 1)[:candidate_count]
        sorted_indexes = candidate_indexes[np.argsort(-final_score[candidate_indexes])][:top_k]

        results: list[RetrievalResult] = []
        for idx in sorted_indexes:
            recipe_set = self.recipe_ingredient_sets[int(idx)]
            matched = sorted(query_set & recipe_set)
            missing = sorted(query_set - recipe_set)
            row = self.recipes.iloc[int(idx)]
            results.append(
                RetrievalResult(
                    row_index=int(idx),
                    recipe_id=int(row["recipe_id"]),
                    name=str(row["name"]),
                    final_score=float(final_score[idx]),
                    ingredient_overlap=float(ingredient_overlap[idx]),
                    tfidf_similarity=float(tfidf_similarity[idx]),
                    rating_quality=float(self.rating_quality[idx]),
                    avg_rating=float(row["avg_rating"]),
                    rating_count=int(row["rating_count"]),
                    matched_ingredients=matched,
                    missing_input_ingredients=missing,
                )
            )
        return results


def generate_recipe_from_retrieval(
    recipes: pd.DataFrame,
    retrieval_result: RetrievalResult,
    input_ingredients: list[str],
) -> dict[str, Any]:
    row = recipes.iloc[retrieval_result.row_index]
    recipe_ingredients = parse_json_list(row["normalized_ingredients_json"])
    steps = parse_json_list(row["steps_json"])
    input_normalized = [normalize_ingredient(value) for value in input_ingredients]
    input_set = set(input_normalized)

    generated_ingredients = []
    for ingredient in recipe_ingredients:
        source = "user_input" if ingredient in input_set else "suggested_extra"
        generated_ingredients.append({"name": ingredient, "source": source})

    title = f"{row['name']} inspired by your ingredients"
    return {
        "title": title,
        "source_recipe_id": int(row["recipe_id"]),
        "source_recipe_name": str(row["name"]),
        "minutes": int(row["minutes"]),
        "ingredients": generated_ingredients,
        "steps": steps,
        "nutrition": {
            "calories": float(row["calories"]),
            "protein_pdv": float(row["protein_pdv"]),
            "total_fat_pdv": float(row["total_fat_pdv"]),
            "carbohydrates_pdv": float(row["carbohydrates_pdv"]),
        },
        "retrieval": {
            "final_score": retrieval_result.final_score,
            "ingredient_overlap": retrieval_result.ingredient_overlap,
            "tfidf_similarity": retrieval_result.tfidf_similarity,
            "avg_rating": retrieval_result.avg_rating,
            "rating_count": retrieval_result.rating_count,
            "matched_ingredients": retrieval_result.matched_ingredients,
            "missing_input_ingredients": retrieval_result.missing_input_ingredients,
        },
    }


def validate_generated_recipe(generated: dict[str, Any], input_ingredients: list[str]) -> dict[str, Any]:
    input_set = {normalize_ingredient(value) for value in input_ingredients}
    generated_set = {item["name"] for item in generated["ingredients"]}
    covered = sorted(input_set & generated_set)
    missing = sorted(input_set - generated_set)
    extra = sorted(generated_set - input_set)
    extra_suggested_ingredient_rate = len(extra) / max(len(generated_set), 1)

    return {
        "input_ingredient_count": len(input_set),
        "generated_ingredient_count": len(generated_set),
        "covered_input_ingredients": covered,
        "missing_input_ingredients": missing,
        "extra_suggested_ingredients": extra,
        "ingredient_coverage": len(covered) / max(len(input_set), 1),
        "extra_suggested_ingredient_rate": extra_suggested_ingredient_rate,
        "hallucinated_ingredient_rate": extra_suggested_ingredient_rate,
        "has_steps": bool(generated.get("steps")),
        "step_count": len(generated.get("steps", [])),
    }


def build_generation_splits(recipes: pd.DataFrame, output_dir: Path, seed: int = 42) -> None:
    generation_dir = output_dir / "generation_data"
    generation_dir.mkdir(parents=True, exist_ok=True)

    indexes = list(range(len(recipes)))
    rng = random.Random(seed)
    rng.shuffle(indexes)

    train_end = int(len(indexes) * 0.8)
    val_end = int(len(indexes) * 0.9)
    splits = {
        "train": indexes[:train_end],
        "validation": indexes[train_end:val_end],
        "test": indexes[val_end:],
    }

    for split, split_indexes in splits.items():
        path = generation_dir / f"{split}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for idx in split_indexes:
                row = recipes.iloc[idx]
                ingredients = parse_json_list(row["normalized_ingredients_json"])
                input_text = (
                    "generate recipe | ingredients: "
                    + ", ".join(ingredients)
                    + f" | max_time: {int(row['minutes'])}"
                )
                target_text = "title: " + str(row["name"]) + " | steps: " + " ".join(parse_json_list(row["steps_json"]))
                record = {
                    "recipe_id": int(row["recipe_id"]),
                    "input": input_text,
                    "target": target_text,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")


def evaluate_modeling(retriever: RecipeRetriever, output_dir: Path, sample_size: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    candidate_indexes = [
        idx
        for idx, values in enumerate(retriever.recipe_ingredients)
        if len(values) >= 4
    ]
    eval_indexes = rng.sample(candidate_indexes, min(sample_size, len(candidate_indexes)))

    rows: list[dict[str, Any]] = []
    generated_examples: list[dict[str, Any]] = []

    for idx in eval_indexes:
        source_row = retriever.recipes.iloc[idx]
        full_ingredients = retriever.recipe_ingredients[idx]
        query_size = max(2, min(5, math.ceil(len(full_ingredients) * 0.55)))
        query_ingredients = rng.sample(full_ingredients, query_size)

        results = retriever.retrieve(query_ingredients, top_k=10)
        top = results[0]
        top_ids = [result.recipe_id for result in results]
        generated = generate_recipe_from_retrieval(retriever.recipes, top, query_ingredients)
        validation = validate_generated_recipe(generated, query_ingredients)

        reference_steps = " ".join(parse_json_list(source_row["steps_json"]))
        generated_steps = " ".join(generated["steps"])
        rouge_l = rouge_l_f1(reference_steps, generated_steps)

        rows.append(
            {
                "source_recipe_id": int(source_row["recipe_id"]),
                "query_ingredients": json.dumps(query_ingredients, ensure_ascii=False),
                "top_recipe_id": top.recipe_id,
                "hit_at_1": int(top.recipe_id == int(source_row["recipe_id"])),
                "hit_at_5": int(int(source_row["recipe_id"]) in top_ids[:5]),
                "hit_at_10": int(int(source_row["recipe_id"]) in top_ids[:10]),
                "top_final_score": top.final_score,
                "top_ingredient_overlap": top.ingredient_overlap,
                "top_tfidf_similarity": top.tfidf_similarity,
                "top_avg_rating": top.avg_rating,
                "ingredient_coverage": validation["ingredient_coverage"],
                "extra_suggested_ingredient_rate": validation["extra_suggested_ingredient_rate"],
                "hallucinated_ingredient_rate": validation["hallucinated_ingredient_rate"],
                "rouge_l_f1": rouge_l,
            }
        )

        if len(generated_examples) < 10:
            generated_examples.append(
                {
                    "query_ingredients": query_ingredients,
                    "generated_recipe": generated,
                    "validation": validation,
                }
            )

    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(output_dir / "retrieval_generation_eval.csv", index=False, encoding="utf-8")
    (output_dir / "generated_recipe_examples.json").write_text(
        json.dumps(generated_examples, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    non_hit_df = eval_df[eval_df["hit_at_1"] == 0]
    hit_df = eval_df[eval_df["hit_at_1"] == 1]

    def generation_metrics(frame: pd.DataFrame) -> dict[str, float | int | None]:
        if frame.empty:
            return {
                "sample_size": 0,
                "mean_ingredient_coverage": None,
                "mean_extra_suggested_ingredient_rate": None,
                "mean_hallucinated_ingredient_rate": None,
                "mean_rouge_l_f1": None,
            }
        return {
            "sample_size": int(len(frame)),
            "mean_ingredient_coverage": float(frame["ingredient_coverage"].mean()),
            "mean_extra_suggested_ingredient_rate": float(frame["extra_suggested_ingredient_rate"].mean()),
            "mean_hallucinated_ingredient_rate": float(frame["hallucinated_ingredient_rate"].mean()),
            "mean_rouge_l_f1": float(frame["rouge_l_f1"].mean()),
        }

    metrics = {
        "sample_size": int(len(eval_df)),
        "retrieval": {
            "hit_at_1": float(eval_df["hit_at_1"].mean()),
            "hit_at_5": float(eval_df["hit_at_5"].mean()),
            "hit_at_10": float(eval_df["hit_at_10"].mean()),
            "mean_top_final_score": float(eval_df["top_final_score"].mean()),
            "mean_ingredient_overlap": float(eval_df["top_ingredient_overlap"].mean()),
            "mean_tfidf_similarity": float(eval_df["top_tfidf_similarity"].mean()),
        },
        "generation_baseline": generation_metrics(eval_df),
        "generation_baseline_when_retrieval_hit_at_1": generation_metrics(hit_df),
        "generation_baseline_when_retrieval_missed_at_1": generation_metrics(non_hit_df),
        "metric_notes": {
            "extra_suggested_ingredient_rate": (
                "Share of generated ingredient list not present in the user query. "
                "For this retrieval baseline, these are better interpreted as suggested missing ingredients."
            ),
            "hallucinated_ingredient_rate": (
                "Kept for project TODO compatibility. In the current retrieval baseline it equals "
                "extra_suggested_ingredient_rate, not a verified unsafe hallucination metric."
            ),
            "rouge_l_f1": (
                "Longest-common-subsequence F1 between generated steps and the held-out source recipe steps. "
                "This is inflated when retrieval returns the exact source recipe at rank 1."
            ),
        },
    }
    (output_dir / "modeling_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metrics


def write_demo_query(retriever: RecipeRetriever, output_dir: Path) -> None:
    query = ["chicken", "tomato", "onion", "rice"]
    results = retriever.retrieve(query, top_k=5)
    generated = generate_recipe_from_retrieval(retriever.recipes, results[0], query)
    validation = validate_generated_recipe(generated, query)
    demo = {
        "query_ingredients": query,
        "top_retrieval_results": [result.__dict__ for result in results],
        "generated_recipe": generated,
        "validation": validation,
    }
    (output_dir / "demo_query_result.json").write_text(
        json.dumps(demo, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--output-dir", type=Path, default=MODELING_DIR)
    parser.add_argument("--eval-sample-size", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    retriever = RecipeRetriever(args.processed_dir)
    build_generation_splits(retriever.recipes, args.output_dir, args.seed)
    metrics = evaluate_modeling(retriever, args.output_dir, args.eval_sample_size, args.seed)
    write_demo_query(retriever, args.output_dir)

    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Modeling outputs written to: {args.output_dir}")


if __name__ == "__main__":
    main()
