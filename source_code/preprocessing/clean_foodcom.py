"""Clean Food.com recipe data and build basic modeling representations.

Run from the project root:
    python source_code/preprocessing/clean_foodcom.py
"""

from __future__ import annotations

import argparse
import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.preprocessing import MultiLabelBinarizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPRESENTATION_DIR = PROCESSED_DIR / "representations"

NUTRITION_COLUMNS = [
    "calories",
    "total_fat_pdv",
    "sugar_pdv",
    "sodium_pdv",
    "protein_pdv",
    "saturated_fat_pdv",
    "carbohydrates_pdv",
]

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


def parse_list(value: Any) -> list[Any]:
    """Parse Food.com list-like strings into Python lists."""
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        return []
    return parsed if isinstance(parsed, list) else []


def normalize_ingredient(value: Any) -> str:
    """Normalize one ingredient name for matching and vocabulary building."""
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


def unique_keep_order(values: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value and value not in seen:
            seen.add(value)
            result.append(value)
    return result


def to_json_list(values: list[Any]) -> str:
    return json.dumps(values, ensure_ascii=False)


def build_recipe_ratings(interactions_path: Path) -> pd.DataFrame:
    interactions = pd.read_csv(interactions_path)
    interactions["review"] = interactions["review"].fillna("").astype(str)

    ratings = (
        interactions.groupby("recipe_id")
        .agg(
            avg_rating=("rating", "mean"),
            rating_count=("rating", "size"),
            review_count=("review", lambda s: int((s.str.strip() != "").sum())),
            first_review_date=("date", "min"),
            last_review_date=("date", "max"),
        )
        .reset_index()
    )
    ratings["avg_rating"] = ratings["avg_rating"].round(4)
    return ratings


def clean_recipes(recipes_path: Path, ratings: pd.DataFrame) -> pd.DataFrame:
    recipes = pd.read_csv(recipes_path)
    original_count = len(recipes)

    recipes = recipes.rename(columns={"id": "recipe_id"})
    recipes["name"] = recipes["name"].fillna("").astype(str).str.strip()
    recipes["description"] = recipes["description"].fillna("").astype(str).str.strip()

    recipes["ingredients_list"] = recipes["ingredients"].apply(parse_list)
    recipes["steps_list"] = recipes["steps"].apply(parse_list)
    recipes["tags_list"] = recipes["tags"].apply(parse_list)
    recipes["nutrition_list"] = recipes["nutrition"].apply(parse_list)

    recipes["normalized_ingredients_list"] = recipes["ingredients_list"].apply(
        lambda values: unique_keep_order([normalize_ingredient(value) for value in values])
    )

    nutrition = pd.DataFrame(
        recipes["nutrition_list"].apply(
            lambda values: values[: len(NUTRITION_COLUMNS)]
            if len(values) >= len(NUTRITION_COLUMNS)
            else values + [None] * (len(NUTRITION_COLUMNS) - len(values))
        ).tolist(),
        columns=NUTRITION_COLUMNS,
        index=recipes.index,
    )
    for column in NUTRITION_COLUMNS:
        nutrition[column] = pd.to_numeric(nutrition[column], errors="coerce")
    recipes = pd.concat([recipes, nutrition], axis=1)

    recipes["n_normalized_ingredients"] = recipes["normalized_ingredients_list"].apply(len)
    recipes["steps_text"] = recipes["steps_list"].apply(lambda values: " ".join(map(str, values)))
    recipes["ingredients_text"] = recipes["normalized_ingredients_list"].apply(lambda values: " ".join(values))
    recipes["tags_text"] = recipes["tags_list"].apply(lambda values: " ".join(map(str, values)))

    recipes = recipes.merge(ratings, on="recipe_id", how="left")
    recipes["avg_rating"] = recipes["avg_rating"].fillna(0.0)
    recipes["rating_count"] = recipes["rating_count"].fillna(0).astype("int64")
    recipes["review_count"] = recipes["review_count"].fillna(0).astype("int64")

    valid = (
        recipes["recipe_id"].notna()
        & (recipes["name"] != "")
        & recipes["ingredients_list"].apply(bool)
        & recipes["steps_list"].apply(bool)
        & recipes["normalized_ingredients_list"].apply(bool)
        & recipes["minutes"].between(1, 24 * 60)
        & recipes["n_steps"].between(1, 100)
    )
    recipes = recipes.loc[valid].drop_duplicates(subset=["recipe_id"]).copy()

    recipes["ingredients_json"] = recipes["ingredients_list"].apply(to_json_list)
    recipes["normalized_ingredients_json"] = recipes["normalized_ingredients_list"].apply(to_json_list)
    recipes["steps_json"] = recipes["steps_list"].apply(to_json_list)
    recipes["tags_json"] = recipes["tags_list"].apply(to_json_list)

    recipes["model_text"] = (
        recipes["name"]
        + " "
        + recipes["description"]
        + " "
        + recipes["ingredients_text"]
        + " "
        + recipes["tags_text"]
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    output_columns = [
        "recipe_id",
        "name",
        "minutes",
        "submitted",
        "description",
        "n_steps",
        "steps_json",
        "steps_text",
        "ingredients_json",
        "normalized_ingredients_json",
        "ingredients_text",
        "tags_json",
        "tags_text",
        "n_ingredients",
        "n_normalized_ingredients",
        *NUTRITION_COLUMNS,
        "avg_rating",
        "rating_count",
        "review_count",
        "first_review_date",
        "last_review_date",
        "model_text",
    ]

    cleaned = recipes[output_columns].reset_index(drop=True)
    cleaned.attrs["original_count"] = original_count
    return cleaned


def build_ingredient_vocabulary(cleaned: pd.DataFrame) -> pd.DataFrame:
    ingredient_lists = cleaned["normalized_ingredients_json"].apply(json.loads)
    total_counter: Counter[str] = Counter()
    recipe_counter: Counter[str] = Counter()

    for ingredients in ingredient_lists:
        total_counter.update(ingredients)
        recipe_counter.update(set(ingredients))

    vocabulary = pd.DataFrame(
        [
            {
                "ingredient": ingredient,
                "total_count": total_counter[ingredient],
                "recipe_count": recipe_counter[ingredient],
            }
            for ingredient in sorted(total_counter)
        ]
    )
    vocabulary = vocabulary.sort_values(
        ["recipe_count", "total_count", "ingredient"], ascending=[False, False, True]
    ).reset_index(drop=True)
    vocabulary.insert(0, "ingredient_id", range(len(vocabulary)))
    return vocabulary


def build_representations(cleaned: pd.DataFrame, representation_dir: Path) -> None:
    representation_dir.mkdir(parents=True, exist_ok=True)

    ingredient_lists = cleaned["normalized_ingredients_json"].apply(json.loads).tolist()
    mlb = MultiLabelBinarizer(sparse_output=True)
    ingredient_matrix = mlb.fit_transform(ingredient_lists).astype("int8")
    sparse.save_npz(representation_dir / "recipe_ingredient_matrix.npz", ingredient_matrix)
    joblib.dump(mlb, representation_dir / "ingredient_multilabel_binarizer.joblib")

    tfidf = TfidfVectorizer(
        min_df=2,
        max_features=50_000,
        ngram_range=(1, 2),
        stop_words="english",
    )
    tfidf_matrix = tfidf.fit_transform(cleaned["model_text"].fillna(""))
    sparse.save_npz(representation_dir / "recipe_tfidf_matrix.npz", tfidf_matrix)
    joblib.dump(tfidf, representation_dir / "tfidf_vectorizer.joblib")

    svd = TruncatedSVD(n_components=256, random_state=42)
    lsa_embeddings = normalize(svd.fit_transform(tfidf_matrix), norm="l2")
    np.save(representation_dir / "recipe_lsa_embeddings.npy", lsa_embeddings.astype("float32"))
    joblib.dump(svd, representation_dir / "lsa_svd.joblib")

    cleaned[["recipe_id", "name"]].to_csv(
        representation_dir / "representation_recipe_ids.csv", index=False, encoding="utf-8"
    )


def write_summary(
    cleaned: pd.DataFrame,
    ratings: pd.DataFrame,
    vocabulary: pd.DataFrame,
    processed_dir: Path,
) -> None:
    summary = {
        "raw_recipe_count": int(cleaned.attrs.get("original_count", 0)),
        "clean_recipe_count": int(len(cleaned)),
        "rating_recipe_count": int(len(ratings)),
        "ingredient_vocabulary_size": int(len(vocabulary)),
        "outputs": {
            "recipes_clean": "data/processed/recipes_clean.csv",
            "recipe_ratings": "data/processed/recipe_ratings.csv",
            "ingredient_vocabulary": "data/processed/ingredient_vocabulary.csv",
            "ingredient_matrix": "data/processed/representations/recipe_ingredient_matrix.npz",
            "tfidf_matrix": "data/processed/representations/recipe_tfidf_matrix.npz",
            "lsa_embeddings": "data/processed/representations/recipe_lsa_embeddings.npy",
        },
    }
    (processed_dir / "preprocessing_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()

    raw_dir = args.raw_dir
    processed_dir = args.processed_dir
    representation_dir = processed_dir / "representations"

    recipes_path = raw_dir / "RAW_recipes.csv"
    interactions_path = raw_dir / "RAW_interactions.csv"
    if not recipes_path.exists() or not interactions_path.exists():
        raise FileNotFoundError("Missing RAW_recipes.csv or RAW_interactions.csv in data/raw.")

    processed_dir.mkdir(parents=True, exist_ok=True)

    ratings = build_recipe_ratings(interactions_path)
    ratings.to_csv(processed_dir / "recipe_ratings.csv", index=False, encoding="utf-8")

    cleaned = clean_recipes(recipes_path, ratings)
    cleaned.to_csv(processed_dir / "recipes_clean.csv", index=False, encoding="utf-8")

    vocabulary = build_ingredient_vocabulary(cleaned)
    vocabulary.to_csv(processed_dir / "ingredient_vocabulary.csv", index=False, encoding="utf-8")

    build_representations(cleaned, representation_dir)
    write_summary(cleaned, ratings, vocabulary, processed_dir)

    print(f"Clean recipes: {len(cleaned):,}")
    print(f"Recipe ratings: {len(ratings):,}")
    print(f"Ingredient vocabulary: {len(vocabulary):,}")
    print(f"Processed data written to: {processed_dir}")


if __name__ == "__main__":
    main()
