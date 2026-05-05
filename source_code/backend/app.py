"""FastAPI backend for Food.com recipe retrieval and generation."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from source_code.backend.storage import init_db, list_recent_requests, save_generation_request
from source_code.modeling.recipe_modeling import (
    RecipeRetriever,
    normalize_ingredient,
    generate_recipe_from_retrieval,
    validate_generated_recipe,
)


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELING_DIR = PROJECT_ROOT / "data" / "modeling"
VISUALIZATION_DIR = PROJECT_ROOT / "data" / "visualization"

MEAT_INGREDIENTS = {
    "beef",
    "chicken",
    "pork",
    "bacon",
    "ham",
    "turkey",
    "lamb",
    "veal",
    "sausage",
    "fish",
    "salmon",
    "tuna",
    "shrimp",
    "prawn",
    "crab",
}


class RecipeRequest(BaseModel):
    ingredients: list[str] = Field(..., min_length=1, description="Ingredients available to the user.")
    max_time: int | None = Field(default=None, ge=1, description="Optional maximum cooking time in minutes.")
    diet: str | None = Field(default=None, description="Optional diet preference.")
    match_mode: str = Field(default="flexible", pattern="^(flexible|strict)$", description="Flexible returns closest recipes; strict requires all input ingredients.")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of similar recipes to return.")
    save_history: bool = Field(default=True, description="Whether to persist the request in SQLite.")


class SearchRequest(BaseModel):
    ingredients: list[str] = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)


class RecipeResponse(BaseModel):
    input_ingredients: list[str]
    constraints: dict[str, Any]
    retrieval_results: list[dict[str, Any]]
    generated_recipe: dict[str, Any]
    validation: dict[str, Any]
    request_id: int | None = None


@lru_cache(maxsize=1)
def get_retriever() -> RecipeRetriever:
    return RecipeRetriever(PROCESSED_DIR)


@lru_cache(maxsize=1)
def get_visualization_summary() -> dict[str, Any]:
    path = VISUALIZATION_DIR / "visualization_summary.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def get_modeling_metrics() -> dict[str, Any]:
    path = MODELING_DIR / "modeling_metrics.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def retrieval_result_to_dict(result: Any) -> dict[str, Any]:
    return {
        "recipe_id": result.recipe_id,
        "name": result.name,
        "final_score": result.final_score,
        "ingredient_overlap": result.ingredient_overlap,
        "tfidf_similarity": result.tfidf_similarity,
        "rating_quality": result.rating_quality,
        "avg_rating": result.avg_rating,
        "rating_count": result.rating_count,
        "matched_ingredients": result.matched_ingredients,
        "missing_input_ingredients": result.missing_input_ingredients,
    }


def has_diet_conflict(ingredients: list[str], diet: str | None) -> str | None:
    if diet != "vegetarian":
        return None
    normalized = {normalize_ingredient(ingredient) for ingredient in ingredients}
    conflicts = sorted(normalized & MEAT_INGREDIENTS)
    if conflicts:
        return f"Vegetarian preference conflicts with input ingredient(s): {', '.join(conflicts)}."
    return None


def recipe_matches_diet(row: pd.Series, diet: str | None) -> bool:
    if not diet:
        return True

    if diet == "high-protein":
        return float(row["protein_pdv"]) >= 50.0
    if diet == "low-calorie":
        return float(row["calories"]) <= 400.0
    if diet == "vegetarian":
        tags = set(json.loads(row["tags_json"]))
        return "vegetarian" in tags
    return True


def apply_constraints(
    results: list[Any],
    recipes: pd.DataFrame,
    max_time: int | None,
    diet: str | None,
    require_full_match: bool,
) -> list[Any]:
    if max_time is None and not diet and not require_full_match:
        return results
    filtered = []
    for result in results:
        row = recipes.iloc[result.row_index]
        time_ok = max_time is None or int(row["minutes"]) <= max_time
        diet_ok = recipe_matches_diet(row, diet)
        match_ok = not require_full_match or not result.missing_input_ingredients
        if time_ok and diet_ok and match_ok:
            filtered.append(result)
    return filtered


app = FastAPI(
    title="Food.com Recipe Generation API",
    description="Ingredient-based recipe retrieval and retrieval-augmented generation backend.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    init_db()
    get_retriever()


@app.get("/health")
def health() -> dict[str, Any]:
    retriever = get_retriever()
    return {
        "status": "ok",
        "recipe_count": int(len(retriever.recipes)),
        "processed_dir": str(PROCESSED_DIR),
    }


@app.get("/metrics")
def metrics() -> dict[str, Any]:
    return {
        "modeling": get_modeling_metrics(),
        "visualization": get_visualization_summary(),
    }


@app.post("/search")
def search(request: SearchRequest) -> dict[str, Any]:
    retriever = get_retriever()
    try:
        results = retriever.retrieve(request.ingredients, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "input_ingredients": request.ingredients,
        "normalized_ingredients": retriever.normalize_query(request.ingredients),
        "results": [retrieval_result_to_dict(result) for result in results],
    }


@app.post("/generate", response_model=RecipeResponse)
def generate(request: RecipeRequest) -> RecipeResponse:
    retriever = get_retriever()
    conflict = has_diet_conflict(request.ingredients, request.diet)
    if conflict:
        raise HTTPException(status_code=400, detail=conflict)

    try:
        raw_results = retriever.retrieve(request.ingredients, top_k=max(request.top_k * 40, 200))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    require_full_match = request.match_mode == "strict"
    results = apply_constraints(raw_results, retriever.recipes, request.max_time, request.diet, require_full_match)[: request.top_k]
    if not results:
        if require_full_match:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No exact-match recipe found for all input ingredients under the selected constraints. "
                    "Switch to flexible mode to see the closest real recipes and missing ingredients."
                ),
            )
        raise HTTPException(status_code=404, detail="No recipe candidates satisfy the selected time and diet constraints.")

    generated = generate_recipe_from_retrieval(retriever.recipes, results[0], request.ingredients)
    validation = validate_generated_recipe(generated, request.ingredients)
    constraints = {
        "max_time": request.max_time,
        "diet": request.diet,
        "match_mode": request.match_mode,
        "generation_strategy": "retrieval_augmented_baseline",
    }
    response = {
        "input_ingredients": request.ingredients,
        "constraints": constraints,
        "retrieval_results": [retrieval_result_to_dict(result) for result in results],
        "generated_recipe": generated,
        "validation": validation,
        "request_id": None,
    }
    if request.save_history:
        response["request_id"] = save_generation_request(response)
    return RecipeResponse(**response)


@app.get("/history")
def history(limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    return {"requests": list_recent_requests(limit=limit)}
