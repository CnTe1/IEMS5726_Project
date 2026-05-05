"""SQLite storage helpers for recipe generation requests."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "application" / "recipe_app.sqlite3"


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS generation_requests (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                input_ingredients TEXT NOT NULL,
                constraints TEXT NOT NULL,
                top_recipe_id INTEGER,
                generated_title TEXT,
                ingredient_coverage REAL,
                extra_suggested_ingredient_rate REAL,
                response_json TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_generation_request(
    response: dict[str, Any],
    db_path: Path = DEFAULT_DB_PATH,
) -> int:
    init_db(db_path)
    validation = response.get("validation", {})
    generated_recipe = response.get("generated_recipe", {})
    retrieval_results = response.get("retrieval_results", [])
    top_recipe_id = retrieval_results[0]["recipe_id"] if retrieval_results else None

    with sqlite3.connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO generation_requests (
                created_at,
                input_ingredients,
                constraints,
                top_recipe_id,
                generated_title,
                ingredient_coverage,
                extra_suggested_ingredient_rate,
                response_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                json.dumps(response.get("input_ingredients", []), ensure_ascii=False),
                json.dumps(response.get("constraints", {}), ensure_ascii=False),
                top_recipe_id,
                generated_recipe.get("title"),
                validation.get("ingredient_coverage"),
                validation.get("extra_suggested_ingredient_rate"),
                json.dumps(response, ensure_ascii=False),
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def list_recent_requests(limit: int = 20, db_path: Path = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT
                id,
                created_at,
                input_ingredients,
                constraints,
                top_recipe_id,
                generated_title,
                ingredient_coverage,
                extra_suggested_ingredient_rate
            FROM generation_requests
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            **dict(row),
            "input_ingredients": json.loads(row["input_ingredients"]),
            "constraints": json.loads(row["constraints"]),
        }
        for row in rows
    ]
