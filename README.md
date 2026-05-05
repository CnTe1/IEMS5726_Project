# IEMS5726 Group Project — Food.com Recipe Generation

A data science application that generates detailed recipes from a list of available ingredients, built on the [Food.com Recipes and Interactions](https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions) dataset.

## Quick Start

### 1. Install dependencies

```powershell
pip install -r requirements.txt
```

### 2. Download raw data

Raw data is not included in this repository (files are too large). Download from Kaggle using the helper script:

```powershell
python source_code/data_collection/download_data.py
```

Or follow the manual instructions in [`source_code/data_collection/README.md`](source_code/data_collection/README.md).

### 3. Run the preprocessing pipeline

```powershell
python source_code/preprocessing/clean_foodcom.py
```

Outputs go to `data/processed/`.

### 4. Run modeling and evaluation

```powershell
python source_code/modeling/recipe_modeling.py
```

Outputs go to `data/modeling/`.

### 5. Generate visualizations

```powershell
python source_code/visualization/visualize_foodcom.py
```

Outputs go to `data/visualization/`.

### 6. Start the backend API

```powershell
uvicorn source_code.backend.app:app --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

### 7. Start the frontend

```powershell
python -m http.server 5173
```

Open: http://127.0.0.1:5173/source_code/frontend/index.html

## Project Structure

```
IEMS5726Project-Group16/
├── source_code/
│   ├── data_collection/        # Data download script and instructions
│   ├── preprocessing/          # Data cleaning and representation building
│   ├── modeling/               # Retrieval, generation, and evaluation
│   ├── visualization/          # EDA and metric plots
│   ├── backend/                # FastAPI backend (app.py, storage.py)
│   └── frontend/               # Static HTML/CSS/JS frontend
├── application/
│   ├── README.md               # Deployment instructions
│   ├── system_architecture.md  # System architecture diagram (Mermaid)
│   ├── model_link.txt          # Model file links (no external model required)
│   └── api_examples.http       # Ready-to-use API request examples
├── data/
│   ├── raw/                    # Raw CSVs (not in repo, download from Kaggle)
│   ├── processed/              # Cleaned data and representations (not in repo)
│   ├── modeling/               # Modeling outputs and metrics
│   └── visualization/          # Figures and tables
├── requirements.txt
└── README.md
```

## System Architecture

See [`application/system_architecture.md`](application/system_architecture.md) for the full Mermaid diagram.

Key components:

- **Frontend**: static HTML/CSS/JS, no build step required.
- **Backend**: FastAPI with `/health`, `/metrics`, `/search`, `/generate`, `/history`.
- **Retrieval**: ingredient overlap (Jaccard) + TF-IDF cosine similarity + rating quality.
- **Generation**: retrieval-augmented baseline using the top retrieved real Food.com recipe.
- **Validator**: checks ingredient coverage, missing inputs, and extra suggested ingredients.
- **Storage**: SQLite for generation request history.

## API Example

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/generate `
  -ContentType 'application/json' `
  -Body '{"ingredients":["chicken","tomato","onion","rice"],"max_time":60,"match_mode":"flexible","top_k":5}'
```

See [`application/api_examples.http`](application/api_examples.http) for more examples including strict mode and diet filters.

## Data Source

- **Dataset**: Food.com Recipes and Interactions
- **Kaggle**: https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions
- **License**: CC0 Public Domain
- **Reference**: Generating Personalized Recipes from Historical User Preferences, EMNLP 2019.
