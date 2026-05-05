const API_BASE = "http://127.0.0.1:8000";

const elements = {
  apiStatus: document.querySelector("#apiStatus"),
  alertBox: document.querySelector("#alertBox"),
  alertTitle: document.querySelector("#alertTitle"),
  alertMessage: document.querySelector("#alertMessage"),
  alertCloseButton: document.querySelector("#alertCloseButton"),
  recipeForm: document.querySelector("#recipeForm"),
  ingredientsInput: document.querySelector("#ingredientsInput"),
  maxTimeInput: document.querySelector("#maxTimeInput"),
  dietInput: document.querySelector("#dietInput"),
  matchModeInputs: document.querySelectorAll('input[name="matchMode"]'),
  topKInput: document.querySelector("#topKInput"),
  generateButton: document.querySelector("#generateButton"),
  loadHistoryButton: document.querySelector("#loadHistoryButton"),
  refreshMetricsButton: document.querySelector("#refreshMetricsButton"),
  emptyState: document.querySelector("#emptyState"),
  resultContent: document.querySelector("#resultContent"),
  recipeTitle: document.querySelector("#recipeTitle"),
  coverageBadge: document.querySelector("#coverageBadge"),
  sourceRecipe: document.querySelector("#sourceRecipe"),
  recipeMinutes: document.querySelector("#recipeMinutes"),
  recipeCalories: document.querySelector("#recipeCalories"),
  stepCount: document.querySelector("#stepCount"),
  ingredientList: document.querySelector("#ingredientList"),
  validationMetrics: document.querySelector("#validationMetrics"),
  stepsList: document.querySelector("#stepsList"),
  similarRecipesBody: document.querySelector("#similarRecipesBody"),
  similarCount: document.querySelector("#similarCount"),
  modelMetrics: document.querySelector("#modelMetrics"),
  metricSampleSize: document.querySelector("#metricSampleSize"),
  historyList: document.querySelector("#historyList"),
  historyCount: document.querySelector("#historyCount"),
};

let alertTimer = null;

function parseIngredients(value) {
  return value
    .split(/[\n,]+/)
    .map((item) => item.trim())
    .filter(Boolean);
}

function getMatchMode() {
  const selected = document.querySelector('input[name="matchMode"]:checked');
  return selected ? selected.value : "flexible";
}

function formatPercent(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "n/a";
  }
  return `${Math.round(Number(value) * 100)}%`;
}

function formatNumber(value, digits = 3) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) {
    return "n/a";
  }
  return Number(value).toFixed(digits);
}

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) {
    const text = await response.text();
    let message = text || `HTTP ${response.status}`;
    try {
      const parsed = JSON.parse(text);
      message = parsed.detail || message;
    } catch (_) {
      // Keep raw server response when it is not JSON.
    }
    throw new Error(message);
  }
  return response.json();
}

function showAlert(title, message, variant = "error", autoHide = false) {
  if (alertTimer) {
    clearTimeout(alertTimer);
    alertTimer = null;
  }
  elements.alertTitle.textContent = title;
  elements.alertMessage.textContent = message;
  elements.alertBox.classList.toggle("info", variant === "info");
  elements.alertBox.classList.remove("hidden");
  if (autoHide) {
    alertTimer = setTimeout(clearAlert, 3200);
  }
}

function clearAlert() {
  if (alertTimer) {
    clearTimeout(alertTimer);
    alertTimer = null;
  }
  elements.alertBox.classList.add("hidden");
  elements.alertBox.classList.remove("info");
  elements.alertTitle.textContent = "";
  elements.alertMessage.textContent = "";
}

function setBusy(isBusy) {
  elements.generateButton.disabled = isBusy;
  elements.generateButton.textContent = isBusy ? "Generating..." : "Generate Recipe";
}

function renderMetricBar(container, label, value, color = "var(--blue)") {
  const row = document.createElement("div");
  row.className = "metric-row";
  row.innerHTML = `
    <div class="metric-row-header">
      <span>${label}</span>
      <strong>${formatPercent(value)}</strong>
    </div>
    <div class="bar-track">
      <div class="bar-fill" style="width:${Math.max(0, Math.min(100, Number(value) * 100))}%; background:${color}"></div>
    </div>
  `;
  container.appendChild(row);
}

function renderResult(data) {
  const recipe = data.generated_recipe;
  const validation = data.validation;

  elements.emptyState.classList.add("hidden");
  elements.resultContent.classList.remove("hidden");
  elements.recipeTitle.textContent = recipe.title;
  elements.coverageBadge.textContent = `Coverage ${formatPercent(validation.ingredient_coverage)}`;
  elements.sourceRecipe.textContent = recipe.source_recipe_name;
  elements.recipeMinutes.textContent = `${recipe.minutes} min`;
  elements.recipeCalories.textContent = `${Math.round(recipe.nutrition.calories)} kcal`;
  elements.stepCount.textContent = String(validation.step_count);

  elements.ingredientList.replaceChildren();
  recipe.ingredients.forEach((ingredient) => {
    const item = document.createElement("li");
    item.innerHTML = `${ingredient.name} <span class="source-pill">${ingredient.source.replaceAll("_", " ")}</span>`;
    elements.ingredientList.appendChild(item);
  });

  elements.validationMetrics.replaceChildren();
  renderMetricBar(elements.validationMetrics, "Ingredient coverage", validation.ingredient_coverage, "var(--green)");
  renderMetricBar(
    elements.validationMetrics,
    "Extra suggested ingredient rate",
    validation.extra_suggested_ingredient_rate,
    "var(--gold)",
  );
  renderMetricBar(elements.validationMetrics, "Missing input share", validation.missing_input_ingredients.length / Math.max(1, validation.input_ingredient_count), "var(--red)");

  elements.stepsList.replaceChildren();
  recipe.steps.forEach((step) => {
    const item = document.createElement("li");
    item.textContent = step;
    elements.stepsList.appendChild(item);
  });

  renderSimilarRecipes(data.retrieval_results);
}

function renderSimilarRecipes(results) {
  elements.similarRecipesBody.replaceChildren();
  elements.similarCount.textContent = `${results.length} returned`;

  results.forEach((recipe) => {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${recipe.name}</td>
      <td>${formatNumber(recipe.final_score)}</td>
      <td>${formatPercent(recipe.ingredient_overlap)}</td>
      <td>${formatNumber(recipe.avg_rating, 2)} (${recipe.rating_count})</td>
      <td>${recipe.matched_ingredients.join(", ") || "none"}</td>
    `;
    elements.similarRecipesBody.appendChild(row);
  });
}

function renderModelMetrics(metrics) {
  const modeling = metrics.modeling || {};
  const retrieval = modeling.retrieval || {};
  const generation = modeling.generation_baseline || {};

  elements.modelMetrics.replaceChildren();
  elements.metricSampleSize.textContent = generation.sample_size ? `${generation.sample_size} eval samples` : "";
  renderMetricBar(elements.modelMetrics, "Hit@1", retrieval.hit_at_1 || 0, "var(--blue)");
  renderMetricBar(elements.modelMetrics, "Hit@5", retrieval.hit_at_5 || 0, "var(--blue)");
  renderMetricBar(elements.modelMetrics, "Hit@10", retrieval.hit_at_10 || 0, "var(--blue)");
  renderMetricBar(elements.modelMetrics, "Ingredient coverage", generation.mean_ingredient_coverage || 0, "var(--green)");
  renderMetricBar(elements.modelMetrics, "Extra ingredient rate", generation.mean_extra_suggested_ingredient_rate || 0, "var(--gold)");
  renderMetricBar(elements.modelMetrics, "ROUGE-L F1", generation.mean_rouge_l_f1 || 0, "var(--blue)");
}

function renderHistory(payload) {
  const requests = payload.requests || [];
  elements.historyList.replaceChildren();
  elements.historyCount.textContent = `${requests.length} shown`;

  if (!requests.length) {
    const empty = document.createElement("p");
    empty.className = "status-line";
    empty.textContent = "No saved requests yet.";
    elements.historyList.appendChild(empty);
    return;
  }

  requests.forEach((request) => {
    const item = document.createElement("div");
    item.className = "history-item";
    item.innerHTML = `
      <span>${request.input_ingredients.join(", ")}</span>
      <span>${request.generated_title || "Untitled"}</span>
      <strong>${formatPercent(request.ingredient_coverage)}</strong>
    `;
    elements.historyList.appendChild(item);
  });
}

async function checkHealth() {
  try {
    const health = await requestJson("/health");
    elements.apiStatus.textContent = `API online, ${health.recipe_count.toLocaleString()} recipes loaded`;
    elements.apiStatus.className = "status-line ok";
  } catch (error) {
    elements.apiStatus.textContent = "API offline. Start FastAPI on http://127.0.0.1:8000";
    elements.apiStatus.className = "status-line warning";
  }
}

async function loadMetrics() {
  elements.refreshMetricsButton.disabled = true;
  elements.refreshMetricsButton.textContent = "Refreshing...";
  try {
    const metrics = await requestJson("/metrics");
    renderModelMetrics(metrics);
    showAlert("Metrics refreshed", "Model metrics were loaded from the backend.", "info", true);
  } catch (error) {
    elements.modelMetrics.replaceChildren();
    const message = document.createElement("p");
    message.className = "warning";
    message.textContent = "Metrics unavailable.";
    elements.modelMetrics.appendChild(message);
    showAlert("Metrics unavailable", error.message, "error");
  } finally {
    elements.refreshMetricsButton.disabled = false;
    elements.refreshMetricsButton.textContent = "Refresh Metrics";
  }
}

async function loadHistory() {
  clearAlert();
  try {
    const history = await requestJson("/history?limit=10");
    renderHistory(history);
  } catch (error) {
    elements.historyList.replaceChildren();
    const message = document.createElement("p");
    message.className = "warning";
    message.textContent = "History unavailable.";
    elements.historyList.appendChild(message);
    showAlert("History unavailable", error.message, "error");
  }
}

elements.recipeForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearAlert();
  const ingredients = parseIngredients(elements.ingredientsInput.value);
  if (!ingredients.length) {
    elements.apiStatus.textContent = "Enter at least one ingredient.";
    elements.apiStatus.className = "status-line warning";
    showAlert("Missing ingredients", "Enter at least one ingredient before generating a recipe.", "error");
    return;
  }

  const maxTime = elements.maxTimeInput.value ? Number(elements.maxTimeInput.value) : null;
  const topK = Number(elements.topKInput.value || 5);
  const diet = elements.dietInput.value || null;
  const matchMode = getMatchMode();

  setBusy(true);
  try {
    const data = await requestJson("/generate", {
      method: "POST",
      body: JSON.stringify({
        ingredients,
        max_time: maxTime,
        diet,
        match_mode: matchMode,
        top_k: topK,
        save_history: true,
      }),
    });
    renderResult(data);
    elements.apiStatus.textContent = "Recipe generated successfully.";
    elements.apiStatus.className = "status-line ok";
    await loadHistory();
  } catch (error) {
    elements.apiStatus.textContent = `Generation failed: ${error.message}`;
    elements.apiStatus.className = "status-line warning";
    showAlert("Generation failed", error.message, "error");
  } finally {
    setBusy(false);
  }
});

elements.loadHistoryButton.addEventListener("click", loadHistory);
elements.refreshMetricsButton.addEventListener("click", loadMetrics);
elements.alertCloseButton.addEventListener("click", clearAlert);

[elements.ingredientsInput, elements.maxTimeInput, elements.dietInput, elements.topKInput, ...elements.matchModeInputs].forEach((control) => {
  control.addEventListener("input", clearAlert);
  control.addEventListener("change", clearAlert);
});

checkHealth();
loadMetrics();
loadHistory();
