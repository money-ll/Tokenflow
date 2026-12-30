const API_BASE = import.meta.env.VITE_API_BASE || "http://localhost:8000/api/v1";

async function parseResponseJson(response) {
  try {
    return await response.json();
  } catch {
    return null;
  }
}

export async function optimizeFile(
  file,
  query = "",
  targetReduction = 0.45,
  evaluate = false,
  useAbstractive = false,
  budgetOptions = {}
) {
  const form = new FormData();
  form.append("file", file);
  form.append("query", query);
  form.append("target_reduction", String(targetReduction));
  form.append("evaluate", String(evaluate));
  form.append("use_abstractive", String(useAbstractive));
  if (budgetOptions.maxTokens != null && budgetOptions.maxTokens !== "") {
    form.append("max_tokens", String(budgetOptions.maxTokens));
  }
  if (budgetOptions.reservedTokens != null && budgetOptions.reservedTokens !== "") {
    form.append("reserved_tokens", String(budgetOptions.reservedTokens));
  }
  if (budgetOptions.tokenizerName) {
    form.append("tokenizer_name", String(budgetOptions.tokenizerName));
  }
  if (budgetOptions.skipMathOcr) {
    form.append("skip_math_ocr", "true");
  }

  const response = await fetch(`${API_BASE}/optimize`, {
    method: "POST",
    body: form,
  });

  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Optimization failed (HTTP ${response.status}).`);
  }
  if (!data) {
    throw new Error("Server returned an empty or invalid response.");
  }
  return data;
}

export async function optimizeMultipleFiles(
  files,
  query = "",
  targetReduction = 0.45,
  evaluate = false,
  useAbstractive = false,
  budgetOptions = {}
) {
  const form = new FormData();
  for (const f of files) {
    form.append("files", f);
  }
  form.append("query", query);
  form.append("target_reduction", String(targetReduction));
  form.append("evaluate", String(evaluate));
  form.append("use_abstractive", String(useAbstractive));
  if (budgetOptions.maxTokens != null && budgetOptions.maxTokens !== "") {
    form.append("max_tokens", String(budgetOptions.maxTokens));
  }
  if (budgetOptions.reservedTokens != null && budgetOptions.reservedTokens !== "") {
    form.append("reserved_tokens", String(budgetOptions.reservedTokens));
  }
  if (budgetOptions.tokenizerName) {
    form.append("tokenizer_name", String(budgetOptions.tokenizerName));
  }
  if (budgetOptions.skipMathOcr) {
    form.append("skip_math_ocr", "true");
  }

  const response = await fetch(`${API_BASE}/optimize/multi`, {
    method: "POST",
    body: form,
  });

  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Optimization failed (HTTP ${response.status}).`);
  }
  if (!data) {
    throw new Error("Server returned an empty or invalid response.");
  }
  return data;
}

export async function runSensitivityAnalysis(file, query = "", includeBertscore = false) {
  const form = new FormData();
  form.append("file", file);
  form.append("query", query);
  form.append("include_bertscore", String(includeBertscore));

  const response = await fetch(`${API_BASE}/sensitivity`, {
    method: "POST",
    body: form,
  });

  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Sensitivity analysis failed (HTTP ${response.status}).`);
  }
  return data;
}

export async function getHistory(limit = 50) {
  const response = await fetch(`${API_BASE}/history?limit=${limit}`);
  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Couldn't load history (HTTP ${response.status}).`);
  }
  return data || { items: [] };
}

export async function getHistoryItem(id) {
  const response = await fetch(`${API_BASE}/history/${encodeURIComponent(id)}`);
  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Couldn't load history item (HTTP ${response.status}).`);
  }
  return data;
}

export async function clearHistory() {
  const response = await fetch(`${API_BASE}/history`, { method: "DELETE" });
  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Couldn't clear history (HTTP ${response.status}).`);
  }
  return data;
}

export async function getAnalytics() {
  const response = await fetch(`${API_BASE}/analytics`);
  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Couldn't load analytics (HTTP ${response.status}).`);
  }
  return data;
}

export async function getLLMProviders() {
  const response = await fetch(`${API_BASE}/llm/providers`);
  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Couldn't load LLM providers (HTTP ${response.status}).`);
  }
  return data || { providers: [] };
}

export async function queryLLM({ prompt, provider, model, api_key }) {
  const response = await fetch(`${API_BASE}/llm/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      prompt,
      provider,
      model: model || undefined,
      api_key: api_key || undefined,
    }),
  });

  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `LLM request failed (HTTP ${response.status}).`);
  }
  return data;
}

export async function compareLLM({
  original_text,
  optimized_text,
  query,
  provider,
  model,
  api_key,
  include_bertscore = true,
}) {
  const response = await fetch(`${API_BASE}/llm/compare`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      original_text,
      optimized_text,
      query: query || "",
      provider,
      model: model || undefined,
      api_key: api_key || undefined,
      include_bertscore: Boolean(include_bertscore),
    }),
  });

  const data = await parseResponseJson(response);
  if (!response.ok) {
    throw new Error(data?.detail || `Comparison failed (HTTP ${response.status}).`);
  }
  return data;
}
