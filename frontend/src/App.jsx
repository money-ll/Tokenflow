import React, { useState, useRef, useEffect } from "react";
import {
  Upload,
  FileText,
  FileType,
  History,
  CheckCircle2,
  Copy,
  Download,
  RotateCcw,
  AlertCircle,
  PenTool,
  FileSearch,
  Camera,
  EyeOff,
  Sigma,
  Table2,
  BarChart3,
  Send,
  Trash2,
  Sparkles,
  ExternalLink,
  Layers,
  Scale,
  X,
} from "lucide-react";
import {
  optimizeFile,
  optimizeMultipleFiles,
  runSensitivityAnalysis,
  getHistory,
  getHistoryItem,
  clearHistory,
  getAnalytics,
  getLLMProviders,
  queryLLM,
  compareLLM,
} from "./services/api";

const ALLOWED_EXTS = ["txt", "docx", "pdf", "png", "jpg", "jpeg", "tif", "tiff"];

const WEB_CHAT_TARGETS = [
  {
    id: "chatgpt",
    name: "ChatGPT",
    baseUrl: "https://chatgpt.com/",
  },
  {
    id: "claude",
    name: "Claude",
    baseUrl: "https://claude.ai/new",
  },
  {
    id: "gemini",
    name: "Gemini",
    baseUrl: "https://gemini.google.com/app",
  },
  {
    id: "perplexity",
    name: "Perplexity",
    baseUrl: "https://www.perplexity.ai/",
  },
];

const SOURCE_LABELS = {
  handwritten: { icon: PenTool, label: "Handwritten" },
  printed: { icon: FileSearch, label: "Printed / scanned" },
  mixed: { icon: FileSearch, label: "Mixed text + photo" },
  contextual: { icon: Camera, label: "Contextual image" },
  photo: { icon: Camera, label: "Photo, no text" },
  math: { icon: Sigma, label: "Math / Equation" },
  blank: { icon: EyeOff, label: "No text detected" },
  pdf: { icon: FileType, label: "PDF" },
  docx: { icon: FileText, label: "Word document" },
  text: { icon: FileText, label: "Text file" },
  multimodal: { icon: Layers, label: "Multimodal fusion" },
};

function formatLatency(ms) {
  if (ms == null) return null;
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}

function formatScore(val) {
  return val == null ? "–" : Number(val).toFixed(4);
}

function formatUsd(val) {
  if (val <= 0) return "$0.00";
  if (val < 0.01) return `<$0.01`;
  return `$${val.toFixed(2)}`;
}

function App() {
  const [files, setFiles] = useState([]);
  const [promptView, setPromptView] = useState("optimized");
  const [query, setQuery] = useState("");
  const [targetReduction, setTargetReduction] = useState(0.45);
  const [evaluateQuality, setEvaluateQuality] = useState(false);
  const [useAbstractive, setUseAbstractive] = useState(false);
  const [maxTokens, setMaxTokens] = useState("");
  const [reservedTokens, setReservedTokens] = useState("");
  const [tokenizerName, setTokenizerName] = useState("cl100k_base");
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  // History & Analytics
  const [history, setHistory] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [showHistory, setShowHistory] = useState(false);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState("");

  // Sensitivity Analysis
  const [sensitivity, setSensitivity] = useState(null);
  const [sensitivityLoading, setSensitivityLoading] = useState(false);
  const [sensitivityError, setSensitivityError] = useState("");

  // LLM Forwarding
  const [llmMode, setLlmMode] = useState("browser");
  const [webChatNotice, setWebChatNotice] = useState("");
  const [providers, setProviders] = useState([]);
  const [selectedProvider, setSelectedProvider] = useState("gemini");
  const [llmApiKey, setLlmApiKey] = useState("");
  const [llmLoading, setLlmLoading] = useState(false);
  const [llmError, setLlmError] = useState("");
  const [llmResponse, setLlmResponse] = useState(null);

  // Raw vs. Optimized A/B Comparison
  const [compareQuery, setCompareQuery] = useState("");
  const [compareLoading, setCompareLoading] = useState(false);
  const [compareError, setCompareError] = useState("");
  const [compareResult, setCompareResult] = useState(null);
  const [compareBertscore, setCompareBertscore] = useState(true);

  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef(null);

  useEffect(() => {
    getLLMProviders()
      .then((data) => {
        const list = data.providers || [];
        setProviders(list);
        const configured = list.find((p) => p.configured);
        if (configured) setSelectedProvider(configured.id);
      })
      .catch(() => {});
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    };
  }, []);

  const handleFiles = (selected) => {
    const incoming = Array.from(selected || []);
    if (incoming.length === 0) return;

    const valid = [];
    for (const next of incoming) {
      const ext = next.name.toLowerCase().split(".").pop();
      if (!ALLOWED_EXTS.includes(ext)) {
        setError("Supported formats: .txt, .docx, .pdf, .png, .jpg, .jpeg, .tif, .tiff.");
        return;
      }
      if (next.size > 10 * 1024 * 1024) {
        setError(`"${next.name}" exceeds the 10 MB per-file limit.`);
        return;
      }
      valid.push(next);
    }

    setError("");
    setFiles((prev) => {
      const merged = [...prev];
      for (const f of valid) {
        if (!merged.some((e) => e.name === f.name && e.size === f.size)) {
          merged.push(f);
        }
      }
      return merged.slice(0, 10);
    });
    setResult(null);
    setPromptView("optimized");
    setSensitivity(null);
    setSensitivityError("");
    setLlmResponse(null);
    setLlmError("");
    setWebChatNotice("");
    setCompareResult(null);
    setCompareError("");
  };

  const removeFile = (index) => {
    setFiles((prev) => prev.filter((_, i) => i !== index));
  };

  const run = async () => {
    if (files.length === 0) return;
    const trimmedMax = maxTokens.trim();
    const trimmedReserved = reservedTokens.trim();
    let parsedMax = null;
    let parsedReserved = 0;

    if (trimmedMax !== "") {
      if (!/^\d+$/.test(trimmedMax) || Number(trimmedMax) < 1) {
        setError("Max tokens must be a positive integer.");
        return;
      }
      parsedMax = Number(trimmedMax);
    }
    if (trimmedReserved !== "") {
      if (!/^\d+$/.test(trimmedReserved) || Number(trimmedReserved) < 0) {
        setError("Reserved system tokens must be a non-negative integer.");
        return;
      }
      parsedReserved = Number(trimmedReserved);
    }

    const budgetOptions = {
      maxTokens: parsedMax,
      reservedTokens: parsedReserved > 0 ? parsedReserved : undefined,
      tokenizerName: tokenizerName && tokenizerName !== "cl100k_base" ? tokenizerName : undefined,
    };

    setLoading(true);
    setError("");
    setPromptView("optimized");
    setSensitivity(null);
    setSensitivityError("");
    setLlmResponse(null);
    setLlmError("");
    setWebChatNotice("");
    setCompareResult(null);
    setCompareError("");
    try {
      const data =
        files.length === 1
          ? await optimizeFile(
              files[0],
              query,
              targetReduction,
              evaluateQuality,
              useAbstractive,
              budgetOptions
            )
          : await optimizeMultipleFiles(
              files,
              query,
              targetReduction,
              evaluateQuality,
              useAbstractive,
              budgetOptions
            );
      setResult(data);
      setCompareQuery(query);
      refreshHistory();
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  const runSensitivity = async () => {
    if (files.length !== 1) return;
    setSensitivityLoading(true);
    setSensitivityError("");
    try {
      const data = await runSensitivityAnalysis(files[0], query, false);
      setSensitivity(data);
    } catch (e) {
      setSensitivityError(e.message);
    } finally {
      setSensitivityLoading(false);
    }
  };

  const exportSensitivityCsv = () => {
    if (!sensitivity?.points?.length) return;
    const header = "target_reduction,optimized_tokens,token_reduction_rate,rouge1_f1,rouge2_f1,rougeL_f1,compression_ms";
    const rows = sensitivity.points.map(
      (p) =>
        `${p.target_reduction},${p.optimized_tokens},${p.token_reduction_rate},${p.rouge1_f1},${p.rouge2_f1},${p.rougeL_f1},${p.compression_ms}`
    );
    const blob = new Blob([[header, ...rows].join("\n")], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${sensitivity.filename}.sensitivity.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const openInWebChat = async (target) => {
    const prompt = result?.assembled_prompt || "";
    if (!prompt) return;

    let copiedOk = false;
    try {
      await navigator.clipboard.writeText(prompt);
      copiedOk = true;
    } catch {
      copiedOk = false;
    }

    window.open(target.baseUrl, "_blank", "noopener,noreferrer");

    setWebChatNotice(
      copiedOk
        ? `Prompt copied — press Ctrl+V in ${target.name} to review before sending.`
        : `Opened ${target.name}. Use Copy above and press Ctrl+V to review before sending.`
    );
  };

  const sendToLLM = async () => {
    if (!result?.assembled_prompt) return;
    setLlmLoading(true);
    setLlmError("");
    try {
      const resp = await queryLLM({
        prompt: result.assembled_prompt,
        provider: selectedProvider,
        api_key: llmApiKey.trim() || undefined,
      });
      if (resp.error) {
        setLlmError(resp.error);
      } else {
        setLlmResponse(resp);
      }
    } catch (e) {
      setLlmError(e.message);
    } finally {
      setLlmLoading(false);
    }
  };

  const runComparison = async () => {
    if (!result) return;
    setCompareLoading(true);
    setCompareError("");
    try {
      const data = await compareLLM({
        original_text: result.original_text || result.optimized_text,
        optimized_text: result.optimized_text,
        query: compareQuery || query,
        provider: selectedProvider,
        api_key: llmApiKey.trim() || undefined,
        include_bertscore: compareBertscore,
      });
      setCompareResult(data);
    } catch (e) {
      setCompareError(e.message);
    } finally {
      setCompareLoading(false);
    }
  };

  const exportComparisonJson = () => {
    if (!compareResult || !result) return;
    const blob = new Blob([JSON.stringify(compareResult, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${result.filename}.ab-comparison.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const refreshHistory = async () => {
    try {
      const [h, a] = await Promise.all([getHistory(), getAnalytics()]);
      setHistory(h.items || []);
      setAnalytics(a);
    } catch {
      // ignore silent refresh failures
    }
  };

  const openHistory = async () => {
    setShowHistory(true);
    setHistoryLoading(true);
    setHistoryError("");
    try {
      const [h, a] = await Promise.all([getHistory(), getAnalytics()]);
      setHistory(h.items || []);
      setAnalytics(a);
    } catch {
      setHistoryError("Couldn't load history.");
    } finally {
      setHistoryLoading(false);
    }
  };

  const loadHistoryItem = async (id) => {
    try {
      const item = await getHistoryItem(id);
      setResult(item);
      setPromptView("optimized");
      setLlmResponse(item.llm_response || null);
      setLlmError("");
      setCompareResult(null);
      setCompareError("");
      setSensitivity(null);
      setSensitivityError("");
      setShowHistory(false);
    } catch (e) {
      setHistoryError(e.message);
    }
  };

  const handleClearHistory = async () => {
    try {
      await clearHistory();
      setHistory([]);
      setAnalytics({
        total_runs: 0,
        total_tokens_saved: 0,
        avg_reduction_rate: 0,
      });
    } catch (e) {
      setHistoryError(e.message);
    }
  };

  const copy = async () => {
    if (result?.assembled_prompt) {
      await navigator.clipboard.writeText(result.assembled_prompt);
      setCopied(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopied(false), 1500);
    }
  };

  const download = () => {
    if (!result) return;
    const blob = new Blob([result.assembled_prompt], { type: "text/plain" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${result.filename}.optimized.txt`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const rawSourceInfo = result?.source ? SOURCE_LABELS[result.source.source_type] : null;
  const sourceInfo =
    rawSourceInfo && result?.source?.source_type === "photo"
      ? {
          ...rawSourceInfo,
          label: result.source.has_text ? "Photo with text" : "Photo, no text",
        }
      : rawSourceInfo;

  const activeProvider = providers.find((p) => p.id === selectedProvider);

  return (
    <div className="app-shell">
      <header className="topbar">
        <span className="brand">TokenFlow</span>
        <nav>
          <button onClick={openHistory}>
            <History size={15} /> History
          </button>
        </nav>
      </header>

      {showHistory && (
        <div className="history-overlay" onClick={() => setShowHistory(false)}>
          <div className="history-panel" onClick={(e) => e.stopPropagation()}>
            <div className="history-panel-header">
              <h3>History & Analytics</h3>
              <div className="history-header-actions">
                {history.length > 0 && (
                  <button className="history-clear-btn" onClick={handleClearHistory}>
                    <Trash2 size={13} /> Clear
                  </button>
                )}
                <button className="history-close" onClick={() => setShowHistory(false)}>
                  ×
                </button>
              </div>
            </div>

            {analytics && analytics.total_runs > 0 && (
              <div className="analytics-bar">
                <div>
                  <span>Runs</span>
                  <b>{analytics.total_runs}</b>
                </div>
                <div>
                  <span>Tokens saved</span>
                  <b>{analytics.total_tokens_saved.toLocaleString()}</b>
                </div>
                <div>
                  <span>Avg TRR</span>
                  <b>{analytics.avg_reduction_rate}%</b>
                </div>
              </div>
            )}

            {historyLoading && <p className="history-status">Loading…</p>}
            {historyError && <p className="history-status error">{historyError}</p>}
            {!historyLoading && !historyError && history.length === 0 && (
              <p className="history-status">No history yet.</p>
            )}

            <div className="history-list">
              {history.map((item) => (
                <button
                  type="button"
                  className="history-item history-item-btn"
                  key={item.id}
                  onClick={() => loadHistoryItem(item.id)}
                >
                  <div className="history-item-main">
                    <b>{item.filename}</b>
                    <span className="history-item-date">
                      {item.created_at ? new Date(item.created_at).toLocaleString() : ""}
                    </span>
                  </div>
                  <span className="history-item-reduction">
                    {item.metrics?.token_reduction_rate ?? "–"}% reduced
                    {item.evaluation?.rougeL_f1 != null && (
                      <> · R-L {item.evaluation.rougeL_f1}</>
                    )}
                    {item.evaluation?.bertscore_f1 != null && (
                      <> · F1 {item.evaluation.bertscore_f1}</>
                    )}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>
      )}

      <main className="container">
        {!result ? (
          <section className="workspace">
            <div
              className={`dropzone ${dragging ? "dragging" : ""} ${files.length > 0 ? "has-file" : ""}`}
              onDragOver={(e) => {
                e.preventDefault();
                setDragging(true);
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDragging(false);
                handleFiles(e.dataTransfer.files);
              }}
              onClick={() => document.getElementById("file-input").click()}
            >
              <input
                id="file-input"
                type="file"
                accept=".txt,.docx,.pdf,.png,.jpg,.jpeg,.tif,.tiff"
                multiple
                hidden
                onChange={(e) => {
                  handleFiles(e.target.files);
                  e.target.value = "";
                }}
              />
              <Upload size={22} className="upload-icon" />
              {files.length > 0 ? (
                <>
                  <p className="dropzone-name">
                    {files.length === 1
                      ? files[0].name
                      : `${files.length} files selected (multimodal fusion)`}
                  </p>
                  <p className="dropzone-sub">
                    Click or drop to add more files (up to 10)
                  </p>
                  <div
                    className="file-chips"
                    onClick={(e) => e.stopPropagation()}
                  >
                    {files.map((f, idx) => (
                      <span className="file-chip" key={`${f.name}-${idx}`}>
                        {f.name} ({(f.size / 1024).toFixed(1)} KB)
                        <button
                          type="button"
                          onClick={() => removeFile(idx)}
                          aria-label={`Remove ${f.name}`}
                        >
                          <X size={11} />
                        </button>
                      </span>
                    ))}
                  </div>
                </>
              ) : (
                <>
                  <p className="dropzone-name">Drop one or more files, or click to browse</p>
                  <p className="dropzone-sub">
                    .txt, .docx, .pdf, .png, .jpg, .tiff — up to 10 MB each
                  </p>
                </>
              )}
            </div>

            <div className="controls">
              <label>
                <span>Task / query (optional)</span>
                <textarea
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="e.g. Summarize key findings, or 'only introduction'"
                />
              </label>
              <label>
                <span>
                  Compression target — <b>{Math.round(targetReduction * 100)}%</b>
                </span>
                <input
                  type="range"
                  min="0.1"
                  max="0.9"
                  step="0.05"
                  value={targetReduction}
                  onChange={(e) => setTargetReduction(Number(e.target.value))}
                />
              </label>
            </div>

            <div className="budget-controls">
              <label>
                <span>Max tokens (optional)</span>
                <input
                  type="number"
                  min="1"
                  step="1"
                  value={maxTokens}
                  onChange={(e) => setMaxTokens(e.target.value)}
                  placeholder="No hard limit"
                />
                <small>Caps the complete prompt (context, query, wrappers, and reserved tokens).</small>
              </label>
              <label>
                <span>Reserved system tokens (optional)</span>
                <input
                  type="number"
                  min="0"
                  step="1"
                  value={reservedTokens}
                  onChange={(e) => setReservedTokens(e.target.value)}
                  placeholder="0"
                />
                <small>Extra headroom reserved for your downstream system prompt.</small>
              </label>
              <label>
                <span>Tokenizer</span>
                <select
                  value={tokenizerName}
                  onChange={(e) => setTokenizerName(e.target.value)}
                >
                  <option value="cl100k_base">cl100k_base (default)</option>
                  <option value="o200k_base">o200k_base (GPT-4o)</option>
                  <option value="p50k_base">p50k_base</option>
                </select>
                <small>Encoding used for budgeting and final verification.</small>
              </label>
            </div>

            <div className="options-row">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={evaluateQuality}
                  onChange={(e) => setEvaluateQuality(e.target.checked)}
                />
                <span>Evaluate quality (BERTScore + ROUGE)</span>
              </label>

              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={useAbstractive}
                  onChange={(e) => setUseAbstractive(e.target.checked)}
                />
                <span>
                  <Sparkles size={13} /> Abstractive refinement (BART)
                </span>
              </label>
            </div>

            {error && <div className="error">{error}</div>}

            <button className="primary-btn" disabled={files.length === 0 || loading} onClick={run}>
              {loading ? (
                <>
                  <span className="spinner"></span>{" "}
                  {evaluateQuality ? "Optimizing & evaluating…" : "Optimizing…"}
                </>
              ) : files.length > 1 ? (
                `Fuse & Optimize (${files.length} files)`
              ) : (
                "Optimize"
              )}
            </button>
          </section>
        ) : (
          <section className="results">
            <div className="result-header">
              <div>
                <h2>{result.filename}</h2>
                <div className="source-meta">
                  {sourceInfo && (
                    <span className="source-badge">
                      <sourceInfo.icon size={13} />
                      {sourceInfo.label}
                    </span>
                  )}
                  {result.metrics?.equations_preserved > 0 && (
                    <span className="source-badge">
                      <Sigma size={13} />
                      {result.metrics.equations_preserved}{" "}
                      {result.metrics.equations_preserved === 1 ? "equation" : "equations"} preserved
                    </span>
                  )}
                  {result.source?.tables_found > 0 && (
                    <span className="source-badge">
                      <Table2 size={13} />
                      {result.source.tables_found}{" "}
                      {result.source.tables_found === 1 ? "table" : "tables"} extracted
                    </span>
                  )}
                  {result.strategy?.abstractive_model && (
                    <span className="source-badge">
                      <Sparkles size={13} />
                      BART refined
                    </span>
                  )}
                  {result.strategy?.grammar_preserving_light_mode && (
                    <span className="source-badge">Grammar-preserving</span>
                  )}
                  {result.strategy?.query_aware_ranking && (
                    <span className="source-badge">Query-aware</span>
                  )}
                  {result.section?.found && (
                    <span className="source-badge">
                      {result.section.requested} section only
                    </span>
                  )}
                  {result.metrics?.budget?.requested_max_tokens != null && (
                    <span
                      className={`source-badge ${
                        result.metrics.budget.budget_achieved ? "budget-ok" : "budget-warn"
                      }`}
                    >
                      {result.metrics.budget.budget_achieved
                        ? `Within budget (${result.metrics.budget.effective_total_tokens ?? result.metrics.budget.final_prompt_tokens}/${result.metrics.budget.requested_max_tokens})`
                        : `Over budget (${result.metrics.budget.effective_total_tokens ?? result.metrics.budget.final_prompt_tokens}/${result.metrics.budget.requested_max_tokens})`}
                    </span>
                  )}
                </div>

                {result.metrics?.budget?.warning && (
                  <div className="image-description">
                    <AlertCircle size={14} />
                    <span>{result.metrics.budget.warning}</span>
                  </div>
                )}

                {result.section && !result.section.found && (
                  <div className="image-description">
                    <AlertCircle size={14} />
                    <span>
                      Couldn't find a "{result.section.requested}" section in this
                      document — optimized the full text instead.
                    </span>
                  </div>
                )}

                {result.strategy?.abstractive_error && (
                  <div className="image-description">
                    <AlertCircle size={14} />
                    <span>
                      BART refinement skipped: {result.strategy.abstractive_error}
                    </span>
                  </div>
                )}

                {result.source?.source_type === "pdf" && (
                  <p className="pdf-page-summary">
                    {result.source.typed_pages} typed page
                    {result.source.typed_pages === 1 ? "" : "s"}
                    {result.source.ocr_pages > 0 && (
                      <>
                        {" "}
                        · {result.source.ocr_pages} scanned page
                        {result.source.ocr_pages === 1 ? "" : "s"} via OCR
                      </>
                    )}
                    {result.source.blank_pages > 0 && (
                      <> · {result.source.blank_pages} blank skipped</>
                    )}
                  </p>
                )}

                {result.source?.description && !result.source?.has_text && (
                  <div className="image-description">
                    <AlertCircle size={14} />
                    <span>{result.source.description}</span>
                  </div>
                )}
              </div>

              <div className="actions">
                {files.length === 1 && (
                  <button onClick={runSensitivity} disabled={sensitivityLoading}>
                    <BarChart3 size={14} />
                    {sensitivityLoading ? "Analyzing…" : "Sensitivity"}
                  </button>
                )}
                <button onClick={copy}>
                  {copied ? <CheckCircle2 size={14} /> : <Copy size={14} />}
                  {copied ? "Copied" : "Copy"}
                </button>
                <button onClick={download}>
                  <Download size={14} /> Download
                </button>
                <button
                  onClick={() => {
                    setResult(null);
                    setFiles([]);
                    setPromptView("optimized");
                    setCopied(false);
                    setSensitivity(null);
                    setSensitivityError("");
                    setLlmResponse(null);
                    setLlmError("");
                    setWebChatNotice("");
                    setCompareResult(null);
                    setCompareError("");
                  }}
                >
                  <RotateCcw size={14} /> New
                </button>
              </div>
            </div>

            <div className="metrics">
              <Metric
                label="Token reduction"
                value={`${result.metrics.token_reduction_rate}%`}
                accent
              />
              <Metric
                label="Original tokens"
                value={result.metrics.original_tokens.toLocaleString()}
              />
              <Metric
                label="Optimized tokens"
                value={result.metrics.optimized_tokens.toLocaleString()}
              />
              <Metric
                label="Duplicates removed"
                value={result.metrics.duplicate_sentences_removed}
              />
            </div>

            {result.evaluation && (
              <div className="panel eval-panel">
                <div className="panel-title">
                  <span>Quality evaluation</span>
                </div>
                {result.evaluation.error && result.evaluation.rouge1_f1 == null ? (
                  <p className="eval-error">{result.evaluation.error}</p>
                ) : (
                  <div className="eval-grid">
                    <Metric
                      label="BERTScore F1"
                      value={formatScore(result.evaluation.bertscore_f1)}
                      accent
                    />
                    <Metric
                      label="ROUGE-1 F1"
                      value={formatScore(result.evaluation.rouge1_f1)}
                    />
                    <Metric
                      label="ROUGE-2 F1"
                      value={formatScore(result.evaluation.rouge2_f1)}
                    />
                    <Metric
                      label="ROUGE-L F1"
                      value={formatScore(result.evaluation.rougeL_f1)}
                    />
                  </div>
                )}
                {result.evaluation.error && result.evaluation.rouge1_f1 != null && (
                  <p className="eval-error">{result.evaluation.error}</p>
                )}
              </div>
            )}

            {sensitivityError && <div className="error">{sensitivityError}</div>}

            {sensitivity && (
              <div className="panel sensitivity-panel">
                <div className="panel-title">
                  <span>
                    Compression sensitivity analysis · {sensitivity.original_tokens.toLocaleString()} base tokens
                  </span>
                  <button
                    type="button"
                    className="csv-export-btn"
                    onClick={exportSensitivityCsv}
                  >
                    <Download size={12} /> CSV
                  </button>
                </div>
                <table className="sensitivity-table">
                  <thead>
                    <tr>
                      <th>Target</th>
                      <th>Tokens</th>
                      <th>TRR</th>
                      <th>ROUGE-1</th>
                      <th>ROUGE-L</th>
                      <th>Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {sensitivity.points.map((pt) => (
                      <tr key={pt.target_reduction}>
                        <td>{Math.round(pt.target_reduction * 100)}%</td>
                        <td>{pt.optimized_tokens.toLocaleString()}</td>
                        <td>
                          <div className="bar-cell">
                            <span
                              className="bar-fill"
                              style={{
                                width: `${Math.max(0, Math.min(100, pt.token_reduction_rate))}%`,
                              }}
                            />
                            <b>{pt.token_reduction_rate}%</b>
                          </div>
                        </td>
                        <td>{formatScore(pt.rouge1_f1)}</td>
                        <td>{formatScore(pt.rougeL_f1)}</td>
                        <td>{formatLatency(pt.compression_ms)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

            <div className="result-grid">
              <div className="panel">
                <div className="panel-title">
                  <span>
                    {promptView === "optimized"
                      ? `Optimized prompt · ${result.metrics.optimized_tokens.toLocaleString()} tokens`
                      : `Original extracted · ${result.metrics.original_tokens.toLocaleString()} tokens`}
                  </span>
                  {result.original_text && (
                    <div className="llm-mode-tabs">
                      <button
                        type="button"
                        className={promptView === "optimized" ? "active" : ""}
                        onClick={() => setPromptView("optimized")}
                      >
                        Optimized
                      </button>
                      <button
                        type="button"
                        className={promptView === "original" ? "active" : ""}
                        onClick={() => setPromptView("original")}
                      >
                        Original
                      </button>
                    </div>
                  )}
                </div>
                <pre>
                  {promptView === "optimized"
                    ? result.assembled_prompt
                    : result.original_text}
                </pre>
              </div>

              <div className="panel">
                <div className="panel-title">
                  Pipeline
                  {result.metrics?.latency_ms?.total != null && (
                    <span>{formatLatency(result.metrics.latency_ms.total)}</span>
                  )}
                </div>
                <div className="stage-list">
                  {Object.entries(result.metrics.stage_tokens).map(([name, value]) => (
                    <div className="stage" key={name}>
                      <span>{name.replaceAll("_", " ")}</span>
                      <b>{value.toLocaleString()}</b>
                    </div>
                  ))}
                </div>
                {(() => {
                  const saved = Math.max(
                    0,
                    result.metrics.original_tokens - result.metrics.optimized_tokens
                  );
                  if (saved <= 0) return null;
                  const per1k = (saved * 1000) / 1_000_000;
                  return (
                    <div className="pipeline-sub">
                      <div className="pipeline-sub-title">Est. savings / 1k calls</div>
                      <div className="stage">
                        <span>GPT-4o ($2.50/1M)</span>
                        <b>{formatUsd(per1k * 2.5)}</b>
                      </div>
                      <div className="stage">
                        <span>Claude ($3.00/1M)</span>
                        <b>{formatUsd(per1k * 3.0)}</b>
                      </div>
                      <div className="stage">
                        <span>Gemini Flash ($0.15/1M)</span>
                        <b>{formatUsd(per1k * 0.15)}</b>
                      </div>
                    </div>
                  );
                })()}
                {result.metrics?.latency_ms && (
                  <div className="pipeline-sub">
                    <div className="pipeline-sub-title">Stage latency</div>
                    <div className="stage">
                      <span>Extraction</span>
                      <b>{formatLatency(result.metrics.latency_ms.extraction)}</b>
                    </div>
                    <div className="stage">
                      <span>Compression</span>
                      <b>{formatLatency(result.metrics.latency_ms.compression)}</b>
                    </div>
                    <div className="stage">
                      <span>Assembly</span>
                      <b>{formatLatency(result.metrics.latency_ms.assembly)}</b>
                    </div>
                    {result.metrics.latency_ms.evaluation != null && (
                      <div className="stage">
                        <span>Evaluation</span>
                        <b>{formatLatency(result.metrics.latency_ms.evaluation)}</b>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>

            <div className="panel llm-panel">
              <div className="panel-title">
                <span>Send optimized prompt to AI</span>
                <div className="llm-mode-tabs">
                  <button
                    type="button"
                    className={llmMode === "browser" ? "active" : ""}
                    onClick={() => setLlmMode("browser")}
                  >
                    Open in Browser
                  </button>
                  <button
                    type="button"
                    className={llmMode === "api" ? "active" : ""}
                    onClick={() => setLlmMode("api")}
                  >
                    API Mode
                  </button>
                  <button
                    type="button"
                    className={llmMode === "compare" ? "active" : ""}
                    onClick={() => setLlmMode("compare")}
                  >
                    Compare A/B
                  </button>
                </div>
              </div>

              {llmMode === "browser" ? (
                <div className="web-chat-body">
                  <div className="web-chat-grid">
                    {WEB_CHAT_TARGETS.map((target) => (
                      <button
                        key={target.id}
                        type="button"
                        className="web-chat-btn"
                        onClick={() => openInWebChat(target)}
                      >
                        <span className="web-chat-name">
                          {target.name} <ExternalLink size={12} />
                        </span>
                        <span className="web-chat-hint">Copy &amp; Open</span>
                      </button>
                    ))}
                  </div>
                  {webChatNotice && (
                    <div className="web-chat-notice">
                      <CheckCircle2 size={14} />
                      <span>{webChatNotice}</span>
                    </div>
                  )}
                </div>
              ) : llmMode === "api" ? (
                <>
                  <div className="llm-controls">
                    <select
                      value={selectedProvider}
                      onChange={(e) => setSelectedProvider(e.target.value)}
                    >
                      {(providers.length > 0
                        ? providers
                        : [
                            { id: "gemini", name: "Google Gemini", configured: false },
                            { id: "openai", name: "OpenAI", configured: false },
                            { id: "anthropic", name: "Anthropic Claude", configured: false },
                          ]
                      ).map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                          {p.configured ? " (ready)" : ""}
                        </option>
                      ))}
                    </select>
                    <input
                      type="password"
                      placeholder={
                        activeProvider?.configured
                          ? "Using API key from .env (optional override)"
                          : "Enter API key (never stored)"
                      }
                      value={llmApiKey}
                      onChange={(e) => setLlmApiKey(e.target.value)}
                    />
                    <button
                      className="llm-send-btn"
                      onClick={sendToLLM}
                      disabled={llmLoading}
                    >
                      <Send size={13} />
                      {llmLoading ? "Sending…" : "Send"}
                    </button>
                  </div>
                  {llmError && <div className="error llm-error">{llmError}</div>}
                  {llmResponse?.content && (
                    <>
                      {llmResponse.latency_ms != null && (
                        <div className="llm-latency">
                          Response time: {formatLatency(llmResponse.latency_ms)}
                        </div>
                      )}
                      <pre className="llm-output">{llmResponse.content}</pre>
                    </>
                  )}
                </>
              ) : (
                <div className="compare-body">
                  <div className="compare-query-row">
                    <input
                      type="text"
                      placeholder="Question / task for both Raw & Optimized prompts (default: summarize key points)"
                      value={compareQuery}
                      onChange={(e) => setCompareQuery(e.target.value)}
                    />
                  </div>
                  <div className="llm-controls compare-controls">
                    <select
                      value={selectedProvider}
                      onChange={(e) => setSelectedProvider(e.target.value)}
                    >
                      {(providers.length > 0
                        ? providers
                        : [
                            { id: "gemini", name: "Google Gemini", configured: false },
                            { id: "openai", name: "OpenAI", configured: false },
                            { id: "anthropic", name: "Anthropic Claude", configured: false },
                          ]
                      ).map((p) => (
                        <option key={p.id} value={p.id}>
                          {p.name}
                          {p.configured ? " (ready)" : ""}
                        </option>
                      ))}
                    </select>
                    <input
                      type="password"
                      placeholder={
                        activeProvider?.configured
                          ? "Using API key from .env (optional override)"
                          : "Enter API key (never stored)"
                      }
                      value={llmApiKey}
                      onChange={(e) => setLlmApiKey(e.target.value)}
                    />
                    <button
                      className="llm-send-btn"
                      onClick={runComparison}
                      disabled={compareLoading}
                    >
                      <Scale size={13} />
                      {compareLoading ? "Comparing…" : "Compare A/B"}
                    </button>
                  </div>
                  <label className="checkbox-row compare-opt">
                    <input
                      type="checkbox"
                      checked={compareBertscore}
                      onChange={(e) => setCompareBertscore(e.target.checked)}
                    />
                    <span>Compute Answer BERTScore F1 (semantic equivalence)</span>
                  </label>

                  {compareError && <div className="error llm-error">{compareError}</div>}

                  {compareResult && (
                    <div className="compare-results">
                      <div className="compare-summary-head">
                        <span className="compare-badge">
                          {compareResult.provider} · {compareResult.model}
                        </span>
                        <button
                          type="button"
                          className="csv-export-btn"
                          onClick={exportComparisonJson}
                        >
                          <Download size={12} /> Export JSON
                        </button>
                      </div>

                      <div className="compare-metrics">
                        <div className="metric accent">
                          <span>Answer BERTScore F1</span>
                          <strong>{formatScore(compareResult.summary.answer_bertscore_f1)}</strong>
                        </div>
                        <div className="metric">
                          <span>Answer ROUGE-L F1</span>
                          <strong>{formatScore(compareResult.summary.answer_rougeL_f1)}</strong>
                          <small>
                            R-1 {formatScore(compareResult.summary.answer_rouge1_f1)} · R-2{" "}
                            {formatScore(compareResult.summary.answer_rouge2_f1)}
                          </small>
                        </div>
                        <div className="metric accent">
                          <span>Actual tokens saved</span>
                          <strong>{compareResult.summary.tokens_saved.toLocaleString()}</strong>
                          <small>{compareResult.summary.token_reduction_rate}% fewer input tokens</small>
                        </div>
                        <div className="metric">
                          <span>Latency &amp; est. savings</span>
                          <strong>
                            {compareResult.summary.latency_saved_ms >= 0
                              ? `${formatLatency(compareResult.summary.latency_saved_ms)} faster`
                              : `${formatLatency(Math.abs(compareResult.summary.latency_saved_ms))} slower`}
                          </strong>
                          <small>
                            {formatUsd(compareResult.summary.estimated_cost_saved_per_1k_usd)} / 1k calls
                          </small>
                        </div>
                      </div>

                      {compareResult.summary.evaluation_error && (
                        <p className="eval-error">{compareResult.summary.evaluation_error}</p>
                      )}

                      <div className="compare-grid">
                        <div className="compare-card">
                          <div className="compare-card-head">
                            <b>Raw Prompt Answer</b>
                            <span>
                              {compareResult.summary.raw_input_tokens.toLocaleString()} tokens ·{" "}
                              {formatLatency(compareResult.summary.raw_latency_ms)}
                            </span>
                          </div>
                          {compareResult.raw_response.error ? (
                            <div className="error llm-error">{compareResult.raw_response.error}</div>
                          ) : (
                            <pre className="compare-output">{compareResult.raw_response.content}</pre>
                          )}
                        </div>
                        <div className="compare-card optimized">
                          <div className="compare-card-head">
                            <b>Optimized Prompt Answer</b>
                            <span>
                              {compareResult.summary.optimized_input_tokens.toLocaleString()} tokens ·{" "}
                              {formatLatency(compareResult.summary.optimized_latency_ms)} · -
                              {compareResult.summary.token_reduction_rate}%
                            </span>
                          </div>
                          {compareResult.optimized_response.error ? (
                            <div className="error llm-error">
                              {compareResult.optimized_response.error}
                            </div>
                          ) : (
                            <pre className="compare-output">
                              {compareResult.optimized_response.content}
                            </pre>
                          )}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        )}
      </main>
    </div>
  );
}

function Metric({ label, value, accent }) {
  return (
    <div className={`metric ${accent ? "accent" : ""}`}>
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

export default App;
