"use strict";

const names = [
  "main", "alpha-select", "new-alpha", "status", "save-version", "run", "shortcut", "error", "retry",
  "active-alpha", "editor-state", "highlight", "expression", "run-settings", "universe",
  "start-date", "end-date", "alpha-name", "category", "tags", "metadata", "save-details",
  "delete-alpha", "version-select", "version-date", "submit-alpha", "submission-status",
  "preview-empty", "preview", "preview-select", "preview-date", "preview-rows", "stale-results",
  "pnl-summary", "pnl-total", "pnl-chart", "chart-empty", "pnl-point", "point-controls",
  "point-date", "point-cumulative", "point-daily", "metrics-empty", "metrics", "overview-metrics",
  "yearly-rows", "correlation-context", "correlation-status", "correlation-results", "correlation-empty", "correlations", "correlation-rows",
];
const ui = Object.fromEntries(names.map(id => [id, document.getElementById(id)]));

const number = new Intl.NumberFormat(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
const sampleNumber = new Intl.NumberFormat(undefined, {maximumSignificantDigits: 8});
const percent = new Intl.NumberFormat(undefined, {style: "percent", maximumFractionDigits: 2});
const dollars = new Intl.NumberFormat("en-US", {style: "currency", currency: "USD"});
const axisDollars = new Intl.NumberFormat("en-US", {
  style: "currency", currency: "USD", notation: "compact", maximumFractionDigits: 2,
});
const axisDate = new Intl.DateTimeFormat(undefined, {month: "short", year: "numeric", timeZone: "UTC"});
const display = (value, formatter = number) => Number.isFinite(value) ? formatter.format(value) : "—";
const margin = value => Number.isFinite(value) ? `${number.format(value)} bps` : "—";
const metricColumns = [
  ["sharpe", "Sharpe", display], ["turnover", "Turnover", value => display(value, percent)],
  ["fitness", "Fitness", display], ["returns", "Returns", value => display(value, percent)],
  ["drawdown", "Drawdown", value => display(value, percent)], ["margin_bps", "Margin", margin],
];

let config = null;
let libraryReady = false;
let busy = false;
let alphas = [];
let activeAlpha = null;
let versions = [];
let activeVersion = null;
let previews = [];
let plotRows = [];
let plotBounds = null;
let evaluatedRun = null;
let runCheck = null;
let savedCheck = null;
let correlationRequestId = 0;
let correlationAbortController = null;
let correlationLoading = false;

const CORRELATION_LOADING_MESSAGE = "Checking correlations for latest saved version…";

function setCorrelationBusy(isBusy) {
  const results = ui["correlation-results"];
  if (!results) return;
  if (isBusy) results.setAttribute("aria-busy", "true");
  else results.removeAttribute("aria-busy");
}

function correlationSummary(rows) {
  if (!rows.length) return "Correlations loaded: none available";
  const blockingCount = rows.filter(row => row.blocking).length;
  if (blockingCount) return `Correlations loaded: ${blockingCount} blocking submission`;
  return `Correlations loaded: ${rows.length} checked, none blocking`;
}

function cancelCorrelationRequest() {
  const wasLoading = correlationLoading;
  correlationRequestId += 1;
  if (correlationAbortController) {
    correlationAbortController.abort();
    correlationAbortController = null;
  }
  correlationLoading = false;
  setCorrelationBusy(false);
  setLiveStatus(ui["correlation-status"], "", false);
  if (wasLoading && !evaluatedRun) renderSavedCorrelations();
}

function readRun() {
  return {
    expression: ui.expression.value,
    universe: ui.universe.value,
    startDate: ui["start-date"].value,
    endDate: ui["end-date"].value,
  };
}

function readDetails() {
  const previousTags = activeAlpha?.tags ?? [];
  const tags = ui.tags.value === previousTags.join(", ") ? previousTags :
    [...new Set(ui.tags.value.split(",").map(tag => tag.trim()).filter(Boolean))];
  return {
    name: ui["alpha-name"].value.trim(),
    category: ui.category.value.trim(),
    tags,
  };
}

let savedRun = readRun();
const sameRun = (a, b) => a.expression === b.expression && a.universe === b.universe &&
  a.startDate === b.startDate && a.endDate === b.endDate;
const runDirty = () => !sameRun(readRun(), savedRun);
const detailsDirty = () => {
  const {name, category, tags} = readDetails();
  const previousTags = activeAlpha?.tags ?? [];
  return name !== (activeAlpha?.name ?? "") || category !== (activeAlpha?.category ?? "") ||
    tags.length !== previousTags.length || tags.some((tag, index) => tag !== previousTags[index]);
};
const alphaURL = alpha => `/api/alphas/${encodeURIComponent(alpha.id)}`;
const versionName = version => `Version ${version.version}`;
const allowDiscard = dirty => !dirty || window.confirm("Discard unsaved changes?");

const STALE_RESULTS_MESSAGE = "These results are from the previous run. Run again to apply your edits.";
const invalidFields = new Set();
const liveMessages = new WeakMap();

function setErrorBanner(message = "") {
  ui.error.classList.toggle("live-hidden", !message);
  ui.error.textContent = message;
}

function setFieldError(field, message) {
  clearAllFieldErrors();
  if (field) {
    field.setAttribute("aria-invalid", "true");
    const ids = (field.getAttribute("aria-describedby") || "").split(/\s+/).filter(Boolean);
    if (!ids.includes("error")) ids.push("error");
    field.setAttribute("aria-describedby", ids.join(" "));
    invalidFields.add(field);
  }
  setErrorBanner(message);
  field?.focus();
}

function clearFieldError(field) {
  if (!field) return;
  if (field.hasAttribute("aria-invalid")) field.removeAttribute("aria-invalid");
  const describedBy = field.getAttribute("aria-describedby");
  if (describedBy) {
    const ids = describedBy.split(/\s+/).filter(id => id && id !== "error");
    if (ids.length) field.setAttribute("aria-describedby", ids.join(" "));
    else field.removeAttribute("aria-describedby");
  }
  invalidFields.delete(field);
}

function clearAllFieldErrors() {
  for (const field of [...invalidFields]) clearFieldError(field);
}

function setLiveStatus(element, text, visible = Boolean(text)) {
  const nextText = visible ? text : "";
  const previous = liveMessages.get(element) ?? element.textContent;
  element.classList.toggle("live-hidden", !visible);
  if (previous !== nextText) {
    element.textContent = nextText;
    liveMessages.set(element, nextText);
  } else if (!liveMessages.has(element)) {
    liveMessages.set(element, nextText);
  }
}

function showError(message = "") {
  clearAllFieldErrors();
  setErrorBanner(message);
}

class RequestError extends Error {
  constructor(message, status, detail) {
    super(message);
    this.status = status;
    this.detail = detail;
  }
}

async function request(url, method = "GET", data, signal) {
  const options = {method, headers: {Accept: "application/json"}};
  if (signal) options.signal = signal;
  if (data !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(data);
  }
  const response = await fetch(url, options);
  if (response.status === 204) return null;
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const detail = payload?.detail ?? payload?.error ?? payload?.message;
    const message = Array.isArray(detail) ? detail.map(item => item.msg).filter(Boolean).join("\n") :
      typeof detail === "string" ? detail : detail?.message;
    throw new RequestError(message || `The server returned HTTP ${response.status}.`, response.status, detail);
  }
  if (payload === null) throw new Error("The server returned an invalid JSON response.");
  return payload;
}

function canFocus(element) {
  if (!(element instanceof HTMLElement) || !element.isConnected) return false;
  if (element.hidden || element.closest("[hidden]") || element.closest("[inert]")) return false;
  if (element.matches(":disabled")) return false;
  if (element.tabIndex < 0 && !element.hasAttribute("tabindex")) return false;
  if (element.getClientRects().length === 0) return false;
  const style = getComputedStyle(element);
  return style.display !== "none" && style.visibility !== "hidden" && style.visibility !== "collapse";
}

async function perform(progress, operation, fallbackFocus = []) {
  if (busy) return;
  const focused = document.activeElement;
  busy = true;
  ui.status.textContent = progress;
  clearAllFieldErrors();
  showError();
  syncControls();
  try {
    ui.status.textContent = await operation();
  } catch (error) {
    ui.status.textContent = "Action failed";
    showError(error.message);
  } finally {
    busy = false;
    syncControls();
    if ((!document.activeElement || document.activeElement === document.body || !canFocus(document.activeElement)) &&
        focused instanceof HTMLElement && focused !== document.body) {
      const fallbacks = Array.isArray(fallbackFocus) ? fallbackFocus : fallbackFocus ? [fallbackFocus] : [];
      const target = [focused, ...fallbacks, ui.main].find(canFocus);
      target?.focus({preventScroll: true});
    }
  }
}

function syncControls() {
  const unsavedRun = runDirty();
  const unsavedDetails = detailsDirty();
  const latestVersion = activeVersion && activeVersion === versions[0];
  ui.expression.disabled = !config && busy;
  ui.expression.readOnly = busy;
  ui["run-settings"].disabled = busy || !config;
  ui.metadata.disabled = busy || !libraryReady;
  ui["alpha-select"].disabled = busy || !alphas.length;
  ui["new-alpha"].disabled = busy;
  ui["version-select"].disabled = busy || !versions.length;
  ui["save-version"].disabled = busy || !config || !libraryReady;
  ui["save-details"].disabled = busy || !libraryReady || !unsavedDetails;
  ui["delete-alpha"].disabled = busy || !activeAlpha;
  ui["submit-alpha"].disabled = busy || !latestVersion || unsavedRun;
  ui.run.disabled = busy || !config;
  ui.retry.disabled = busy;
  ui.retry.hidden = Boolean(config && libraryReady);
  ui["active-alpha"].textContent = ui["alpha-name"].value.trim() || "Untitled draft";
  ui["editor-state"].textContent = unsavedRun || unsavedDetails ? "Unsaved changes" :
    activeVersion ? versionName(activeVersion) : "Draft";
  const stale = Boolean(evaluatedRun && !sameRun(evaluatedRun, readRun()));
  setLiveStatus(ui["stale-results"], STALE_RESULTS_MESSAGE, stale);
  const submissionVisible = Boolean(activeAlpha?.status);
  let submissionMessage = "";
  if (submissionVisible) {
    if (activeVersion && !latestVersion) submissionMessage = "Select the latest version to submit.";
    else if (unsavedRun) submissionMessage = "Save a version to submit your edits.";
    else submissionMessage = activeAlpha.status === "submitted" ? "Submitted locally" : "Draft";
  }
  setLiveStatus(ui["submission-status"], submissionMessage, submissionVisible);
}

function renderAlphaOptions() {
  const placeholder = new Option(alphas.length ? "Saved alphas" : "No saved alphas", "");
  placeholder.disabled = true;
  ui["alpha-select"].replaceChildren(placeholder, ...alphas.map(alpha => new Option(alpha.name, alpha.id)));
  ui["alpha-select"].value = activeAlpha?.id ?? "";
}

function renderVersions() {
  const placeholder = new Option(versions.length ? "Select version" : "No versions saved", "");
  placeholder.disabled = true;
  ui["version-select"].replaceChildren(placeholder, ...versions.map(version => new Option(versionName(version), version.id)));
  ui["version-select"].value = activeVersion?.id ?? "";
  setDate(ui["version-date"], activeVersion?.created_at?.slice(0, 10));
}

function setDate(time, isoDate) {
  time.hidden = !isoDate;
  time.dateTime = isoDate || "";
  time.textContent = isoDate || "";
}

function useDetails(alpha) {
  activeAlpha = alpha;
  ui["alpha-name"].value = alpha?.name ?? "";
  ui.category.value = alpha?.category ?? "";
  ui.tags.value = alpha?.tags?.join(", ") ?? "";
}

function useVersion(version) {
  activeVersion = version;
  ui.expression.value = version?.expression ?? "";
  const universe = version?.universe ?? config?.universes[0] ?? "";
  if (universe && !Array.from(ui.universe.options).some(option => option.value === universe)) {
    ui.universe.add(new Option(universe, universe));
  }
  ui.universe.value = universe;
  ui["start-date"].value = version?.startDate ?? config?.startDate ?? "";
  ui["end-date"].value = version?.endDate ?? config?.endDate ?? "";
  savedRun = readRun();
  highlightExpression();
  renderVersions();
}

function applyConfig(data) {
  config = data;
  const {universe, startDate, endDate} = readRun();
  ui.universe.replaceChildren(...data.universes.map(value => new Option(value, value)));
  if (universe && !data.universes.includes(universe)) ui.universe.add(new Option(universe, universe));
  ui.universe.value = universe || data.universes[0] || "";
  ui["start-date"].value = startDate || data.startDate;
  ui["end-date"].value = endDate || data.endDate;
  for (const input of [ui["start-date"], ui["end-date"]]) {
    input.min = data.startDate;
    input.max = data.endDate;
  }
  if (!activeVersion) savedRun = {...readRun(), expression: savedRun.expression};
}

function initialize() {
  return perform("Loading workspace…", async () => {
    const pending = [];
    if (!config) pending.push(request("/api/config").then(applyConfig));
    if (!libraryReady) pending.push(request("/api/alphas").then(rows => {
      alphas = rows;
      libraryReady = true;
      renderAlphaOptions();
    }));
    const responses = await Promise.allSettled(pending);
    const errors = responses.filter(result => result.status === "rejected").map(result => result.reason.message);
    if (errors.length) throw new Error(errors.join("\n"));
    return "Ready";
  }, [ui.expression]);
}

function resetDraft() {
  cancelCorrelationRequest();
  useDetails(null);
  versions = [];
  savedCheck = null;
  useVersion(null);
  renderAlphaOptions();
  renderEvaluation(null);
}

async function loadSavedCorrelations(alpha, latest) {
  cancelCorrelationRequest();
  const requestId = correlationRequestId;
  const alphaId = alpha.id;
  const versionId = latest.id;
  const controller = new AbortController();
  correlationAbortController = controller;
  correlationLoading = true;
  setCorrelationBusy(true);
  if (!evaluatedRun) {
    renderSavedCorrelations();
    setLiveStatus(ui["correlation-status"], CORRELATION_LOADING_MESSAGE, true);
  }
  try {
    const rows = await request(`${alphaURL(alpha)}/correlations`, "GET", undefined, controller.signal);
    if (requestId !== correlationRequestId || activeAlpha?.id !== alphaId || versions[0]?.id !== versionId) return;
    correlationLoading = false;
    setCorrelationBusy(false);
    savedCheck = rows;
    if (!evaluatedRun) {
      renderSavedCorrelations();
      setLiveStatus(ui["correlation-status"], correlationSummary(rows), true);
    }
  } catch (error) {
    if (error?.name === "AbortError" || requestId !== correlationRequestId || activeAlpha?.id !== alphaId || versions[0]?.id !== versionId) {
      return;
    }
    correlationLoading = false;
    setCorrelationBusy(false);
    setLiveStatus(ui["correlation-status"], "", false);
    if (!evaluatedRun) renderSavedCorrelations();
    showError(error.message);
  } finally {
    if (correlationAbortController === controller) correlationAbortController = null;
    if (requestId === correlationRequestId && correlationLoading) {
      correlationLoading = false;
      setCorrelationBusy(false);
      if (!evaluatedRun) {
        setLiveStatus(ui["correlation-status"], "", false);
        renderSavedCorrelations();
      }
    }
  }
}

async function selectAlpha() {
  const next = alphas.find(alpha => String(alpha.id) === ui["alpha-select"].value);
  if (!next || next === activeAlpha) return;
  if (!allowDiscard(runDirty() || detailsDirty())) {
    ui["alpha-select"].value = activeAlpha?.id ?? "";
    return;
  }
  let latest = null;
  try {
    await perform("Loading alpha…", async () => {
      cancelCorrelationRequest();
      const path = alphaURL(next);
      const rows = await request(`${path}/versions`);
      versions = rows.sort((a, b) => b.version - a.version);
      useDetails(next);
      latest = versions[0] ?? null;
      savedCheck = null;
      useVersion(latest);
      renderEvaluation(null);
      return "Alpha loaded";
    });
  } finally {
    ui["alpha-select"].value = activeAlpha?.id ?? "";
  }
  if (activeAlpha === next && latest) {
    loadSavedCorrelations(next, latest);
  }
}

function selectVersion() {
  const next = versions.find(version => String(version.id) === ui["version-select"].value);
  if (!next || next === activeVersion) return;
  if (!allowDiscard(runDirty())) {
    ui["version-select"].value = activeVersion?.id ?? "";
    return;
  }
  clearAllFieldErrors();
  showError();
  useVersion(next);
  renderEvaluation(null);
  ui.status.textContent = `${versionName(next)} loaded`;
  syncControls();
}

function updateAlpha(saved) {
  const index = alphas.findIndex(alpha => alpha.id === saved.id);
  if (index < 0) alphas.unshift(saved);
  else alphas[index] = saved;
  activeAlpha = saved;
  renderAlphaOptions();
}

function validateDetails() {
  if (readDetails().name) return true;
  setFieldError(ui["alpha-name"], "Enter a name for this alpha.");
  return false;
}

function validateRun() {
  if (!ui.expression.value.trim()) {
    setFieldError(ui.expression, "Enter an alpha expression.");
    return false;
  }
  if (!ui.universe.value) {
    setFieldError(ui.universe, "Select a universe.");
    return false;
  }
  const start = ui["start-date"];
  const end = ui["end-date"];
  if (!start.value) {
    setFieldError(start, "Enter a start date.");
    return false;
  }
  if (!start.checkValidity()) {
    const message = start.min && start.max ?
      `Choose a start date between ${start.min} and ${start.max}.` :
      start.validationMessage || "Enter a valid start date.";
    setFieldError(start, message);
    return false;
  }
  if (!end.value) {
    setFieldError(end, "Enter an end date.");
    return false;
  }
  if (!end.checkValidity()) {
    const message = end.min && end.max ?
      `Choose an end date between ${end.min} and ${end.max}.` :
      end.validationMessage || "Enter a valid end date.";
    setFieldError(end, message);
    return false;
  }
  if (start.value > end.value) {
    setFieldError(end, "The end date must be on or after the start date.");
    return false;
  }
  return true;
}

async function saveDetails() {
  if (!validateDetails()) return;
  await perform("Saving details…", async () => {
    const saved = activeAlpha ? await request(alphaURL(activeAlpha), "PATCH", readDetails()) :
      await request("/api/alphas", "POST", readDetails());
    updateAlpha(saved);
    useDetails(saved);
    return "Details saved";
  }, [ui["alpha-name"], ui["alpha-select"]]);
}

async function saveVersion() {
  if (!validateRun() || (!activeAlpha && !validateDetails())) return;
  await perform("Saving version…", async () => {
    cancelCorrelationRequest();
    const input = readRun();
    if (!activeAlpha) {
      const created = await request("/api/alphas", "POST", readDetails());
      updateAlpha(created);
      useDetails(created);
    }
    const version = await request(`${alphaURL(activeAlpha)}/versions`, "POST", input);
    versions.unshift(version);
    savedCheck = null;
    useVersion(version);
    if (evaluatedRun) renderCorrelations(runCheck, "Last run");
    else renderSavedCorrelations();
    return `${versionName(version)} saved`;
  });
}

function deleteAlpha() {
  if (!activeAlpha || !window.confirm(`Delete “${activeAlpha.name}” and all its versions?`)) return;
  return perform("Deleting alpha…", async () => {
    cancelCorrelationRequest();
    await request(alphaURL(activeAlpha), "DELETE");
    alphas = alphas.filter(alpha => alpha !== activeAlpha);
    resetDraft();
    return "Alpha deleted";
  }, [ui.expression, ui["new-alpha"]]);
}

function submitAlpha() {
  return perform("Checking saved version…", async () => {
    cancelCorrelationRequest();
    try {
      const result = await request(`${alphaURL(activeAlpha)}/submit`, "POST");
      savedCheck = result.correlations;
      updateAlpha({...activeAlpha, status: "submitted"});
      renderSavedCorrelations();
      return "Alpha submitted locally";
    } catch (error) {
      if (error.status === 409 && Array.isArray(error.detail?.correlations)) {
        savedCheck = error.detail.correlations;
        renderSavedCorrelations();
      }
      throw error;
    }
  });
}

function evaluate() {
  if (ui.run.disabled || !validateRun()) return;
  return perform("Running backtest…", async () => {
    cancelCorrelationRequest();
    const input = readRun();
    const data = await request("/api/evaluate", "POST", input);
    renderEvaluation(data, input);
    return "Run complete";
  });
}

const tokens = /(?<comment>#[^\n]*)|(?<string>"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*')|\b(?<call>[A-Za-z_]\w*)(?=[ \t]*\()|(?<number>\b\d+(?:\.\d*)?(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|(?<operator>[+*/=<>!%&|^-])/g;

function highlightExpression() {
  const source = ui.expression.value;
  const fragment = document.createDocumentFragment();
  let offset = 0;
  for (const match of source.matchAll(tokens)) {
    fragment.append(source.slice(offset, match.index));
    const token = document.createElement("span");
    token.className = `token-${Object.keys(match.groups).find(key => match.groups[key] !== undefined)}`;
    token.textContent = match[0];
    fragment.append(token);
    offset = match.index + match[0].length;
  }
  fragment.append(`${source.slice(offset)}\n`);
  ui.highlight.replaceChildren(fragment);
  scrollHighlight();
  syncEditorOverlay();
}

function syncEditorOverlay() {
  const wrap = ui.expression.parentElement;
  if (!wrap) return;
  const drifted = Boolean(ui.expression.value) && Math.abs(ui.highlight.scrollWidth - ui.expression.scrollWidth) > 2;
  wrap.classList.toggle("plain-editor", drifted);
}

function scrollHighlight() {
  ui.highlight.scrollTop = ui.expression.scrollTop;
  ui.highlight.scrollLeft = ui.expression.scrollLeft;
}

function rowOf(label, values) {
  const row = document.createElement("tr");
  const heading = document.createElement("th");
  heading.scope = "row";
  heading.textContent = label;
  row.append(heading);
  for (const value of values) row.insertCell().textContent = value;
  return row;
}

function emptyRow(text, columns) {
  const row = document.createElement("tr");
  const cell = row.insertCell();
  cell.colSpan = columns;
  cell.className = "cell-empty";
  cell.textContent = text;
  return row;
}

function renderPreview() {
  const sample = previews[Number(ui["preview-select"].value)];
  ui.preview.hidden = !sample;
  ui["preview-empty"].hidden = Boolean(sample);
  ui["preview-empty"].textContent = evaluatedRun ? "This run returned no intermediate values." :
    "Run an expression to inspect its intermediate values.";
  setDate(ui["preview-date"], sample?.date);
  const rows = sample?.instruments.map(({id, value}) =>
    rowOf(id, [typeof value === "string" ? value : display(value, sampleNumber)])) ?? [];
  ui["preview-rows"].replaceChildren(...(rows.length ? rows : [emptyRow("No instrument values for this step.", 2)]));
}

function renderCorrelations(rows, context) {
  ui["correlation-context"].hidden = !context;
  ui["correlation-context"].textContent = context;
  ui["correlation-empty"].hidden = Boolean(rows?.length) || correlationLoading;
  ui["correlation-empty"].textContent = correlationLoading ? CORRELATION_LOADING_MESSAGE :
    rows ? "No correlations available for this check." :
    "Run an expression to check correlation with saved alphas.";
  ui.correlations.hidden = !rows?.length;
  ui["correlation-rows"].replaceChildren(...(rows ?? []).map(({id, name, correlation, blocking}) => {
    const row = rowOf(name || id, [display(correlation), blocking ? "Blocks submission" : "Passes"]);
    if (blocking) row.lastElementChild.className = "blocking";
    return row;
  }));
}

function renderSavedCorrelations() {
  renderCorrelations(savedCheck, savedCheck ? `Latest saved version (${versionName(versions[0]).toLowerCase()})` : "");
}

function renderEvaluation(result, input = null) {
  evaluatedRun = input;
  runCheck = result?.correlations ?? null;
  previews = result?.preview ?? [];
  ui["preview-select"].replaceChildren(...previews.map((sample, index) => new Option(sample.name, index)));
  renderPreview();
  ui.metrics.hidden = !result;
  ui["metrics-empty"].hidden = Boolean(result);
  ui["overview-metrics"].replaceChildren(...(result ? metricColumns.map(([key, label, format]) => {
    const item = document.createElement("div");
    const term = document.createElement("dt");
    const value = document.createElement("dd");
    term.textContent = label;
    value.textContent = format(result.metrics[key]);
    item.append(term, value);
    return item;
  }) : []));
  const yearly = result?.yearly.map(year => rowOf(year.year, metricColumns.map(([key, , format]) => format(year[key])))) ?? [];
  ui["yearly-rows"].replaceChildren(...(yearly.length ? yearly : [emptyRow("No yearly metrics for this run.", 7)]));
  if (result) renderCorrelations(runCheck, "Last run");
  else renderSavedCorrelations();
  setPnL(result?.pnl ?? []);
}

function setPnL(rows) {
  plotRows = rows.filter(row => Number.isFinite(row.cumulative));
  const first = plotRows[0];
  const last = plotRows.at(-1);
  ui["pnl-chart"].hidden = !last;
  ui["chart-empty"].hidden = Boolean(last);
  ui["chart-empty"].textContent = evaluatedRun ? "No PnL reported for this run" : "No run yet";
  ui["pnl-total"].hidden = !last;
  ui["pnl-total"].textContent = last ? display(last.cumulative, dollars) : "";
  ui["pnl-total"].classList.toggle("positive", Boolean(last && last.cumulative > 0));
  ui["pnl-total"].classList.toggle("negative", Boolean(last && last.cumulative < 0));
  const sessions = plotRows.length === 1 ? "1 trading session" : `${plotRows.length.toLocaleString()} trading sessions`;
  ui["pnl-summary"].textContent = last ?
    `${first === last ? last.date : `${first.date} to ${last.date}`}. ${sessions}.` :
    "Daily trading PnL accumulated in US dollars.";
  ui["point-controls"].hidden = !last;
  ui["pnl-point"].max = String(Math.max(0, plotRows.length - 1));
  ui["pnl-point"].disabled = plotRows.length <= 1;
  if (last) selectPoint(plotRows.length - 1);
}

function selectPoint(index) {
  const point = plotRows[index];
  if (!point) return;
  const cumulative = display(point.cumulative, dollars);
  const daily = display(point.pnl, dollars);
  ui["pnl-point"].value = String(index);
  ui["pnl-point"].setAttribute("aria-valuetext", `${point.date}, cumulative ${cumulative}, daily ${daily}`);
  setDate(ui["point-date"], point.date);
  ui["point-cumulative"].textContent = cumulative;
  ui["point-daily"].textContent = daily;
  drawChart();
}

function chartScale(rows) {
  let low = 0;
  let high = 0;
  for (const {cumulative} of rows) {
    low = Math.min(low, cumulative);
    high = Math.max(high, cumulative);
  }
  if (low === high) return {min: -1, max: 1, step: 0.5};
  const interval = (high - low) / 4;
  const base = 10 ** Math.floor(Math.log10(interval));
  const step = ([1, 2, 2.5, 5, 10].find(value => value * base >= interval) ?? 10) * base;
  return {min: Math.floor(low / step) * step, max: Math.ceil(high / step) * step, step};
}

function drawChart() {
  if (!plotRows.length) return;
  const canvas = ui["pnl-chart"];
  const {width, height} = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  const pixelsWide = Math.round(width * ratio);
  const pixelsTall = Math.round(height * ratio);
  if (canvas.width !== pixelsWide || canvas.height !== pixelsTall) {
    canvas.width = pixelsWide;
    canvas.height = pixelsTall;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, width, height);
  ctx.font = '12px "Segoe UI", Aptos, system-ui, sans-serif';
  ctx.fillStyle = "#4e6276";
  const {min, max, step} = chartScale(plotRows);
  const levels = Array.from({length: Math.round((max - min) / step) + 1}, (_, index) => min + index * step);
  const labels = levels.map(value => axisDollars.format(Math.abs(value) < step / 2 ? 0 : value));
  const left = Math.ceil(Math.max(...labels.map(label => ctx.measureText(label).width))) + 12;
  const right = width - 10;
  const bottom = height - 26;
  const top = 15;
  if (right <= left || bottom <= top) return;
  plotBounds = {left, right};
  const y = value => bottom - ((value - min) / (max - min)) * (bottom - top);
  const x = index => plotRows.length > 1 ? left + index / (plotRows.length - 1) * (right - left) : (left + right) / 2;
  const drawLine = (x1, y1, x2, y2, color) => {
    ctx.strokeStyle = color;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    ctx.stroke();
  };
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const zeroLineColor = getComputedStyle(document.documentElement).getPropertyValue("--chart-zero-line").trim() || "#6c7f93";
  levels.forEach((level, index) => {
    const lineY = y(level);
    drawLine(left, lineY, right, lineY, Math.abs(level) < step / 2 ? zeroLineColor : "#dee6ee");
    ctx.fillText(labels[index], left - 8, lineY);
  });

  function tracePoints() {
    ctx.moveTo(x(0), y(plotRows[0].cumulative));
    for (let index = 1; index < plotRows.length; index++) {
      ctx.lineTo(x(index), y(plotRows[index].cumulative));
    }
  }
  if (plotRows.length > 1) {
    ctx.beginPath();
    tracePoints();
    ctx.lineTo(x(plotRows.length - 1), y(0));
    ctx.lineTo(x(0), y(0));
    ctx.closePath();
    ctx.fillStyle = "rgba(7, 94, 164, .12)";
    ctx.fill();
    ctx.beginPath();
    tracePoints();
    ctx.lineWidth = 2;
    ctx.lineJoin = "round";
    ctx.strokeStyle = "#075ea4";
    ctx.stroke();
  }

  const selected = Number(ui["pnl-point"].value);
  const markerX = x(selected);
  const markerY = y(plotRows[selected].cumulative);
  ctx.lineWidth = 1;
  ctx.setLineDash([3, 3]);
  drawLine(markerX, top, markerX, bottom, "#54718c");
  ctx.setLineDash([]);
  ctx.beginPath();
  ctx.arc(markerX, markerY, 4.5, 0, 2 * Math.PI);
  ctx.fillStyle = "#075ea4";
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = "#fff";
  ctx.stroke();

  const last = plotRows.length - 1;
  const dateTicks = last === 0 ? [0] : right - left > 340 && last > 2 ? [0, Math.floor(last / 2), last] : [0, last];
  const dates = dateTicks.map(index => plotRows[index].date);
  const dateLabels = dates.map(date => axisDate.format(new Date(`${date}T00:00:00Z`)));
  const distinctDates = new Set(dateLabels).size === dateLabels.length;
  ctx.fillStyle = "#4e6276";
  ctx.textBaseline = "top";
  dateTicks.forEach((index, tick) => {
    ctx.textAlign = last === 0 || (index > 0 && index < last) ? "center" : index === 0 ? "left" : "right";
    ctx.fillText(distinctDates ? dateLabels[tick] : dates[tick], x(index), bottom + 7);
  });
}

ui.expression.addEventListener("input", () => {
  clearFieldError(ui.expression);
  highlightExpression();
  syncControls();
});
ui.expression.addEventListener("scroll", scrollHighlight);
ui["run-settings"].addEventListener("input", event => {
  if (event.target instanceof HTMLElement) {
    clearFieldError(event.target);
    if (event.target === ui["start-date"] && ui["start-date"].value <= ui["end-date"].value) {
      clearFieldError(ui["end-date"]);
    }
  }
  syncControls();
});
ui.metadata.addEventListener("input", event => {
  if (event.target instanceof HTMLElement) clearFieldError(event.target);
  syncControls();
});
ui["alpha-select"].addEventListener("change", selectAlpha);
ui["version-select"].addEventListener("change", selectVersion);
ui["new-alpha"].addEventListener("click", () => {
  if (!allowDiscard(runDirty() || detailsDirty())) return;
  clearAllFieldErrors();
  showError();
  resetDraft();
  ui.status.textContent = "Draft ready";
  syncControls();
  ui.expression.focus();
});
ui["save-details"].addEventListener("click", saveDetails);
ui["save-version"].addEventListener("click", saveVersion);
ui["delete-alpha"].addEventListener("click", deleteAlpha);
ui["submit-alpha"].addEventListener("click", submitAlpha);
ui["preview-select"].addEventListener("change", renderPreview);
ui["pnl-point"].addEventListener("input", event => selectPoint(Number(event.target.value)));
ui["pnl-chart"].addEventListener("click", event => {
  if (!plotBounds || plotRows.length < 2) return;
  const offset = event.clientX - ui["pnl-chart"].getBoundingClientRect().left;
  const position = (offset - plotBounds.left) / (plotBounds.right - plotBounds.left);
  const index = Math.round(Math.max(0, Math.min(1, position)) * (plotRows.length - 1));
  selectPoint(index);
});
ui.retry.addEventListener("click", initialize);
ui.run.addEventListener("click", evaluate);
if (/Mac|iPhone|iPad/.test(navigator.platform)) ui.shortcut.textContent = "⌘+Enter";
document.addEventListener("keydown", event => {
  if (event.key !== "Enter" || (!event.ctrlKey && !event.metaKey) || event.isComposing) return;
  event.preventDefault();
  if (!event.repeat) evaluate();
});
new ResizeObserver(drawChart).observe(ui["pnl-chart"]);
new ResizeObserver(syncEditorOverlay).observe(ui.expression);
document.fonts?.ready.then(syncEditorOverlay);
initialize();
