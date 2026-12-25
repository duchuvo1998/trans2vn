/**
 * Trans2VN Popup Controller (strictly uses textContent / DOM properties).
 */

const extApi =
  typeof browser !== "undefined" && browser.runtime
    ? browser
    : typeof chrome !== "undefined" && chrome.runtime
      ? chrome
      : null;

const DEFAULT_SETTINGS = {
  enabled: true,
  endpointUrl: "ws://127.0.0.1:8765/ws",
  discoveryUrl: "",
  apiToken: "dev-local-token",
  mode: "auto",
  srcLang: "auto",
  register: "auto",
  domain: "general",
  bilingual: false,
  fontSizePx: 22
};

function getEl(id) {
  return document.getElementById(id);
}

function renderStatus(snap) {
  const dot = getEl("statusDot");
  const label = getEl("statusLabel");
  const lanesBadge = getEl("lanesBadge");
  const latencyBadge = getEl("latencyBadge");
  if (!dot || !label || !lanesBadge || !latencyBadge) return;

  dot.classList.remove("connected", "connecting", "offline");
  if (!snap) {
    dot.classList.add("offline");
    label.textContent = "Offline WASM";
    lanesBadge.textContent = "NMT";
    latencyBadge.textContent = "-- ms";
    return;
  }

  if (snap.state === "connected" || snap.state === "local") {
    dot.classList.add("connected");
    label.textContent = snap.state === "local" ? "Local Sidecar" : "WS Đã kết nối";
  } else if (snap.state === "connecting") {
    dot.classList.add("connecting");
    label.textContent = "Đang kết nối...";
  } else {
    dot.classList.add("offline");
    label.textContent = "Offline WASM";
  }

  const lanes = Array.isArray(snap.lanes) && snap.lanes.length ? snap.lanes.join("+").toUpperCase() : "NMT";
  lanesBadge.textContent = lanes;
  latencyBadge.textContent =
    typeof snap.latencyMs === "number" && Number.isFinite(snap.latencyMs)
      ? `${Math.round(snap.latencyMs)} ms`
      : "-- ms";
}

function populateForm(cfg) {
  getEl("enabledToggle").checked = Boolean(cfg.enabled);
  getEl("endpointUrl").value = cfg.endpointUrl || "";
  getEl("discoveryUrl").value = cfg.discoveryUrl || "";
  getEl("apiToken").value = cfg.apiToken || "";
  getEl("modeSelect").value = cfg.mode || "auto";
  getEl("srcLangSelect").value = cfg.srcLang || "auto";
  getEl("registerSelect").value = cfg.register || "auto";
  getEl("domainSelect").value = cfg.domain || "general";
  getEl("bilingualToggle").checked = Boolean(cfg.bilingual);
  const fontSize = Number(cfg.fontSizePx) || 22;
  getEl("fontSizeRange").value = String(fontSize);
  getEl("fontSizeValue").textContent = `${fontSize} px`;
}

function collectForm() {
  return {
    enabled: Boolean(getEl("enabledToggle").checked),
    endpointUrl: getEl("endpointUrl").value.trim(),
    discoveryUrl: getEl("discoveryUrl").value.trim(),
    apiToken: getEl("apiToken").value.trim(),
    mode: getEl("modeSelect").value,
    srcLang: getEl("srcLangSelect").value,
    register: getEl("registerSelect").value,
    domain: getEl("domainSelect").value,
    bilingual: Boolean(getEl("bilingualToggle").checked),
    fontSizePx: Number(getEl("fontSizeRange").value) || 22
  };
}

function setFeedback(text) {
  const el = getEl("feedbackText");
  if (el) el.textContent = text;
}

function sendRuntimeMessage(payload) {
  if (!extApi || !extApi.runtime || typeof extApi.runtime.sendMessage !== "function") {
    return Promise.resolve(null);
  }
  return new Promise((resolve) => {
    try {
      extApi.runtime.sendMessage(payload, (resp) => {
        resolve(resp || null);
      });
    } catch (_err) {
      resolve(null);
    }
  });
}

async function loadInitialState() {
  let saved = { ...DEFAULT_SETTINGS };
  if (extApi && extApi.storage && extApi.storage.local) {
    saved = await new Promise((resolve) => {
      extApi.storage.local.get(Object.keys(DEFAULT_SETTINGS), (res) => {
        resolve({ ...DEFAULT_SETTINGS, ...(res || {}) });
      });
    });
  }
  populateForm(saved);
  const status = await sendRuntimeMessage({ type: "GET_STATUS" });
  renderStatus(status);
}

function bindEvents() {
  const form = getEl("settingsForm");
  const fontRange = getEl("fontSizeRange");
  const enabledToggle = getEl("enabledToggle");
  const pseudoFsBtn = getEl("pseudoFsBtn");

  if (fontRange) {
    fontRange.addEventListener("input", () => {
      getEl("fontSizeValue").textContent = `${fontRange.value} px`;
    });
  }

  const saveSettings = async () => {
    const config = collectForm();
    if (extApi && extApi.storage && extApi.storage.local) {
      await new Promise((resolve) => extApi.storage.local.set(config, () => resolve()));
    }
    const snap = await sendRuntimeMessage({ type: "UPDATE_CONFIG", config });
    renderStatus(snap);
    setFeedback("Đã lưu cấu hình & đồng bộ.");
  };

  if (form) {
    form.addEventListener("submit", (ev) => {
      ev.preventDefault();
      saveSettings().catch(() => setFeedback("Không thể lưu cấu hình."));
    });
  }

  if (enabledToggle) {
    enabledToggle.addEventListener("change", () => {
      saveSettings().catch(() => {});
    });
  }

  if (pseudoFsBtn) {
    pseudoFsBtn.addEventListener("click", async () => {
      if (!extApi || !extApi.tabs) return;
      try {
        const tabs = await new Promise((resolve) => {
          extApi.tabs.query({ active: true, currentWindow: true }, (res) => resolve(res || []));
        });
        if (tabs[0] && tabs[0].id !== undefined) {
          extApi.tabs.sendMessage(tabs[0].id, { type: "TOGGLE_PSEUDO_FS" }, () => {});
          setFeedback("Đã bật/tắt Pseudo-Fullscreen.");
        }
      } catch (_err) {
        setFeedback("Mở tab video trước khi bật Pseudo-FS.");
      }
    });
  }
}

if (typeof document !== "undefined") {
  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadInitialState().catch(() => {});
  });
}
