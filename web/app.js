/**
 * Interactive WebAssembly DSP Console for `physfx`.
 * Drives `physfx-worklet.js` (real-time AudioWorklet) + `physfx-wasm.js` (offline WAV export).
 */

import {
  PHYSFX_FORMAT_JSON,
  computeStemCalibrationScale,
  instantiatePhysfxWasm,
} from "./physfx-wasm.js";

// Exact 9-stop Inferno colormap matching `physfx-analysis/src/plot.rs`.
const INFERNO_STOPS = [
  [0.0, [0, 0, 4]],
  [0.125, [27, 12, 65]],
  [0.25, [74, 12, 107]],
  [0.375, [120, 28, 109]],
  [0.5, [165, 44, 96]],
  [0.625, [207, 68, 70]],
  [0.75, [237, 105, 37]],
  [0.875, [251, 155, 6]],
  [1.0, [252, 255, 164]],
];

const INFERNO_LUT = buildInfernoLut();

function buildInfernoLut() {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let rgb = INFERNO_STOPS[INFERNO_STOPS.length - 1][1];
    for (let s = 0; s < INFERNO_STOPS.length - 1; s++) {
      const [t0, c0] = INFERNO_STOPS[s];
      const [t1, c1] = INFERNO_STOPS[s + 1];
      if (t <= t1) {
        const u = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
        rgb = [
          Math.round(c0[0] + (c1[0] - c0[0]) * u),
          Math.round(c0[1] + (c1[1] - c0[1]) * u),
          Math.round(c0[2] + (c1[2] - c0[2]) * u),
        ];
        break;
      }
    }
    lut[i * 3] = rgb[0];
    lut[i * 3 + 1] = rgb[1];
    lut[i * 3 + 2] = rgb[2];
  }
  return lut;
}

const EVENT_CAPABLE_TYPES = new Set([
  "FriedlanderBlast",
  "BallisticNWave",
  "FireballTurbulence",
  "ContactExciter",
  "ElectricArc",
  "utility.Envelope",
]);

const CATEGORY_GROUPS = [
  { key: "weapon", label: "Blasts & Ballistics" },
  { key: "engine", label: "Engines & Rotors" },
  { key: "impact", label: "Solids & Contacts" },
  { key: "contact", label: "Solids & Contacts" },
  { key: "fluid", label: "Fluids, Wind & Electric" },
  { key: "weather", label: "Fluids, Wind & Electric" },
  { key: "utility", label: "DSP Utilities" },
];

function groupLabelForCategory(cat) {
  const prefix = (cat || "").split(".")[0];
  if (cat === "weapon.melee") return "Fluids, Wind & Electric";
  const match = CATEGORY_GROUPS.find((g) => g.key === prefix);
  return match ? match.label : "Other";
}

// Application State
const state = {
  presets: [],
  activePreset: null,
  activePatchObj: null,
  meta: null,
  variationIndex: 0,
  playing: false,
  muted: false,
  freeplay: false,
  activeOutputIndex: 0,
  activeOutputName: "main",
  macroValues: new Map(),
  nodeParamValues: new Map(),

  // WebAudio & WASM
  wasmBytes: null,
  offlineRuntime: null,
  audioCtx: null,
  workletNode: null,
  analyser: null,
  workletReady: false,
  initPromise: null,
  compileSeq: 0,

  // Visualizer state
  timeDomainBuf: null,
  freqDbBuf: null,
  peakHoldL: 0,
  peakHoldR: 0,
  rafId: 0,
};

// DOM Elements
const el = {
  statusEngine: document.getElementById("status-engine"),
  metricSr: document.getElementById("metric-sr"),
  metricPdc: document.getElementById("metric-pdc"),
  metricCpu: document.getElementById("metric-cpu"),
  metricPhys: document.getElementById("metric-phys"),
  btnPower: document.getElementById("btn-power"),
  masterGain: document.getElementById("master-gain"),
  btnMute: document.getElementById("btn-mute"),

  presetCount: document.getElementById("preset-count"),
  presetList: document.getElementById("preset-list"),
  activePresetName: document.getElementById("active-preset-name"),
  activePresetBadge: document.getElementById("active-preset-badge"),
  stemDomainBadge: document.getElementById("stem-domain-badge"),
  stemSelector: document.getElementById("stem-selector"),
  activePresetDesc: document.getElementById("active-preset-desc"),

  vizCanvas: document.getElementById("viz-canvas"),
  overlayCta: document.getElementById("overlay-cta"),
  btnOverlayStart: document.getElementById("btn-overlay-start"),
  meterRmsL: document.getElementById("meter-rms-l"),
  meterRmsR: document.getElementById("meter-rms-r"),
  meterPeakL: document.getElementById("meter-peak-l"),
  meterPeakR: document.getElementById("meter-peak-r"),
  meterDbReadout: document.getElementById("meter-db-readout"),

  btnReplay: document.getElementById("btn-replay"),
  btnPause: document.getElementById("btn-pause"),
  btnVariation: document.getElementById("btn-variation"),
  variationIdx: document.getElementById("variation-idx"),
  btnExportWav: document.getElementById("btn-export-wav"),
  chkFreeplay: document.getElementById("chk-freeplay"),
  triggerVelocity: document.getElementById("trigger-velocity"),
  triggerVelocityVal: document.getElementById("trigger-velocity-val"),
  triggerPadsWrap: document.getElementById("trigger-pads-wrap"),
  triggerPads: document.getElementById("trigger-pads"),

  macroSliders: document.getElementById("macro-sliders"),
  nodeParamCount: document.getElementById("node-param-count"),
  nodeParamFilter: document.getElementById("node-param-filter"),
  nodeParamGroups: document.getElementById("node-param-groups"),

  patchEditor: document.getElementById("patch-editor"),
  btnFormatJson: document.getElementById("btn-format-json"),
  btnCompileJson: document.getElementById("btn-compile-json"),
  errorBanner: document.getElementById("error-banner"),
  compileStatus: document.getElementById("compile-status"),
};

// ============================================================================
// Bootstrap
// ============================================================================

async function boot() {
  bindEvents();
  initVisualizerCanvas();

  try {
    const [presetsResp, wasmResp] = await Promise.all([
      fetch("./assets/presets.json"),
      fetch("./assets/physfx_ffi.wasm"),
    ]);
    if (!presetsResp.ok) throw new Error(`Failed to fetch presets.json (${presetsResp.status})`);
    if (!wasmResp.ok) {
      throw new Error(
        `Failed to fetch physfx_ffi.wasm (${wasmResp.status}). Run ./web/build.sh first.`
      );
    }

    const presetsJson = await presetsResp.json();
    state.presets = presetsJson.presets || [];
    state.wasmBytes = await wasmResp.arrayBuffer();

    el.presetCount.textContent = String(state.presets.length);
    renderPresetSidebar();

    // Default selection: canonical assault rifle or first preset.
    const defaultPreset =
      state.presets.find((p) => p.id === "assault_rifle_556_downrange") || state.presets[0];
    if (defaultPreset) {
      selectPreset(defaultPreset, false);
    }
  } catch (err) {
    showError(`Initialization failed: ${err.message}`);
  }
}

function bindEvents() {
  el.btnPower.addEventListener("click", () => startAudioAndCompileCurrent());
  el.btnOverlayStart.addEventListener("click", () => startAudioAndCompileCurrent());

  el.masterGain.addEventListener("input", () => {
    const val = Number(el.masterGain.value);
    postWorklet({ type: "setMasterGain", gain: val });
  });

  el.btnMute.addEventListener("click", () => toggleMute());

  el.btnReplay.addEventListener("click", async () => {
    await ensureAudioReady();
    if (!state.meta) {
      await compileCurrentEditor(true);
      return;
    }
    state.playing = true;
    updateTransportButtons();
    postWorklet({ type: "replay" });
  });

  el.btnPause.addEventListener("click", () => {
    state.playing = !state.playing;
    postWorklet({ type: "setPlaying", playing: state.playing });
    updateTransportButtons();
  });

  el.btnVariation.addEventListener("click", async () => {
    await ensureAudioReady();
    state.variationIndex += 1;
    el.variationIdx.textContent = `#${state.variationIndex}`;
    await compileCurrentEditor(true, {
      variationIndex: state.variationIndex,
      applyJitter: true,
    });
  });

  el.chkFreeplay.addEventListener("change", async () => {
    state.freeplay = el.chkFreeplay.checked;
    if (state.workletReady) {
      await compileCurrentEditor(true);
    }
  });

  el.triggerVelocity.addEventListener("input", () => {
    el.triggerVelocityVal.textContent = Number(el.triggerVelocity.value).toFixed(2);
  });

  el.btnExportWav.addEventListener("click", () => exportDeterministicWav());

  el.btnFormatJson.addEventListener("click", () => {
    try {
      const parsed = JSON.parse(el.patchEditor.value);
      el.patchEditor.value = JSON.stringify(parsed, null, 2) + "\n";
      clearError();
    } catch (e) {
      showError(`Invalid JSON: ${e.message}`);
    }
  });

  el.btnCompileJson.addEventListener("click", async () => {
    await ensureAudioReady();
    state.variationIndex = 0;
    el.variationIdx.textContent = "#0";
    await compileCurrentEditor(true);
  });

  el.patchEditor.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      el.btnCompileJson.click();
    }
  });

  el.nodeParamFilter.addEventListener("input", () => renderNodeParamsUI());

  // Global keyboard shortcuts (disabled when typing inside textarea/inputs).
  window.addEventListener("keydown", (e) => {
    const tag = document.activeElement?.tagName;
    if (tag === "TEXTAREA" || tag === "INPUT") return;
    if (e.code === "Space") {
      e.preventDefault();
      if (!state.workletReady) {
        startAudioAndCompileCurrent();
      } else {
        el.btnReplay.click();
      }
    } else if (e.key === "m" || e.key === "M") {
      toggleMute();
    }
  });
}

function toggleMute() {
  state.muted = !state.muted;
  el.btnMute.classList.toggle("muted", state.muted);
  postWorklet({ type: "setMuted", muted: state.muted });
}

// ============================================================================
// WebAudio + AudioWorklet Initialization
// ============================================================================

async function startAudioAndCompileCurrent() {
  try {
    await ensureAudioReady();
    await compileCurrentEditor(true);
  } catch (err) {
    showError(`Audio initialization failed: ${err.message}`);
  }
}

async function ensureAudioReady() {
  if (state.workletReady) {
    if (state.audioCtx.state === "suspended") {
      await state.audioCtx.resume();
    }
    return;
  }
  if (state.initPromise) {
    return state.initPromise;
  }

  state.initPromise = (async () => {
    if (!state.wasmBytes) {
      const resp = await fetch("./assets/physfx_ffi.wasm");
      if (!resp.ok) throw new Error(`Unable to fetch physfx_ffi.wasm (${resp.status})`);
      state.wasmBytes = await resp.arrayBuffer();
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      throw new Error("WebAudio API is not supported in this browser.");
    }
    const ctx = new AudioCtx({ latencyHint: "interactive" });
    if (ctx.state === "suspended") {
      await ctx.resume();
    }
    if (!ctx.audioWorklet) {
      throw new Error("AudioWorklet requires a secure context (http://localhost or https://).");
    }

    await ctx.audioWorklet.addModule("./physfx-worklet.js");

    const worklet = new AudioWorkletNode(ctx, "physfx-processor", {
      numberOfInputs: 0,
      numberOfOutputs: 1,
      outputChannelCount: [2],
    });

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 2048;
    analyser.smoothingTimeConstant = 0.0;
    analyser.minDecibels = -90;
    analyser.maxDecibels = 0;

    worklet.connect(analyser);
    analyser.connect(ctx.destination);

    state.audioCtx = ctx;
    state.workletNode = worklet;
    state.analyser = analyser;
    state.timeDomainBuf = new Float32Array(analyser.fftSize);
    state.freqDbBuf = new Float32Array(analyser.frequencyBinCount);

    await new Promise((resolve, reject) => {
      worklet.port.onmessage = (ev) => {
        const msg = ev.data;
        if (msg?.type === "wasmReady") {
          resolve();
        } else if (msg?.type === "error" && !state.workletReady) {
          reject(new Error(msg.message));
        } else {
          handleWorkletMessage(msg);
        }
      };
      // Copy buffer so main thread keeps `state.wasmBytes` intact for offline WAV exports!
      const copyForWorklet = state.wasmBytes.slice(0);
      worklet.port.postMessage({ type: "initWasm", wasmBytes: copyForWorklet }, [copyForWorklet]);
    });

    worklet.port.onmessage = (ev) => handleWorkletMessage(ev.data);

    state.workletReady = true;
    el.overlayCta.classList.add("hidden");
    el.statusEngine.textContent = "LIVE";
    el.statusEngine.className = "metric-value status-live";
    el.btnPower.textContent = "Audio Active";
    el.btnPower.disabled = true;
    el.metricSr.textContent = `${ctx.sampleRate} Hz`;

    postWorklet({ type: "setMasterGain", gain: Number(el.masterGain.value) });
    postWorklet({ type: "setMuted", muted: state.muted });

    startVisualizerLoop();
  })();

  try {
    await state.initPromise;
  } catch (err) {
    state.initPromise = null;
    throw err;
  }
}

function postWorklet(msg) {
  if (state.workletNode) {
    state.workletNode.port.postMessage(msg);
  }
}

function handleWorkletMessage(msg) {
  if (!msg || typeof msg !== "object") return;
  switch (msg.type) {
    case "compiled": {
      if (msg.requestId !== state.compileSeq) return;
      clearError();
      state.meta = msg.meta;
      state.activeOutputIndex = msg.meta.mainOutputIndex;
      state.activeOutputName = "main";
      state.playing = true;
      state.macroValues.clear();
      state.nodeParamValues.clear();
      for (const m of msg.meta.macros) state.macroValues.set(m.slot, m.value);
      for (const p of msg.meta.nodeParams) state.nodeParamValues.set(p.handle, p.value);

      updateTelemetryMeta(msg.meta);
      renderStemSelector(msg.meta);
      renderTriggerPads(msg.meta);
      renderMacroSliders(msg.meta);
      renderNodeParamsUI();
      updateTransportButtons();

      const pdcMs = ((msg.meta.pdcLatencySamples / msg.meta.sampleRate) * 1000).toFixed(2);
      el.compileStatus.textContent = `Compiled (${msg.meta.nodes.length} nodes, PDC ${msg.meta.pdcLatencySamples} smp / ${pdcMs} ms)`;
      break;
    }
    case "stemCalibration": {
      if (msg.isPressureStem) {
        el.stemDomainBadge.textContent = `Pa → ${msg.micSplDb} dB SPL Mic`;
        el.stemDomainBadge.className = "pill pill-pressure";
      } else {
        el.stemDomainBadge.textContent = "Line dBFS";
        el.stemDomainBadge.className = "pill pill-dim";
      }
      break;
    }
    case "telemetry": {
      updateMeters(msg.peakL, msg.peakR, msg.rmsL, msg.rmsR);
      el.metricCpu.textContent = `${msg.cpuPct.toFixed(1)}% (${msg.avgRenderUs.toFixed(0)}µs)`;
      break;
    }
    case "error": {
      showError(`[Code ${msg.code ?? 1}] ${msg.message}`);
      el.compileStatus.textContent = "Compile/Runtime Error";
      break;
    }
    default:
      break;
  }
}

// ============================================================================
// Preset Selection & Patch Compilation
// ============================================================================

function renderPresetSidebar() {
  const groups = new Map();
  for (const preset of state.presets) {
    const label = groupLabelForCategory(preset.category);
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(preset);
  }

  el.presetList.innerHTML = "";
  for (const [groupName, items] of groups.entries()) {
    const title = document.createElement("div");
    title.className = "preset-group-title";
    title.textContent = groupName;
    el.presetList.appendChild(title);

    for (const item of items) {
      const btn = document.createElement("button");
      btn.className = "preset-item";
      btn.dataset.presetId = item.id;
      btn.innerHTML = `
        <div class="preset-item-top">
          <span class="preset-item-name">${escapeHtml(item.id)}</span>
          <span class="preset-dot ${item.continuous ? "continuous" : "oneshot"}" title="${
            item.continuous ? "Continuous real-time source" : "Event-triggered one-shot"
          }"></span>
        </div>
        <span class="preset-item-cat">${escapeHtml(item.category)}${
          item.hasAutomation ? " · automated" : ""
        }</span>
      `;
      btn.addEventListener("click", async () => {
        selectPreset(item, false);
        await startAudioAndCompileCurrent();
      });
      el.presetList.appendChild(btn);
    }
  }
}

function selectPreset(preset, compileImmediately) {
  state.activePreset = preset;
  state.variationIndex = 0;
  el.variationIdx.textContent = "#0";

  for (const btn of el.presetList.querySelectorAll(".preset-item")) {
    btn.classList.toggle("active", btn.dataset.presetId === preset.id);
  }

  el.activePresetName.textContent = preset.name;
  el.activePresetDesc.textContent = preset.description;
  el.activePresetBadge.textContent = preset.continuous ? "CONTINUOUS" : "ONE-SHOT";
  el.activePresetBadge.className = `pill ${preset.continuous ? "pill-live" : "pill-oneshot"}`;

  el.patchEditor.value = JSON.stringify(preset.patch, null, 2) + "\n";
  clearError();

  if (compileImmediately && state.workletReady) {
    compileCurrentEditor(true);
  }
}

function buildEffectivePatchFromEditor() {
  const rawText = el.patchEditor.value;
  let parsed = null;
  try {
    parsed = JSON.parse(rawText);
  } catch (_) {
    // Let Rust's strict parser handle TOML or report exact JSON syntax error.
    return { patchText: rawText, patchObj: null };
  }

  if (state.freeplay && parsed && typeof parsed === "object") {
    const clone = structuredClone(parsed);
    delete clone.automation;
    return { patchText: JSON.stringify(clone), patchObj: clone };
  }
  return { patchText: rawText, patchObj: parsed };
}

async function compileCurrentEditor(autoPlay = true, extra = {}) {
  if (!state.workletReady) return;
  const { patchText, patchObj } = buildEffectivePatchFromEditor();
  state.activePatchObj = patchObj;
  const reqId = ++state.compileSeq;
  el.compileStatus.textContent = "Compiling…";
  postWorklet({
    type: "compile",
    requestId: reqId,
    patchText,
    patchObj,
    autoPlay,
    variationIndex: extra.variationIndex ?? 0,
    applyJitter: Boolean(extra.applyJitter),
  });
}

// ============================================================================
// Dynamic UI Builders (Stems, Trigger Pads, Macros, Direct Node Params)
// ============================================================================

function updateTelemetryMeta(meta) {
  el.metricSr.textContent = `${meta.sampleRate} Hz`;
  const pdcMs = ((meta.pdcLatencySamples / meta.sampleRate) * 1000).toFixed(2);
  el.metricPdc.textContent = `${meta.pdcLatencySamples} smp (${pdcMs} ms)`;

  const parts = [];
  if (meta.fundamentalHz) parts.push(`f0 ${meta.fundamentalHz.toFixed(1)} Hz`);
  if (meta.physicalArrivalDelayS !== null) {
    parts.push(`Δt ${(meta.physicalArrivalDelayS * 1000).toFixed(1)} ms`);
  }
  el.metricPhys.textContent = parts.length ? parts.join(" · ") : `${meta.nodes.length} nodes`;
}

function updateTransportButtons() {
  const ready = Boolean(state.workletReady && state.meta);
  el.btnReplay.disabled = !ready;
  el.btnPause.disabled = !ready;
  el.btnVariation.disabled = !ready;
  el.btnExportWav.disabled = !ready;
  el.btnPause.textContent = state.playing ? "Pause" : "Resume";
}

function renderStemSelector(meta) {
  el.stemSelector.innerHTML = "";
  for (const out of meta.outputs) {
    const btn = document.createElement("button");
    btn.className = `stem-btn ${out.index === state.activeOutputIndex ? "active" : ""}`;
    btn.textContent = out.name;
    btn.title = `${out.name} (${out.channels === 2 ? "Stereo" : "Mono"})`;
    btn.addEventListener("click", () => {
      state.activeOutputIndex = out.index;
      state.activeOutputName = out.name;
      for (const sibling of el.stemSelector.querySelectorAll(".stem-btn")) {
        sibling.classList.toggle("active", sibling === btn);
      }
      postWorklet({ type: "setOutput", outputIndex: out.index });
    });
    el.stemSelector.appendChild(btn);
  }
}

function renderTriggerPads(meta) {
  const patch = state.activePatchObj;
  const targets = new Map();

  // Include all nodes targeted by patch.events first.
  if (Array.isArray(patch?.events)) {
    for (const ev of patch.events) {
      const nodeId = String(ev.target || "").split(".")[0];
      const found = meta.nodes.find((n) => n.id === nodeId);
      if (found && !targets.has(found.id)) {
        targets.set(found.id, {
          nodeIndex: found.index,
          nodeId: found.id,
          type: patch?.nodes?.[found.id]?.type || "",
        });
      }
    }
  }

  // Also include any event-capable node types present in the patch.
  if (patch?.nodes) {
    for (const n of meta.nodes) {
      const nType = patch.nodes[n.id]?.type;
      if (EVENT_CAPABLE_TYPES.has(nType) && !targets.has(n.id)) {
        targets.set(n.id, { nodeIndex: n.index, nodeId: n.id, type: nType });
      }
    }
  }

  el.triggerPads.innerHTML = "";
  if (targets.size === 0) {
    el.triggerPadsWrap.classList.add("hidden");
    return;
  }

  el.triggerPadsWrap.classList.remove("hidden");
  for (const t of targets.values()) {
    const btn = document.createElement("button");
    btn.className = "pad-btn";
    btn.textContent = `⚡ ${t.nodeId}`;
    btn.title = `Live zero-alloc trigger_event on ${t.nodeId} (${t.type})`;
    btn.addEventListener("pointerdown", () => {
      const vel = Number(el.triggerVelocity.value) || 1.0;
      state.playing = true;
      updateTransportButtons();
      postWorklet({
        type: "triggerEvent",
        nodeIndex: t.nodeIndex,
        sampleOffset: 0,
        velocity: vel,
        tag: 0,
      });
    });
    el.triggerPads.appendChild(btn);
  }
}

function renderMacroSliders(meta) {
  el.macroSliders.innerHTML = "";
  if (!meta.macros.length) {
    el.macroSliders.innerHTML =
      '<div class="empty-note">No macros declared on this patch. Expand Direct Node Parameters below to sculpt individual nodes live.</div>';
    return;
  }

  for (const m of meta.macros) {
    const unit = state.activePatchObj?.macros?.[m.name]?.unit || "";
    const card = buildSliderCard({
      label: m.name,
      unit,
      min: m.min,
      max: m.max,
      value: m.value,
      defaultValue: m.defaultValue,
      onInput: (val) => {
        state.macroValues.set(m.slot, val);
        postWorklet({ type: "setMacro", slot: m.slot, value: val });
      },
    });
    el.macroSliders.appendChild(card);
  }
}

function renderNodeParamsUI() {
  if (!state.meta) return;
  const query = (el.nodeParamFilter.value || "").trim().toLowerCase();
  const params = state.meta.nodeParams.filter((p) => {
    if (!query) return true;
    return (
      p.nodeId.toLowerCase().includes(query) ||
      p.name.toLowerCase().includes(query) ||
      (state.activePatchObj?.nodes?.[p.nodeId]?.type || "").toLowerCase().includes(query)
    );
  });

  el.nodeParamCount.textContent = String(state.meta.nodeParams.length);
  el.nodeParamGroups.innerHTML = "";

  const byNode = new Map();
  for (const p of params) {
    if (!byNode.has(p.nodeId)) byNode.set(p.nodeId, []);
    byNode.get(p.nodeId).push(p);
  }

  for (const [nodeId, list] of byNode.entries()) {
    const group = document.createElement("div");
    const nodeType = state.activePatchObj?.nodes?.[nodeId]?.type || "";
    const hdr = document.createElement("div");
    hdr.className = "node-group-header";
    hdr.innerHTML = `<span>${escapeHtml(nodeId)}</span><span class="node-group-type">${escapeHtml(
      nodeType
    )}</span>`;
    group.appendChild(hdr);

    const grid = document.createElement("div");
    grid.className = "slider-grid";
    grid.style.padding = "0";

    for (const p of list) {
      const curVal = state.nodeParamValues.get(p.handle) ?? p.value;
      const card = buildSliderCard({
        label: p.name,
        unit: "",
        min: p.min,
        max: p.max,
        value: curVal,
        defaultValue: p.defaultValue,
        onInput: (val) => {
          state.nodeParamValues.set(p.handle, val);
          postWorklet({ type: "setNodeParam", handle: p.handle, value: val });
        },
      });
      grid.appendChild(card);
    }

    group.appendChild(grid);
    el.nodeParamGroups.appendChild(group);
  }
}

function buildSliderCard({ label, unit, min, max, value, defaultValue, onInput }) {
  const span = Math.max(1e-9, max - min);
  const step = span / 500;
  const card = document.createElement("div");
  card.className = "slider-card";

  const top = document.createElement("div");
  top.className = "slider-top";
  const nameEl = document.createElement("span");
  nameEl.className = "slider-name";
  nameEl.textContent = label;
  const valEl = document.createElement("span");
  valEl.className = "slider-val";
  valEl.textContent = formatValue(value, unit);
  top.append(nameEl, valEl);

  const input = document.createElement("input");
  input.type = "range";
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(value);

  input.addEventListener("input", () => {
    const v = Number(input.value);
    valEl.textContent = formatValue(v, unit);
    onInput(v);
  });

  input.addEventListener("dblclick", () => {
    input.value = String(defaultValue);
    valEl.textContent = formatValue(defaultValue, unit);
    onInput(defaultValue);
  });

  const bounds = document.createElement("div");
  bounds.className = "slider-bounds";
  bounds.innerHTML = `<span>${formatCompact(min)}</span><span>${formatCompact(max)}</span>`;

  card.append(top, input, bounds);
  return card;
}

function formatValue(v, unit) {
  const abs = Math.abs(v);
  let num;
  if (abs >= 100) num = v.toFixed(1);
  else if (abs >= 10) num = v.toFixed(2);
  else num = v.toFixed(3);
  return unit ? `${num} ${unit}` : num;
}

function formatCompact(v) {
  if (Math.abs(v) >= 1000) return v.toFixed(0);
  if (Math.abs(v) >= 10) return v.toFixed(1);
  return Number(v.toPrecision(3)).toString();
}

// ============================================================================
// Deterministic Offline WAV Export (Direct Main-Thread WASM Render)
// ============================================================================

function exportDeterministicWav() {
  if (!state.wasmBytes) return;
  try {
    if (!state.offlineRuntime) {
      state.offlineRuntime = instantiatePhysfxWasm(state.wasmBytes);
    }
    const { patchText, patchObj } = buildEffectivePatchFromEditor();
    const graph = state.offlineRuntime.createGraph(patchText, {
      sampleRateOverride: 0, // Use patch's canonical sample_rate for deterministic CLI parity
      maxBlockSize: 64,
      variationIndex: state.variationIndex,
      applyJitter: state.variationIndex > 0,
      format: PHYSFX_FORMAT_JSON,
    });
    try {
      for (const [slot, val] of state.macroValues.entries()) {
        try {
          graph.setMacro(slot, val);
        } catch (_) {}
      }
      for (const [handle, val] of state.nodeParamValues.entries()) {
        try {
          graph.setNodeParam(handle, val);
        } catch (_) {}
      }
      const cal = computeStemCalibrationScale(patchObj, state.activeOutputName);
      const wavBytes = graph.renderOfflineWavBytes(
        state.activeOutputIndex,
        cal.scale,
        cal.isPressureStem
      );
      const blob = new Blob([wavBytes], { type: "audio/wav" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      const baseName = (patchObj?.meta?.name || state.activePreset?.id || "physfx_render").replace(
        /[^a-zA-Z0-9_-]+/g,
        "_"
      );
      const suffix = state.activeOutputName === "main" ? "" : `_${state.activeOutputName}`;
      a.href = url;
      a.download = `${baseName}${suffix}.wav`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    } finally {
      graph.destroy();
    }
  } catch (err) {
    showError(`WAV export failed: ${err.message}`);
  }
}

// ============================================================================
// Live Oscilloscope + Log-Frequency Inferno Spectrogram Waterfall
// ============================================================================

let specCanvas = null;
let specCtx = null;

function initVisualizerCanvas() {
  const ctx = el.vizCanvas.getContext("2d");
  ctx.fillStyle = "#08090e";
  ctx.fillRect(0, 0, el.vizCanvas.width, el.vizCanvas.height);

  specCanvas = document.createElement("canvas");
  specCanvas.width = el.vizCanvas.width;
  specCanvas.height = Math.round(el.vizCanvas.height * 0.72);
  specCtx = specCanvas.getContext("2d");
  specCtx.fillStyle = "#000004";
  specCtx.fillRect(0, 0, specCanvas.width, specCanvas.height);
}

function startVisualizerLoop() {
  if (state.rafId) cancelAnimationFrame(state.rafId);

  const canvas = el.vizCanvas;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const waveH = Math.round(H * 0.26);
  const divH = 2;
  const specY = waveH + divH;
  const specH = H - specY;
  if (specCanvas.height !== specH) {
    specCanvas.height = specH;
    specCtx.fillStyle = "#000004";
    specCtx.fillRect(0, 0, W, specH);
  }

  const colImg = specCtx.createImageData(2, specH);

  function frame() {
    state.rafId = requestAnimationFrame(frame);
    if (!state.analyser) return;

    state.analyser.getFloatTimeDomainData(state.timeDomainBuf);
    state.analyser.getFloatFrequencyData(state.freqDbBuf);

    // 1. Oscilloscope top strip
    ctx.fillStyle = "#0c0e16";
    ctx.fillRect(0, 0, W, waveH);

    // Zero baseline & ±0.5 guides
    const midY = waveH / 2;
    ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, midY * 0.5);
    ctx.lineTo(W, midY * 0.5);
    ctx.moveTo(0, midY * 1.5);
    ctx.lineTo(W, midY * 1.5);
    ctx.stroke();

    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.beginPath();
    ctx.moveTo(0, midY);
    ctx.lineTo(W, midY);
    ctx.stroke();

    // Waveform path
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    const td = state.timeDomainBuf;
    const step = td.length / W;
    for (let x = 0; x < W; x++) {
      const s = td[Math.floor(x * step)];
      const y = midY - Math.max(-1, Math.min(1, s)) * (midY - 4);
      if (x === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // Divider
    ctx.fillStyle = "#323c4e";
    ctx.fillRect(0, waveH, W, divH);

    // 2. Scroll Inferno log-frequency spectrogram left by 2 px
    specCtx.drawImage(specCanvas, 2, 0, W - 2, specH, 0, 0, W - 2, specH);

    const sr = state.audioCtx ? state.audioCtx.sampleRate : 48000;
    const nyquist = sr * 0.5;
    const fMin = 20.0;
    const lnMin = Math.log(fMin);
    const lnSpan = Math.log(nyquist) - lnMin;
    const bins = state.freqDbBuf.length;
    const freqToBin = (bins * 2) / sr;
    const data = colImg.data;

    for (let ry = 0; ry < specH; ry++) {
      const frac = 1.0 - ry / Math.max(1, specH - 1);
      const freq = Math.exp(lnMin + frac * lnSpan);
      const bin = Math.min(bins - 1, Math.max(0, Math.round(freq * freqToBin)));
      const db = state.freqDbBuf[bin];
      const norm = Math.max(0, Math.min(1, (db + 90) / 90));
      const lutIdx = Math.round(norm * 255) * 3;
      const r = INFERNO_LUT[lutIdx];
      const g = INFERNO_LUT[lutIdx + 1];
      const b = INFERNO_LUT[lutIdx + 2];

      for (let dx = 0; dx < 2; dx++) {
        const px = (ry * 2 + dx) * 4;
        data[px] = r;
        data[px + 1] = g;
        data[px + 2] = b;
        data[px + 3] = 255;
      }
    }
    specCtx.putImageData(colImg, W - 2, 0);
    ctx.drawImage(specCanvas, 0, specY);

    // Subtle log-frequency grid lines
    ctx.strokeStyle = "rgba(226, 232, 240, 0.12)";
    ctx.lineWidth = 1;
    for (const f of [100, 500, 1000, 4000, 10000]) {
      if (f >= nyquist) continue;
      const frac = (Math.log(f) - lnMin) / lnSpan;
      const y = specY + Math.round((1.0 - frac) * (specH - 1));
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(W, y);
      ctx.stroke();
    }
  }

  state.rafId = requestAnimationFrame(frame);
}

function linToMeterPct(lin) {
  if (lin <= 1e-5) return 0;
  const db = 20 * Math.log10(lin);
  return Math.max(0, Math.min(100, ((db + 60) / 60) * 100));
}

function updateMeters(peakL, peakR, rmsL, rmsR) {
  state.peakHoldL = Math.max(peakL, state.peakHoldL * 0.88);
  state.peakHoldR = Math.max(peakR, state.peakHoldR * 0.88);

  el.meterRmsL.style.height = `${linToMeterPct(rmsL)}%`;
  el.meterRmsR.style.height = `${linToMeterPct(rmsR)}%`;
  el.meterPeakL.style.bottom = `${linToMeterPct(state.peakHoldL)}%`;
  el.meterPeakR.style.bottom = `${linToMeterPct(state.peakHoldR)}%`;

  const maxPeak = Math.max(state.peakHoldL, state.peakHoldR);
  el.meterDbReadout.textContent =
    maxPeak <= 1e-5 ? "-∞ dB" : `${(20 * Math.log10(maxPeak)).toFixed(1)} dB`;
}

// ============================================================================
// Diagnostics Helpers
// ============================================================================

function showError(msg) {
  el.errorBanner.textContent = msg;
  el.errorBanner.classList.remove("hidden");
}

function clearError() {
  el.errorBanner.textContent = "";
  el.errorBanner.classList.add("hidden");
}

function escapeHtml(s) {
  return String(s)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

boot();
