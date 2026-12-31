/**
 * Top-Level Application Controller for `physfx // BALLISTICS`.
 * Orchestrates Three.js 3D Tactical CAD Cockpit, WebAudio AudioWorklet DSP host,
 * HUD Telemetry & Oscilloscope, Ballistic Tuning Drawer, hotkeys, touch ergonomics,
 * and shareable URL hash persistence.
 */

import {
  ENVIRONMENTS,
  PERSPECTIVES,
  FLOOR_SURFACES,
  AMMO_PRESETS,
  MUZZLE_DEVICES,
  DEFAULT_TUNE_STATE,
  buildFirearmPatch,
  computeBallisticTelemetry,
  getAmmoPresetById,
  getAmmoPresets,
  getBarrelBounds,
  getFireModeLabel,
  getFireModes,
  getMuzzleDeviceById,
  getMuzzleDevices,
  getRpmBounds,
} from "./patch-builder.js";
import { FirearmScene3D } from "./scene-3d.js";
import { HudTelemetry } from "./hud-telemetry.js";
import { TuneDrawer } from "./tune-drawer.js";

const STEM_KEYS = ["blast", "mech", "crack", "shells", "tail"];

const FALLBACK_MANIFEST = {
  firearms: [
    { id: "m4a1", shortName: "M4A1 5.56", name: "M4A1 Carbine", status: "ready" },
    { id: "g19", shortName: "G19 9MM", name: "Glock 19", status: "locked" },
    { id: "m870", shortName: "M870 12GA", name: "Remington 870", status: "locked" },
    { id: "akm", shortName: "AKM 7.62", name: "AKM", status: "locked" },
    { id: "m82", shortName: "M82 .50", name: "Barrett M82", status: "locked" },
    { id: "m134", shortName: "M134 7.62", name: "M134 Minigun", status: "locked" },
  ],
};

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function cloneTuneState(ts) {
  return {
    ...ts,
    stems: { ...(ts.stems || { blast: true, mech: true, crack: true, shells: true, tail: true }) },
  };
}

function encodeTuneHash(tuneState) {
  const params = new URLSearchParams();
  params.set("w", tuneState.weaponId || "m4a1");
  params.set("fm", tuneState.fireMode);
  params.set("env", tuneState.environment);
  params.set("p", tuneState.perspective);
  params.set("mz", tuneState.muzzleDevice);
  params.set("sd", Number(tuneState.suppressorDamping).toFixed(2));
  params.set("frp", Number(tuneState.frpIntensity).toFixed(2));
  params.set("am", tuneState.ammoPreset);
  params.set("m", Number(tuneState.machNumber).toFixed(2));
  params.set("bl", Number(tuneState.barrelLengthIn).toFixed(1));
  params.set("rpm", String(Math.round(tuneState.rpm)));
  params.set("bw", Number(tuneState.boltWeight).toFixed(2));
  params.set("bd", Number(tuneState.boltDamping).toFixed(2));
  params.set("tw", Number(tuneState.bufferTwang).toFixed(2));
  params.set("fl", tuneState.floorSurface);
  params.set("d", Number(tuneState.distanceM).toFixed(1));
  params.set("rt", Number(tuneState.rt60Scale).toFixed(2));
  params.set("mo", Number(tuneState.micOverload).toFixed(2));
  params.set("cp", Number(tuneState.cinematicPunch).toFixed(2));

  const stems = tuneState.stems || {};
  const enabledStems = STEM_KEYS.filter((k) => Boolean(stems[k]));
  if (enabledStems.length > 0 && enabledStems.length < STEM_KEYS.length) {
    params.set("st", enabledStems.join(","));
  }
  return `#${params.toString()}`;
}

function parseWeaponIdFromHash(hashStr) {
  if (!hashStr || hashStr.length < 2) return null;
  const raw = hashStr.startsWith("#") ? hashStr.slice(1) : hashStr;
  try {
    const params = new URLSearchParams(raw);
    const w = params.get("w");
    return w ? w.trim().toLowerCase() : null;
  } catch {
    return null;
  }
}

function decodeTuneHash(hashStr, baseState, profile = null) {
  if (!hashStr || hashStr.length < 2) return baseState;
  const raw = hashStr.startsWith("#") ? hashStr.slice(1) : hashStr;
  let params;
  try {
    params = new URLSearchParams(raw);
  } catch {
    return baseState;
  }

  const next = cloneTuneState(baseState);
  const validFireModes = getFireModes(profile);
  const validEnvs = new Set(ENVIRONMENTS.map((e) => e.id));
  const validPersps = new Set(PERSPECTIVES.map((p) => p.id));
  const validMuzzles = new Set(getMuzzleDevices(profile).map((m) => m.id));
  const validAmmos = new Set(getAmmoPresets(profile).map((a) => a.id));
  const validFloors = new Set(FLOOR_SURFACES.map((f) => f.id));
  const [barrelMin, barrelMax] = getBarrelBounds(profile);
  const [rpmMin, rpmMax] = getRpmBounds(profile);

  const readNum = (key, lo, hi) => {
    if (!params.has(key)) return null;
    const v = Number(params.get(key));
    return Number.isFinite(v) ? clamp(v, lo, hi) : null;
  };

  if (params.has("fm") && validFireModes.includes(params.get("fm"))) next.fireMode = params.get("fm");
  if (params.has("env") && validEnvs.has(params.get("env"))) next.environment = params.get("env");
  if (params.has("p") && validPersps.has(params.get("p"))) next.perspective = params.get("p");
  if (params.has("mz") && validMuzzles.has(params.get("mz"))) next.muzzleDevice = params.get("mz");
  if (params.has("am") && validAmmos.has(params.get("am"))) next.ammoPreset = params.get("am");
  if (params.has("fl") && validFloors.has(params.get("fl"))) next.floorSurface = params.get("fl");

  const sd = readNum("sd", 0, 1);
  if (sd != null) next.suppressorDamping = sd;
  const frp = readNum("frp", 0, 1);
  if (frp != null) next.frpIntensity = frp;
  const m = readNum("m", 0.3, 5.0);
  if (m != null) next.machNumber = m;
  const bl = readNum("bl", barrelMin, barrelMax);
  if (bl != null) next.barrelLengthIn = bl;
  const rpm = readNum("rpm", rpmMin, rpmMax);
  if (rpm != null) next.rpm = rpm;
  const bw = readNum("bw", 0, 1);
  if (bw != null) next.boltWeight = bw;
  const bd = readNum("bd", 0, 1);
  if (bd != null) next.boltDamping = bd;
  const tw = readNum("tw", 0, 1);
  if (tw != null) next.bufferTwang = tw;
  const dist = readNum("d", 0.35, 500);
  if (dist != null) next.distanceM = dist;
  const rt = readNum("rt", 0.2, 3.0);
  if (rt != null) next.rt60Scale = rt;
  const mo = readNum("mo", 0, 1);
  if (mo != null) next.micOverload = mo;
  const cp = readNum("cp", 0, 1);
  if (cp != null) next.cinematicPunch = cp;

  if (params.has("st")) {
    const picked = new Set(
      params
        .get("st")
        .split(",")
        .map((s) => s.trim())
        .filter((s) => STEM_KEYS.includes(s))
    );
    if (picked.size > 0) {
      next.stems = {};
      for (const k of STEM_KEYS) {
        next.stems[k] = picked.has(k);
      }
    }
  }
  return next;
}

class BallisticsApp {
  constructor() {
    this.manifest = null;
    this.activeWeaponId = "m4a1";
    this.weaponBundleCache = new Map();
    this.switchSeq = 0;
    this.profile = null;
    this.patchTemplate = null;
    this.tuneState = null;
    this.lastUnsuppressedMuzzle = "a2";
    this.lastStructuralKey = null;
    this.hasLoadedGraph = false;
    this.compileSeq = 0;

    // Weapon mechanical snapshot (mirrored from AudioWorklet)
    this.weaponState = {
      weaponId: "m4a1",
      actionType: "closed_bolt_auto",
      fireMode: "semi",
      magRounds: 30,
      magCapacity: 30,
      chamberCapacity: 1,
      chambered: true,
      boltLockedOpen: false,
      needsPump: false,
      spentInChamber: false,
      motorNorm: 0.0,
      barrelSpinRpm: 0.0,
      isReloading: false,
      reloadStage: null,
      magInserted: true,
      dustCoverOpen: false,
      o2Fraction: 1.0,
    };

    // Audio runtime state
    this.audioCtx = null;
    this.workletNode = null;
    this.analyser = null;
    this.wasmBytes = null;
    this.wasmReady = false;
    this.graphReady = false;
    this.bootPromise = null;
    this.masterGain = 1.0;
    this.muted = false;

    // Trigger & input state
    this.triggerHeldByPointer = false;
    this.triggerHeldByKey = false;
    this.pendingTriggerAfterBoot = false;
    this.activePointerId = null;

    // DOM handles
    this.el = {
      sceneCanvas: document.getElementById("scene-canvas"),
      weaponSelector: document.getElementById("weapon-selector"),
      masterGain: document.getElementById("master-gain"),
      masterGainVal: document.getElementById("master-gain-val"),
      btnMute: document.getElementById("btn-mute"),

      bootOverlay: document.getElementById("audio-boot-overlay"),
      bootTitle: document.getElementById("boot-title"),
      bootDesc: document.getElementById("boot-desc"),
      btnBootAudio: document.getElementById("btn-boot-audio"),
      bootStatusSub: document.getElementById("boot-status-sub"),

      cameraPresets: document.getElementById("camera-presets"),
      fireSelector: document.getElementById("fire-selector"),
      btnFire: document.getElementById("btn-fire"),
      btnReload: document.getElementById("btn-reload"),
      btnRack: document.getElementById("btn-rack"),
      btnBoltRel: document.getElementById("btn-bolt-rel"),
      btnMagEject: document.getElementById("btn-mag-eject"),
      btnHudPurgeO2: document.getElementById("btn-hud-purge-o2"),
      envPills: document.getElementById("env-pills"),
      perspectivePills: document.getElementById("perspective-pills"),
      btnSuppressorQuick: document.getElementById("btn-suppressor-quick"),
    };

    this.hud = new HudTelemetry();
    this.scene = new FirearmScene3D(this.el.sceneCanvas, {
      onCameraPresetChange: (presetId) => this._syncCameraPills(presetId),
    });
    this.drawer = new TuneDrawer({
      muzzleDevices: MUZZLE_DEVICES,
      ammoPresets: AMMO_PRESETS,
      floorSurfaces: FLOOR_SURFACES,
      onTuneChange: (partial) => this.applyTuneUpdate(partial),
      onStemsChange: (stems) => this.applyStemsUpdate(stems),
      onPurgeO2: () => this.purgeO2(),
      onCopyShareLink: () => this.copyShareLink(),
      onResetFactory: () => this.resetToFactorySpec(),
    });
  }

  _getManifestList(manifest = this.manifest) {
    if (!manifest) return [];
    return Array.isArray(manifest) ? manifest : manifest.firearms || manifest.weapons || [];
  }

  _findFirearmEntry(weaponId, manifest = this.manifest) {
    const list = this._getManifestList(manifest);
    return list.find((f) => f.id === weaponId) || null;
  }

  _isEntryReady(entry) {
    return Boolean(entry && (entry.status === "ready" || entry.id === "m4a1"));
  }

  async _loadWeaponBundle(entry) {
    const id = entry?.id || "m4a1";
    if (this.weaponBundleCache.has(id)) {
      return this.weaponBundleCache.get(id);
    }
    const profileUrl = entry?.profilePath || `./firearms/${id}/profile.json`;
    const patchUrl = entry?.patchTemplatePath || `./firearms/${id}/patch-template.json`;
    const modelUrl = entry?.modelPath || entry?.model || `./firearms/${id}/model.glb`;

    const [profile, patchTemplate] = await Promise.all([
      this._fetchJson(profileUrl, { id, name: entry?.name || id.toUpperCase(), magCapacity: 30 }),
      this._fetchJson(patchUrl, null),
    ]);
    const bundle = { id, entry, profile, patchTemplate, modelUrl };
    if (patchTemplate) {
      this.weaponBundleCache.set(id, bundle);
    }
    return bundle;
  }

  _resetLocalWeaponState(profile, fireMode) {
    const magCap = Number(profile?.magCapacity ?? 30);
    const chamberCap = Number(profile?.chamberCapacity ?? 1);
    this.weaponState = {
      weaponId: profile?.id || this.activeWeaponId || "m4a1",
      actionType: profile?.actionType || "closed_bolt_auto",
      fireMode: fireMode || profile?.defaultFireMode || "semi",
      magRounds: magCap,
      magCapacity: magCap,
      chamberCapacity: chamberCap,
      chambered: chamberCap > 0,
      boltLockedOpen: false,
      needsPump: false,
      spentInChamber: false,
      motorNorm: 0.0,
      barrelSpinRpm: 0.0,
      isReloading: false,
      reloadStage: null,
      magInserted: true,
      dustCoverOpen: false,
      o2Fraction: 1.0,
    };
  }

  async init() {
    this._renderDeckPills();
    this._bindControls();
    this._bindKeyboard();

    const manifest = await this._fetchJson("./firearms/manifest.json", FALLBACK_MANIFEST);
    this.manifest = manifest;

    // Respect `#w=<id>` from URL hash if that firearm is ready in manifest.json
    const hashWeaponId = parseWeaponIdFromHash(window.location.hash);
    const defaultId = manifest?.defaultFirearm || "m4a1";
    const hashEntry = hashWeaponId ? this._findFirearmEntry(hashWeaponId, manifest) : null;
    const initialEntry =
      (hashEntry && this._isEntryReady(hashEntry) ? hashEntry : null) ||
      this._findFirearmEntry(defaultId, manifest) ||
      this._findFirearmEntry("m4a1", manifest) || {
        id: "m4a1",
        name: "M4A1 Carbine",
        status: "ready",
        profilePath: "./firearms/m4a1/profile.json",
        patchTemplatePath: "./firearms/m4a1/patch-template.json",
        modelPath: "./firearms/m4a1/model.glb",
      };

    this.activeWeaponId = initialEntry.id;
    const bundle = await this._loadWeaponBundle(initialEntry);
    this.profile = bundle.profile;
    this.patchTemplate = bundle.patchTemplate;

    // Initialize default tune state + restore any URL hash share config
    const factoryDefaults = DEFAULT_TUNE_STATE(this.profile);
    this.tuneState = decodeTuneHash(window.location.hash, factoryDefaults, this.profile);
    this.tuneState.weaponId = this.activeWeaponId;
    if (this.tuneState.muzzleDevice !== "suppressor") {
      this.lastUnsuppressedMuzzle = this.tuneState.muzzleDevice;
    }

    this._resetLocalWeaponState(this.profile, this.tuneState.fireMode);

    this._renderWeaponSelector(manifest);
    this._renderFireSelector();
    this._updateActionLabels();
    this._updateBootCard();
    this.drawer.applyProfile(this.profile, factoryDefaults);

    // Sync UI & 3D immediately while model.glb loads asynchronously
    this._syncAllUi();
    this.scene.applyProfile(this.profile);
    this.scene.applyConfig(this.tuneState);
    this.scene.applyWeaponState(this.weaponState);

    // Load articulated Blender GLB
    this.scene.loadModel(bundle.modelUrl, this.profile);
  }

  async selectWeapon(weaponId) {
    if (!weaponId || weaponId === this.activeWeaponId) return;
    const entry = this._findFirearmEntry(weaponId);
    if (!entry || !this._isEntryReady(entry)) {
      this.hud.showToast(`${String(weaponId).toUpperCase()} — MODULAR SLOT COMING SOON`, "amber", 1700);
      return;
    }

    const seq = ++this.switchSeq;
    this._releaseAllTriggers();

    const bundle = await this._loadWeaponBundle(entry);
    if (seq !== this.switchSeq) return;
    if (!bundle.patchTemplate) {
      this.hud.showError(`Failed to load patch template for ${entry.name || weaponId}`);
      return;
    }

    this.activeWeaponId = weaponId;
    this.profile = bundle.profile;
    this.patchTemplate = bundle.patchTemplate;

    // Reset weapon-specific defaults while preserving Environment, Perspective, Floor Surface,
    // Master Gain, and Multi-Stem audition selection.
    const nextDefaults = DEFAULT_TUNE_STATE(this.profile);
    const prev = this.tuneState || nextDefaults;
    this.tuneState = {
      ...nextDefaults,
      weaponId,
      environment: prev.environment || nextDefaults.environment,
      perspective: prev.perspective || nextDefaults.perspective,
      distanceM: prev.distanceM ?? nextDefaults.distanceM,
      floorSurface: prev.floorSurface || nextDefaults.floorSurface,
      rt60Scale: prev.rt60Scale ?? nextDefaults.rt60Scale,
      stems: { ...(prev.stems || nextDefaults.stems) },
    };

    this.lastUnsuppressedMuzzle =
      this.tuneState.muzzleDevice !== "suppressor" ? this.tuneState.muzzleDevice : "a2";

    this._resetLocalWeaponState(this.profile, this.tuneState.fireMode);

    this._renderWeaponSelector(this.manifest);
    this._renderFireSelector();
    this._updateActionLabels();
    this._updateBootCard();
    this.drawer.applyProfile(this.profile, nextDefaults);
    this._syncAllUi();

    // Swap 3D model cleanly (disposing previous weapon geometries/materials/edges)
    this.scene.applyProfile(this.profile);
    this.scene.applyConfig(this.tuneState);
    this.scene.applyWeaponState(this.weaponState);
    this.scene.loadModel(bundle.modelUrl, this.profile);

    // Compile & crossfade new WASM graph if audio engine is running
    if (this.wasmReady && this.patchTemplate) {
      this._compileAndLoadGraph(true);
    }

    const nameLabel = (this.profile?.name || entry.name || weaponId).toUpperCase();
    const calLabel = this.profile?.caliberLabel || entry.caliber || "";
    this.hud.showToast(
      calLabel ? `ARMED ${nameLabel} · ${calLabel.toUpperCase()}` : `ARMED ${nameLabel}`,
      "green",
      1500
    );
  }

  _updateBootCard() {
    if (!this.profile) return;
    if (this.el.bootTitle) {
      const name = this.profile.shortLabel || this.profile.name || "M4A1";
      const cal = this.profile.caliberLabel || "";
      this.el.bootTitle.textContent = cal ? `${name.toUpperCase()} · ${cal}` : name.toUpperCase();
    }
    if (this.el.bootDesc && this.profile.actionLabel) {
      this.el.bootDesc.textContent = `${this.profile.actionLabel} — Zero-sample real-time physics synthesis: Friedlander uncorking shock, barrel tube resonance, Mach-cone N-wave, suppressor O₂ FRP, and 3D-synced casings.`;
    }
  }

  _renderFireSelector() {
    if (!this.el.fireSelector) return;
    const modes = getFireModes(this.profile);
    this.el.fireSelector.innerHTML = "";
    this.el.fireSelector.style.gridTemplateColumns = `repeat(${modes.length}, minmax(54px, 1fr))`;

    for (const mode of modes) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "sel-btn";
      btn.dataset.mode = mode;
      btn.setAttribute("role", "radio");
      btn.setAttribute("aria-checked", String(mode === this.tuneState?.fireMode));
      btn.textContent = getFireModeLabel(mode, this.profile).toUpperCase();
      btn.addEventListener("click", () => {
        this.setFireMode(mode);
      });
      this.el.fireSelector.appendChild(btn);
    }
  }

  _updateActionLabels() {
    const labels = this.profile?.actionLabels || {};
    const rawRack = String(labels.rack || "RACK").replace(/\s*\[C\]\s*$/i, "").trim();
    const boltRel = String(labels.boltRel || "BOLT REL").trim();
    const magEject = String(labels.magEject || "MAG EJECT").trim();

    if (this.el.btnRack) {
      this.el.btnRack.innerHTML = `${rawRack.toUpperCase()} <kbd class="kbd-mini">C</kbd>`;
      this.el.btnRack.title = `${rawRack} [C]`;
    }
    if (this.el.btnBoltRel) {
      this.el.btnBoltRel.textContent = boltRel.toUpperCase();
      this.el.btnBoltRel.title = boltRel;
    }
    if (this.el.btnMagEject) {
      this.el.btnMagEject.textContent = magEject.toUpperCase();
      this.el.btnMagEject.title = magEject;
    }
  }

  async _fetchJson(url, fallback) {
    try {
      const resp = await fetch(url, { cache: "no-cache" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      return await resp.json();
    } catch (err) {
      console.warn(`[app] Failed to load ${url}:`, err?.message || err);
      return fallback;
    }
  }

  _renderWeaponSelector(manifest) {
    if (!this.el.weaponSelector) return;
    const list = this._getManifestList(manifest);
    if (list.length === 0) return;

    this.el.weaponSelector.innerHTML = "";
    for (const item of list) {
      const isReady = this._isEntryReady(item);
      const isActive = item.id === this.activeWeaponId;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `weapon-pill ${isReady ? (isActive ? "active" : "") : "locked"}`.trim();
      btn.dataset.weapon = item.id;
      const label = item.shortLabel || item.shortName || item.label || item.name || item.id.toUpperCase();

      if (isReady) {
        btn.innerHTML = `<span class="weapon-dot"></span>${label}`;
        btn.title = isActive
          ? `${item.name || label} — Active`
          : `Switch to ${item.name || label}${item.caliber ? ` (${item.caliber})` : ""}`;
        btn.addEventListener("click", () => {
          this.selectWeapon(item.id);
        });
      } else {
        btn.innerHTML = `<span class="weapon-lock" aria-hidden="true">🔒</span>${label}`;
        btn.title = `${item.name || label} — Coming soon (modular firearm registry)`;
        btn.addEventListener("click", () => {
          this.hud.showToast(`${label} — MODULAR SLOT COMING SOON`, "amber", 1700);
        });
      }
      this.el.weaponSelector.appendChild(btn);
    }
  }

  _renderDeckPills() {
    if (this.el.envPills) {
      this.el.envPills.innerHTML = "";
      ENVIRONMENTS.forEach((env, idx) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "deck-pill";
        btn.dataset.env = env.id;
        btn.title = env.description || env.label;
        const keyHint = env.key || String(idx + 1);
        btn.innerHTML = `<kbd class="kbd-mini">${keyHint}</kbd><span>${(env.shortLabel || env.label).toUpperCase()}</span>`;
        btn.addEventListener("click", () => this.applyTuneUpdate({ environment: env.id }));
        this.el.envPills.appendChild(btn);
      });
    }

    if (this.el.perspectivePills) {
      this.el.perspectivePills.innerHTML = "";
      for (const p of PERSPECTIVES) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "deck-pill";
        btn.dataset.perspective = p.id;
        btn.title = p.label;
        btn.textContent = (p.shortLabel || p.label).toUpperCase();
        btn.addEventListener("click", () => this.setPerspective(p.id));
        this.el.perspectivePills.appendChild(btn);
      }
    }
  }

  _bindControls() {
    // Boot CTA
    if (this.el.btnBootAudio) {
      this.el.btnBootAudio.addEventListener("click", () => {
        this.ensureAudioReady();
      });
    }

    // Master Volume & Mute
    if (this.el.masterGain) {
      this.el.masterGain.addEventListener("input", () => {
        this.masterGain = clamp(Number(this.el.masterGain.value) || 0, 0, 2.0);
        if (this.el.masterGainVal) {
          this.el.masterGainVal.textContent = `${Math.round(this.masterGain * 100)}%`;
        }
        this._postWorklet({ type: "setMasterGain", gain: this.masterGain });
      });
    }

    if (this.el.btnMute) {
      this.el.btnMute.addEventListener("click", () => this.toggleMute());
    }

    // Camera Presets
    if (this.el.cameraPresets) {
      this.el.cameraPresets.querySelectorAll("[data-cam]").forEach((btn) => {
        btn.addEventListener("click", () => {
          this.scene.setCameraPreset(btn.dataset.cam);
        });
      });
    }

    // 4-Position Fire Selector
    if (this.el.fireSelector) {
      this.el.fireSelector.querySelectorAll("[data-mode]").forEach((btn) => {
        btn.addEventListener("click", () => {
          this.setFireMode(btn.dataset.mode);
        });
      });
    }

    // Press-and-Hold FIRE Trigger Pad (touch + mouse pointer capture)
    if (this.el.btnFire) {
      this.el.btnFire.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.pointerType === "mouse") return;
        e.preventDefault();
        try {
          this.el.btnFire.setPointerCapture(e.pointerId);
        } catch {
          // Ignore if synthetic pointer event
        }
        const wasHeld = this.triggerHeldByPointer || this.triggerHeldByKey;
        this.activePointerId = e.pointerId;
        this.triggerHeldByPointer = true;
        if (!wasHeld) {
          this._handleTriggerDown();
        }
      });

      const releasePointer = (e) => {
        if (this.activePointerId !== null && e.pointerId !== this.activePointerId) return;
        this.activePointerId = null;
        if (this.triggerHeldByPointer) {
          this.triggerHeldByPointer = false;
          this._handleTriggerUp();
        }
      };

      this.el.btnFire.addEventListener("pointerup", releasePointer);
      this.el.btnFire.addEventListener("pointercancel", releasePointer);
      this.el.btnFire.addEventListener("lostpointercapture", releasePointer);
    }

    // Safety net: never leave trigger stuck on tab switch or blur
    window.addEventListener("blur", () => this._releaseAllTriggers());
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) this._releaseAllTriggers();
    });

    // Reload & Standalone Mechanical Foley Buttons
    if (this.el.btnReload) {
      this.el.btnReload.addEventListener("click", () => this.triggerAction("reload"));
    }
    if (this.el.btnRack) {
      this.el.btnRack.addEventListener("click", () => this.triggerAction("rackBolt"));
    }
    if (this.el.btnBoltRel) {
      this.el.btnBoltRel.addEventListener("click", () => this.triggerAction("boltRelease"));
    }
    if (this.el.btnMagEject) {
      this.el.btnMagEject.addEventListener("click", () => this.triggerAction("magEject"));
    }
    if (this.el.btnHudPurgeO2) {
      this.el.btnHudPurgeO2.addEventListener("click", () => this.purgeO2());
    }

    // Quick Suppressor Toggle
    if (this.el.btnSuppressorQuick) {
      this.el.btnSuppressorQuick.addEventListener("click", () => this.toggleSuppressor());
    }
  }

  _bindKeyboard() {
    window.addEventListener("keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const tag = e.target?.tagName;
      if (tag === "INPUT" && e.target.type !== "range") return;
      if (tag === "TEXTAREA" || tag === "SELECT") return;

      if (e.code === "Space") {
        e.preventDefault();
        if (e.repeat) return;
        const wasHeld = this.triggerHeldByPointer || this.triggerHeldByKey;
        this.triggerHeldByKey = true;
        if (!wasHeld) {
          this._handleTriggerDown();
        }
        return;
      }

      if (e.repeat) return;
      const key = e.key.toLowerCase();

      if (key === "b") {
        e.preventDefault();
        this.cycleFireMode();
      } else if (key === "r") {
        e.preventDefault();
        this.triggerAction("reload");
      } else if (key === "c") {
        e.preventDefault();
        this.triggerAction("rackBolt");
      } else if (key === "s") {
        e.preventDefault();
        this.toggleSuppressor();
      } else if (key === "p") {
        e.preventDefault();
        this.cyclePerspective();
      } else if (key === "m") {
        e.preventDefault();
        this.toggleMute();
      } else if (key === "t") {
        e.preventDefault();
        this.drawer.toggle();
      } else if (e.key === "Escape" && this.drawer.isOpen) {
        this.drawer.setOpen(false);
      } else if (key >= "1" && key <= "5") {
        const idx = Number(key) - 1;
        if (ENVIRONMENTS[idx]) {
          e.preventDefault();
          this.applyTuneUpdate({ environment: ENVIRONMENTS[idx].id });
        }
      }
    });

    window.addEventListener("keyup", (e) => {
      if (e.code === "Space") {
        e.preventDefault();
        if (this.triggerHeldByKey) {
          this.triggerHeldByKey = false;
          this._handleTriggerUp();
        }
      }
    });
  }

  async ensureAudioReady() {
    if (this.audioCtx && this.workletNode && this.graphReady) {
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume();
      }
      return true;
    }
    if (this.bootPromise) return this.bootPromise;

    this.bootPromise = this._bootAudioEngine().finally(() => {
      if (!this.graphReady) {
        this.bootPromise = null;
      }
    });
    return this.bootPromise;
  }

  async _bootAudioEngine() {
    try {
      this.hud.setEngineStatus("standby", "BOOTING…");
      if (this.el.bootStatusSub) {
        this.el.bootStatusSub.textContent = "Loading physfx_ffi.wasm and AudioWorklet physics kernel…";
      }

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      if (!AudioCtx) {
        throw new Error("WebAudio API is not supported in this browser.");
      }

      this.audioCtx = new AudioCtx({ latencyHint: "interactive" });
      if (this.audioCtx.state === "suspended") {
        await this.audioCtx.resume();
      }

      if (!this.audioCtx.audioWorklet) {
        throw new Error("AudioWorklet requires a secure context (localhost or HTTPS).");
      }

      const [wasmResp] = await Promise.all([
        fetch("./assets/physfx_ffi.wasm", { cache: "no-cache" }),
        this.audioCtx.audioWorklet.addModule("./js/worklet-processor.js"),
      ]);

      if (!wasmResp.ok) {
        throw new Error(`Failed to fetch physfx_ffi.wasm (HTTP ${wasmResp.status}). Run ./web/build.sh first.`);
      }
      this.wasmBytes = await wasmResp.arrayBuffer();

      this.workletNode = new AudioWorkletNode(this.audioCtx, "physfx-firearm-processor", {
        numberOfInputs: 0,
        numberOfOutputs: 1,
        outputChannelCount: [2],
      });

      this.analyser = this.audioCtx.createAnalyser();
      this.analyser.smoothingTimeConstant = 0.0;
      this.workletNode.connect(this.analyser);
      this.analyser.connect(this.audioCtx.destination);

      this.hud.attachAnalyser(this.analyser, this.audioCtx.sampleRate);

      // Promise resolves on wasmReady -> graphReady
      await new Promise((resolve, reject) => {
        const timeoutId = setTimeout(() => {
          reject(new Error("Timed out waiting for AudioWorklet WASM graph compilation."));
        }, 8000);

        this._bootResolve = () => {
          clearTimeout(timeoutId);
          resolve();
        };
        this._bootReject = (err) => {
          clearTimeout(timeoutId);
          reject(err);
        };

        this.workletNode.port.onmessage = (event) => this._onWorkletMessage(event.data);
        this.workletNode.onprocessorerror = (err) => {
          const msg = `AudioWorklet processor crashed: ${err?.message || "unknown error"}`;
          this.hud.setEngineStatus("error", "FAULT");
          this.hud.showError(msg);
          if (this._bootReject) this._bootReject(new Error(msg));
        };

        this.workletNode.port.postMessage({
          type: "initWasm",
          wasmBytes: this.wasmBytes.slice(0),
          sampleRate: this.audioCtx.sampleRate,
          profile: this.profile,
        });
      });

      // Dismiss boot CTA overlay cleanly
      if (this.el.bootOverlay) {
        this.el.bootOverlay.classList.add("dismissed");
        setTimeout(() => this.el.bootOverlay?.classList.add("hidden"), 260);
      }

      this.hud.setEngineStatus("live", "LIVE");
      this.hud.hideError();

      // If the user initiated boot by pulling the trigger, fire immediately!
      if (this.pendingTriggerAfterBoot) {
        this.pendingTriggerAfterBoot = false;
        this._postWorklet({ type: "triggerDown" });
        if (!this.triggerHeldByKey && !this.triggerHeldByPointer) {
          setTimeout(() => this._postWorklet({ type: "triggerUp" }), 40);
        }
      }
      return true;
    } catch (err) {
      const msg = err?.message ? String(err.message) : String(err);
      this.hud.setEngineStatus("error", "ERROR");
      this.hud.showError(msg);
      if (this.el.bootStatusSub) {
        this.el.bootStatusSub.textContent = `Boot failed: ${msg}`;
      }
      console.error("[app] Audio boot error:", err);
      return false;
    }
  }

  _onWorkletMessage(msg) {
    if (!msg || typeof msg !== "object") return;

    switch (msg.type) {
      case "wasmReady": {
        this.wasmReady = true;
        this._compileAndLoadGraph(false);
        break;
      }
      case "graphReady": {
        this.graphReady = true;
        this.hasLoadedGraph = true;
        // Sync current gain, mute, fire mode, stems right after load
        this._postWorklet({ type: "setMasterGain", gain: this.masterGain });
        this._postWorklet({ type: "setMuted", muted: this.muted });
        this._postWorklet({
          type: "setFireMode",
          fireMode: this.tuneState.fireMode,
          mode: this.tuneState.fireMode,
        });
        this._postWorklet({ type: "setStems", stems: { ...this.tuneState.stems } });

        if (this._bootResolve) {
          const fn = this._bootResolve;
          this._bootResolve = null;
          this._bootReject = null;
          fn();
        }
        break;
      }
      case "weaponState": {
        this.weaponState = { ...this.weaponState, ...msg };
        if (!this.weaponState.isReloading && !this.weaponState.reloading) {
          this.weaponState.reloadStage = null;
        }
        const validModes = getFireModes(this.profile);
        if (msg.fireMode && validModes.includes(msg.fireMode)) {
          this.tuneState.fireMode = msg.fireMode;
        }
        this.scene.applyWeaponState(this.weaponState);
        this.hud.updateWeaponState(this.weaponState, this.tuneState);
        this._syncDeckButtons();
        break;
      }
      case "fxEvent": {
        this._handleFxEvent(msg);
        break;
      }
      case "telemetry": {
        this.hud.pushAudioTelemetry(msg);
        if (typeof this.scene.applyTelemetry === "function") {
          this.scene.applyTelemetry(msg);
        }
        break;
      }
      case "error": {
        const errMsg = msg.message || `DSP error (code ${msg.code ?? 1})`;
        this.hud.showError(errMsg);
        if (this._bootReject) {
          const fn = this._bootReject;
          this._bootResolve = null;
          this._bootReject = null;
          fn(new Error(errMsg));
        }
        break;
      }
      default:
        break;
    }
  }

  _handleFxEvent(evt) {
    this.scene.handleFxEvent(evt);
    const actionType = this.profile?.actionType || "closed_bolt_auto";

    switch (evt.kind) {
      case "shot": {
        const bal = computeBallisticTelemetry(this.tuneState, this.profile);
        this.hud.pulseShotSpl(bal?.estimatedPeakSplDb);
        if (evt.o2Fraction != null) {
          this.hud.setO2Fraction(evt.o2Fraction);
        }
        if (evt.isFrp && this.tuneState.muzzleDevice === "suppressor") {
          this.hud.showToast("COLD-BORE FIRST-ROUND POP (O₂ IGNITION)", "amber", 1500);
        }
        break;
      }
      case "blockedTrigger": {
        this.hud.showToast("WEAPON ON SAFE — PRESS [B] TO SELECT FIRE MODE", "amber", 1500);
        break;
      }
      case "pumpRequired": {
        this.hud.showToast("PUMP REQUIRED — PRESS [C] TO CYCLE ACTION", "amber", 1500);
        break;
      }
      case "dryFire": {
        const msg =
          actionType === "rotary_electric"
            ? "BELT EMPTY — PRESS [R] TO SWAP 500RD BOX"
            : "DRY FIRE — CHAMBER EMPTY · PRESS [R] TO RELOAD";
        this.hud.showToast(msg, "red", 1600);
        break;
      }
      case "motorSpin": {
        if (evt.state === "belt_empty") {
          this.hud.showToast("500RD BELT DEPLETED — COASTING DOWN · PRESS [R]", "amber", 1700);
        }
        break;
      }
      case "safetyClick": {
        const modeVal = evt.mode ?? evt.fireMode ?? this.tuneState.fireMode;
        const modeLabel = getFireModeLabel(modeVal, this.profile).toUpperCase();
        if (modeLabel) {
          this.hud.showToast(`SELECTOR → ${modeLabel}`, "green", 900);
        }
        break;
      }
      case "reloadStage": {
        this.weaponState.reloadStage = evt.stage === "complete" ? null : (evt.stage || null);
        this.hud.updateWeaponState(this.weaponState, this.tuneState);
        break;
      }
      case "magEject": {
        if (evt.action === "tube_full") {
          this.hud.showToast("TUBE MAGAZINE FULL", "amber", 1100);
        } else {
          const isRotary = actionType === "rotary_electric";
          this.hud.showToast(
            evt.action === "inserted"
              ? isRotary
                ? "500RD BELT BOX ATTACHED"
                : "MAGAZINE INSERTED"
              : isRotary
                ? "500RD BELT BOX DETACHED"
                : "MAGAZINE EJECTED",
            evt.action === "inserted" ? "green" : "amber",
            1200
          );
        }
        break;
      }
      case "boltRelease": {
        let label;
        if (actionType === "pistol_striker") {
          label = evt.wasLockedOpen === false ? "SLIDE STOP CLICK" : "SLIDE RELEASED — CHAMBERED";
        } else if (actionType === "pump_action") {
          label = "ACTION BAR LOCK RELEASED";
        } else if (actionType === "rotary_electric") {
          label = "DELINKER CLUTCH ENGAGED";
        } else {
          label =
            evt.wasLockedOpen === false
              ? "BOLT CATCH PADDLE SLAP"
              : "BOLT RELEASED — CHAMBERED";
        }
        this.hud.showToast(label, "green", 1100);
        break;
      }
      case "rackBolt": {
        if (evt.stage === "spin_test") {
          this.hud.showToast("M134 DRY ROTARY SPIN TEST", "amber", 1200);
        } else if (!evt.stage || evt.stage === "pull") {
          const label =
            actionType === "pump_action"
              ? "PUMP CYCLED — CHK-CHK!"
              : actionType === "pistol_striker"
                ? "SLIDE RACKED"
                : "CHARGING HANDLE RACKED";
          this.hud.showToast(label, "green", 1100);
        }
        break;
      }
      default:
        break;
    }
  }

  _postWorklet(payload) {
    if (this.workletNode) {
      this.workletNode.port.postMessage(payload);
    }
  }

  _compileAndLoadGraph(crossfade = true) {
    if (!this.wasmReady || !this.patchTemplate || !this.tuneState) return;
    const built = buildFirearmPatch(this.profile, this.patchTemplate, this.tuneState);
    this.lastStructuralKey = built.structuralKey;
    this._postWorklet({
      type: "loadGraph",
      requestId: ++this.compileSeq,
      patchJson: built.patchJson,
      patchObj: built.patchObj,
      profile: this.profile,
      tuneState: cloneTuneState(this.tuneState),
      crossfade: Boolean(crossfade && this.hasLoadedGraph),
    });
  }

  applyTuneUpdate(partial = {}) {
    if (!this.tuneState) return;
    const prevEnv = this.tuneState.environment;
    const prevFloor = this.tuneState.floorSurface;

    this.tuneState = {
      ...this.tuneState,
      ...partial,
      stems: partial.stems ? { ...partial.stems } : { ...this.tuneState.stems },
    };

    if (this.tuneState.muzzleDevice !== "suppressor") {
      this.lastUnsuppressedMuzzle = this.tuneState.muzzleDevice;
    }

    // Update 3D model & HUD immediately
    this.scene.applyConfig(this.tuneState);
    this._syncAllUi();

    // Update AudioWorklet (seamless crossfade if environment/surface changed, else zero-glitch live RTPC)
    if (this.wasmReady && this.patchTemplate) {
      const built = buildFirearmPatch(this.profile, this.patchTemplate, this.tuneState);
      const structuralChanged =
        built.structuralKey !== this.lastStructuralKey ||
        this.tuneState.environment !== prevEnv ||
        this.tuneState.floorSurface !== prevFloor;

      if (structuralChanged) {
        this.lastStructuralKey = built.structuralKey;
        this._postWorklet({
          type: "loadGraph",
          requestId: ++this.compileSeq,
          patchJson: built.patchJson,
          patchObj: built.patchObj,
          profile: this.profile,
          tuneState: cloneTuneState(this.tuneState),
          crossfade: Boolean(this.hasLoadedGraph),
        });
      } else {
        this._postWorklet({
          type: "updateTune",
          tuneState: cloneTuneState(this.tuneState),
          patchObj: built.patchObj,
        });
      }
    }
  }

  applyStemsUpdate(stems) {
    if (!this.tuneState) return;
    this.tuneState = {
      ...this.tuneState,
      stems: { ...stems },
    };
    this.drawer.sync(this.tuneState);
    this._postWorklet({ type: "setStems", stems: { ...stems } });
  }

  setFireMode(mode) {
    const validModes = getFireModes(this.profile);
    if (!validModes.includes(mode) || !this.tuneState) return;
    this.tuneState.fireMode = mode;
    this.weaponState.fireMode = mode;

    // On rotary electric weapons (M134), selecting low/high syncs RPM to rotary preset cleanly.
    if (this.profile?.actionType === "rotary_electric" && (mode === "low" || mode === "high")) {
      const targetRpm =
        mode === "high"
          ? Number(this.profile?.rotary?.highRpm ?? 4000)
          : Number(this.profile?.rotary?.lowRpm ?? 2000);
      if (Number.isFinite(targetRpm)) {
        this.tuneState.rpm = targetRpm;
        this._postWorklet({
          type: "updateTune",
          tuneState: cloneTuneState(this.tuneState),
        });
      }
    }

    this.scene.applyWeaponState({ fireMode: mode });
    this.hud.updateWeaponState(this.weaponState, this.tuneState);
    this.drawer.sync(this.tuneState);
    this._syncDeckButtons();
    this._postWorklet({ type: "setFireMode", fireMode: mode, mode });
  }

  cycleFireMode() {
    const modes = getFireModes(this.profile);
    const idx = modes.indexOf(this.tuneState?.fireMode);
    const next = modes[(idx + 1) % modes.length];
    this.setFireMode(next);
  }

  setPerspective(perspId) {
    const p = PERSPECTIVES.find((item) => item.id === perspId);
    if (!p) return;
    this.applyTuneUpdate({
      perspective: p.id,
      distanceM: p.defaultDistanceM ?? this.tuneState.distanceM,
    });
    this.hud.showToast(`PERSPECTIVE → ${p.label.toUpperCase()}`, "green", 1100);
  }

  cyclePerspective() {
    const idx = PERSPECTIVES.findIndex((p) => p.id === this.tuneState?.perspective);
    const next = PERSPECTIVES[(idx + 1) % PERSPECTIVES.length];
    if (next) this.setPerspective(next.id);
  }

  toggleSuppressor() {
    if (!this.tuneState) return;
    if (this.tuneState.muzzleDevice === "suppressor") {
      const nextDev = this.lastUnsuppressedMuzzle || "a2";
      const devMeta = getMuzzleDeviceById(nextDev, this.profile);
      this.applyTuneUpdate({ muzzleDevice: nextDev });
      this.hud.showToast(`MUZZLE → ${(devMeta?.label || nextDev).toUpperCase()}`, "green", 1100);
    } else {
      this.lastUnsuppressedMuzzle = this.tuneState.muzzleDevice;
      const supMeta = getMuzzleDeviceById("suppressor", this.profile);
      this.applyTuneUpdate({ muzzleDevice: "suppressor" });
      this.hud.showToast(
        `${(supMeta?.label || "SUPPRESSOR").toUpperCase()} ATTACHED · O₂ COLD-BORE READY`,
        "amber",
        1300
      );
    }
  }

  async purgeO2() {
    this.hud.setO2Fraction(1.0);
    this.hud.showToast("COLD BORE — SUPPRESSOR O₂ PURGED TO 100%", "amber", 1500);
    if (this.graphReady) {
      this._postWorklet({ type: "purgeO2" });
    }
  }

  toggleMute() {
    this.muted = !this.muted;
    if (this.el.btnMute) {
      this.el.btnMute.classList.toggle("muted", this.muted);
      this.el.btnMute.setAttribute("aria-pressed", String(this.muted));
    }
    this._postWorklet({ type: "setMuted", muted: this.muted });
    this.hud.showToast(this.muted ? "AUDIO MUTED" : "AUDIO UNMUTED", this.muted ? "red" : "green", 1000);
  }

  async _handleTriggerDown() {
    if (this.el.btnFire) {
      this.el.btnFire.classList.add("firing");
    }
    this.scene.setTriggerHeld(true);

    if (!this.graphReady) {
      this.pendingTriggerAfterBoot = true;
      await this.ensureAudioReady();
      return;
    }

    if (this.audioCtx && this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }
    this._postWorklet({ type: "triggerDown" });
  }

  _handleTriggerUp() {
    const stillHeld = this.triggerHeldByKey || this.triggerHeldByPointer;
    if (stillHeld) return;
    if (this.el.btnFire) {
      this.el.btnFire.classList.remove("firing");
    }
    this.scene.setTriggerHeld(false);
    this._postWorklet({ type: "triggerUp" });
  }

  _releaseAllTriggers() {
    if (this.triggerHeldByKey || this.triggerHeldByPointer) {
      this.triggerHeldByKey = false;
      this.triggerHeldByPointer = false;
      this.activePointerId = null;
      this._handleTriggerUp();
    }
  }

  async triggerAction(type) {
    if (!this.graphReady) {
      const ok = await this.ensureAudioReady();
      if (!ok) return;
    }
    if (this.audioCtx && this.audioCtx.state === "suspended") {
      await this.audioCtx.resume();
    }
    this._postWorklet({ type });
  }

  async copyShareLink() {
    if (!this.tuneState) return false;
    const hash = encodeTuneHash(this.tuneState);
    try {
      window.history.replaceState(null, "", hash);
    } catch {
      window.location.hash = hash;
    }
    const url = window.location.href;
    let copied = false;
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      try {
        await navigator.clipboard.writeText(url);
        copied = true;
      } catch {
        copied = false;
      }
    }
    this.hud.showToast(copied ? "SHAREABLE CONFIG URL COPIED" : "URL HASH UPDATED", "green", 1500);
    return copied;
  }

  resetToFactorySpec() {
    const defaults = DEFAULT_TUNE_STATE(this.profile);
    this.lastUnsuppressedMuzzle = defaults.muzzleDevice !== "suppressor" ? defaults.muzzleDevice : "a2";
    try {
      window.history.replaceState(null, "", window.location.pathname + window.location.search);
    } catch {
      // Ignore
    }
    this.applyTuneUpdate(defaults);
    this.setFireMode(defaults.fireMode);
    this.applyStemsUpdate(defaults.stems);
    const label = (this.profile?.shortLabel || this.profile?.id || "FACTORY").toUpperCase();
    this.hud.showToast(`RESET TO ${label} FACTORY SPEC`, "green", 1400);
  }

  _syncCameraPills(activeId) {
    if (!this.el.cameraPresets) return;
    this.el.cameraPresets.querySelectorAll("[data-cam]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.cam === activeId);
    });
  }

  _syncDeckButtons() {
    const ts = this.tuneState;
    if (!ts) return;

    if (this.el.fireSelector) {
      this.el.fireSelector.querySelectorAll("[data-mode]").forEach((btn) => {
        const active = btn.dataset.mode === ts.fireMode;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-checked", String(active));
      });
    }

    if (this.el.btnFire) {
      this.el.btnFire.classList.toggle("safe-locked", ts.fireMode === "safe");
    }

    if (this.el.btnReload) {
      const roundsInMag = Number(this.weaponState.magRounds ?? this.weaponState.magAmmo ?? 0);
      const chamberCap = Number(this.weaponState.chamberCapacity ?? this.profile?.chamberCapacity ?? 1);
      const isReloading = Boolean(this.weaponState.isReloading ?? this.weaponState.reloading);
      const isEmpty = chamberCap === 0 ? roundsInMag === 0 : roundsInMag === 0 && !this.weaponState.chambered;
      const needsReload =
        Boolean(this.weaponState.boltLockedOpen) || isEmpty || !this.weaponState.magInserted;
      this.el.btnReload.classList.toggle("needs-reload", needsReload && !isReloading);
      this.el.btnReload.classList.toggle("reloading", isReloading);
    }

    if (this.el.btnRack) {
      this.el.btnRack.classList.toggle("highlight-pump", Boolean(this.weaponState.needsPump));
    }

    if (this.el.btnBoltRel) {
      this.el.btnBoltRel.classList.toggle("highlight-bolt", Boolean(this.weaponState.boltLockedOpen));
    }

    if (this.el.envPills) {
      this.el.envPills.querySelectorAll("[data-env]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.env === ts.environment);
      });
    }

    if (this.el.perspectivePills) {
      this.el.perspectivePills.querySelectorAll("[data-perspective]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.perspective === ts.perspective);
      });
    }

    if (this.el.btnSuppressorQuick) {
      const isSup = ts.muzzleDevice === "suppressor";
      this.el.btnSuppressorQuick.classList.toggle("active", isSup);
      this.el.btnSuppressorQuick.setAttribute("aria-pressed", String(isSup));
    }
  }

  _syncAllUi() {
    if (!this.tuneState) return;
    const balTelemetry = computeBallisticTelemetry(this.tuneState, this.profile);
    const envMeta = ENVIRONMENTS.find((e) => e.id === this.tuneState.environment);
    const perspMeta = PERSPECTIVES.find((p) => p.id === this.tuneState.perspective);
    const muzzleMeta = getMuzzleDeviceById(this.tuneState.muzzleDevice, this.profile);
    const ammoMeta = getAmmoPresetById(this.tuneState.ammoPreset, this.profile);

    this.hud.updateSpecAndBallistics({
      profile: this.profile,
      tuneState: this.tuneState,
      telemetry: balTelemetry,
      envMeta,
      perspMeta,
      muzzleMeta,
      ammoMeta,
    });
    this.hud.updateWeaponState(this.weaponState, this.tuneState);
    this.drawer.sync(this.tuneState);
    this._syncDeckButtons();
  }
}

const app = new BallisticsApp();
app.init().catch((err) => {
  console.error("[app] Fatal initialization error:", err);
});
