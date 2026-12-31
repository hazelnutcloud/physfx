/**
 * Collapsible Ballistic Tuning Drawer (Right Drawer on Desktop / Bottom Sheet on Mobile).
 * Controls Muzzle & Ammo, Action & Mechanics, Acoustics & Mix (including Multi-Stem Solo/Mute),
 * URL Share Link copy, and Reset to Factory Spec.
 */

import {
  getAmmoPresets,
  getBarrelBounds,
  getMuzzleDevices,
  getRpmBounds,
} from "./patch-builder.js";

const STEM_KEYS = ["blast", "mech", "crack", "shells", "tail"];

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

function formatBarrelIn(v) {
  const n = Number(v);
  if (!Number.isFinite(n)) return '14.5"';
  return Math.abs(n * 10 - Math.round(n * 10)) > 0.05
    ? `${n.toFixed(2)}"`
    : `${n.toFixed(1)}"`;
}

function applyBounds(inputEl, boundSpec, fallbackVal) {
  if (!inputEl) return;
  if (boundSpec) {
    if (Array.isArray(boundSpec) && boundSpec.length >= 2) {
      inputEl.min = String(boundSpec[0]);
      inputEl.max = String(boundSpec[1]);
      if (boundSpec[2] != null) inputEl.step = String(boundSpec[2]);
    } else if (typeof boundSpec === "object") {
      if (boundSpec.min != null) inputEl.min = String(boundSpec.min);
      if (boundSpec.max != null) inputEl.max = String(boundSpec.max);
      if (boundSpec.step != null) inputEl.step = String(boundSpec.step);
    }
  }
  // Ensure the profile's default value always fits comfortably inside slider bounds
  if (Number.isFinite(fallbackVal)) {
    const curMin = Number(inputEl.min);
    const curMax = Number(inputEl.max);
    if (Number.isFinite(curMin) && fallbackVal < curMin) inputEl.min = String(fallbackVal);
    if (Number.isFinite(curMax) && fallbackVal > curMax) inputEl.max = String(fallbackVal);
  }
}

export class TuneDrawer {
  constructor(options) {
    this.muzzleDevices = options.muzzleDevices || [];
    this.ammoPresets = options.ammoPresets || [];
    this.floorSurfaces = options.floorSurfaces || [];
    this.onTuneChange = options.onTuneChange || (() => {});
    this.onStemsChange = options.onStemsChange || (() => {});
    this.onPurgeO2 = options.onPurgeO2 || (() => {});
    this.onCopyShareLink = options.onCopyShareLink || (() => {});
    this.onResetFactory = options.onResetFactory || (() => {});

    this.isOpen = false;
    this.currentState = null;

    this.el = {
      drawer: document.getElementById("tune-drawer"),
      backdrop: document.getElementById("tune-backdrop"),
      btnToggle: document.getElementById("btn-tune"),
      btnClose: document.getElementById("btn-tune-close"),
      stemBadge: document.getElementById("tune-stem-badge"),

      muzzleGroup: document.getElementById("tune-muzzle-group"),
      fieldSuppDamp: document.getElementById("field-suppressor-damping"),
      fieldFrp: document.getElementById("field-frp-intensity"),
      suppDamp: document.getElementById("tune-suppressor-damping"),
      valSuppDamp: document.getElementById("val-suppressor-damping"),
      frpIntensity: document.getElementById("tune-frp-intensity"),
      valFrpIntensity: document.getElementById("val-frp-intensity"),
      btnPurgeO2: document.getElementById("btn-purge-o2"),

      ammoGroup: document.getElementById("tune-ammo-group"),
      mach: document.getElementById("tune-mach"),
      valMach: document.getElementById("val-mach"),
      barrel: document.getElementById("tune-barrel"),
      valBarrel: document.getElementById("val-barrel"),
      barrelPresets: document.getElementById("tune-barrel-presets"),

      rpm: document.getElementById("tune-rpm"),
      valRpm: document.getElementById("val-rpm"),
      boltWeight: document.getElementById("tune-bolt-weight"),
      valBoltWeight: document.getElementById("val-bolt-weight"),
      boltDamping: document.getElementById("tune-bolt-damping"),
      valBoltDamping: document.getElementById("val-bolt-damping"),
      fieldBufferTwang: document.getElementById("field-buffer-twang"),
      bufferTwang: document.getElementById("tune-buffer-twang"),
      valBufferTwang: document.getElementById("val-buffer-twang"),
      floorGroup: document.getElementById("tune-floor-group"),

      distance: document.getElementById("tune-distance"),
      valDistance: document.getElementById("val-distance"),
      rt60: document.getElementById("tune-rt60"),
      valRt60: document.getElementById("val-rt60"),
      micOverload: document.getElementById("tune-mic-overload"),
      valMicOverload: document.getElementById("val-mic-overload"),
      cinematicPunch: document.getElementById("tune-cinematic-punch"),
      valCinematicPunch: document.getElementById("val-cinematic-punch"),
      stemsGroup: document.getElementById("tune-stems-group"),

      btnCopyShare: document.getElementById("btn-copy-share"),
      btnResetFactory: document.getElementById("btn-reset-factory"),
    };

    this._buildDynamicGroups();
    this._bindEvents();
  }

  applyProfile(profile, defaultTuneState) {
    this.muzzleDevices = getMuzzleDevices(profile);
    this.ammoPresets = getAmmoPresets(profile);
    this._buildMuzzleGroup();
    this._buildAmmoGroup();
    this._buildBarrelPresets(profile);
    this.applyProfileBounds(profile, defaultTuneState);

    if (this.el.fieldBufferTwang) {
      this.el.fieldBufferTwang.classList.toggle("disabled-field", profile?.hasBufferTwang === false);
    }
  }

  applyProfileBounds(profile, defaultTuneState) {
    const bounds = profile?.tuneBounds || profile?.bounds || {};
    const def = defaultTuneState || {};
    const [bMin, bMax] = getBarrelBounds(profile);
    const [rMin, rMax] = getRpmBounds(profile);

    applyBounds(this.el.suppDamp, bounds.suppressorDamping, def.suppressorDamping);
    applyBounds(this.el.frpIntensity, bounds.frpIntensity, def.frpIntensity);
    applyBounds(this.el.mach, bounds.machNumber, def.machNumber);
    applyBounds(
      this.el.barrel,
      bounds.barrelLengthIn || [bMin, bMax, bMax - bMin <= 4.0 ? 0.02 : 0.1],
      def.barrelLengthIn
    );
    applyBounds(
      this.el.rpm,
      bounds.rpm || [rMin, rMax, rMax >= 1500 ? 50 : 5],
      def.rpm
    );
    applyBounds(this.el.boltWeight, bounds.boltWeight, def.boltWeight);
    applyBounds(this.el.boltDamping, bounds.boltDamping, def.boltDamping);
    applyBounds(this.el.bufferTwang, bounds.bufferTwang, def.bufferTwang);
    applyBounds(this.el.distance, bounds.distanceM, def.distanceM);
    applyBounds(this.el.rt60, bounds.rt60Scale, def.rt60Scale);
    applyBounds(this.el.micOverload, bounds.micOverload, def.micOverload);
    applyBounds(this.el.cinematicPunch, bounds.cinematicPunch, def.cinematicPunch);
  }

  _buildMuzzleGroup() {
    if (!this.el.muzzleGroup) return;
    this.el.muzzleGroup.innerHTML = "";
    for (const dev of this.muzzleDevices) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn";
      btn.dataset.muzzle = dev.id;
      btn.textContent = (dev.shortLabel || dev.label || dev.id).toUpperCase();
      btn.title = dev.label || dev.shortLabel || dev.id;
      btn.addEventListener("click", () => {
        this.onTuneChange({ muzzleDevice: dev.id });
      });
      this.el.muzzleGroup.appendChild(btn);
    }
  }

  _buildAmmoGroup() {
    if (!this.el.ammoGroup) return;
    this.el.ammoGroup.innerHTML = "";
    for (const ammo of this.ammoPresets) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "seg-btn";
      btn.dataset.ammo = ammo.id;
      btn.textContent = (ammo.shortLabel || ammo.label || ammo.id).toUpperCase();
      btn.title = `${ammo.label} (Mach ${Number(ammo.mach).toFixed(2)})`;
      btn.addEventListener("click", () => {
        this.onTuneChange({
          ammoPreset: ammo.id,
          machNumber: ammo.mach,
        });
      });
      this.el.ammoGroup.appendChild(btn);
    }
  }

  _buildBarrelPresets(profile) {
    if (!this.el.barrelPresets) return;
    const raw = profile?.barrelPresetsIn;
    if (!Array.isArray(raw) || raw.length === 0) return;

    this.el.barrelPresets.innerHTML = "";
    for (const entry of raw) {
      const isObj = entry && typeof entry === "object";
      const val = Number(isObj ? (entry.value ?? entry.lengthIn ?? entry.barrelIn) : entry);
      if (!Number.isFinite(val)) continue;
      const label = isObj && entry.label ? String(entry.label) : formatBarrelIn(val);
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      btn.dataset.barrel = String(val);
      btn.textContent = label;
      btn.addEventListener("click", () => {
        this.onTuneChange({ barrelLengthIn: val });
      });
      this.el.barrelPresets.appendChild(btn);
    }
  }

  _buildDynamicGroups() {
    this._buildMuzzleGroup();
    this._buildAmmoGroup();

    if (this.el.floorGroup) {
      this.el.floorGroup.innerHTML = "";
      for (const surf of this.floorSurfaces) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "seg-btn";
        btn.dataset.floor = surf.id;
        btn.textContent = (surf.label || surf.id).toUpperCase();
        btn.addEventListener("click", () => {
          this.onTuneChange({ floorSurface: surf.id });
        });
        this.el.floorGroup.appendChild(btn);
      }
    }
  }

  _bindEvents() {
    if (this.el.btnToggle) {
      this.el.btnToggle.addEventListener("click", () => this.toggle());
    }
    if (this.el.btnClose) {
      this.el.btnClose.addEventListener("click", () => this.setOpen(false));
    }
    if (this.el.backdrop) {
      this.el.backdrop.addEventListener("click", () => this.setOpen(false));
    }

    const bindRange = (inputEl, key) => {
      if (!inputEl) return;
      inputEl.addEventListener("input", () => {
        const num = Number(inputEl.value);
        if (Number.isFinite(num)) {
          this.onTuneChange({ [key]: num });
        }
      });
    };

    bindRange(this.el.suppDamp, "suppressorDamping");
    bindRange(this.el.frpIntensity, "frpIntensity");
    bindRange(this.el.mach, "machNumber");
    bindRange(this.el.barrel, "barrelLengthIn");
    bindRange(this.el.rpm, "rpm");
    bindRange(this.el.boltWeight, "boltWeight");
    bindRange(this.el.boltDamping, "boltDamping");
    bindRange(this.el.bufferTwang, "bufferTwang");
    bindRange(this.el.distance, "distanceM");
    bindRange(this.el.rt60, "rt60Scale");
    bindRange(this.el.micOverload, "micOverload");
    bindRange(this.el.cinematicPunch, "cinematicPunch");

    if (this.el.barrelPresets) {
      this.el.barrelPresets.querySelectorAll("[data-barrel]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const val = Number(btn.dataset.barrel);
          if (Number.isFinite(val)) {
            this.onTuneChange({ barrelLengthIn: val });
          }
        });
      });
    }

    if (this.el.btnPurgeO2) {
      this.el.btnPurgeO2.addEventListener("click", () => this.onPurgeO2());
    }

    // Multi-stem Solo/Mute controls
    if (this.el.stemsGroup) {
      this.el.stemsGroup.querySelectorAll("[data-stem]").forEach((btn) => {
        btn.addEventListener("click", () => {
          const stem = btn.dataset.stem;
          this._handleStemClick(stem);
        });
      });
    }

    if (this.el.btnCopyShare) {
      this.el.btnCopyShare.addEventListener("click", async () => {
        const ok = await this.onCopyShareLink();
        const prev = this.el.btnCopyShare.textContent;
        this.el.btnCopyShare.textContent = ok !== false ? "LINK COPIED ✓" : "HASH UPDATED";
        setTimeout(() => {
          if (this.el.btnCopyShare) this.el.btnCopyShare.textContent = prev;
        }, 1600);
      });
    }

    if (this.el.btnResetFactory) {
      this.el.btnResetFactory.addEventListener("click", () => this.onResetFactory());
    }
  }

  _handleStemClick(stem) {
    const cur = this.currentState?.stems || {
      blast: true,
      mech: true,
      crack: true,
      shells: true,
      tail: true,
    };

    if (stem === "all") {
      this.onStemsChange({ blast: true, mech: true, crack: true, shells: true, tail: true });
      return;
    }

    const allOn = STEM_KEYS.every((k) => Boolean(cur[k]));
    let next;
    if (allOn) {
      // One-click solo when transitioning from ALL
      next = {};
      for (const k of STEM_KEYS) {
        next[k] = k === stem;
      }
    } else {
      // Combine / toggle individual stems cleanly
      next = { ...cur, [stem]: !cur[stem] };
      const anyOn = STEM_KEYS.some((k) => Boolean(next[k]));
      if (!anyOn) {
        for (const k of STEM_KEYS) next[k] = true;
      }
    }
    this.onStemsChange(next);
  }

  toggle() {
    this.setOpen(!this.isOpen);
  }

  setOpen(open) {
    this.isOpen = Boolean(open);
    if (this.el.drawer) {
      this.el.drawer.classList.toggle("open", this.isOpen);
      this.el.drawer.setAttribute("aria-hidden", String(!this.isOpen));
    }
    if (this.el.backdrop) {
      this.el.backdrop.classList.toggle("hidden", !this.isOpen);
    }
    if (this.el.btnToggle) {
      this.el.btnToggle.classList.toggle("open", this.isOpen);
      this.el.btnToggle.setAttribute("aria-expanded", String(this.isOpen));
    }
  }

  sync(tuneState) {
    if (!tuneState) return;
    this.currentState = tuneState;

    const isSuppressed = tuneState.muzzleDevice === "suppressor";

    if (this.el.muzzleGroup) {
      this.el.muzzleGroup.querySelectorAll("[data-muzzle]").forEach((btn) => {
        const active = btn.dataset.muzzle === tuneState.muzzleDevice;
        btn.classList.toggle("active", active && btn.dataset.muzzle === "a2");
        btn.classList.toggle("active-amber", active && btn.dataset.muzzle !== "a2");
      });
    }

    if (this.el.fieldSuppDamp) this.el.fieldSuppDamp.classList.toggle("disabled-field", !isSuppressed);
    if (this.el.fieldFrp) this.el.fieldFrp.classList.toggle("disabled-field", !isSuppressed);

    if (this.el.suppDamp) {
      this.el.suppDamp.value = String(tuneState.suppressorDamping);
      if (this.el.valSuppDamp) {
        this.el.valSuppDamp.textContent = `${Math.round(tuneState.suppressorDamping * 100)}%`;
      }
    }

    if (this.el.frpIntensity) {
      this.el.frpIntensity.value = String(tuneState.frpIntensity);
      if (this.el.valFrpIntensity) {
        this.el.valFrpIntensity.textContent = `${Math.round(tuneState.frpIntensity * 100)}%`;
      }
    }

    if (this.el.ammoGroup) {
      this.el.ammoGroup.querySelectorAll("[data-ammo]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.ammo === tuneState.ammoPreset);
      });
    }

    if (this.el.mach) {
      this.el.mach.value = String(tuneState.machNumber);
      if (this.el.valMach) {
        this.el.valMach.textContent = `M ${Number(tuneState.machNumber).toFixed(2)}`;
      }
    }

    if (this.el.barrel) {
      this.el.barrel.value = String(tuneState.barrelLengthIn);
      if (this.el.valBarrel) {
        this.el.valBarrel.textContent = formatBarrelIn(tuneState.barrelLengthIn);
      }
    }

    if (this.el.barrelPresets) {
      this.el.barrelPresets.querySelectorAll("[data-barrel]").forEach((btn) => {
        const b = Number(btn.dataset.barrel);
        btn.classList.toggle("active", Math.abs(b - Number(tuneState.barrelLengthIn)) < 0.12);
      });
    }

    if (this.el.rpm) {
      this.el.rpm.value = String(tuneState.rpm);
      if (this.el.valRpm) this.el.valRpm.textContent = `${Math.round(tuneState.rpm)} RPM`;
    }

    if (this.el.boltWeight) {
      this.el.boltWeight.value = String(tuneState.boltWeight);
      if (this.el.valBoltWeight) {
        this.el.valBoltWeight.textContent = `${Math.round(Number(tuneState.boltWeight) * 100)}%`;
      }
    }

    if (this.el.boltDamping) {
      this.el.boltDamping.value = String(tuneState.boltDamping);
      if (this.el.valBoltDamping) {
        this.el.valBoltDamping.textContent = `${Math.round(Number(tuneState.boltDamping) * 100)}%`;
      }
    }

    if (this.el.bufferTwang) {
      this.el.bufferTwang.value = String(tuneState.bufferTwang);
      if (this.el.valBufferTwang) {
        this.el.valBufferTwang.textContent = `${Math.round(Number(tuneState.bufferTwang) * 100)}%`;
      }
    }

    if (this.el.floorGroup) {
      this.el.floorGroup.querySelectorAll("[data-floor]").forEach((btn) => {
        btn.classList.toggle("active", btn.dataset.floor === tuneState.floorSurface);
      });
    }

    if (this.el.distance) {
      const dist = clamp(
        Number(tuneState.distanceM || 0.75),
        Number(this.el.distance.min || 0.35),
        Number(this.el.distance.max || 500)
      );
      this.el.distance.value = String(dist);
      if (this.el.valDistance) {
        this.el.valDistance.textContent = dist < 10 ? `${dist.toFixed(1)} m` : `${Math.round(dist)} m`;
      }
    }

    if (this.el.rt60) {
      this.el.rt60.value = String(tuneState.rt60Scale);
      if (this.el.valRt60) {
        this.el.valRt60.textContent = `${Number(tuneState.rt60Scale).toFixed(2)}×`;
      }
    }

    if (this.el.micOverload) {
      this.el.micOverload.value = String(tuneState.micOverload);
      if (this.el.valMicOverload) {
        this.el.valMicOverload.textContent = `${Math.round(Number(tuneState.micOverload) * 100)}%`;
      }
    }

    if (this.el.cinematicPunch) {
      this.el.cinematicPunch.value = String(tuneState.cinematicPunch);
      if (this.el.valCinematicPunch) {
        this.el.valCinematicPunch.textContent = `${Math.round(Number(tuneState.cinematicPunch) * 100)}%`;
      }
    }

    // Stems state
    const stems = tuneState.stems || { blast: true, mech: true, crack: true, shells: true, tail: true };
    const allOn = STEM_KEYS.every((k) => Boolean(stems[k]));
    if (this.el.stemsGroup) {
      this.el.stemsGroup.querySelectorAll("[data-stem]").forEach((btn) => {
        const s = btn.dataset.stem;
        if (s === "all") {
          btn.classList.toggle("active", allOn);
          btn.classList.remove("soloed");
        } else {
          const on = Boolean(stems[s]);
          btn.classList.toggle("active", allOn && on);
          btn.classList.toggle("soloed", !allOn && on);
        }
      });
    }

    if (this.el.stemBadge) {
      this.el.stemBadge.classList.toggle("hidden", allOn);
    }
  }
}
