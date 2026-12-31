/**
 * Tactical Ballistics HUD Telemetry & Phosphor Oscilloscope Controller.
 * Drives live weapon spec readout, ballistic Mach/Δt telemetry, peak SPL dB,
 * AnalyserNode phosphor oscilloscope, Suppressor O2/FRP bar, and 30+1 ammo HUD.
 */

const SCOPE_BG = "#05090c";
const SCOPE_GRID = "rgba(56, 242, 156, 0.12)";
const SCOPE_AXIS = "rgba(56, 242, 156, 0.28)";
const SCOPE_TRACE = "#38f29c";
const SCOPE_TRACE_HOT = "#fbbf24";

function clamp(v, lo, hi) {
  return Math.max(lo, Math.min(hi, v));
}

export class HudTelemetry {
  constructor() {
    this.el = {
      statusDot: document.getElementById("engine-status-dot"),
      statusText: document.getElementById("engine-status-text"),

      weaponTitle: document.getElementById("hud-weapon-title"),
      weaponSpec: document.getElementById("hud-weapon-spec"),
      badgePerspective: document.getElementById("hud-badge-perspective"),
      badgeEnv: document.getElementById("hud-badge-env"),
      badgeMuzzle: document.getElementById("hud-badge-muzzle"),

      mach: document.getElementById("hud-mach"),
      machTag: document.getElementById("hud-mach-tag"),
      delta: document.getElementById("hud-delta"),
      distance: document.getElementById("hud-distance"),
      sos: document.getElementById("hud-sos"),

      splValue: document.getElementById("hud-spl-value"),
      splSub: document.getElementById("hud-spl-sub"),
      cpu: document.getElementById("hud-cpu"),
      xfadeBadge: document.getElementById("hud-xfade-badge"),
      meterL: document.getElementById("hud-meter-l"),
      meterR: document.getElementById("hud-meter-r"),
      scopeCanvas: document.getElementById("oscilloscope-canvas"),

      frpPanel: document.getElementById("hud-frp-panel"),
      frpState: document.getElementById("hud-frp-state"),
      frpFill: document.getElementById("hud-frp-fill"),
      frpPct: document.getElementById("hud-frp-pct"),

      ammoMag: document.getElementById("hud-ammo-mag"),
      ammoChamber: document.getElementById("hud-ammo-chamber"),
      ammoStatus: document.getElementById("hud-ammo-status"),
      rotaryPanel: document.getElementById("hud-rotary-panel"),
      rotaryPct: document.getElementById("hud-rotary-pct"),
      rotaryRpm: document.getElementById("hud-rotary-rpm"),
      rotaryFill: document.getElementById("hud-rotary-fill"),
      rpmVal: document.getElementById("hud-rpm-val"),
      firemodeBadge: document.getElementById("hud-firemode-badge"),

      toast: document.getElementById("hud-toast"),
      errorBanner: document.getElementById("hud-error-banner"),
      errorText: document.getElementById("hud-error-text"),
      errorDismiss: document.getElementById("btn-error-dismiss"),
    };

    this.profile = null;
    this.actionType = "closed_bolt_auto";
    this.motorNorm = 0.0;
    this.barrelSpinRpm = 0.0;
    this._lastWeaponState = null;

    if (this.el.errorDismiss) {
      this.el.errorDismiss.addEventListener("click", () => this.hideError());
    }

    // Audio AnalyserNode & oscilloscope buffer
    this.analyser = null;
    this.timeBuf = null;
    this.ctx = this.el.scopeCanvas ? this.el.scopeCanvas.getContext("2d") : null;
    this._setupScopeCanvas();
    this._scopeResizeObserver =
      this.el.scopeCanvas && typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => this._setupScopeCanvas())
        : null;
    if (this._scopeResizeObserver && this.el.scopeCanvas) {
      this._scopeResizeObserver.observe(this.el.scopeCanvas);
    }

    // Smooth telemetry hold & decay state
    this.peakSplHold = 0;
    this.peakSplHoldTime = 0;
    this.displaySpl = 0;
    this.meterLevelL = 0;
    this.meterLevelR = 0;
    this.o2Fraction = 1.0;
    this.frpThreshold = 0.45;
    this.suppressorActive = false;
    this.lastO2UpdateMs = performance.now();
    this.toastTimer = null;

    this._lastFrameMs = performance.now();
    this._rafId = 0;
    this._disposed = false;
    this._tick = this._tick.bind(this);
    this._rafId = requestAnimationFrame(this._tick);
  }

  _setupScopeCanvas() {
    const canvas = this.el.scopeCanvas;
    if (!canvas || !this.ctx) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cssW = canvas.clientWidth || 240;
    const cssH = canvas.clientHeight || 68;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.scopeW = cssW;
    this.scopeH = cssH;
  }

  attachAnalyser(analyser, sampleRate = 48000) {
    this.analyser = analyser;
    if (analyser) {
      analyser.fftSize = 1024;
      this.timeBuf = new Float32Array(analyser.fftSize);
    }
    if (this.el.splSub) {
      this.el.splSub.textContent = `WASM ${(sampleRate / 1000).toFixed(1)}kHz`;
    }
  }

  setEngineStatus(state, label) {
    if (this.el.statusDot) {
      this.el.statusDot.className = `status-dot status-${state}`;
    }
    if (this.el.statusText) {
      this.el.statusText.textContent = label || state.toUpperCase();
    }
  }

  updateSpecAndBallistics({ profile, tuneState, telemetry, envMeta, perspMeta, muzzleMeta, ammoMeta }) {
    if (profile) {
      this.profile = profile;
      this.actionType = profile.actionType || "closed_bolt_auto";
    }
    const weaponName = profile?.name || profile?.displayName || "M4A1 CARBINE";
    const caliber = profile?.caliberLabel || profile?.caliber || "5.56×45mm NATO";
    const barrelNum = Number(tuneState.barrelLengthIn || 14.5);
    const barrelFmt =
      Math.abs(barrelNum * 10 - Math.round(barrelNum * 10)) > 0.05
        ? barrelNum.toFixed(2)
        : barrelNum.toFixed(1);
    const barrelStr = `${barrelFmt}"`;
    const baseAmmoStr = ammoMeta?.shortLabel || ammoMeta?.label || String(tuneState.ammoPreset || "M855").toUpperCase();
    const isCustomMach =
      ammoMeta &&
      Number.isFinite(Number(ammoMeta.mach)) &&
      Math.abs(Number(tuneState.machNumber) - Number(ammoMeta.mach)) > 0.04;
    const ammoStr = isCustomMach ? `${baseAmmoStr}*` : baseAmmoStr;

    if (this.el.weaponTitle) {
      this.el.weaponTitle.textContent = weaponName.toUpperCase();
    }
    if (this.el.weaponSpec) {
      this.el.weaponSpec.textContent = `${caliber} · ${barrelStr} · ${ammoStr}`;
    }

    if (this.el.badgePerspective) {
      this.el.badgePerspective.textContent = (perspMeta?.label || tuneState.perspective || "SHOOTER POV").toUpperCase();
    }
    if (this.el.badgeEnv) {
      this.el.badgeEnv.textContent = (envMeta?.label || tuneState.environment || "INDOOR RANGE").toUpperCase();
    }
    if (this.el.badgeMuzzle) {
      this.el.badgeMuzzle.textContent = (muzzleMeta?.label || tuneState.muzzleDevice || "A2").toUpperCase();
      this.el.badgeMuzzle.classList.toggle("hud-badge-amber", tuneState.muzzleDevice !== "a2");
    }

    if (profile?.suppressorO2?.frpThreshold != null) {
      const thresh = Number(profile.suppressorO2.frpThreshold);
      if (Number.isFinite(thresh)) this.frpThreshold = clamp(thresh, 0, 1);
    }

    // Suppressor O2/FRP panel visibility
    this.suppressorActive = tuneState.muzzleDevice === "suppressor";
    if (this.el.frpPanel) {
      this.el.frpPanel.classList.toggle("hidden", !this.suppressorActive);
    }

    // Rotary spinup telemetry bar visibility (M134)
    if (this.el.rotaryPanel) {
      this.el.rotaryPanel.classList.toggle("hidden", this.actionType !== "rotary_electric");
    }

    // Ballistic readout
    if (telemetry) {
      const machVal = Number(telemetry.mach ?? tuneState.machNumber ?? 2.74);
      const isSuper = Boolean(telemetry.isSupersonic ?? machVal > 1.0);
      const sos = Number(telemetry.speedOfSoundMps ?? 343.2);
      const effDist = Number(telemetry.effectiveDistanceM ?? tuneState.distanceM ?? 0.75);
      const hasDelta = telemetry.deltaMs != null && Number.isFinite(Number(telemetry.deltaMs));
      const deltaMs = hasDelta ? Number(telemetry.deltaMs) : 0;

      if (this.el.mach) {
        this.el.mach.textContent = `MACH ${machVal.toFixed(2)}`;
      }
      if (this.el.machTag) {
        this.el.machTag.textContent = isSuper ? "SUPERSONIC" : "SUBSONIC";
        this.el.machTag.className = `bal-tag ${isSuper ? "bal-supersonic" : "bal-subsonic"}`;
      }
      if (this.el.delta) {
        if (!isSuper) {
          this.el.delta.textContent = "SUBSONIC — NO MACH CRACK";
          this.el.delta.style.color = "var(--cyan)";
        } else if (hasDelta && deltaMs > 0.05) {
          this.el.delta.textContent = `Δt ${Math.max(0, deltaMs).toFixed(1)} ms`;
          this.el.delta.style.color = "var(--amber-hi)";
        } else {
          this.el.delta.textContent = `Δt 0.0 ms (MUZZLE)`;
          this.el.delta.style.color = "var(--text-0)";
        }
      }
      if (this.el.distance) {
        const distFmt = effDist < 10 ? effDist.toFixed(1) : Math.round(effDist).toString();
        this.el.distance.textContent = `DIST ${distFmt} m`;
      }
      if (this.el.sos) {
        this.el.sos.textContent = `${sos.toFixed(1)} m/s`;
      }
    }

    if (this.el.rpmVal) {
      this.el.rpmVal.textContent = `${Math.round(tuneState.rpm || 820)}`;
    }
  }

  updateWeaponState(ws = {}, tuneState = null) {
    this._lastWeaponState = ws;
    const profile = this.profile;
    const actionType = ws.actionType || profile?.actionType || this.actionType || "closed_bolt_auto";
    this.actionType = actionType;

    const magAmmo = Number(ws.magAmmo ?? ws.magRounds ?? ws.ammoInMag ?? ws.roundsInMag ?? 30);
    const magCap = Number(ws.magCapacity ?? ws.capacity ?? profile?.magCapacity ?? 30);
    const chamberCap = Number(ws.chamberCapacity ?? profile?.chamberCapacity ?? 1);
    const chambered = Boolean(ws.chambered ?? ws.chamberLoaded ?? ws.hasChamberRound ?? false);
    const boltLocked = Boolean(ws.boltLockedOpen ?? ws.boltLocked ?? false);
    const needsPump = Boolean(ws.needsPump ?? false);
    const reloading = Boolean(ws.reloading ?? ws.isReloading ?? false);
    const magInserted = ws.magInserted ?? ws.hasMagazine ?? true;
    const fireMode = String(ws.fireMode ?? ws.mode ?? tuneState?.fireMode ?? "semi").toLowerCase();
    const o2 = ws.o2Fraction ?? ws.suppressorO2 ?? ws.frpCharge;
    const liveRpm = ws.liveRpm ?? tuneState?.rpm ?? ws.rpm ?? ws.cyclicRpm;
    const magLabel = profile?.magLabel || `STANAG ${magCap}RD`;

    if (o2 != null && Number.isFinite(Number(o2))) {
      this.setO2Fraction(Number(o2));
    }

    if (ws.motorNorm != null && Number.isFinite(Number(ws.motorNorm))) {
      this.motorNorm = clamp(Number(ws.motorNorm), 0, 1);
    }
    if (ws.barrelSpinRpm != null && Number.isFinite(Number(ws.barrelSpinRpm))) {
      this.barrelSpinRpm = Math.max(0, Number(ws.barrelSpinRpm));
    }

    if (this.el.rotaryPanel) {
      this.el.rotaryPanel.classList.toggle("hidden", actionType !== "rotary_electric");
    }
    if (actionType === "rotary_electric") {
      this._renderRotaryBar();
    }

    const padWidth = magCap >= 100 ? 3 : 2;
    const lowThresh = Math.max(2, Math.round(magCap * 0.17));
    const isEmpty = chamberCap === 0 ? magAmmo === 0 : magAmmo === 0 && !chambered;

    if (this.el.ammoMag) {
      this.el.ammoMag.textContent = String(Math.max(0, Math.round(magAmmo))).padStart(padWidth, "0");
      this.el.ammoMag.classList.toggle("ammo-low", magAmmo > 0 && magAmmo <= lowThresh);
      this.el.ammoMag.classList.toggle("ammo-empty", isEmpty);
    }

    if (this.el.ammoChamber) {
      if (chamberCap === 0) {
        this.el.ammoChamber.textContent = magInserted && magAmmo > 0 ? "BELT" : "OPEN";
        this.el.ammoChamber.classList.toggle("chamber-loaded", magInserted && magAmmo > 0);
      } else {
        this.el.ammoChamber.textContent = chambered ? "+1" : "+0";
        this.el.ammoChamber.classList.toggle("chamber-loaded", chambered);
      }
    }

    if (this.el.ammoStatus) {
      this.el.ammoStatus.classList.remove("status-alert", "status-reloading", "status-pump");
      if (reloading) {
        if (actionType === "pump_action") {
          this.el.ammoStatus.textContent = `LOADING TUBE (${Math.round(magAmmo)}/${Math.round(magCap)})…`;
        } else {
          const stageLabel = ws.reloadStage ? ` (${String(ws.reloadStage).toUpperCase().replace(/_/g, " ")})` : "";
          this.el.ammoStatus.textContent = `RELOADING${stageLabel}…`;
        }
        this.el.ammoStatus.classList.add("status-reloading");
      } else if (needsPump) {
        this.el.ammoStatus.textContent = "PUMP REQUIRED [C]";
        this.el.ammoStatus.classList.add("status-pump");
      } else if (boltLocked) {
        this.el.ammoStatus.textContent =
          actionType === "pistol_striker"
            ? "SLIDE LOCKED OPEN · PRESS [R]"
            : "BOLT LOCKED OPEN · PRESS [R]";
        this.el.ammoStatus.classList.add("status-alert");
      } else if (!magInserted) {
        this.el.ammoStatus.textContent =
          actionType === "rotary_electric"
            ? "BELT BOX REMOVED · PRESS [R]"
            : chambered
              ? "NO MAG · 1 IN CHAMBER"
              : "MAG EJECTED · PRESS [R]";
        this.el.ammoStatus.classList.add("status-alert");
      } else if (isEmpty) {
        this.el.ammoStatus.textContent =
          actionType === "rotary_electric"
            ? "BELT EMPTY · PRESS [R] TO SWAP"
            : "EMPTY · PRESS [R] TO RELOAD";
        this.el.ammoStatus.classList.add("status-alert");
      } else if (actionType === "rotary_electric") {
        const pct = Math.round(this.motorNorm * 100);
        this.el.ammoStatus.textContent =
          pct > 2
            ? `${magLabel} · SPINUP ${pct}%`
            : `${magLabel} · OPEN-BOLT READY`;
      } else {
        this.el.ammoStatus.textContent = `${magLabel} · ${chambered ? "CHAMBERED" : "OPEN CHAMBER"}`;
      }
    }

    if (this.el.firemodeBadge) {
      const profileLabel = profile?.fireModeLabels?.[fireMode];
      const defaultBadges = {
        safe: "SAFE",
        semi: "SEMI",
        burst: "3-RD BURST",
        auto: "FULL AUTO",
        pump: "PUMP",
        low: "2000 RPM",
        high: "4000 RPM",
      };
      let badgeText = defaultBadges[fireMode] || fireMode.toUpperCase();
      if (profileLabel) {
        if (fireMode === "burst" && profileLabel.toUpperCase() === "BURST") {
          badgeText = "3-RD BURST";
        } else if (fireMode === "auto" && profileLabel.toUpperCase() === "AUTO") {
          badgeText = "FULL AUTO";
        } else if (/^\d+$/.test(profileLabel.trim())) {
          badgeText = `${profileLabel.trim()} RPM`;
        } else {
          badgeText = profileLabel.toUpperCase();
        }
      }
      this.el.firemodeBadge.textContent = badgeText;
      this.el.firemodeBadge.className = `firemode-tag mode-${fireMode}`;
    }

    if (this.el.rpmVal && liveRpm != null && Number.isFinite(Number(liveRpm))) {
      this.el.rpmVal.textContent = `${Math.round(Number(liveRpm))}`;
    }
  }

  _renderRotaryBar() {
    const pct = Math.round(clamp(this.motorNorm, 0, 1) * 100);
    if (this.el.rotaryPct) {
      this.el.rotaryPct.textContent = `${pct}%`;
    }
    if (this.el.rotaryRpm) {
      this.el.rotaryRpm.textContent = `${Math.round(this.barrelSpinRpm)} B-RPM`;
    }
    if (this.el.rotaryFill) {
      this.el.rotaryFill.style.width = `${pct}%`;
    }
  }

  setO2Fraction(val) {
    this.o2Fraction = clamp(Number(val), 0, 1);
    this.lastO2UpdateMs = performance.now();
    this._renderO2Bar();
  }

  _renderO2Bar() {
    const pct = Math.round(this.o2Fraction * 100);
    if (this.el.frpFill) {
      this.el.frpFill.style.width = `${pct}%`;
    }
    if (this.el.frpPct) {
      this.el.frpPct.textContent = `${pct}%`;
    }
    if (this.el.frpState) {
      const isColdBore = this.o2Fraction >= this.frpThreshold;
      this.el.frpState.textContent = isColdBore ? "COLD BORE" : "O₂ DEPLETED";
      this.el.frpState.className = `frp-state ${isColdBore ? "frp-hot" : "frp-cool"}`;
    }
  }

  pushAudioTelemetry(msg = {}) {
    const peakL = clamp(Number(msg.peakL || 0), 0, 1.5);
    const peakR = clamp(Number(msg.peakR || 0), 0, 1.5);
    const spl = Number(msg.estimatedSplDb);
    const cpu = Number(msg.cpuPct);
    const activeGraphs = Number(msg.activeGraphs || 1);

    if (msg.o2Fraction != null && Number.isFinite(Number(msg.o2Fraction))) {
      this.setO2Fraction(Number(msg.o2Fraction));
    }

    if (this.actionType === "rotary_electric") {
      let rotaryDirty = false;
      if (msg.motorNorm != null && Number.isFinite(Number(msg.motorNorm))) {
        this.motorNorm = clamp(Number(msg.motorNorm), 0, 1);
        rotaryDirty = true;
      }
      if (msg.barrelSpinRpm != null && Number.isFinite(Number(msg.barrelSpinRpm))) {
        this.barrelSpinRpm = Math.max(0, Number(msg.barrelSpinRpm));
        rotaryDirty = true;
      }
      if (rotaryDirty) {
        this._renderRotaryBar();
        const ws = this._lastWeaponState;
        const magAmmo = Number(ws?.magRounds ?? ws?.magAmmo ?? 1);
        const reloading = Boolean(ws?.isReloading ?? ws?.reloading);
        const magInserted = ws?.magInserted ?? true;
        if (this.el.ammoStatus && !reloading && magInserted && magAmmo > 0) {
          const magLabel = this.profile?.magLabel || "500RD BELT";
          const pct = Math.round(this.motorNorm * 100);
          this.el.ammoStatus.textContent =
            pct > 2
              ? `${magLabel} · SPINUP ${pct}%`
              : `${magLabel} · OPEN-BOLT READY`;
        }
      }
    }

    this.meterLevelL = Math.max(peakL, this.meterLevelL * 0.72);
    this.meterLevelR = Math.max(peakR, this.meterLevelR * 0.72);

    if (this.el.meterL) {
      this.el.meterL.style.width = `${clamp(this.meterLevelL * 100, 0, 100).toFixed(1)}%`;
    }
    if (this.el.meterR) {
      this.el.meterR.style.width = `${clamp(this.meterLevelR * 100, 0, 100).toFixed(1)}%`;
    }

    if (Number.isFinite(spl) && spl > 25) {
      if (spl >= this.peakSplHold) {
        this.peakSplHold = spl;
        this.peakSplHoldTime = performance.now();
      }
      this.displaySpl = Math.max(spl, this.displaySpl);
    }

    if (this.el.cpu && Number.isFinite(cpu)) {
      this.el.cpu.textContent = `CPU ${cpu.toFixed(1)}%`;
    }

    if (this.el.xfadeBadge) {
      this.el.xfadeBadge.classList.toggle("hidden", activeGraphs <= 1);
    }
  }

  pulseShotSpl(estimatedPeakSplDb) {
    if (Number.isFinite(Number(estimatedPeakSplDb))) {
      const val = Number(estimatedPeakSplDb);
      if (val > this.peakSplHold) {
        this.peakSplHold = val;
        this.peakSplHoldTime = performance.now();
      }
    }
  }

  showToast(message, tone = "green", durationMs = 1800) {
    if (!this.el.toast) return;
    this.el.toast.textContent = message;
    this.el.toast.className = `hud-toast ${tone === "amber" ? "toast-amber" : tone === "red" ? "toast-red" : ""}`;
    if (this.toastTimer) clearTimeout(this.toastTimer);
    this.toastTimer = setTimeout(() => {
      if (this.el.toast) this.el.toast.classList.add("hidden");
    }, durationMs);
  }

  showError(message) {
    if (!this.el.errorBanner || !this.el.errorText) return;
    this.el.errorText.textContent = message;
    this.el.errorBanner.classList.remove("hidden");
  }

  hideError() {
    if (this.el.errorBanner) {
      this.el.errorBanner.classList.add("hidden");
    }
  }

  _tick(now) {
    if (this._disposed) return;
    this._rafId = requestAnimationFrame(this._tick);
    const dt = clamp((now - this._lastFrameMs) * 0.001, 0.001, 0.1);
    this._lastFrameMs = now;

    // Peak SPL smooth hold & decay
    if (now - this.peakSplHoldTime > 850) {
      this.peakSplHold = Math.max(0, this.peakSplHold - dt * 28);
    }
    this.displaySpl = Math.max(this.peakSplHold, this.displaySpl - dt * 45);
    if (this.el.splValue) {
      if (this.displaySpl > 32) {
        this.el.splValue.textContent = this.displaySpl.toFixed(1);
        this.el.splValue.classList.toggle("spl-hot", this.displaySpl >= 145 && this.displaySpl < 160);
        this.el.splValue.classList.toggle("spl-peak", this.displaySpl >= 160);
      } else {
        this.el.splValue.textContent = "—";
        this.el.splValue.classList.remove("spl-hot", "spl-peak");
      }
    }

    // Smooth meter decay between worklet telemetry packets
    this.meterLevelL *= Math.exp(-9 * dt);
    this.meterLevelR *= Math.exp(-9 * dt);
    if (this.el.meterL) this.el.meterL.style.width = `${clamp(this.meterLevelL * 100, 0, 100).toFixed(1)}%`;
    if (this.el.meterR) this.el.meterR.style.width = `${clamp(this.meterLevelR * 100, 0, 100).toFixed(1)}%`;

    // Smooth visual O2 recovery during silence (mirrors ~15s tau in FirearmBlast DSP)
    if (this.suppressorActive && this.o2Fraction < 0.999) {
      const elapsedS = (now - this.lastO2UpdateMs) * 0.001;
      if (elapsedS > 0.25) {
        this.o2Fraction = 1.0 - (1.0 - this.o2Fraction) * Math.exp(-dt / 15.0);
        this._renderO2Bar();
      }
    }

    this._drawOscilloscope();
  }

  _drawOscilloscope() {
    const ctx = this.ctx;
    if (!ctx) return;

    const w = this.scopeW || 240;
    const h = this.scopeH || 68;
    const midY = h * 0.5;

    ctx.fillStyle = SCOPE_BG;
    ctx.fillRect(0, 0, w, h);

    // Subtle reticle grid
    ctx.strokeStyle = SCOPE_GRID;
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let x = w / 6; x < w; x += w / 6) {
      ctx.moveTo(Math.round(x) + 0.5, 0);
      ctx.lineTo(Math.round(x) + 0.5, h);
    }
    ctx.moveTo(0, Math.round(h * 0.25) + 0.5);
    ctx.lineTo(w, Math.round(h * 0.25) + 0.5);
    ctx.moveTo(0, Math.round(h * 0.75) + 0.5);
    ctx.lineTo(w, Math.round(h * 0.75) + 0.5);
    ctx.stroke();

    // Center datum axis
    ctx.strokeStyle = SCOPE_AXIS;
    ctx.beginPath();
    ctx.moveTo(0, Math.round(midY) + 0.5);
    ctx.lineTo(w, Math.round(midY) + 0.5);
    ctx.stroke();

    if (!this.analyser || !this.timeBuf) {
      // Quiet standby scanline
      ctx.strokeStyle = "rgba(56, 242, 156, 0.45)";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      ctx.moveTo(0, midY);
      ctx.lineTo(w, midY);
      ctx.stroke();
      return;
    }

    this.analyser.getFloatTimeDomainData(this.timeBuf);
    const n = this.timeBuf.length;

    // Rising-edge zero-crossing trigger stabilization
    let triggerIdx = 0;
    let peakAmp = 0;
    for (let i = 0; i < n; i++) {
      const a = Math.abs(this.timeBuf[i]);
      if (a > peakAmp) peakAmp = a;
    }
    if (peakAmp > 0.01) {
      const searchEnd = Math.floor(n * 0.45);
      for (let i = 1; i < searchEnd; i++) {
        if (this.timeBuf[i - 1] <= 0 && this.timeBuf[i] > 0) {
          triggerIdx = i;
          break;
        }
      }
    }

    const drawCount = Math.min(512, n - triggerIdx);
    const gainY = h * 0.44;
    const isHot = peakAmp > 0.75;

    ctx.save();
    ctx.strokeStyle = isHot ? SCOPE_TRACE_HOT : SCOPE_TRACE;
    ctx.shadowColor = isHot ? "rgba(251, 191, 36, 0.65)" : "rgba(56, 242, 156, 0.65)";
    ctx.shadowBlur = peakAmp > 0.04 ? 6 : 2;
    ctx.lineWidth = 1.5;
    ctx.beginPath();

    for (let i = 0; i < drawCount; i++) {
      const x = (i / Math.max(1, drawCount - 1)) * w;
      const sample = clamp(this.timeBuf[triggerIdx + i], -1.0, 1.0);
      const y = midY - sample * gainY;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.restore();
  }

  dispose() {
    this._disposed = true;
    cancelAnimationFrame(this._rafId);
    if (this._scopeResizeObserver) this._scopeResizeObserver.disconnect();
    if (this.toastTimer) clearTimeout(this.toastTimer);
  }
}
