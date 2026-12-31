/**
 * Real-Time Firearms Procedural AudioWorkletProcessor (`"physfx-firearm-processor"`).
 *
 * Features:
 * - Zero-allocation audio hot path over standalone `physfx_ffi.wasm` (pure-JS UTF-8).
 * - Dual-graph tail-preserving crossfader (`activeSlot` + up to 2 `drainingSlots` with
 *   40 ms equal-power ramp-in and natural tail drain until RMS < -72 dB or 2.0 s).
 * - Sample-accurate pre-allocated pending-event pool dispatching into `triggerEvent`
 *   strictly for the current block (eliminating `EventQueueFull`).
 * - Full `30 + 1` M4A1 fire-control, action kinematics, empty vs. tactical reload,
 *   manual foley (`rackBolt`, `boltRelease`, `magEject`), and suppressor O2/FRP tracker.
 * - Physics-integrated brass bounce scheduler synced to `brassBounce` fxEvents.
 * - Calibrated multi-stem audition (`main` when all 5 active, or weighted PressurePa stem sum).
 */

import {
  PHYSFX_FORMAT_JSON,
  computeStemCalibrationScale,
  instantiatePhysfxWasm,
} from "./physfx-wasm.js";
import {
  DEFAULT_TUNE_STATE,
  clampNumber,
  computeBallisticTelemetry,
  computeLiveMacroValues,
  getFireModes,
  getFloorSurfaceById,
  getRpmBounds,
} from "./patch-builder.js";

const MAX_PENDING_EVENTS = 1024;
const MAX_DRAINING_GRAPHS = 2;
const CROSSFADE_IN_S = 0.04; // 40 ms equal-power ramp-in
const MAX_DRAIN_S = 2.0; // Hard drain cap (with 30 ms safety ramp-out)
const MIN_DRAIN_S = 0.06; // Minimum drain before RMS silence check
const DRAIN_SILENCE_RMS_SQ = 6.3095734448e-8; // (-72 dB)^2
const DRAIN_SILENCE_BLOCKS = 6;
const HALF_PI = Math.PI * 0.5;

const STEM_NAMES = ["blast", "mech", "crack", "shells", "tail"];
// Match stem send weights in `patch-template.json` so soloed/muted mixes match `main` balance.
const STEM_MIX_WEIGHTS = {
  blast: 1.0,
  mech: 3.1623,
  crack: 0.8414,
  shells: 3.9811,
  tail: 0.5957,
};

// Pre-allocated staggered outdoor supersonic bullet-crack terrain reflection schedules
// (`supersonic_refl` adds its own ~75-81 ms Mach-cone transit latency, producing a rolling
// tearing slapback across ~85-480 ms after the muzzle blast; zero alloc in process()).
const REFL_DELAYS_CANYON_MS = new Float64Array([0.0, 58.0, 148.0, 272.0]);
const REFL_VELS_CANYON = new Float64Array([0.95, 0.76, 0.58, 0.4]);
const REFL_DELAYS_VALLEY_MS = new Float64Array([8.0, 72.0, 165.0, 295.0]);
const REFL_VELS_VALLEY = new Float64Array([1.45, 1.15, 0.85, 0.56]);
const REFL_DELAYS_FOREST_MS = new Float64Array([0.0, 52.0, 128.0, 225.0]);
const REFL_VELS_FOREST = new Float64Array([1.25, 0.92, 0.62, 0.38]);
const REFL_DELAYS_TUNNEL_MS = new Float64Array([0.0]);
const REFL_VELS_TUNNEL = new Float64Array([0.55]);

// Pending event action codes (zero closures/allocations on audio hot path).
const ACTION_NONE = 0;
const ACTION_RELOAD_MAG_OUT = 1;
const ACTION_RELOAD_MAG_IN = 2;
const ACTION_RELOAD_BOLT_RELEASE = 3;
const ACTION_RELOAD_RACK_CHAMBER = 4;
const ACTION_COMPLETE = 5;
const ACTION_RACK_REAR = 6;
const ACTION_RACK_FORWARD = 7;
const ACTION_BOLT_REL_HOME = 8;
const ACTION_MAG_EJECT_TOGGLE = 9;
const ACTION_PUMP_REAR = 10;
const ACTION_PUMP_FORWARD = 11;
const ACTION_PUMP_SHELL_IN = 12;
const ACTION_ROTARY_BOX_OUT = 13;
const ACTION_ROTARY_BOX_IN = 14;

// Priority tiers for pool eviction (higher = never evict before lower).
const PRIO_BRASS = 1;
const PRIO_MECH = 2;
const PRIO_SHOT = 3;
const PRIO_STATE = 4;

function nowMs() {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

function getSampleRate() {
  return typeof sampleRate === "number" && sampleRate > 0 ? sampleRate : 48000;
}

class PhysfxFirearmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.runtime = null;
    this.profile = null;
    this.tuneState = DEFAULT_TUNE_STATE(null);

    // Dual-graph tail-preserving crossfader slots.
    this.activeSlot = null;
    this.drainingSlots = [];

    // Audio bus control.
    this.masterGain = 0.85;
    this.muted = false;
    this.stems = {
      blast: true,
      mech: true,
      crack: true,
      shells: true,
      tail: true,
    };
    this.allStemsEnabled = true;
    this.currentMicSplDb = 156.0;
    this.stemCalScale = computeStemCalibrationScale(null, "blast", 156.0).scale;
    this.o2RecoveryTauS = 15.0;
    this.o2DepleteRetain = 0.15;
    this.o2FloorFraction = 0.05;
    this.o2FrpThreshold = 0.45;

    // Pre-allocated audio scratch buffers (zero GC in process()).
    this.activeL256 = new Float32Array(256);
    this.activeR256 = new Float32Array(256);
    this.drainL256 = new Float32Array(256);
    this.drainR256 = new Float32Array(256);
    this.monoScratchR256 = new Float32Array(256);
    this.activeL128 = this.activeL256.subarray(0, 128);
    this.activeR128 = this.activeR256.subarray(0, 128);
    this.drainL128 = this.drainL256.subarray(0, 128);
    this.drainR128 = this.drainR256.subarray(0, 128);
    this.monoScratchR128 = this.monoScratchR256.subarray(0, 128);

    // Pre-allocated stem index/weight tables for zero-alloc multi-stem audition.
    this.stemIdxBuf = new Int32Array(STEM_NAMES.length);
    this.stemWeightBuf = new Float32Array(STEM_NAMES.length);

    // Pre-allocated pending-event pool + per-block due index scratch list.
    this.eventPool = new Array(MAX_PENDING_EVENTS);
    for (let i = 0; i < MAX_PENDING_EVENTS; i++) {
      this.eventPool[i] = {
        active: false,
        sample: 0,
        order: 0,
        priority: PRIO_MECH,
        nodeId: null,
        velocity: 1.0,
        tag: 0,
        actionCode: ACTION_NONE,
        fxKind: null,
        fxA: 0,
        fxB: 0,
        fxC: 0,
        fxStrA: null,
        fxStrB: null,
      };
    }
    this.dueIndices = new Int32Array(256);
    this.eventSeq = 0;

    // Monotonic audio-thread sample clock & deterministic PRNG state.
    this.sampleClock = 0;
    this.rngState = 0x556041a1 >>> 0;

    // Multi-firearm profile & action archetype state (default M4A1 30+1 closed_bolt_auto).
    this.weaponId = "m4a1";
    this.actionType = "closed_bolt_auto";
    this.validFireModes = ["safe", "semi", "burst", "auto"];
    this.hasBoltLockOpen = true;
    this.hasBufferTwang = true;
    this.rpmMin = 600;
    this.rpmMax = 1050;
    this.pumpCfg = {
      shellLoadIntervalMs: 410,
      pumpBackMs: 110,
      pumpForwardMs: 245,
      pumpCompleteMs: 365,
    };
    this.rotaryCfg = {
      spinUpMs: 420,
      coastDownMs: 1150,
      lowRpm: 2000,
      highRpm: 4000,
      barrels: 6,
    };

    this.magCapacity = 30;
    this.chamberCapacity = 1;
    this.magRounds = 30;
    this.chambered = true;
    this.magInserted = true;
    this.boltLockedOpen = false;
    this.dustCoverOpen = false;
    this.spentInChamber = false;
    this.needsPump = false;
    this.fireMode = "semi";
    this.triggerHeld = false;
    this.burstRemaining = 0;
    this.nextCyclicSample = 0;
    this.actionLock = null;
    this.o2Fraction = 1.0;
    this.shotCounter = 0;
    this.casingIdCounter = 0;

    // Pump-action shell-by-shell tube reload state (M870).
    this.pumpReloadActive = false;
    this.pumpReloadNeedsFinalPump = false;
    this.nextShellLoadSample = 0;

    // Rotary electric minigun motor & rain-throttle state (M134).
    this.motorNorm = 0.0;
    this.motorGatedOn = false;
    this.motorSpinTestEndSample = 0;
    this.nextCamTickSample = 0;
    this.lastBrassAudioSample = -1000000;
    this.rotaryShotMod = 0;

    // Cached peak SPL ceiling for realistic meter calibration under brickwall limiting.
    this.cachedTelemetryPeakSpl = computeBallisticTelemetry(this.tuneState, this.profile).estimatedPeakSplDb;

    // Rolling ~20 Hz telemetry accumulators.
    this.blocksSinceTelemetry = 0;
    this.accumRenderMs = 0;
    this.peakL = 0;
    this.peakR = 0;
    this.rawPeak = 0;
    this.sumSqL = 0;
    this.sumSqR = 0;
    this.sampleAccum = 0;

    this.port.onmessage = (event) => this.handleMessage(event.data);
  }

  /** Fast deterministic xorshift32 PRNG returning [0, 1). */
  nextRand() {
    let x = this.rngState | 0;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.rngState = x >>> 0;
    return this.rngState / 4294967296.0;
  }

  /** Deterministic uniform value in [-1, 1). */
  nextRandSigned() {
    return this.nextRand() * 2.0 - 1.0;
  }

  msToSamples(ms) {
    return Math.round((ms * 0.001) * getSampleRate());
  }

  getKinematics() {
    const k = this.profile?.kinematics;
    let def;
    if (this.actionType === "pistol_striker") {
      def = {
        hammerFallMs: 1.8,
        boltUnlockMs: 4.5,
        boltRearBottomMs: 18.0,
        bufferTwangDelayMs: 19.0,
        brassEjectDelayMs: 22.0,
        boltLockOpenMs: 28.0,
        boltLockupMs: 40.0,
      };
    } else if (this.actionType === "short_recoil_heavy") {
      def = {
        hammerFallMs: 3.0,
        boltUnlockMs: 16.0,
        boltRearBottomMs: 66.0,
        bufferTwangDelayMs: 68.0,
        brassEjectDelayMs: 74.0,
        boltLockOpenMs: 96.0,
        boltLockupMs: 130.0,
      };
    } else {
      def = {
        hammerFallMs: 2.2,
        boltUnlockMs: 8.5,
        boltRearBottomMs: 36.0,
        bufferTwangDelayMs: 37.5,
        brassEjectDelayMs: 42.0,
        boltLockOpenMs: 54.0,
        boltLockupMs: 68.0,
      };
    }
    return {
      hammerFallMs: k?.hammerFallMs ?? def.hammerFallMs,
      boltUnlockMs: k?.boltUnlockMs ?? def.boltUnlockMs,
      boltRearBottomMs: k?.boltRearBottomMs ?? def.boltRearBottomMs,
      bufferTwangDelayMs: k?.bufferTwangDelayMs ?? def.bufferTwangDelayMs,
      brassEjectDelayMs: k?.brassEjectDelayMs ?? def.brassEjectDelayMs,
      boltLockOpenMs: k?.boltLockOpenMs ?? def.boltLockOpenMs,
      boltLockupMs: k?.boltLockupMs ?? def.boltLockupMs,
    };
  }

  getEffectiveTwang() {
    if (!this.hasBufferTwang) return 0.0;
    return clampNumber(this.tuneState.bufferTwang, 0.0, 1.0, 0.65);
  }

  getActiveRotaryRpm() {
    const fallback =
      this.fireMode === "high" ? this.rotaryCfg.highRpm : this.rotaryCfg.lowRpm;
    return clampNumber(this.tuneState.rpm, this.rpmMin, this.rpmMax, fallback);
  }

  getBarrelSpinRpm() {
    if (this.actionType !== "rotary_electric") return 0.0;
    const barrels = Math.max(1, this.rotaryCfg.barrels || 6);
    return (this.motorNorm * this.getActiveRotaryRpm()) / barrels;
  }

  syncProfileCache(profile) {
    if (!profile || typeof profile !== "object") return;
    this.profile = profile;
    this.actionType = profile.actionType || "closed_bolt_auto";
    this.magCapacity = Number.isFinite(Number(profile.magCapacity))
      ? Math.max(1, Math.round(Number(profile.magCapacity)))
      : 30;
    this.chamberCapacity = Number.isFinite(Number(profile.chamberCapacity))
      ? Math.max(0, Math.round(Number(profile.chamberCapacity)))
      : this.actionType === "rotary_electric"
        ? 0
        : 1;
    this.validFireModes = getFireModes(profile);
    this.hasBoltLockOpen =
      profile.hasBoltLockOpen !== undefined
        ? Boolean(profile.hasBoltLockOpen)
        : this.actionType !== "pump_action" && this.actionType !== "rotary_electric";
    this.hasBufferTwang =
      profile.hasBufferTwang !== undefined
        ? Boolean(profile.hasBufferTwang)
        : this.actionType === "closed_bolt_auto";

    const [rMin, rMax] = getRpmBounds(profile);
    this.rpmMin = rMin;
    this.rpmMax = rMax;

    const p = profile.pump;
    this.pumpCfg = {
      shellLoadIntervalMs: clampNumber(p?.shellLoadIntervalMs, 120, 1200, 410),
      pumpBackMs: clampNumber(p?.pumpBackMs, 40, 400, 110),
      pumpForwardMs: clampNumber(p?.pumpForwardMs, 90, 700, 245),
      pumpCompleteMs: clampNumber(p?.pumpCompleteMs, 140, 1000, 365),
    };

    const r = profile.rotary;
    this.rotaryCfg = {
      spinUpMs: clampNumber(r?.spinUpMs, 80, 2000, 420),
      coastDownMs: clampNumber(r?.coastDownMs, 150, 4000, 1150),
      lowRpm: clampNumber(r?.lowRpm, 500, 6000, 2000),
      highRpm: clampNumber(r?.highRpm, 500, 6000, 4000),
      barrels: Math.max(1, Math.round(clampNumber(r?.barrels, 1, 12, 6))),
    };

    const o = profile.suppressorO2;
    this.o2RecoveryTauS = o?.recoveryTauS ?? 15.0;
    this.o2DepleteRetain = o?.depleteRetain ?? 0.15;
    this.o2FloorFraction = o?.floorFraction ?? 0.05;
    this.o2FrpThreshold = o?.frpThreshold ?? 0.45;
  }

  clearPendingEvents() {
    for (let i = 0; i < MAX_PENDING_EVENTS; i++) {
      const ev = this.eventPool[i];
      ev.active = false;
      ev.nodeId = null;
      ev.fxKind = null;
      ev.fxStrA = null;
      ev.fxStrB = null;
    }
  }

  resetWeaponStateForProfile(profile, tuneStateOverride = null) {
    this.clearPendingEvents();
    this.syncProfileCache(profile);
    this.weaponId = profile?.id || tuneStateOverride?.weaponId || this.weaponId || "m4a1";

    this.tuneState = DEFAULT_TUNE_STATE(this.profile);
    if (tuneStateOverride && typeof tuneStateOverride === "object") {
      this.mergeTuneState(tuneStateOverride);
    }

    this.magRounds = this.magCapacity;
    this.chambered = this.chamberCapacity > 0;
    this.magInserted = true;
    this.boltLockedOpen = false;
    this.dustCoverOpen = false;
    this.spentInChamber = false;
    this.needsPump = false;
    this.triggerHeld = false;
    this.burstRemaining = 0;
    this.nextCyclicSample = 0;
    this.actionLock = null;
    this.o2Fraction = 1.0;

    this.pumpReloadActive = false;
    this.pumpReloadNeedsFinalPump = false;
    this.nextShellLoadSample = 0;

    this.motorNorm = 0.0;
    this.motorGatedOn = false;
    this.motorSpinTestEndSample = 0;
    this.nextCamTickSample = 0;
    this.lastBrassAudioSample = -1000000;
    this.rotaryShotMod = 0;

    this.fireMode = this.validFireModes.includes(this.tuneState.fireMode)
      ? this.tuneState.fireMode
      : this.profile?.defaultFireMode || this.validFireModes[1] || this.validFireModes[0] || "semi";
    this.tuneState.fireMode = this.fireMode;
  }

  setMotorEnvGate(slot, open, sampleOffset = 0) {
    if (!slot) return;
    const nodeIdx = slot.nodeIndexById.motor_env;
    if (typeof nodeIdx !== "number") return;
    try {
      slot.graph.triggerEvent(nodeIdx, sampleOffset, 1.0, open ? 0 : 1);
    } catch (_) {
      // Protect audio thread.
    }
  }

  setMotorRpmMacro(slot, normVal) {
    if (!slot) return;
    const info = slot.macroInfoByName.motor_rpm;
    if (!info) return;
    const clamped = clampNumber(normVal, info.min, info.max, 0.0);
    if (Math.abs(clamped - info.value) > 1e-4 || (clamped === 0.0 && info.value !== 0.0)) {
      slot.graph.setMacro(info.slot, clamped);
      info.value = clamped;
    }
  }

  refreshStemCalibration(patchObj) {
    this.stemCalScale = computeStemCalibrationScale(
      patchObj || this.activeSlot?.patchObj || null,
      "blast",
      this.currentMicSplDb
    ).scale;
  }

  getTimelines() {
    const t = this.profile?.timelines;
    return {
      emptyReloadMs: {
        magRelease: t?.emptyReloadMs?.magRelease ?? 0,
        magOut: t?.emptyReloadMs?.magOut ?? 58,
        magIn: t?.emptyReloadMs?.magIn ?? 650,
        magSeat: t?.emptyReloadMs?.magSeat ?? 732,
        boltRelease: t?.emptyReloadMs?.boltRelease ?? 1120,
        boltHome: t?.emptyReloadMs?.boltHome ?? 1154,
        rackPull: t?.emptyReloadMs?.rackPull ?? 1120,
        rackHammerCock: t?.emptyReloadMs?.rackHammerCock ?? 1180,
        rackRear: t?.emptyReloadMs?.rackRear ?? 1242,
        rackRelease: t?.emptyReloadMs?.rackRelease ?? 1388,
        complete: t?.emptyReloadMs?.complete ?? 1690,
      },
      tacticalReloadMs: {
        magRelease: t?.tacticalReloadMs?.magRelease ?? 0,
        magOut: t?.tacticalReloadMs?.magOut ?? 58,
        magIn: t?.tacticalReloadMs?.magIn ?? 690,
        magSeat: t?.tacticalReloadMs?.magSeat ?? 772,
        complete: t?.tacticalReloadMs?.complete ?? 1360,
      },
      rackBoltMs: {
        pullStart: t?.rackBoltMs?.pullStart ?? 0,
        hammerCock: t?.rackBoltMs?.hammerCock ?? 60,
        pullRear: t?.rackBoltMs?.pullRear ?? 122,
        releaseForward: t?.rackBoltMs?.releaseForward ?? 268,
        complete: t?.rackBoltMs?.complete ?? 400,
      },
      boltReleaseMs: {
        paddleSlap: t?.boltReleaseMs?.paddleSlap ?? 0,
        boltHome: t?.boltReleaseMs?.boltHome ?? 34,
        complete: t?.boltReleaseMs?.complete ?? 180,
      },
      magEjectMs: {
        magRelease: t?.magEjectMs?.magRelease ?? 0,
        magOut: t?.magEjectMs?.magOut ?? 58,
        magInsertSeat: t?.magEjectMs?.magInsertSeat ?? 82,
        complete: t?.magEjectMs?.complete ?? 260,
      },
    };
  }

  /**
   * Schedules a physically realistic finite-duration multi-point metal-on-metal micro-collision
   * (`0 / 0.35 / 1.05 / 2.25 ms` sub-ms contact stagger) to eliminate single-sample Dirac needle
   * spikes, cut crest factor by ~6 dB, and fill out natural forged-metal collision density.
   */
  scheduleMicroImpact(atSample, nodeId, velocity, spreadScale = 1.0, priority = PRIO_MECH, actionCode = ACTION_NONE, fxKind = null, fxStrA = null, fxStrB = null) {
    this.scheduleEvent({
      sample: atSample,
      priority,
      nodeId,
      velocity: velocity * 0.72,
      actionCode,
      fxKind,
      fxStrA,
      fxStrB,
    });
    this.scheduleEvent({
      sample: atSample + this.msToSamples(0.35 * spreadScale),
      priority: PRIO_MECH,
      nodeId,
      velocity: velocity * 0.56,
    });
    this.scheduleEvent({
      sample: atSample + this.msToSamples(1.08 * spreadScale),
      priority: PRIO_MECH,
      nodeId,
      velocity: velocity * 0.4,
    });
    this.scheduleEvent({
      sample: atSample + this.msToSamples(2.3 * spreadScale),
      priority: PRIO_MECH,
      nodeId,
      velocity: velocity * 0.26,
    });
  }

  /**
   * Schedules the commanding, cohesive M4A1 forged-steel BCG battery slam ("K-TSCHAK-cltrrr"):
   * multi-contact forged-steel slam at `homeSample` (`bolt_body` + `receiver_body`)
   * + crisp 7-lug cam-lock snap at `+6.5 ms` + irregular non-periodic H-buffer dead-blow &
   * carrier-lock metallic settle (`+15 / +27 / +42 ms`) + tight cheek-weld buffer-spring shimmer.
   */
  scheduleBoltBatterySlam(homeSample, twangAmt, actionCode = ACTION_NONE, fxKind = null, fxStrA = null, fxStrB = null) {
    const twangDrive = twangAmt > 0.01 ? 0.48 + 0.52 * twangAmt : 0.0;
    // Stage A: Authoritative multi-point forged-steel bolt face & carrier slam into barrel extension.
    this.scheduleMicroImpact(
      homeSample,
      "bolt_body",
      1.05,
      1.0,
      PRIO_STATE,
      actionCode,
      fxKind,
      fxStrA,
      fxStrB
    );
    this.scheduleMicroImpact(homeSample + this.msToSamples(0.4), "receiver_body", 0.92, 0.9);
    // Stage B (+6.5 ms): Crisp bright 7-lug rotating-bolt cam-lock snap.
    this.scheduleMicroImpact(homeSample + this.msToSamples(6.5), "receiver_body", 0.95, 0.85);
    this.scheduleMicroImpact(homeSample + this.msToSamples(7.0), "bolt_body", 0.58, 0.9);
    // Stage C (+15 / +27 / +42 ms): Cohesive irregular AR-15 H-buffer dead-blow & carrier-lock rattle settle.
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(15.0),
      priority: PRIO_MECH,
      nodeId: "bolt_body",
      velocity: 0.34,
    });
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(16.2),
      priority: PRIO_MECH,
      nodeId: "receiver_body",
      velocity: 0.32,
    });
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(27.5),
      priority: PRIO_MECH,
      nodeId: "receiver_body",
      velocity: 0.22,
    });
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(29.0),
      priority: PRIO_MECH,
      nodeId: "bolt_body",
      velocity: 0.19,
    });
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(42.5),
      priority: PRIO_MECH,
      nodeId: "receiver_body",
      velocity: 0.14,
    });
    // Cheek-weld AR-15 helical buffer spring metallic coil shimmer (tight, controlled by bufferTwang).
    if (twangDrive > 0.0) {
      this.scheduleEvent({
        sample: homeSample + this.msToSamples(3.5),
        priority: PRIO_MECH,
        nodeId: "buffer_exciter",
        velocity: 0.78 * twangDrive,
      });
    }
  }

  /** Allocates an inactive slot in the fixed-size pending event pool (zero heap alloc). */
  acquireEventSlot(priority) {
    for (let i = 0; i < MAX_PENDING_EVENTS; i++) {
      if (!this.eventPool[i].active) {
        return this.eventPool[i];
      }
    }
    // Pool saturated: evict oldest lowest-priority event (never evict higher priority).
    let victimIdx = -1;
    let lowestPrio = priority;
    let oldestOrder = Infinity;
    for (let i = 0; i < MAX_PENDING_EVENTS; i++) {
      const s = this.eventPool[i];
      if (s.priority < lowestPrio || (s.priority === lowestPrio && s.order < oldestOrder)) {
        lowestPrio = s.priority;
        oldestOrder = s.order;
        victimIdx = i;
      }
    }
    return victimIdx >= 0 ? this.eventPool[victimIdx] : null;
  }

  scheduleEvent({
    sample,
    priority = PRIO_MECH,
    nodeId = null,
    velocity = 1.0,
    tag = 0,
    actionCode = ACTION_NONE,
    fxKind = null,
    fxA = 0,
    fxB = 0,
    fxC = 0,
    fxStrA = null,
    fxStrB = null,
  }) {
    const slot = this.acquireEventSlot(priority);
    if (!slot) return;
    slot.active = true;
    slot.sample = Math.max(this.sampleClock, Math.round(sample));
    slot.order = ++this.eventSeq;
    slot.priority = priority;
    slot.nodeId = nodeId;
    slot.velocity = velocity;
    slot.tag = tag;
    slot.actionCode = actionCode;
    slot.fxKind = fxKind;
    slot.fxA = fxA;
    slot.fxB = fxB;
    slot.fxC = fxC;
    slot.fxStrA = fxStrA;
    slot.fxStrB = fxStrB;
  }

  postWeaponState() {
    this.port.postMessage({
      type: "weaponState",
      weaponId: this.weaponId || this.tuneState.weaponId || "m4a1",
      actionType: this.actionType,
      fireMode: this.fireMode,
      magRounds: this.magRounds,
      magCapacity: this.magCapacity,
      chamberCapacity: this.chamberCapacity,
      chambered: this.chambered,
      magInserted: this.magInserted,
      boltLockedOpen: this.boltLockedOpen,
      dustCoverOpen: this.dustCoverOpen,
      needsPump: this.needsPump,
      spentInChamber: this.spentInChamber,
      motorNorm: this.motorNorm,
      barrelSpinRpm: this.getBarrelSpinRpm(),
      actionLock: this.actionLock,
      isReloading:
        this.actionLock === "reloading_empty" ||
        this.actionLock === "reloading_tactical" ||
        this.actionLock === "reloading_tube" ||
        this.actionLock === "reloading_belt",
      o2Fraction: this.o2Fraction,
      shotCount: this.shotCounter,
    });
  }

  buildGraphSlot(graph, meta, patchObj, fadeInSamples) {
    const nodeIndexById = Object.create(null);
    for (let i = 0; i < meta.nodes.length; i++) {
      nodeIndexById[meta.nodes[i].id] = meta.nodes[i].index;
    }

    const macroInfoByName = Object.create(null);
    for (let i = 0; i < meta.macros.length; i++) {
      macroInfoByName[meta.macros[i].name] = meta.macros[i];
    }

    const outputIndexByName = Object.create(null);
    for (let i = 0; i < meta.outputs.length; i++) {
      outputIndexByName[meta.outputs[i].name] = meta.outputs[i].index;
    }

    return {
      graph,
      meta,
      patchObj: patchObj || null,
      nodeIndexById,
      macroInfoByName,
      outputIndexByName,
      mainOutputIndex: meta.mainOutputIndex,
      fadeSamples: fadeInSamples,
      fadePos: fadeInSamples > 0 ? 0 : 1,
      drainSamples: 0,
      silentBlocks: 0,
    };
  }

  applyLiveMacrosToSlot(slot, tuneState) {
    if (!slot) return;
    const macros = computeLiveMacroValues(this.profile, tuneState);
    macros.motor_rpm = clampNumber(this.motorNorm, 0.0, 1.0, 0.0);
    this.currentMicSplDb = macros.mic_sensitivity_spl_db;
    this.refreshStemCalibration(slot.patchObj);
    for (const name in macros) {
      const info = slot.macroInfoByName[name];
      if (!info) continue;
      const clamped = clampNumber(macros[name], info.min, info.max, info.value);
      if (clamped !== info.value) {
        slot.graph.setMacro(info.slot, clamped);
        info.value = clamped;
      }
    }
    this.cachedTelemetryPeakSpl = computeBallisticTelemetry(tuneState, this.profile).estimatedPeakSplDb;
  }

  updateStemsState(stemsInput) {
    if (!stemsInput || typeof stemsInput !== "object") return;
    for (let i = 0; i < STEM_NAMES.length; i++) {
      const key = STEM_NAMES[i];
      if (typeof stemsInput[key] === "boolean") {
        this.stems[key] = stemsInput[key];
      }
    }
    this.allStemsEnabled =
      this.stems.blast &&
      this.stems.mech &&
      this.stems.crack &&
      this.stems.shells &&
      this.stems.tail;
  }

  handleMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    try {
      switch (msg.type) {
        case "initWasm": {
          this.runtime = instantiatePhysfxWasm(msg.wasmBytes);
          if (msg.profile && typeof msg.profile === "object") {
            this.resetWeaponStateForProfile(msg.profile, null);
          }
          this.refreshStemCalibration(null);
          this.port.postMessage({
            type: "wasmReady",
            sampleRate: getSampleRate(),
          });
          this.postWeaponState();
          break;
        }

        case "loadGraph": {
          if (!this.runtime) {
            throw new Error("WASM runtime not initialized yet");
          }
          const incomingWeaponId =
            msg.profile?.id || msg.tuneState?.weaponId || this.weaponId || "m4a1";
          const weaponChanged = incomingWeaponId !== this.weaponId;

          if (weaponChanged && this.activeSlot && this.motorGatedOn) {
            // Cleanly release old rotary motor gate before draining previous weapon's graph.
            this.setMotorEnvGate(this.activeSlot, false, 0);
          }

          if (weaponChanged && msg.profile && typeof msg.profile === "object") {
            this.resetWeaponStateForProfile(msg.profile, msg.tuneState);
          } else {
            if (msg.profile && typeof msg.profile === "object") {
              this.syncProfileCache(msg.profile);
            }
            if (msg.tuneState && typeof msg.tuneState === "object") {
              this.mergeTuneState(msg.tuneState);
            }
          }

          const sr = Math.round(getSampleRate());
          const nextGraph = this.runtime.createGraph(msg.patchJson, {
            sampleRateOverride: sr,
            maxBlockSize: 128,
            format: PHYSFX_FORMAT_JSON,
          });
          const nextMeta = nextGraph.inspect();
          const useCrossfade = msg.crossfade !== false && this.activeSlot !== null;
          const fadeSamples = useCrossfade ? Math.max(1, Math.round(CROSSFADE_IN_S * sr)) : 0;
          const nextSlot = this.buildGraphSlot(nextGraph, nextMeta, msg.patchObj, fadeSamples);

          this.applyLiveMacrosToSlot(nextSlot, this.tuneState);
          if (!weaponChanged && this.actionType === "rotary_electric" && this.motorGatedOn && this.motorNorm >= 0.02) {
            this.setMotorEnvGate(nextSlot, true, 0);
          }

          if (this.activeSlot) {
            if (useCrossfade) {
              this.activeSlot.drainSamples = 0;
              this.activeSlot.silentBlocks = 0;
              this.drainingSlots.push(this.activeSlot);
              while (this.drainingSlots.length > MAX_DRAINING_GRAPHS) {
                const oldest = this.drainingSlots.shift();
                if (oldest) oldest.graph.destroy();
              }
            } else {
              this.activeSlot.graph.destroy();
              for (let i = 0; i < this.drainingSlots.length; i++) {
                this.drainingSlots[i].graph.destroy();
              }
              this.drainingSlots.length = 0;
            }
          }

          this.activeSlot = nextSlot;
          this.port.postMessage({
            type: "graphReady",
            requestId: msg.requestId,
            meta: nextMeta,
            activeGraphs: 1 + this.drainingSlots.length,
          });
          this.postWeaponState();
          break;
        }

        case "updateTune": {
          const patch = msg.tuneState && typeof msg.tuneState === "object" ? msg.tuneState : msg;
          this.mergeTuneState(patch);
          if (this.activeSlot) {
            this.applyLiveMacrosToSlot(this.activeSlot, this.tuneState);
          }
          break;
        }

        case "setFireMode": {
          const nextMode = msg.mode ?? msg.fireMode;
          if (this.validFireModes.includes(nextMode)) {
            if (nextMode !== this.fireMode) {
              this.fireMode = nextMode;
              this.tuneState.fireMode = nextMode;
              this.burstRemaining = 0;
              if (this.actionType === "rotary_electric" && (nextMode === "low" || nextMode === "high")) {
                this.tuneState.rpm =
                  nextMode === "high" ? this.rotaryCfg.highRpm : this.rotaryCfg.lowRpm;
              }
              this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.58, 0.55);
              this.scheduleEvent({
                sample: this.sampleClock + this.msToSamples(3.5),
                priority: PRIO_MECH,
                nodeId: "receiver_body",
                velocity: 0.24,
              });
              this.port.postMessage({
                type: "fxEvent",
                kind: "safetyClick",
                mode: nextMode,
              });
              this.postWeaponState();
            }
          }
          break;
        }

        case "triggerDown": {
          this.handleTriggerDown();
          break;
        }

        case "triggerUp": {
          this.handleTriggerUp();
          break;
        }

        case "reload": {
          this.handleReload();
          break;
        }

        case "rackBolt": {
          this.handleRackBolt();
          break;
        }

        case "boltRelease": {
          this.handleBoltRelease();
          break;
        }

        case "magEject": {
          this.handleMagEject();
          break;
        }

        case "purgeO2": {
          this.o2Fraction = 1.0;
          if (this.activeSlot) {
            const blastIdx = this.activeSlot.nodeIndexById.blast;
            if (typeof blastIdx === "number") {
              // tag = 1 silently resets internal FirearmBlast o2_fraction to 1.0 without firing.
              this.activeSlot.graph.triggerEvent(blastIdx, 0, 1.0, 1);
            }
          }
          this.postWeaponState();
          break;
        }

        case "setStems": {
          this.updateStemsState(msg.stems && typeof msg.stems === "object" ? msg.stems : msg);
          break;
        }

        case "setMasterGain": {
          const g = msg.gain ?? msg.value;
          this.masterGain = clampNumber(g, 0.0, 2.5, 0.85);
          break;
        }

        case "setMuted": {
          this.muted = Boolean(msg.muted);
          break;
        }

        default:
          break;
      }
    } catch (err) {
      this.port.postMessage({
        type: "error",
        requestId: msg.requestId,
        code: err.exitCode ?? 1,
        message: err?.message ? String(err.message) : String(err),
      });
    }
  }

  mergeTuneState(patch) {
    for (const key in patch) {
      if (key === "type" || key === "stems") continue;
      if (Object.prototype.hasOwnProperty.call(this.tuneState, key)) {
        this.tuneState[key] = patch[key];
      }
    }
    if (patch.stems && typeof patch.stems === "object") {
      this.updateStemsState(patch.stems);
    }
    if (patch.fireMode && this.validFireModes.includes(patch.fireMode)) {
      this.fireMode = patch.fireMode;
    }
  }

  handleTriggerUp() {
    const wasHeld = this.triggerHeld;
    this.triggerHeld = false;
    if (this.actionType === "rotary_electric" && wasHeld && this.motorNorm > 0.04) {
      this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.72, 0.7);
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(1.2),
        priority: PRIO_MECH,
        nodeId: "bolt_body",
        velocity: 0.46,
      });
      this.port.postMessage({
        type: "fxEvent",
        kind: "motorSpin",
        state: "coast_down",
        motorNorm: this.motorNorm,
      });
    }
  }

  handleTriggerDown() {
    if (this.triggerHeld) return;
    this.triggerHeld = true;

    // Pump-action: shell-by-shell tube reload is IMMEDIATELY interruptible by triggerDown if chambered!
    if (this.actionType === "pump_action" && this.pumpReloadActive) {
      if (this.chambered && !this.needsPump) {
        this.pumpReloadActive = false;
        this.pumpReloadNeedsFinalPump = false;
        this.actionLock = null;
        this.port.postMessage({
          type: "fxEvent",
          kind: "reloadStage",
          mode: "tube",
          stage: "interrupted",
        });
      } else {
        return;
      }
    }

    if (this.actionLock !== null) return;
    if (this.fireMode === "burst" && this.burstRemaining > 0) return;

    if (this.fireMode === "safe") {
      this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.36, 0.55);
      this.port.postMessage({
        type: "fxEvent",
        kind: "blockedTrigger",
        fireMode: "safe",
      });
      return;
    }

    // Rotary electric (M134 Minigun): open-bolt electric motor spin-up -> fire once motorNorm >= 0.82.
    if (this.actionType === "rotary_electric") {
      if (!this.magInserted || this.magRounds <= 0) {
        this.scheduleEvent({
          sample: this.sampleClock,
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.65,
        });
        this.scheduleMicroImpact(this.sampleClock + this.msToSamples(1.0), "receiver_body", 0.52, 0.6);
        this.port.postMessage({
          type: "fxEvent",
          kind: "dryFire",
          reason: !this.magInserted ? "no_mag" : "empty_belt",
        });
        return;
      }
      this.motorSpinTestEndSample = 0;
      if (!this.motorGatedOn) {
        this.motorGatedOn = true;
        this.setMotorEnvGate(this.activeSlot, true, 0);
      }
      // Crisp 24V DC solenoid engage click.
      this.scheduleEvent({
        sample: this.sampleClock,
        priority: PRIO_SHOT,
        nodeId: "sear_exciter",
        velocity: 0.85,
      });
      this.scheduleMicroImpact(this.sampleClock + this.msToSamples(1.0), "receiver_body", 0.55, 0.65);
      this.nextCyclicSample = this.sampleClock;
      if (this.nextCamTickSample < this.sampleClock) {
        this.nextCamTickSample = this.sampleClock + this.msToSamples(24);
      }
      this.port.postMessage({
        type: "fxEvent",
        kind: "motorSpin",
        state: "spin_up",
        motorNorm: this.motorNorm,
      });
      return;
    }

    // Pump-action (M870): pulling trigger while spent hull needs pumping gives dry click + pumpRequired.
    if (this.actionType === "pump_action" && this.needsPump) {
      this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.78, 0.6);
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(6.0),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.24,
      });
      this.port.postMessage({
        type: "fxEvent",
        kind: "pumpRequired",
        spentInChamber: this.spentInChamber,
        magRounds: this.magRounds,
      });
      return;
    }

    if (this.boltLockedOpen) {
      this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.42, 0.55);
      this.port.postMessage({
        type: "fxEvent",
        kind: "dryFire",
        reason: "bolt_locked",
      });
      return;
    }

    if (!this.chambered) {
      // Razor-crisp bright steel hammer-on-firing-pin *TINK!* (pure receiver_body 6-18 kHz, zero thick bolt_body mud)
      // + brief ~35 ms hammer-spring / pin micro-settle.
      this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.96, 0.6);
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(5.5),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.32,
      });
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(14.5),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.19,
      });
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(28.0),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.11,
      });
      this.port.postMessage({
        type: "fxEvent",
        kind: "dryFire",
        reason: "empty_chamber",
      });
      return;
    }

    if (this.fireMode === "burst") {
      this.burstRemaining = (this.profile?.burstCount ?? 3) - 1;
    } else {
      this.burstRemaining = 0;
    }

    this.fireOneShot(this.sampleClock);
  }

  fireOneShot(atSample) {
    const kin = this.getKinematics();
    const sr = getSampleRate();

    this.chambered = false;
    this.dustCoverOpen = true;
    this.shotCounter++;
    const casingId = ++this.casingIdCounter;

    const isSuppressed = this.tuneState.muzzleDevice === "suppressor";
    const o2Before = this.o2Fraction;
    const isFrp =
      isSuppressed && o2Before >= this.o2FrpThreshold && this.tuneState.frpIntensity > 0.05;

    if (isSuppressed) {
      this.o2Fraction =
        this.o2FloorFraction + (this.o2Fraction - this.o2FloorFraction) * this.o2DepleteRetain;
    }

    const velJitter = 1.0 + this.nextRandSigned() * 0.035;
    const twangAmt = this.getEffectiveTwang();

    // 1. Sear release & firing pin strike.
    this.scheduleEvent({
      sample: atSample,
      priority: PRIO_SHOT,
      nodeId: "sear_exciter",
      velocity: 0.72 * velJitter,
    });

    // 2. Primer ignition & FirearmBlast uncorking shock (tag = 0 fires shot & depletes O2).
    const ignitionSample = atSample + this.msToSamples(kin.hammerFallMs);
    this.scheduleEvent({
      sample: ignitionSample,
      priority: PRIO_SHOT,
      nodeId: "blast",
      velocity: 1.0,
      tag: 0,
    });

    // 3. Downrange BallisticNWave supersonic crack / subsonic passby whiz (ONLY in downrange_flyby),
    //    or terrain-reflected outdoor supersonic crack tail in Shooter POV & Bystander (`mach > 1.0`).
    if (this.tuneState.perspective === "downrange_flyby") {
      this.scheduleEvent({
        sample: ignitionSample,
        priority: PRIO_SHOT,
        nodeId: "nwave",
        velocity: 1.0,
        tag: 0,
      });
    } else {
      this.scheduleSupersonicReflections(ignitionSample);
    }

    // Pump-action (M870): NO automatic bolt cycle or hull ejection — spent hull stays until user pumps [C]!
    if (this.actionType === "pump_action") {
      this.spentInChamber = true;
      this.needsPump = true;
      this.scheduleEvent({
        sample: atSample + this.msToSamples(4.0),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.38 * velJitter,
      });
      this.port.postMessage({
        type: "fxEvent",
        kind: "shot",
        shotNumber: this.shotCounter,
        casingId: null,
        ejectBrass: false,
        needsPump: true,
        spentInChamber: true,
        muzzleDevice: this.tuneState.muzzleDevice,
        isFrp,
        o2Fraction: this.o2Fraction,
        boltLockedOpen: false,
        magRounds: this.magRounds,
        chambered: false,
        isSupersonic: this.tuneState.machNumber > 1.0,
        machNumber: this.tuneState.machNumber,
        perspective: this.tuneState.perspective,
        barrelLengthIn: this.tuneState.barrelLengthIn,
      });
      this.postWeaponState();
      return;
    }

    // 4. Gas-key unlock & rearward bolt/slide impulse.
    this.scheduleEvent({
      sample: atSample + this.msToSamples(kin.boltUnlockMs),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.34 * velJitter,
    });

    // 5. BCG/slide + buffer weight bottom-out + AR-15 buffer spring sproing (only when hasBufferTwang).
    this.scheduleEvent({
      sample: atSample + this.msToSamples(kin.boltRearBottomMs),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.94 * velJitter,
    });
    if (twangAmt > 0.01) {
      this.scheduleEvent({
        sample: atSample + this.msToSamples(kin.bufferTwangDelayMs),
        priority: PRIO_MECH,
        nodeId: "buffer_exciter",
        velocity: 0.78 * twangAmt * velJitter,
      });
    }

    // 6. Eject spent brass casing -> physics-integrated floor bounce sequence.
    const ejectSample = atSample + this.msToSamples(kin.brassEjectDelayMs);
    this.scheduleBrassBounces(ejectSample, casingId);

    // 7. Feed next round OR engage bolt-lock-open on empty magazine (respecting hasBoltLockOpen).
    if (this.magInserted && this.magRounds > 0) {
      this.magRounds -= 1;
      this.chambered = true;
      this.scheduleEvent({
        sample: atSample + this.msToSamples(kin.boltLockupMs),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.88 * velJitter,
      });
      if (this.actionType === "short_recoil_heavy") {
        // Heavy reciprocating barrel-sleeve return thud on Barrett M82.
        this.scheduleEvent({
          sample: atSample + this.msToSamples(kin.boltLockupMs + 6.0),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.44 * velJitter,
        });
      }
      if (twangAmt > 0.01) {
        this.scheduleEvent({
          sample: atSample + this.msToSamples(kin.boltLockupMs + 1.5),
          priority: PRIO_MECH,
          nodeId: "buffer_exciter",
          velocity: 0.36 * twangAmt * velJitter,
        });
      }
    } else if (this.magInserted && this.magRounds === 0 && this.hasBoltLockOpen) {
      // Empty magazine follower engages bolt catch / slide stop: distinct damped steel lock-open signature.
      this.boltLockedOpen = true;
      const lockSample = atSample + this.msToSamples(kin.boltLockOpenMs);
      this.scheduleEvent({
        sample: lockSample,
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.56 * velJitter,
      });
      this.scheduleEvent({
        sample: lockSample + this.msToSamples(1.2),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.76 * velJitter,
      });
      this.scheduleEvent({
        sample: lockSample + this.msToSamples(2.0),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.36 * velJitter,
      });
    } else {
      // Single chambered round fired with no magazine OR weapon without bolt hold-open (AKM):
      // bolt closes on empty chamber.
      this.boltLockedOpen = false;
      this.scheduleEvent({
        sample: atSample + this.msToSamples(kin.boltLockupMs),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.78 * velJitter,
      });
      if (twangAmt > 0.01) {
        this.scheduleEvent({
          sample: atSample + this.msToSamples(kin.boltLockupMs + 1.5),
          priority: PRIO_MECH,
          nodeId: "buffer_exciter",
          velocity: 0.32 * twangAmt * velJitter,
        });
      }
    }

    // 8. Compute next cyclic shot timestamp with deterministic mechanical RPM jitter.
    const rpm = clampNumber(
      this.tuneState.rpm,
      this.rpmMin,
      this.rpmMax,
      this.profile?.defaultRpm ?? 800
    );
    const jitterPct = this.profile?.cyclicJitterPct ?? 0.025;
    const periodS = (60.0 / rpm) * (1.0 + this.nextRandSigned() * jitterPct);
    this.nextCyclicSample = atSample + Math.max(1, Math.round(periodS * sr));

    // 9. Notify main thread (3D recoil, muzzle VFX, brass spawn, HUD counters).
    this.port.postMessage({
      type: "fxEvent",
      kind: "shot",
      shotNumber: this.shotCounter,
      casingId,
      ejectBrass: true,
      barrelReciprocate: this.actionType === "short_recoil_heavy",
      muzzleDevice: this.tuneState.muzzleDevice,
      isFrp,
      o2Fraction: this.o2Fraction,
      boltLockedOpen: this.boltLockedOpen,
      magRounds: this.magRounds,
      chambered: this.chambered,
      isSupersonic: this.tuneState.machNumber > 1.0,
      machNumber: this.tuneState.machNumber,
      perspective: this.tuneState.perspective,
      barrelLengthIn: this.tuneState.barrelLengthIn,
    });
    this.postWeaponState();
  }

  /** Fires one staggered rotary round on `rotary_electric` (M134 Minigun). */
  fireRotaryShot(atSample) {
    const sr = getSampleRate();
    if (this.magRounds <= 0) return;

    this.magRounds = Math.max(0, this.magRounds - 1);
    this.shotCounter++;
    this.rotaryShotMod++;
    const casingId = ++this.casingIdCounter;

    const isSuppressed = this.tuneState.muzzleDevice === "suppressor";
    const o2Before = this.o2Fraction;
    const isFrp =
      isSuppressed && o2Before >= this.o2FrpThreshold && this.tuneState.frpIntensity > 0.05;
    if (isSuppressed) {
      this.o2Fraction =
        this.o2FloorFraction + (this.o2Fraction - this.o2FloorFraction) * this.o2DepleteRetain;
    }

    const velJitter = 1.0 + this.nextRandSigned() * 0.03;

    // 1. Staggered 7.62x51mm rotary blast uncorking shock.
    this.scheduleEvent({
      sample: atSample,
      priority: PRIO_SHOT,
      nodeId: "blast",
      velocity: 1.0,
      tag: 0,
    });

    // 2. Downrange N-wave OR throttled outdoor supersonic Mach-cone crack tail (every 3rd round).
    if (this.tuneState.perspective === "downrange_flyby") {
      this.scheduleEvent({
        sample: atSample,
        priority: PRIO_SHOT,
        nodeId: "nwave",
        velocity: 1.0,
        tag: 0,
      });
    } else if (this.rotaryShotMod % 3 === 1) {
      this.scheduleSupersonicReflections(atSample);
    }

    // 3. Rotary feeder/cam mechanical buzz.
    this.scheduleEvent({
      sample: atSample + this.msToSamples(1.0),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.48 * velJitter,
    });

    // 4. Gracefully throttled brass + M13 link rain (~19 streams/s x 2-3 bounces -> continuous torrent,
    //    never overflowing the 1024-slot pending event pool even at 4000+ RPM!).
    const minBrassSpacing = this.msToSamples(52);
    if (atSample - this.lastBrassAudioSample >= minBrassSpacing) {
      this.lastBrassAudioSample = atSample;
      this.scheduleBrassBounces(atSample + this.msToSamples(18), casingId, 3);
    }

    const rpm = this.getActiveRotaryRpm();
    const jitterPct = this.profile?.cyclicJitterPct ?? 0.012;
    const periodS = (60.0 / rpm) * (1.0 + this.nextRandSigned() * jitterPct);
    this.nextCyclicSample = atSample + Math.max(1, Math.round(periodS * sr));

    const spawn3d = rpm <= 2200 || this.rotaryShotMod % 2 === 1;
    this.port.postMessage({
      type: "fxEvent",
      kind: "shot",
      shotNumber: this.shotCounter,
      casingId: spawn3d ? casingId : null,
      ejectBrass: spawn3d,
      muzzleDevice: this.tuneState.muzzleDevice,
      isFrp,
      o2Fraction: this.o2Fraction,
      boltLockedOpen: false,
      magRounds: this.magRounds,
      chambered: false,
      motorNorm: this.motorNorm,
      barrelSpinRpm: this.getBarrelSpinRpm(),
      isSupersonic: this.tuneState.machNumber > 1.0,
      machNumber: this.tuneState.machNumber,
      perspective: this.tuneState.perspective,
      barrelLengthIn: this.tuneState.barrelLengthIn,
    });
    this.postWeaponState();
  }

  /**
   * Schedules staggered decaying terrain-reflected supersonic Mach-cone crack taps on
   * `supersonic_refl` (routed exclusively into `env_space`) for Shooter POV & Bystander
   * when firing supersonic ammunition (`machNumber > 1.0`). Completely silent on Subsonic
   * (`<= 1.0`) and in `indoor_range`. Zero heap allocations.
   */
  scheduleSupersonicReflections(ignitionSample) {
    const mach = clampNumber(this.tuneState.machNumber, 0.3, 5.0, 2.74);
    if (mach <= 1.0) return;

    const env = this.tuneState.environment || "indoor_range";
    let delays = null;
    let vels = null;
    if (env === "urban_canyon") {
      delays = REFL_DELAYS_CANYON_MS;
      vels = REFL_VELS_CANYON;
    } else if (env === "open_valley") {
      delays = REFL_DELAYS_VALLEY_MS;
      vels = REFL_VELS_VALLEY;
    } else if (env === "forest") {
      delays = REFL_DELAYS_FOREST_MS;
      vels = REFL_VELS_FOREST;
    } else if (env === "concrete_tunnel") {
      delays = REFL_DELAYS_TUNNEL_MS;
      vels = REFL_VELS_TUNNEL;
    } else {
      return; // indoor_range: 22m backstop absorbs projectile before long Mach-cone reflection.
    }

    const machScale = clampNumber((mach - 1.0) / 1.74, 0.2, 1.35, 1.0);
    // Bystander uses 146 dB SPL mic sensitivity (+10 dB hotter than Shooter POV 156 dB SPL).
    const perspScale = this.tuneState.perspective === "bystander" ? 0.52 : 1.0;

    for (let i = 0; i < delays.length; i++) {
      const jitterMs = delays[i] > 0.0 ? delays[i] * this.nextRandSigned() * 0.08 : 0.0;
      const delayMs = Math.max(0.0, delays[i] + jitterMs);
      const velJitter = 1.0 + this.nextRandSigned() * 0.08;
      const vel = clampNumber(vels[i] * machScale * perspScale * velJitter, 0.02, 2.5, 0.4);
      this.scheduleEvent({
        sample: ignitionSample + this.msToSamples(delayMs),
        priority: PRIO_MECH,
        nodeId: "supersonic_refl",
        velocity: vel,
        tag: 0,
      });
    }
  }

  scheduleBrassBounces(ejectSample, casingId, maxBouncesOverride = null) {
    const surface = getFloorSurfaceById(this.tuneState.floorSurface);
    const bp = this.profile?.brassPhysics;
    const sr = getSampleRate();

    const h0 = bp?.initialHeightM ?? 1.4;
    const g = bp?.gravityMps2 ?? 9.81;
    const vyMin = bp?.initialVyMinMps ?? 1.25;
    const vyMax = bp?.initialVyMaxMps ?? 1.65;
    const vy0 = vyMin + (vyMax - vyMin) * this.nextRand();

    // Exact parabolic flight time from ejection port (h0) to floor (y = 0).
    let tElapsedS = (vy0 + Math.sqrt(vy0 * vy0 + 2.0 * g * h0)) / g;
    let vImpact = Math.sqrt(vy0 * vy0 + 2.0 * g * h0);

    // 4-6 damped bounces depending on surface restitution (4 on dirt, 5-6 on concrete/steel).
    const minB = bp?.minBounces ?? 4;
    const maxB = bp?.maxBounces ?? 6;
    let bounceCount =
      surface.id === "dirt"
        ? minB
        : Math.min(maxB, minB + Math.floor(this.nextRand() * (maxB - minB + 1)));
    if (maxBouncesOverride !== null) {
      bounceCount = Math.min(bounceCount, maxBouncesOverride);
    }

    for (let b = 0; b < bounceCount; b++) {
      const impactSample = ejectSample + Math.round(tElapsedS * sr);
      const speedNorm = clampNumber(vImpact / 5.5, 0.06, 1.15, 0.5);
      const brassVel = clampNumber(
        speedNorm * surface.brassBounceGain * (0.9 + 0.2 * this.nextRand()),
        0.04,
        1.35,
        0.35
      );
      const floorVel = clampNumber(
        speedNorm * (0.76 + 0.24 * this.nextRand()),
        0.04,
        1.2,
        0.3
      );

      // Trigger hollow brass shell modal shimmer + synced fxEvent for 3D casing pool.
      this.scheduleEvent({
        sample: impactSample,
        priority: PRIO_BRASS,
        nodeId: "brass_exciter",
        velocity: brassVel,
        fxKind: "brassBounce",
        fxA: casingId,
        fxB: b,
        fxC: Math.round(vImpact * 100) / 100,
        fxStrA: surface.id,
      });

      // Trigger floor surface contact modal impact.
      this.scheduleEvent({
        sample: impactSample,
        priority: PRIO_BRASS,
        nodeId: "floor_exciter",
        velocity: floorVel,
      });

      // Rotational-translational tumble restitution variance for authentic brass skittering.
      const tumbleFactor = 0.86 + 0.24 * this.nextRand();
      vImpact = vImpact * surface.restitution * tumbleFactor;
      if (vImpact < 0.14 && b >= minB - 1) break;
      const dtBounceS = Math.max(0.032, (2.0 * vImpact) / g);
      tElapsedS += dtBounceS;
    }
  }

  scheduleSingleShellInsert(atSample, modeStr, incrementViaAction = true) {
    // 12ga shell pushed past chrome loading gate into tubular magazine + shell-stop latch click.
    this.scheduleMicroImpact(
      atSample,
      "mag_body",
      0.68,
      1.0,
      PRIO_STATE,
      incrementViaAction ? ACTION_PUMP_SHELL_IN : ACTION_NONE,
      "reloadStage",
      modeStr,
      "shell_in"
    );
    this.scheduleEvent({
      sample: atSample + this.msToSamples(2.0),
      priority: PRIO_MECH,
      nodeId: "receiver_body",
      velocity: 0.56,
    });
    this.scheduleEvent({
      sample: atSample + this.msToSamples(22.0),
      priority: PRIO_MECH,
      nodeId: "mag_slide_gate",
      velocity: 0.65,
    });
    // Crisp shell-stop latch catch *CLICK!* behind brass rim.
    this.scheduleMicroImpact(atSample + this.msToSamples(52.0), "receiver_body", 0.84, 0.72);
    this.scheduleEvent({
      sample: atSample + this.msToSamples(54.0),
      priority: PRIO_MECH,
      nodeId: "mag_body",
      velocity: 0.36,
    });
  }

  handleReload() {
    if (this.actionLock !== null) return;

    // 1. Pump-action (M870): authentic shell-by-shell tube loading, interruptible if chambered!
    if (this.actionType === "pump_action") {
      if (this.magRounds >= this.magCapacity && this.chambered && !this.needsPump) {
        return;
      }
      if (this.magRounds >= this.magCapacity && (!this.chambered || this.needsPump)) {
        this.handleRackBolt();
        return;
      }
      this.actionLock = "reloading_tube";
      this.pumpReloadActive = true;
      this.pumpReloadNeedsFinalPump = !this.chambered || this.needsPump;
      this.nextShellLoadSample = this.sampleClock + this.msToSamples(80);
      this.port.postMessage({
        type: "fxEvent",
        kind: "reloadStage",
        mode: "tube",
        stage: "start",
      });
      this.postWeaponState();
      return;
    }

    // 2. Rotary electric (M134): swap 500-rd linked belt box + feeder latch clunk.
    if (this.actionType === "rotary_electric") {
      if (this.magInserted && this.magRounds >= this.magCapacity) return;
      this.triggerHeld = false;
      this.motorSpinTestEndSample = 0;
      this.actionLock = "reloading_belt";
      this.postWeaponState();

      const t0 = this.sampleClock;
      const m = this.getTimelines().tacticalReloadMs;
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magRelease),
        "receiver_body",
        0.85,
        0.75,
        PRIO_STATE,
        ACTION_NONE,
        "reloadStage",
        "belt",
        "mag_release"
      );
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magOut),
        "mag_body",
        this.magInserted ? 0.92 : 0.2,
        1.15,
        PRIO_STATE,
        ACTION_ROTARY_BOX_OUT,
        "reloadStage",
        "belt",
        "mag_out"
      );
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magIn),
        "mag_body",
        0.72,
        1.05,
        PRIO_STATE,
        ACTION_ROTARY_BOX_IN,
        "reloadStage",
        "belt",
        "mag_in"
      );
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magSeat),
        "mag_body",
        1.05,
        1.1,
        PRIO_STATE,
        ACTION_NONE,
        "reloadStage",
        "belt",
        "mag_seat"
      );
      // Heavy delinker feeder latch clunk.
      this.scheduleMicroImpact(t0 + this.msToSamples(m.magSeat + 120), "bolt_body", 0.95, 1.0);
      this.scheduleMicroImpact(t0 + this.msToSamples(m.magSeat + 126), "receiver_body", 0.88, 0.85);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(Math.max(m.complete, m.magSeat + 280)),
        priority: PRIO_STATE,
        actionCode: ACTION_COMPLETE,
        fxKind: "reloadStage",
        fxStrA: "belt",
        fxStrB: "complete",
      });
      return;
    }

    if (this.magInserted && this.magRounds >= this.magCapacity && this.chambered) {
      return;
    }

    this.burstRemaining = 0;
    const tl = this.getTimelines();
    const twangAmt = this.getEffectiveTwang();
    const t0 = this.sampleClock;

    const isEmptyReload = !this.chambered || this.boltLockedOpen;

    if (isEmptyReload) {
      const m = tl.emptyReloadMs;
      this.actionLock = "reloading_empty";
      this.postWeaponState();

      // Stage 1: Crisp bright steel mag-catch button click ("TIK!") + brief aluminum magwell slide cue.
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magRelease),
        "receiver_body",
        0.82,
        0.65,
        PRIO_STATE,
        ACTION_NONE,
        "reloadStage",
        "empty",
        "mag_release"
      );
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magRelease + 6.0),
          priority: PRIO_MECH,
          nodeId: "mag_slide_gate",
          velocity: 0.72,
        });
      }

      // Stage 2 (~58 ms later): Loose hollow stamped-aluminum STANAG drop-clear clatter (~115 ms).
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magOut),
        "mag_body",
        this.magInserted ? 0.82 : 0.18,
        1.1,
        PRIO_STATE,
        ACTION_RELOAD_MAG_OUT,
        "reloadStage",
        "empty",
        "mag_out"
      );
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 15.0),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.44,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 16.5),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.2,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 38.0),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.3,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 68.0),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.18,
        });
      }

      // Stage 3: Hollow aluminum magwell entry touch + continuous PhISM magwell slide into seat.
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magIn),
        "mag_body",
        0.48,
        0.95,
        PRIO_STATE,
        ACTION_RELOAD_MAG_IN,
        "reloadStage",
        "empty",
        "mag_in"
      );
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 1.8),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.34,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 4.0),
        priority: PRIO_MECH,
        nodeId: "mag_slide_gate",
        velocity: 0.88,
      });

      // Stage 4 (~82 ms later): Solid hollow loaded-STANAG seat cluster ("CHAK!") + razor 8-14 kHz steel mag-catch ("-TIK!").
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magSeat),
        "mag_body",
        1.02,
        1.05,
        PRIO_STATE,
        ACTION_NONE,
        "reloadStage",
        "empty",
        "mag_seat"
      );
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 1.2),
        priority: PRIO_MECH,
        nodeId: "bolt_body",
        velocity: 0.34,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 4.5),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.36,
      });
      this.scheduleMicroImpact(t0 + this.msToSamples(m.magSeat + 7.2), "receiver_body", 1.0, 0.7);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 19.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.22,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 21.0),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.16,
      });

      // Stage 5: Commanding forged-steel bolt release OR cohesive metallic charging-handle rack.
      if (this.boltLockedOpen) {
        // Fuller forged-steel bolt-catch paddle slap + brief carrier-travel rail slide.
        this.scheduleMicroImpact(
          t0 + this.msToSamples(m.boltRelease),
          "receiver_body",
          0.78,
          0.8,
          PRIO_STATE,
          ACTION_NONE,
          "reloadStage",
          "empty",
          "bolt_release"
        );
        this.scheduleMicroImpact(t0 + this.msToSamples(m.boltRelease + 0.6), "bolt_body", 0.44, 0.9);
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.boltRelease + 4.0),
          priority: PRIO_MECH,
          nodeId: "rail_gate",
          velocity: 0.52,
        });
        // Crisp metallic feed-lip strip tick.
        const feedTickMs = Math.max(m.boltRelease + 15, m.boltHome - 16);
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.32,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs + 1.2),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.2,
        });
        this.scheduleBoltBatterySlam(
          t0 + this.msToSamples(m.boltHome),
          twangAmt,
          ACTION_RELOAD_BOLT_RELEASE
        );
      } else {
        // Closed-bolt empty reload: cohesive non-periodic metallic AR-15 charging gesture ("tck-SHK-CHIK ... shk-K-TSCHAK-cltrrr").
        const pullStartSample = t0 + this.msToSamples(m.rackPull);
        this.scheduleMicroImpact(
          pullStartSample,
          "receiver_body",
          0.56,
          0.75,
          PRIO_STATE,
          ACTION_NONE,
          "reloadStage",
          "empty",
          "rack_pull"
        );
        this.scheduleEvent({
          sample: pullStartSample + this.msToSamples(0.8),
          priority: PRIO_MECH,
          nodeId: "bolt_body",
          velocity: 0.26,
        });
        // Continuous non-periodic PhISM metallic rail slide bridging latch -> rear stop.
        this.scheduleEvent({
          sample: pullStartSample + this.msToSamples(4.0),
          priority: PRIO_MECH,
          nodeId: "rail_gate",
          velocity: 0.92,
        });
        // Subtle cam-pin & hammer-cock engagement riding inside the slide.
        const hammerCockSample = t0 + this.msToSamples(m.rackHammerCock);
        this.scheduleEvent({
          sample: hammerCockSample,
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.32,
        });
        this.scheduleEvent({
          sample: hammerCockSample + this.msToSamples(1.0),
          priority: PRIO_MECH,
          nodeId: "bolt_body",
          velocity: 0.24,
        });
        // Authoritative bright metallic rear stop ("CHIK-CLAK!") + brief recoil settle.
        const rearSample = t0 + this.msToSamples(m.rackRear);
        this.scheduleMicroImpact(rearSample, "receiver_body", 0.88, 0.85);
        this.scheduleMicroImpact(rearSample + this.msToSamples(0.6), "bolt_body", 0.68, 0.95);
        this.scheduleEvent({
          sample: rearSample + this.msToSamples(7.5),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.36,
        });
        this.scheduleEvent({
          sample: rearSample + this.msToSamples(19.5),
          priority: PRIO_MECH,
          nodeId: "bolt_body",
          velocity: 0.22,
        });
        if (twangAmt > 0.01) {
          this.scheduleEvent({
            sample: rearSample + this.msToSamples(3.5),
            priority: PRIO_MECH,
            nodeId: "buffer_exciter",
            velocity: 0.32 * twangAmt,
          });
        }
        // Non-periodic metallic forward carrier return glide bridging cleanly into forward battery slam.
        this.scheduleEvent({
          sample: t0 + this.msToSamples(Math.max(m.rackRear + 32, m.rackRelease - 72)),
          priority: PRIO_MECH,
          nodeId: "rail_gate",
          velocity: 0.78,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(Math.max(m.rackRear + 20, m.rackRelease - 16)),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.3,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(Math.max(m.rackRear + 21, m.rackRelease - 15)),
          priority: PRIO_MECH,
          nodeId: "bolt_body",
          velocity: 0.18,
        });
        // Commanding forged-steel forward slam ("K-TSCHAK-cltrrr").
        this.scheduleBoltBatterySlam(
          t0 + this.msToSamples(m.rackRelease),
          twangAmt,
          ACTION_RELOAD_RACK_CHAMBER,
          "reloadStage",
          "empty",
          "rack_release"
        );
      }

      // Stage 6: Complete.
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.complete),
        priority: PRIO_STATE,
        actionCode: ACTION_COMPLETE,
        fxKind: "reloadStage",
        fxStrA: "empty",
        fxStrB: "complete",
      });
    } else {
      // Tactical Reload (round remains in chamber -> ends at 30+1, no bolt release).
      const m = tl.tacticalReloadMs;
      this.actionLock = "reloading_tactical";
      this.postWeaponState();

      // Stage 1: Crisp bright steel mag-catch button click ("TIK!") + aluminum magwell slide cue.
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magRelease),
        "receiver_body",
        0.82,
        0.65,
        PRIO_STATE,
        ACTION_NONE,
        "reloadStage",
        "tactical",
        "mag_release"
      );
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magRelease + 6.0),
          priority: PRIO_MECH,
          nodeId: "mag_slide_gate",
          velocity: 0.72,
        });
      }
      // Stage 2 (~58 ms later): Loose hollow stamped-aluminum drop-clear clatter (~115 ms).
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magOut),
        "mag_body",
        this.magInserted ? 0.82 : 0.18,
        1.1,
        PRIO_STATE,
        ACTION_RELOAD_MAG_OUT,
        "reloadStage",
        "tactical",
        "mag_out"
      );
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 15.0),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.44,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 16.5),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.2,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 38.0),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.3,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 68.0),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.18,
        });
      }
      // Stage 3: Hollow aluminum magwell entry touch + PhISM magwell slide into seat.
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magIn),
        "mag_body",
        0.48,
        0.95,
        PRIO_STATE,
        ACTION_RELOAD_MAG_IN,
        "reloadStage",
        "tactical",
        "mag_in"
      );
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 1.8),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.34,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 4.0),
        priority: PRIO_MECH,
        nodeId: "mag_slide_gate",
        velocity: 0.88,
      });
      // Stage 4 (~82 ms later): Solid hollow loaded-STANAG seat cluster + razor steel catch click ("-TIK!").
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magSeat),
        "mag_body",
        1.02,
        1.05,
        PRIO_STATE,
        ACTION_NONE,
        "reloadStage",
        "tactical",
        "mag_seat"
      );
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 1.2),
        priority: PRIO_MECH,
        nodeId: "bolt_body",
        velocity: 0.34,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 4.5),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.36,
      });
      this.scheduleMicroImpact(t0 + this.msToSamples(m.magSeat + 7.2), "receiver_body", 1.0, 0.7);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 19.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.22,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 21.0),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.16,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.complete),
        priority: PRIO_STATE,
        actionCode: ACTION_COMPLETE,
        fxKind: "reloadStage",
        fxStrA: "tactical",
        fxStrB: "complete",
      });
    }
  }

  handleRackBolt() {
    // Pump-action: pressing [C] during shell-by-shell tube reload interrupts reload and pumps immediately!
    if (this.actionType === "pump_action" && this.pumpReloadActive) {
      this.pumpReloadActive = false;
      this.pumpReloadNeedsFinalPump = false;
      this.actionLock = null;
    }

    if (this.actionLock !== null) return;
    this.burstRemaining = 0;

    // 1. Rotary electric (M134): SPIN TEST [C] — brief dry motor spin-up (0.55 s) + coast-down!
    if (this.actionType === "rotary_electric") {
      if (!this.motorGatedOn) {
        this.motorGatedOn = true;
        this.setMotorEnvGate(this.activeSlot, true, 0);
      }
      this.scheduleEvent({
        sample: this.sampleClock,
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.8,
      });
      this.scheduleMicroImpact(this.sampleClock + this.msToSamples(1.0), "receiver_body", 0.5, 0.65);
      this.motorSpinTestEndSample = this.sampleClock + this.msToSamples(550);
      this.nextCamTickSample = this.sampleClock + this.msToSamples(24);
      this.port.postMessage({
        type: "fxEvent",
        kind: "rackBolt",
        stage: "spin_test",
      });
      return;
    }

    // 2. Pump-action (M870): iconic twin-action-bar "CHK-CHK!" cycle.
    if (this.actionType === "pump_action") {
      this.actionLock = "pumping";
      this.postWeaponState();

      const p = this.pumpCfg;
      const t0 = this.sampleClock;

      // Rearward twin-action-bar unlock & slide ("CHK-").
      this.scheduleMicroImpact(
        t0,
        "receiver_body",
        0.72,
        0.8,
        PRIO_STATE,
        ACTION_NONE,
        "rackBolt",
        "pull",
        null
      );
      this.scheduleMicroImpact(t0 + this.msToSamples(1.2), "bolt_body", 0.58, 0.9);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(4.0),
        priority: PRIO_MECH,
        nodeId: "rail_gate",
        velocity: 0.95,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(6.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.42,
      });

      // Rearward stop + eject spent (or live) 12ga shotshell!
      const rearSample = t0 + this.msToSamples(p.pumpBackMs);
      this.scheduleMicroImpact(
        rearSample,
        "bolt_body",
        0.96,
        0.95,
        PRIO_STATE,
        ACTION_PUMP_REAR,
        "rackBolt",
        "rear",
        null
      );
      this.scheduleMicroImpact(rearSample + this.msToSamples(0.8), "receiver_body", 0.88, 0.85);
      this.scheduleEvent({
        sample: rearSample + this.msToSamples(2.5),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.5,
      });

      // Forward twin-action-bar glide + shell-lifter feed click.
      const fwdGlideMs = Math.max(p.pumpBackMs + 28, p.pumpForwardMs - 85);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(fwdGlideMs),
        priority: PRIO_MECH,
        nodeId: "rail_gate",
        velocity: 0.88,
      });
      const feedMs = Math.max(p.pumpBackMs + 36, p.pumpForwardMs - 22);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(feedMs),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.48,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(feedMs + 2.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.38,
      });

      // Forward breech lockup ("-CHK!") chambering next shell from tube.
      const fwdSample = t0 + this.msToSamples(p.pumpForwardMs);
      this.scheduleMicroImpact(
        fwdSample,
        "bolt_body",
        1.04,
        1.0,
        PRIO_STATE,
        ACTION_PUMP_FORWARD,
        "rackBolt",
        "release",
        null
      );
      this.scheduleMicroImpact(fwdSample + this.msToSamples(0.6), "receiver_body", 0.96, 0.88);
      this.scheduleEvent({
        sample: fwdSample + this.msToSamples(2.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.45,
      });
      this.scheduleMicroImpact(fwdSample + this.msToSamples(7.0), "receiver_body", 0.62, 0.8);
      this.scheduleEvent({
        sample: fwdSample + this.msToSamples(16.0),
        priority: PRIO_MECH,
        nodeId: "bolt_body",
        velocity: 0.28,
      });

      this.scheduleEvent({
        sample: t0 + this.msToSamples(p.pumpCompleteMs),
        priority: PRIO_STATE,
        actionCode: ACTION_COMPLETE,
        fxKind: "rackBolt",
        fxStrA: "complete",
      });
      return;
    }

    this.actionLock = "racking";
    this.dustCoverOpen = true;
    this.postWeaponState();

    const m = this.getTimelines().rackBoltMs;
    const twangAmt = this.getEffectiveTwang();
    const t0 = this.sampleClock;

    // 1. Crisp steel charging-handle latch unlock + continuous non-periodic metallic rail slide.
    const pullStartSample = t0 + this.msToSamples(m.pullStart);
    this.scheduleMicroImpact(
      pullStartSample,
      "receiver_body",
      0.56,
      0.75,
      PRIO_STATE,
      ACTION_NONE,
      "rackBolt",
      "pull",
      null
    );
    this.scheduleEvent({
      sample: pullStartSample + this.msToSamples(0.8),
      priority: PRIO_MECH,
      nodeId: "bolt_body",
      velocity: 0.26,
    });
    this.scheduleEvent({
      sample: pullStartSample + this.msToSamples(4.0),
      priority: PRIO_MECH,
      nodeId: "rail_gate",
      velocity: 0.92,
    });

    // 2. Subtle cam-pin & hammer-cock engagement riding smoothly inside the rearward rail glide.
    const hammerCockSample = t0 + this.msToSamples(m.hammerCock);
    this.scheduleEvent({
      sample: hammerCockSample,
      priority: PRIO_MECH,
      nodeId: "receiver_body",
      velocity: 0.32,
    });
    this.scheduleEvent({
      sample: hammerCockSample + this.msToSamples(1.0),
      priority: PRIO_MECH,
      nodeId: "bolt_body",
      velocity: 0.24,
    });

    // 3. Authoritative metallic rear stop ("CHIK-CLAK!") + brief recoil settle (+ eject live round if chambered).
    const rearSample = t0 + this.msToSamples(m.pullRear);
    this.scheduleMicroImpact(
      rearSample,
      "receiver_body",
      0.88,
      0.85,
      PRIO_STATE,
      ACTION_RACK_REAR,
      "rackBolt",
      "rear",
      null
    );
    this.scheduleMicroImpact(rearSample + this.msToSamples(0.6), "bolt_body", 0.68, 0.95);
    this.scheduleEvent({
      sample: rearSample + this.msToSamples(7.5),
      priority: PRIO_MECH,
      nodeId: "receiver_body",
      velocity: 0.36,
    });
    this.scheduleEvent({
      sample: rearSample + this.msToSamples(19.5),
      priority: PRIO_MECH,
      nodeId: "bolt_body",
      velocity: 0.22,
    });
    if (twangAmt > 0.01) {
      this.scheduleEvent({
        sample: rearSample + this.msToSamples(3.5),
        priority: PRIO_MECH,
        nodeId: "buffer_exciter",
        velocity: 0.32 * twangAmt,
      });
    }

    // 4. Non-periodic metallic forward carrier return glide -> feed-strip tick -> commanding slam ("K-TSCHAK-cltrrr").
    this.scheduleEvent({
      sample: t0 + this.msToSamples(Math.max(m.pullRear + 32, m.releaseForward - 72)),
      priority: PRIO_MECH,
      nodeId: "rail_gate",
      velocity: 0.78,
    });
    this.scheduleEvent({
      sample: t0 + this.msToSamples(Math.max(m.pullRear + 20, m.releaseForward - 16)),
      priority: PRIO_MECH,
      nodeId: "receiver_body",
      velocity: 0.3,
    });
    this.scheduleEvent({
      sample: t0 + this.msToSamples(Math.max(m.pullRear + 21, m.releaseForward - 15)),
      priority: PRIO_MECH,
      nodeId: "bolt_body",
      velocity: 0.18,
    });
    this.scheduleBoltBatterySlam(
      t0 + this.msToSamples(m.releaseForward),
      twangAmt,
      ACTION_RACK_FORWARD,
      "rackBolt",
      "release",
      null
    );

    this.scheduleEvent({
      sample: t0 + this.msToSamples(m.complete),
      priority: PRIO_STATE,
      actionCode: ACTION_COMPLETE,
      fxKind: "rackBolt",
      fxStrA: "complete",
    });
  }

  handleBoltRelease() {
    if (this.actionLock !== null) return;
    this.burstRemaining = 0;

    if (this.actionType === "rotary_electric") {
      this.motorSpinTestEndSample = 0;
      this.scheduleMicroImpact(this.sampleClock, "bolt_body", 0.82, 0.9);
      this.scheduleMicroImpact(this.sampleClock + this.msToSamples(2.0), "receiver_body", 0.76, 0.8);
      this.port.postMessage({
        type: "fxEvent",
        kind: "boltRelease",
        wasLockedOpen: false,
      });
      return;
    }

    if (this.actionType === "pump_action") {
      this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.64, 0.75);
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(2.0),
        priority: PRIO_MECH,
        nodeId: "bolt_body",
        velocity: 0.36,
      });
      this.port.postMessage({
        type: "fxEvent",
        kind: "boltRelease",
        wasLockedOpen: false,
      });
      return;
    }

    this.actionLock = "bolt_release";
    const wasLocked = this.boltLockedOpen;
    this.postWeaponState();

    const m = this.getTimelines().boltReleaseMs;
    const twangAmt = this.getEffectiveTwang();
    const t0 = this.sampleClock;

    // Fuller forged-steel ping-pong bolt-catch paddle slap.
    this.scheduleMicroImpact(
      t0 + this.msToSamples(m.paddleSlap),
      "receiver_body",
      0.78,
      0.8,
      PRIO_STATE
    );
    this.scheduleEvent({
      sample: t0 + this.msToSamples(m.paddleSlap),
      priority: PRIO_STATE,
      fxKind: "boltRelease",
      fxA: wasLocked ? 1 : 0,
    });
    this.scheduleMicroImpact(t0 + this.msToSamples(m.paddleSlap + 0.6), "bolt_body", 0.44, 0.9);

    if (wasLocked) {
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.paddleSlap + 4.0),
        priority: PRIO_MECH,
        nodeId: "rail_gate",
        velocity: 0.52,
      });
      if (this.magInserted && this.magRounds > 0) {
        const feedTickMs = Math.max(m.paddleSlap + 15, m.boltHome - 16);
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.32,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs + 1.2),
          priority: PRIO_MECH,
          nodeId: "mag_body",
          velocity: 0.2,
        });
      }
      this.scheduleBoltBatterySlam(
        t0 + this.msToSamples(m.boltHome),
        twangAmt,
        ACTION_BOLT_REL_HOME
      );
    }

    this.scheduleEvent({
      sample: t0 + this.msToSamples(m.complete),
      priority: PRIO_STATE,
      actionCode: ACTION_COMPLETE,
    });
  }

  handleMagEject() {
    if (this.actionLock !== null) return;
    this.burstRemaining = 0;

    // Pump-action (M870): LOAD SHELL inserts 1 single shell into the tube on demand!
    if (this.actionType === "pump_action") {
      if (this.magRounds >= this.magCapacity) {
        this.scheduleMicroImpact(this.sampleClock, "receiver_body", 0.35, 0.6);
        this.port.postMessage({
          type: "fxEvent",
          kind: "magEject",
          action: "tube_full",
        });
        return;
      }
      this.actionLock = "loading_shell";
      this.postWeaponState();
      this.scheduleSingleShellInsert(this.sampleClock, "single", true);
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(220),
        priority: PRIO_STATE,
        actionCode: ACTION_COMPLETE,
      });
      return;
    }

    // Rotary electric (M134): stop motor drive when detaching/attaching 500-rd belt box.
    if (this.actionType === "rotary_electric") {
      this.triggerHeld = false;
      this.motorSpinTestEndSample = 0;
    }

    this.actionLock = "mag_eject";
    this.postWeaponState();

    const m = this.getTimelines().magEjectMs;
    const t0 = this.sampleClock;

    if (this.magInserted) {
      // Ejecting magazine: crisp steel mag-catch click ("TIK!") + aluminum magwell slide -> loose hollow drop-clear clatter (~115 ms).
      this.scheduleMicroImpact(t0 + this.msToSamples(m.magRelease), "receiver_body", 0.82, 0.65, PRIO_STATE);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 6.0),
        priority: PRIO_MECH,
        nodeId: "mag_slide_gate",
        velocity: 0.72,
      });
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magOut),
        "mag_body",
        0.82,
        1.1,
        PRIO_STATE,
        ACTION_MAG_EJECT_TOGGLE,
        "magEject",
        "ejected",
        null
      );
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut + 15.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.44,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut + 16.5),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.2,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut + 38.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.3,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut + 68.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.18,
      });
    } else {
      // Inserting magazine: aluminum entry touch + magwell slide -> solid hollow seat cluster -> razor 8-14 kHz steel catch ("-TIK!").
      this.scheduleMicroImpact(t0 + this.msToSamples(m.magRelease), "mag_body", 0.48, 0.95);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 1.8),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.34,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 4.0),
        priority: PRIO_MECH,
        nodeId: "mag_slide_gate",
        velocity: 0.88,
      });
      this.scheduleMicroImpact(
        t0 + this.msToSamples(m.magInsertSeat),
        "mag_body",
        1.02,
        1.05,
        PRIO_STATE,
        ACTION_MAG_EJECT_TOGGLE,
        "magEject",
        "inserted",
        null
      );
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat + 1.2),
        priority: PRIO_MECH,
        nodeId: "bolt_body",
        velocity: 0.34,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat + 4.5),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.36,
      });
      this.scheduleMicroImpact(t0 + this.msToSamples(m.magInsertSeat + 7.2), "receiver_body", 1.0, 0.7);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat + 19.0),
        priority: PRIO_MECH,
        nodeId: "mag_body",
        velocity: 0.22,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat + 21.0),
        priority: PRIO_MECH,
        nodeId: "receiver_body",
        velocity: 0.16,
      });
    }

    this.scheduleEvent({
      sample: t0 + this.msToSamples(m.complete),
      priority: PRIO_STATE,
      actionCode: ACTION_COMPLETE,
    });
  }

  executeActionCode(code, atSample, slot) {
    switch (code) {
      case ACTION_RELOAD_MAG_OUT:
        this.magInserted = false;
        this.magRounds = 0;
        return true;

      case ACTION_RELOAD_MAG_IN:
        this.magInserted = true;
        this.magRounds = this.magCapacity;
        return true;

      case ACTION_RELOAD_BOLT_RELEASE:
      case ACTION_RELOAD_RACK_CHAMBER:
        this.boltLockedOpen = false;
        this.dustCoverOpen = true;
        if (this.magInserted && this.magRounds > 0) {
          this.magRounds -= 1;
          this.chambered = true;
        }
        return true;

      case ACTION_RACK_REAR: {
        this.boltLockedOpen = false;
        if (this.chambered) {
          this.chambered = false;
          const ejectedId = ++this.casingIdCounter;
          if (slot) {
            slot.fxA = 1;
            slot.fxB = ejectedId;
          }
          this.scheduleBrassBounces(atSample, ejectedId);
        } else if (slot) {
          slot.fxA = 0;
          slot.fxB = 0;
        }
        return true;
      }

      case ACTION_RACK_FORWARD:
        if (this.magInserted && this.magRounds > 0) {
          this.magRounds -= 1;
          this.chambered = true;
          this.boltLockedOpen = false;
        } else if (this.magInserted && this.magRounds === 0 && this.hasBoltLockOpen) {
          this.boltLockedOpen = true;
          this.chambered = false;
        } else {
          this.boltLockedOpen = false;
          this.chambered = false;
        }
        return true;

      case ACTION_PUMP_REAR: {
        if (this.spentInChamber || this.chambered) {
          this.spentInChamber = false;
          this.chambered = false;
          const ejectedId = ++this.casingIdCounter;
          if (slot) {
            slot.fxA = 1;
            slot.fxB = ejectedId;
          }
          this.scheduleBrassBounces(atSample, ejectedId);
        } else if (slot) {
          slot.fxA = 0;
          slot.fxB = 0;
        }
        return true;
      }

      case ACTION_PUMP_FORWARD:
        this.needsPump = false;
        if (this.magRounds > 0) {
          this.magRounds -= 1;
          this.chambered = true;
        } else {
          this.chambered = false;
        }
        return true;

      case ACTION_PUMP_SHELL_IN:
        if (this.magRounds < this.magCapacity) {
          this.magRounds += 1;
        }
        return true;

      case ACTION_ROTARY_BOX_OUT:
        this.magInserted = false;
        this.magRounds = 0;
        this.chambered = false;
        return true;

      case ACTION_ROTARY_BOX_IN:
        this.magInserted = true;
        this.magRounds = this.magCapacity;
        this.chambered = false;
        return true;

      case ACTION_BOLT_REL_HOME:
        this.boltLockedOpen = false;
        this.dustCoverOpen = true;
        if (this.magInserted && this.magRounds > 0 && !this.chambered) {
          this.magRounds -= 1;
          this.chambered = true;
        }
        return true;

      case ACTION_MAG_EJECT_TOGGLE:
        if (this.magInserted) {
          this.magInserted = false;
          this.magRounds = 0;
        } else {
          this.magInserted = true;
          this.magRounds = this.magCapacity;
        }
        return true;

      case ACTION_COMPLETE:
        this.actionLock = null;
        return true;

      default:
        return false;
    }
  }

  emitPendingFxEvent(slot) {
    switch (slot.fxKind) {
      case "brassBounce":
        this.port.postMessage({
          type: "fxEvent",
          kind: "brassBounce",
          casingId: slot.fxA,
          bounceIndex: slot.fxB,
          speed: slot.fxC,
          surface: slot.fxStrA,
        });
        break;
      case "reloadStage":
        this.port.postMessage({
          type: "fxEvent",
          kind: "reloadStage",
          mode: slot.fxStrA,
          stage: slot.fxStrB,
        });
        break;
      case "rackBolt":
        if (slot.fxStrA === "rear") {
          this.port.postMessage({
            type: "fxEvent",
            kind: "rackBolt",
            stage: "rear",
            ejectedRound: slot.fxA !== 0,
            casingId: slot.fxA !== 0 ? slot.fxB : null,
          });
        } else {
          this.port.postMessage({
            type: "fxEvent",
            kind: "rackBolt",
            stage: slot.fxStrA,
          });
        }
        break;
      case "boltRelease":
        this.port.postMessage({
          type: "fxEvent",
          kind: "boltRelease",
          wasLockedOpen: slot.fxA !== 0,
        });
        break;
      case "magEject":
        this.port.postMessage({
          type: "fxEvent",
          kind: "magEject",
          action: slot.fxStrA,
        });
        break;
      default:
        break;
    }
  }

  /**
   * Dispatches ONLY pending events landing inside `[blockStart, blockEnd)` into the
   * active WASM graph (sample-accurate and bounded well below `MAX_LIVE_EVENTS_PER_NODE`).
   */
  dispatchDueEvents(blockStart, blockEnd, frames) {
    let dueCount = 0;
    for (let i = 0; i < MAX_PENDING_EVENTS; i++) {
      const ev = this.eventPool[i];
      if (ev.active && ev.sample < blockEnd) {
        if (dueCount < this.dueIndices.length) {
          this.dueIndices[dueCount++] = i;
        }
      }
    }
    if (dueCount === 0) return;

    // In-place insertion sort by (sample, order) — zero heap allocations.
    for (let i = 1; i < dueCount; i++) {
      const idx = this.dueIndices[i];
      const key = this.eventPool[idx];
      let j = i - 1;
      while (j >= 0) {
        const prev = this.eventPool[this.dueIndices[j]];
        if (prev.sample > key.sample || (prev.sample === key.sample && prev.order > key.order)) {
          this.dueIndices[j + 1] = this.dueIndices[j];
          j--;
        } else {
          break;
        }
      }
      this.dueIndices[j + 1] = idx;
    }

    let stateChanged = false;
    for (let k = 0; k < dueCount; k++) {
      const ev = this.eventPool[this.dueIndices[k]];
      let offset = Math.floor(ev.sample - blockStart);
      if (offset < 0) offset = 0;
      else if (offset >= frames) offset = frames - 1;

      if (ev.nodeId !== null && this.activeSlot) {
        const nodeIdx = this.activeSlot.nodeIndexById[ev.nodeId];
        if (typeof nodeIdx === "number") {
          try {
            this.activeSlot.graph.triggerEvent(nodeIdx, offset, ev.velocity, ev.tag);
          } catch (_) {
            // Protect real-time audio thread if a single trigger is rejected.
          }
        }
      }

      if (ev.actionCode !== ACTION_NONE) {
        if (this.executeActionCode(ev.actionCode, ev.sample, ev)) {
          stateChanged = true;
        }
      }

      if (ev.fxKind !== null) {
        this.emitPendingFxEvent(ev);
      }

      ev.active = false;
      ev.nodeId = null;
      ev.fxKind = null;
      ev.fxStrA = null;
      ev.fxStrB = null;
    }

    if (stateChanged) {
      this.postWeaponState();
    }
  }

  /** Renders one graph slot (`main` when all stems active, or calibrated stem sum). */
  renderGraphSlot(slot, dstL, dstR) {
    if (this.allStemsEnabled) {
      return slot.graph.renderOutputStereoPlanar(slot.mainOutputIndex, dstL, dstR, 1.0, false);
    }

    let stemCount = 0;
    for (let i = 0; i < STEM_NAMES.length; i++) {
      const name = STEM_NAMES[i];
      if (!this.stems[name]) continue;
      const outIdx = slot.outputIndexByName[name];
      if (typeof outIdx === "number") {
        this.stemIdxBuf[stemCount] = outIdx;
        this.stemWeightBuf[stemCount] = STEM_MIX_WEIGHTS[name];
        stemCount++;
      }
    }

    return slot.graph.renderStemMixStereoPlanar(
      this.stemIdxBuf,
      this.stemWeightBuf,
      stemCount,
      dstL,
      dstR,
      this.stemCalScale,
      true
    );
  }

  process(_inputs, outputs) {
    const outBus = outputs[0];
    if (!outBus || outBus.length === 0) return true;
    const outL = outBus[0];
    const outR = outBus.length > 1 ? outBus[1] : null;
    const frames = outL.length;
    const sr = getSampleRate();

    const blockStart = this.sampleClock;
    const blockEnd = blockStart + frames;

    // 1. Advance suppressor O2 idle recovery (~15 s exponential tau toward 1.0).
    if (this.o2Fraction < 1.0) {
      const alpha = 1.0 - Math.exp(-frames / Math.max(1.0, this.o2RecoveryTauS * sr));
      this.o2Fraction = Math.min(1.0, this.o2Fraction + (1.0 - this.o2Fraction) * alpha);
    }

    // 2. Action-archetype block-rate schedulers (zero heap allocations).
    if (this.actionType === "rotary_electric") {
      // M134 Electric Rotary Drive: spin-up -> staggered rotary fire -> inertia coast-down.
      const spinTestActive = this.motorSpinTestEndSample > blockStart;
      if (spinTestActive && blockEnd >= this.motorSpinTestEndSample) {
        this.motorSpinTestEndSample = 0;
        this.scheduleMicroImpact(blockStart, "receiver_body", 0.62, 0.7);
        this.scheduleEvent({
          sample: blockStart + this.msToSamples(1.2),
          priority: PRIO_MECH,
          nodeId: "bolt_body",
          velocity: 0.38,
        });
      }

      const motorPowered =
        (this.triggerHeld &&
          this.fireMode !== "safe" &&
          this.magInserted &&
          this.magRounds > 0 &&
          this.actionLock === null) ||
        spinTestActive;

      const blockMs = (frames / sr) * 1000.0;
      if (motorPowered) {
        if (!this.motorGatedOn) {
          this.motorGatedOn = true;
          this.setMotorEnvGate(this.activeSlot, true, 0);
        }
        const upStep = blockMs / Math.max(40.0, this.rotaryCfg.spinUpMs);
        this.motorNorm = Math.min(1.0, this.motorNorm + upStep);
      } else if (this.motorNorm > 0.0 || this.motorGatedOn) {
        const downStep = blockMs / Math.max(100.0, this.rotaryCfg.coastDownMs);
        this.motorNorm = Math.max(
          0.0,
          this.motorNorm - downStep * (0.45 + 0.95 * this.motorNorm)
        );
        if (this.motorNorm < 0.02) {
          if (this.motorGatedOn) {
            this.motorGatedOn = false;
            this.setMotorEnvGate(this.activeSlot, false, 0);
          }
          if (this.motorNorm < 0.002) {
            this.motorNorm = 0.0;
          }
        }
      }

      this.tuneState.motorRpm = this.motorNorm;
      this.setMotorRpmMacro(this.activeSlot, this.motorNorm);

      const readyToFire =
        motorPowered && !spinTestActive && this.motorNorm >= 0.82 && this.magRounds > 0;

      // Accelerating / decelerating cam-track steel ratchet ticks during spin-up & coast-down.
      if (this.motorNorm > 0.06 && !readyToFire && this.nextCamTickSample < blockEnd) {
        const tickAt = Math.max(blockStart, this.nextCamTickSample);
        const tickMs = clampNumber(14.0 / Math.max(0.12, this.motorNorm), 16.0, 110.0, 45.0);
        this.scheduleEvent({
          sample: tickAt,
          priority: PRIO_MECH,
          nodeId: "bolt_body",
          velocity: 0.22 + 0.34 * this.motorNorm,
        });
        this.scheduleEvent({
          sample: tickAt + this.msToSamples(0.8),
          priority: PRIO_MECH,
          nodeId: "receiver_body",
          velocity: 0.18 + 0.3 * this.motorNorm,
        });
        this.nextCamTickSample = tickAt + this.msToSamples(tickMs);
      }

      // Staggered rotary firing once barrels reach >= 82% speed.
      if (readyToFire) {
        let guard = 0;
        while (this.nextCyclicSample < blockEnd && guard < 4 && this.magRounds > 0) {
          guard++;
          const fireAt = Math.max(blockStart, this.nextCyclicSample);
          this.fireRotaryShot(fireAt);
          if (this.magRounds === 0) {
            this.scheduleMicroImpact(fireAt + this.msToSamples(2.0), "receiver_body", 0.78, 0.75);
            this.scheduleEvent({
              sample: fireAt + this.msToSamples(3.2),
              priority: PRIO_MECH,
              nodeId: "bolt_body",
              velocity: 0.54,
            });
            this.port.postMessage({
              type: "fxEvent",
              kind: "motorSpin",
              state: "belt_empty",
              motorNorm: this.motorNorm,
            });
            this.postWeaponState();
            break;
          }
        }
      }
    } else if (this.actionType === "pump_action" && this.pumpReloadActive) {
      // M870 shell-by-shell tube loading (~410 ms/shell), finishing with a pump if chamber was empty.
      if (this.nextShellLoadSample < blockEnd) {
        if (this.magRounds < this.magCapacity) {
          const loadAt = Math.max(blockStart, this.nextShellLoadSample);
          this.magRounds += 1;
          this.scheduleSingleShellInsert(loadAt, "tube", false);
          this.postWeaponState();
          this.nextShellLoadSample = loadAt + this.msToSamples(this.pumpCfg.shellLoadIntervalMs);
        } else {
          this.pumpReloadActive = false;
          if (this.pumpReloadNeedsFinalPump) {
            this.pumpReloadNeedsFinalPump = false;
            this.actionLock = null;
            this.handleRackBolt();
          } else {
            this.actionLock = null;
            this.port.postMessage({
              type: "fxEvent",
              kind: "reloadStage",
              mode: "tube",
              stage: "complete",
            });
            this.postWeaponState();
          }
        }
      }
    } else if (
      this.actionLock === null &&
      this.fireMode !== "safe" &&
      ((this.fireMode === "auto" && this.triggerHeld) ||
        (this.fireMode === "burst" && this.burstRemaining > 0))
    ) {
      // Cyclic fire-control progression (auto while held; 3-rd burst commits remaining rounds).
      let guard = 0;
      while (this.nextCyclicSample < blockEnd && guard < 4) {
        guard++;
        if (this.chambered && !this.boltLockedOpen) {
          const fireAt = Math.max(blockStart, this.nextCyclicSample);
          this.fireOneShot(fireAt);
          if (this.fireMode === "burst") {
            this.burstRemaining--;
            if (this.burstRemaining <= 0) break;
          }
        } else {
          this.burstRemaining = 0;
          break;
        }
      }
    }

    // 3. Dispatch ONLY events due in this exact audio quantum.
    this.dispatchDueEvents(blockStart, blockEnd, frames);
    this.sampleClock = blockEnd;

    if (!this.activeSlot && this.drainingSlots.length === 0) {
      outL.fill(0);
      if (outR) outR.fill(0);
      return true;
    }

    const t0 = nowMs();

    // Select zero-alloc scratch buffers matching exact frame count.
    if (frames > this.activeL256.length) {
      this.activeL256 = new Float32Array(frames);
      this.activeR256 = new Float32Array(frames);
      this.drainL256 = new Float32Array(frames);
      this.drainR256 = new Float32Array(frames);
      this.monoScratchR256 = new Float32Array(frames);
    }
    const actL = frames === 128 ? this.activeL128 : this.activeL256.subarray(0, frames);
    const actR = frames === 128 ? this.activeR128 : this.activeR256.subarray(0, frames);
    const drnL = frames === 128 ? this.drainL128 : this.drainL256.subarray(0, frames);
    const drnR = frames === 128 ? this.drainR128 : this.drainR256.subarray(0, frames);
    const dstR = outR || (frames === 128 ? this.monoScratchR128 : this.monoScratchR256.subarray(0, frames));

    outL.fill(0);
    dstR.fill(0);

    // 4. Render active graph with optional 40 ms equal-power crossfade ramp-in.
    if (this.activeSlot) {
      const rc = this.renderGraphSlot(this.activeSlot, actL, actR);
      if (rc !== 0) {
        const err = this.runtime.lastError();
        outL.fill(0);
        if (outR) outR.fill(0);
        this.port.postMessage({
          type: "error",
          code: err.code || rc,
          message: `Audio DSP error: ${err.message}`,
        });
        return true;
      }

      if (this.activeSlot.fadeSamples > 0 && this.activeSlot.fadePos < this.activeSlot.fadeSamples) {
        const totalFade = this.activeSlot.fadeSamples;
        let pos = this.activeSlot.fadePos;
        for (let i = 0; i < frames; i++) {
          const g = pos < totalFade ? Math.sin(((pos + 1) / totalFade) * HALF_PI) : 1.0;
          outL[i] = actL[i] * g;
          dstR[i] = actR[i] * g;
          pos++;
        }
        this.activeSlot.fadePos = Math.min(totalFade, pos);
      } else {
        for (let i = 0; i < frames; i++) {
          outL[i] = actL[i];
          dstR[i] = actR[i];
        }
      }
    }

    // 5. Render draining tail graphs (no new triggers; expire at RMS < -72 dB or 2.0 s).
    const maxDrainSamples = Math.round(MAX_DRAIN_S * sr);
    const minDrainSamples = Math.round(MIN_DRAIN_S * sr);
    const safetyRampSamples = Math.round(0.03 * sr);
    const safetyRampStart = Math.max(0, maxDrainSamples - safetyRampSamples);

    for (let d = this.drainingSlots.length - 1; d >= 0; d--) {
      const slot = this.drainingSlots[d];
      const rc = this.renderGraphSlot(slot, drnL, drnR);
      if (rc !== 0) {
        slot.graph.destroy();
        this.drainingSlots.splice(d, 1);
        continue;
      }

      let energySq = 0.0;
      const baseSample = slot.drainSamples;
      for (let i = 0; i < frames; i++) {
        let g = 1.0;
        const sIdx = baseSample + i;
        if (sIdx >= safetyRampStart) {
          const rem = Math.max(0, maxDrainSamples - sIdx);
          g = rem / Math.max(1, safetyRampSamples);
        }
        const dl = drnL[i] * g;
        const dr = drnR[i] * g;
        outL[i] += dl;
        dstR[i] += dr;
        energySq += dl * dl + dr * dr;
      }

      slot.drainSamples += frames;
      const rmsSq = energySq / Math.max(1, frames * 2);
      if (rmsSq < DRAIN_SILENCE_RMS_SQ) {
        slot.silentBlocks++;
      } else {
        slot.silentBlocks = 0;
      }

      if (
        (slot.silentBlocks >= DRAIN_SILENCE_BLOCKS && slot.drainSamples >= minDrainSamples) ||
        slot.drainSamples >= maxDrainSamples
      ) {
        slot.graph.destroy();
        this.drainingSlots.splice(d, 1);
      }
    }

    const elapsedMs = nowMs() - t0;

    // 6. Apply master volume, mute, safety soft-clip, and telemetry metering.
    const gain = this.muted ? 0.0 : this.masterGain;
    const hasOverlap = this.drainingSlots.length > 0;
    for (let i = 0; i < frames; i++) {
      const rawL = outL[i];
      const rawR = dstR[i];
      const absRaw = Math.abs(rawL) > Math.abs(rawR) ? Math.abs(rawL) : Math.abs(rawR);
      if (absRaw > this.rawPeak) this.rawPeak = absRaw;

      let l = rawL * gain;
      let r = rawR * gain;
      if (hasOverlap || gain > 1.0 || Math.abs(l) > 0.99 || Math.abs(r) > 0.99) {
        l = Math.tanh(l);
        r = Math.tanh(r);
      }
      outL[i] = l;
      if (outR) outR[i] = r;

      const al = Math.abs(l);
      const ar = Math.abs(r);
      if (al > this.peakL) this.peakL = al;
      if (ar > this.peakR) this.peakR = ar;
      this.sumSqL += l * l;
      this.sumSqR += r * r;
    }

    this.sampleAccum += frames;
    this.blocksSinceTelemetry++;
    this.accumRenderMs += elapsedMs;

    // 7. Post compact ~20 Hz telemetry (every 18 blocks @ 48 kHz / 128 frames).
    if (this.blocksSinceTelemetry >= 18) {
      const avgMs = this.accumRenderMs / this.blocksSinceTelemetry;
      const budgetMs = (frames / sr) * 1000.0;
      const rmsL = Math.sqrt(this.sumSqL / Math.max(1, this.sampleAccum));
      const rmsR = Math.sqrt(this.sumSqR / Math.max(1, this.sampleAccum));

      let estimatedSplDb = 32.0;
      if (this.rawPeak > 1e-5) {
        const linearSpl = this.currentMicSplDb + 20.0 * Math.log10(this.rawPeak);
        if (this.rawPeak > 0.78 && this.cachedTelemetryPeakSpl > linearSpl) {
          const blend = clampNumber((this.rawPeak - 0.78) / 0.12, 0.0, 1.0, 0.0);
          estimatedSplDb = linearSpl + (this.cachedTelemetryPeakSpl - linearSpl) * blend;
        } else {
          estimatedSplDb = linearSpl;
        }
      }

      this.port.postMessage({
        type: "telemetry",
        peakL: this.peakL,
        peakR: this.peakR,
        rmsL,
        rmsR,
        estimatedSplDb,
        cpuPct: (avgMs / budgetMs) * 100.0,
        activeGraphs: (this.activeSlot ? 1 : 0) + this.drainingSlots.length,
        o2Fraction: this.o2Fraction,
        motorNorm: this.motorNorm,
        barrelSpinRpm: this.getBarrelSpinRpm(),
      });

      this.blocksSinceTelemetry = 0;
      this.accumRenderMs = 0;
      this.peakL = 0;
      this.peakR = 0;
      this.rawPeak = 0;
      this.sumSqL = 0;
      this.sumSqR = 0;
      this.sampleAccum = 0;
    }

    return true;
  }
}

registerProcessor("physfx-firearm-processor", PhysfxFirearmProcessor);
