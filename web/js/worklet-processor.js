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
  getFloorSurfaceById,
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

    // Full 30+1 M4A1 fire-control & suppressor O2 state machine.
    this.magCapacity = 30;
    this.magRounds = 30;
    this.chambered = true;
    this.magInserted = true;
    this.boltLockedOpen = false;
    this.dustCoverOpen = false;
    this.fireMode = "semi";
    this.triggerHeld = false;
    this.burstRemaining = 0;
    this.nextCyclicSample = 0;
    this.actionLock = null;
    this.o2Fraction = 1.0;
    this.shotCounter = 0;
    this.casingIdCounter = 0;

    // Cached peak SPL ceiling for realistic meter calibration under brickwall limiting.
    this.cachedTelemetryPeakSpl = computeBallisticTelemetry(this.tuneState).estimatedPeakSplDb;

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
    return {
      hammerFallMs: k?.hammerFallMs ?? 2.2,
      boltUnlockMs: k?.boltUnlockMs ?? 8.5,
      boltRearBottomMs: k?.boltRearBottomMs ?? 36.0,
      bufferTwangDelayMs: k?.bufferTwangDelayMs ?? 37.5,
      brassEjectDelayMs: k?.brassEjectDelayMs ?? 42.0,
      boltLockOpenMs: k?.boltLockOpenMs ?? 54.0,
      boltLockupMs: k?.boltLockupMs ?? 68.0,
    };
  }

  syncProfileCache(profile) {
    if (!profile || typeof profile !== "object") return;
    this.profile = profile;
    this.magCapacity = profile.magCapacity ?? 30;
    const o = profile.suppressorO2;
    this.o2RecoveryTauS = o?.recoveryTauS ?? 15.0;
    this.o2DepleteRetain = o?.depleteRetain ?? 0.15;
    this.o2FloorFraction = o?.floorFraction ?? 0.05;
    this.o2FrpThreshold = o?.frpThreshold ?? 0.45;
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
        magOut: t?.emptyReloadMs?.magOut ?? 46,
        magIn: t?.emptyReloadMs?.magIn ?? 668,
        magSeat: t?.emptyReloadMs?.magSeat ?? 732,
        boltRelease: t?.emptyReloadMs?.boltRelease ?? 1120,
        boltHome: t?.emptyReloadMs?.boltHome ?? 1154,
        rackPull: t?.emptyReloadMs?.rackPull ?? 1120,
        rackHammerCock: t?.emptyReloadMs?.rackHammerCock ?? 1166,
        rackRear: t?.emptyReloadMs?.rackRear ?? 1290,
        rackRelease: t?.emptyReloadMs?.rackRelease ?? 1415,
        complete: t?.emptyReloadMs?.complete ?? 1720,
      },
      tacticalReloadMs: {
        magRelease: t?.tacticalReloadMs?.magRelease ?? 0,
        magOut: t?.tacticalReloadMs?.magOut ?? 46,
        magIn: t?.tacticalReloadMs?.magIn ?? 708,
        magSeat: t?.tacticalReloadMs?.magSeat ?? 772,
        complete: t?.tacticalReloadMs?.complete ?? 1360,
      },
      rackBoltMs: {
        pullStart: t?.rackBoltMs?.pullStart ?? 0,
        hammerCock: t?.rackBoltMs?.hammerCock ?? 46,
        pullRear: t?.rackBoltMs?.pullRear ?? 170,
        releaseForward: t?.rackBoltMs?.releaseForward ?? 295,
        complete: t?.rackBoltMs?.complete ?? 420,
      },
      boltReleaseMs: {
        paddleSlap: t?.boltReleaseMs?.paddleSlap ?? 0,
        boltHome: t?.boltReleaseMs?.boltHome ?? 34,
        complete: t?.boltReleaseMs?.complete ?? 180,
      },
      magEjectMs: {
        magRelease: t?.magEjectMs?.magRelease ?? 0,
        magOut: t?.magEjectMs?.magOut ?? 46,
        magInsertSeat: t?.magEjectMs?.magInsertSeat ?? 64,
        complete: t?.magEjectMs?.complete ?? 280,
      },
    };
  }

  /**
   * Schedules subtle, irregular physical modal micro-chatter taps connecting charging-handle
   * pull to rear stop (buffer coils compressing + carrier lugs riding rails — ZERO white noise).
   */
  scheduleRackPullChatter(pullStartSample, hammerCockMs, rearMs, twangAmt) {
    const twangDrive = twangAmt > 0.01 ? 0.45 + 0.55 * twangAmt : 0.0;
    const chatterOffsetsMs = [21, hammerCockMs, 82, 117, 146];
    const chatterSeVel = [0.14, 0.34, 0.13, 0.17, 0.2];
    const chatterBoVel = [0.1, 0.24, 0.11, 0.14, 0.18];
    const chatterBuVel = [0.14, 0.22, 0.16, 0.2, 0.24];
    for (let i = 0; i < chatterOffsetsMs.length; i++) {
      const ms = chatterOffsetsMs[i];
      if (ms >= rearMs - 14) continue;
      const s = pullStartSample + this.msToSamples(ms);
      this.scheduleEvent({
        sample: s,
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: chatterSeVel[i],
      });
      this.scheduleEvent({
        sample: s + this.msToSamples(1.8),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: chatterBoVel[i],
      });
      if (twangDrive > 0.0) {
        this.scheduleEvent({
          sample: s + this.msToSamples(3.0),
          priority: PRIO_MECH,
          nodeId: "buffer_exciter",
          velocity: chatterBuVel[i] * twangDrive,
        });
      }
    }
  }

  /**
   * Schedules the authoritative 2-stage M4A1 forged-steel BCG battery slam ("KA-CHAK!"):
   * barrel-extension impact at `homeSample` + distinct 7-lug cam-lock snap at `+9.5 ms` +
   * unmistakable tight AR-15 buffer-tube coil spring settle.
   */
  scheduleBoltBatterySlam(homeSample, twangAmt, actionCode = ACTION_NONE, fxKind = null, fxStrA = null, fxStrB = null) {
    const twangDrive = twangAmt > 0.01 ? 0.45 + 0.55 * twangAmt : 0.0;
    // Stage A ("KA-"): Heavy forged-steel bolt face hits barrel extension + aluminum upper coupling.
    this.scheduleEvent({
      sample: homeSample,
      priority: PRIO_STATE,
      nodeId: "bolt_exciter",
      velocity: 0.94,
      actionCode,
      fxKind,
      fxStrA,
      fxStrB,
    });
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(1.2),
      priority: PRIO_MECH,
      nodeId: "mag_exciter",
      velocity: 0.28,
    });
    // Stage B ("-CHAK!" at +9.5 ms): Carrier seats flush & 7 rotating lugs cam-lock tight.
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(9.5),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.64,
    });
    this.scheduleEvent({
      sample: homeSample + this.msToSamples(9.5),
      priority: PRIO_MECH,
      nodeId: "sear_exciter",
      velocity: 0.86,
    });
    // Cheek-weld AR-15 helical buffer spring settle (primary + recoil-coil secondary excitation).
    if (twangDrive > 0.0) {
      this.scheduleEvent({
        sample: homeSample + this.msToSamples(5.0),
        priority: PRIO_MECH,
        nodeId: "buffer_exciter",
        velocity: 0.78 * twangDrive,
      });
      this.scheduleEvent({
        sample: homeSample + this.msToSamples(13.0),
        priority: PRIO_MECH,
        nodeId: "buffer_exciter",
        velocity: 0.38 * twangDrive,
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
      weaponId: this.tuneState.weaponId || "m4a1",
      fireMode: this.fireMode,
      magRounds: this.magRounds,
      magCapacity: this.magCapacity,
      chambered: this.chambered,
      magInserted: this.magInserted,
      boltLockedOpen: this.boltLockedOpen,
      dustCoverOpen: this.dustCoverOpen,
      actionLock: this.actionLock,
      isReloading:
        this.actionLock === "reloading_empty" || this.actionLock === "reloading_tactical",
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
    this.cachedTelemetryPeakSpl = computeBallisticTelemetry(tuneState).estimatedPeakSplDb;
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
            this.syncProfileCache(msg.profile);
            this.magRounds = this.magCapacity;
            this.tuneState = DEFAULT_TUNE_STATE(msg.profile);
            this.fireMode = this.tuneState.fireMode;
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
          if (msg.profile && typeof msg.profile === "object") {
            this.syncProfileCache(msg.profile);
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

          if (msg.tuneState && typeof msg.tuneState === "object") {
            this.mergeTuneState(msg.tuneState);
          }
          this.applyLiveMacrosToSlot(nextSlot, this.tuneState);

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
          if (
            nextMode === "safe" ||
            nextMode === "semi" ||
            nextMode === "burst" ||
            nextMode === "auto"
          ) {
            if (nextMode !== this.fireMode) {
              this.fireMode = nextMode;
              this.tuneState.fireMode = nextMode;
              this.burstRemaining = 0;
              this.scheduleEvent({
                sample: this.sampleClock,
                priority: PRIO_MECH,
                nodeId: "sear_exciter",
                velocity: 0.48,
              });
              this.scheduleEvent({
                sample: this.sampleClock + this.msToSamples(3.5),
                priority: PRIO_MECH,
                nodeId: "sear_exciter",
                velocity: 0.2,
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
          this.triggerHeld = false;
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
    if (
      patch.fireMode === "safe" ||
      patch.fireMode === "semi" ||
      patch.fireMode === "burst" ||
      patch.fireMode === "auto"
    ) {
      this.fireMode = patch.fireMode;
    }
  }

  handleTriggerDown() {
    if (this.triggerHeld) return;
    this.triggerHeld = true;
    if (this.actionLock !== null) return;
    if (this.fireMode === "burst" && this.burstRemaining > 0) return;

    if (this.fireMode === "safe") {
      this.scheduleEvent({
        sample: this.sampleClock,
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.3,
      });
      this.port.postMessage({
        type: "fxEvent",
        kind: "blockedTrigger",
        fireMode: "safe",
      });
      return;
    }

    if (this.boltLockedOpen) {
      this.scheduleEvent({
        sample: this.sampleClock,
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.34,
      });
      this.port.postMessage({
        type: "fxEvent",
        kind: "dryFire",
        reason: "bolt_locked",
      });
      return;
    }

    if (!this.chambered) {
      this.scheduleEvent({
        sample: this.sampleClock,
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.96,
      });
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(1.8),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.56,
      });
      this.scheduleEvent({
        sample: this.sampleClock + this.msToSamples(3.5),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.18,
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
    const twangAmt = clampNumber(this.tuneState.bufferTwang, 0.0, 1.0, 0.65);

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

    // 4. Gas-key unlock & rearward bolt impulse.
    this.scheduleEvent({
      sample: atSample + this.msToSamples(kin.boltUnlockMs),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.34 * velJitter,
    });

    // 5. BCG + buffer weight bottom-out + subtle damped AR-15 buffer spring sproing.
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

    // 6. Eject spent 5.56mm brass casing -> physics-integrated floor bounce sequence.
    const ejectSample = atSample + this.msToSamples(kin.brassEjectDelayMs);
    this.scheduleBrassBounces(ejectSample, casingId);

    // 7. Feed next round OR engage bolt-lock-open on empty magazine.
    if (this.magInserted && this.magRounds > 0) {
      this.magRounds -= 1;
      this.chambered = true;
      this.scheduleEvent({
        sample: atSample + this.msToSamples(kin.boltLockupMs),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.88 * velJitter,
      });
      if (twangAmt > 0.01) {
        this.scheduleEvent({
          sample: atSample + this.msToSamples(kin.boltLockupMs + 1.5),
          priority: PRIO_MECH,
          nodeId: "buffer_exciter",
          velocity: 0.36 * twangAmt * velJitter,
        });
      }
    } else if (this.magInserted && this.magRounds === 0) {
      // Empty magazine follower engages bolt catch: distinct damped steel lock-open signature.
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
      // Single chambered round fired with no magazine inserted: bolt closes on empty chamber.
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

    // 8. Compute next cyclic shot timestamp with deterministic ±2.5% mechanical RPM jitter.
    const rpm = clampNumber(this.tuneState.rpm, 600, 1050, 800);
    const jitterPct = this.profile?.cyclicJitterPct ?? 0.025;
    const periodS = (60.0 / rpm) * (1.0 + this.nextRandSigned() * jitterPct);
    this.nextCyclicSample = atSample + Math.max(1, Math.round(periodS * sr));

    // 9. Notify main thread (3D recoil, muzzle VFX, brass spawn, HUD counters).
    this.port.postMessage({
      type: "fxEvent",
      kind: "shot",
      shotNumber: this.shotCounter,
      casingId,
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

  scheduleBrassBounces(ejectSample, casingId) {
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
    const bounceCount =
      surface.id === "dirt"
        ? minB
        : Math.min(maxB, minB + Math.floor(this.nextRand() * (maxB - minB + 1)));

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

  handleReload() {
    if (this.actionLock !== null) return;
    if (this.magInserted && this.magRounds >= this.magCapacity && this.chambered) {
      return;
    }

    this.burstRemaining = 0;
    const tl = this.getTimelines();
    const twangAmt = clampNumber(this.tuneState.bufferTwang, 0.0, 1.0, 0.65);
    const t0 = this.sampleClock;

    const isEmptyReload = !this.chambered || this.boltLockedOpen;

    if (isEmptyReload) {
      const m = tl.emptyReloadMs;
      this.actionLock = "reloading_empty";
      this.postWeaponState();

      // Stage 1: Crisp steel mag-release button push + mag catch unhook.
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease),
        priority: PRIO_STATE,
        nodeId: "sear_exciter",
        velocity: 0.72,
        fxKind: "reloadStage",
        fxStrA: "empty",
        fxStrB: "mag_release",
      });
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magRelease + 2.2),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.2,
        });
        // Initial magwell break-free rattle before clearing lip.
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magRelease + 22),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.34,
        });
      }

      // Stage 2: Hollow aluminum STANAG mag clears magwell + decaying clearance rattles (+46/+72/+94 ms).
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: this.magInserted ? 0.5 : 0.14,
        actionCode: ACTION_RELOAD_MAG_OUT,
        fxKind: "reloadStage",
        fxStrA: "empty",
        fxStrB: "mag_out",
      });
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 2),
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.18,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 26),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.24,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 48),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.14,
        });
      }

      // Stage 3: Fresh loaded STANAG mag guides smoothly into beveled magwell (+0/+21/+41 ms).
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: 0.42,
        actionCode: ACTION_RELOAD_MAG_IN,
        fxKind: "reloadStage",
        fxStrA: "empty",
        fxStrB: "mag_in",
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 3.0),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.24,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 21),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.2,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 22.5),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.12,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 41),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.17,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 42),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.14,
      });

      // Stage 4: Decisive heavy hollow loaded-mag seat ("CHUCK!") + BCG underside knock + delayed steel catch snap (+10.5 ms "-tik!").
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: 1.05,
        fxKind: "reloadStage",
        fxStrA: "empty",
        fxStrB: "mag_seat",
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 1.5),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.46,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 10.5),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.86,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 12.0),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.24,
      });

      // Stage 5: Slap ping-pong bolt release ("SLAP — k-KA-CHAK!") OR rack charging handle ("tk-chatter-CHIK — k-KA-CHAK!").
      if (this.boltLockedOpen) {
        // Real hollow aluminum upper-receiver palm thump + crisp ping-pong paddle slap.
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.boltRelease),
          priority: PRIO_STATE,
          nodeId: "sear_exciter",
          velocity: 0.86,
          fxKind: "reloadStage",
          fxStrA: "empty",
          fxStrB: "bolt_release",
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.boltRelease + 1.2),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.48,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.boltRelease + 2.5),
          priority: PRIO_MECH,
          nodeId: "bolt_exciter",
          velocity: 0.24,
        });
        // Distinct top-round feed-lip strip tick ("k-") 12 ms before battery impact.
        const feedTickMs = Math.max(m.boltRelease + 12, m.boltHome - 12);
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.22,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs + 1.5),
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.26,
        });
        this.scheduleBoltBatterySlam(
          t0 + this.msToSamples(m.boltHome),
          twangAmt,
          ACTION_RELOAD_BOLT_RELEASE
        );
      } else {
        // Closed-bolt empty reload: latch unclip -> rail/spring micro-chatter -> bright rear stop "CHIK!" -> heavy forward slam "KA-CHAK!".
        const pullStartSample = t0 + this.msToSamples(m.rackPull);
        this.scheduleEvent({
          sample: pullStartSample,
          priority: PRIO_STATE,
          nodeId: "sear_exciter",
          velocity: 0.68,
          fxKind: "reloadStage",
          fxStrA: "empty",
          fxStrB: "rack_pull",
        });
        this.scheduleEvent({
          sample: pullStartSample + this.msToSamples(2.0),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.18,
        });
        this.scheduleRackPullChatter(
          pullStartSample,
          m.rackHammerCock - m.rackPull,
          m.rackRear - m.rackPull,
          twangAmt
        );
        // Tighter, brighter rear buffer stop ("CHIK!").
        const rearSample = t0 + this.msToSamples(m.rackRear);
        this.scheduleEvent({
          sample: rearSample,
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.78,
        });
        this.scheduleEvent({
          sample: rearSample + this.msToSamples(1.2),
          priority: PRIO_MECH,
          nodeId: "bolt_exciter",
          velocity: 0.66,
        });
        this.scheduleEvent({
          sample: rearSample + this.msToSamples(7.5),
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.42,
        });
        this.scheduleEvent({
          sample: rearSample + this.msToSamples(7.5),
          priority: PRIO_MECH,
          nodeId: "bolt_exciter",
          velocity: 0.26,
        });
        if (twangAmt > 0.01) {
          this.scheduleEvent({
            sample: rearSample + this.msToSamples(4.0),
            priority: PRIO_MECH,
            nodeId: "buffer_exciter",
            velocity: 0.42 * twangAmt,
          });
        }
        // Subtle forward coil-zip & top-round feed-lip strip leading into heavy "KA-CHAK!".
        const zipMs = Math.max(m.rackRear + 28, m.rackRelease - 30);
        if (twangAmt > 0.01) {
          this.scheduleEvent({
            sample: t0 + this.msToSamples(zipMs),
            priority: PRIO_MECH,
            nodeId: "buffer_exciter",
            velocity: 0.24 * twangAmt,
          });
        }
        this.scheduleEvent({
          sample: t0 + this.msToSamples(zipMs + 2),
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.16,
        });
        const feedTickMs = Math.max(m.rackRear + 36, m.rackRelease - 12);
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.2,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs + 1.5),
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.26,
        });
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

      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease),
        priority: PRIO_STATE,
        nodeId: "sear_exciter",
        velocity: 0.7,
        fxKind: "reloadStage",
        fxStrA: "tactical",
        fxStrB: "mag_release",
      });
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magRelease + 2.2),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.18,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magRelease + 22),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.34,
        });
      }
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: this.magInserted ? 0.48 : 0.14,
        actionCode: ACTION_RELOAD_MAG_OUT,
        fxKind: "reloadStage",
        fxStrA: "tactical",
        fxStrB: "mag_out",
      });
      if (this.magInserted) {
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 2),
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.16,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 26),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.22,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(m.magOut + 48),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.13,
        });
      }
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: 0.42,
        actionCode: ACTION_RELOAD_MAG_IN,
        fxKind: "reloadStage",
        fxStrA: "tactical",
        fxStrB: "mag_in",
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 3.0),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.22,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 21),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.19,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 22.5),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.12,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 41),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.17,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magIn + 42),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.14,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: 1.04,
        fxKind: "reloadStage",
        fxStrA: "tactical",
        fxStrB: "mag_seat",
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 1.5),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.44,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 10.5),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.84,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magSeat + 12.0),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.22,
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
    if (this.actionLock !== null) return;
    this.burstRemaining = 0;
    this.actionLock = "racking";
    this.dustCoverOpen = true;
    this.postWeaponState();

    const m = this.getTimelines().rackBoltMs;
    const twangAmt = clampNumber(this.tuneState.bufferTwang, 0.0, 1.0, 0.65);
    const t0 = this.sampleClock;

    // 1. Charging handle latch unclip click + handle tap.
    const pullStartSample = t0 + this.msToSamples(m.pullStart);
    this.scheduleEvent({
      sample: pullStartSample,
      priority: PRIO_STATE,
      nodeId: "sear_exciter",
      velocity: 0.68,
      fxKind: "rackBolt",
      fxStrA: "pull",
    });
    this.scheduleEvent({
      sample: pullStartSample + this.msToSamples(2.0),
      priority: PRIO_MECH,
      nodeId: "mag_exciter",
      velocity: 0.18,
    });
    // 2. Irregular physical rail/spring micro-chatter + hammer-cock tick connecting pull -> rear stop.
    this.scheduleRackPullChatter(
      pullStartSample,
      m.hammerCock - m.pullStart,
      m.pullRear - m.pullStart,
      twangAmt
    );
    // 3. Tighter, brighter rear buffer stop ("CHIK!") (+ eject live round if chambered).
    const rearSample = t0 + this.msToSamples(m.pullRear);
    this.scheduleEvent({
      sample: rearSample,
      priority: PRIO_STATE,
      nodeId: "sear_exciter",
      velocity: 0.8,
      actionCode: ACTION_RACK_REAR,
      fxKind: "rackBolt",
      fxStrA: "rear",
    });
    this.scheduleEvent({
      sample: rearSample + this.msToSamples(1.2),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.68,
    });
    this.scheduleEvent({
      sample: rearSample + this.msToSamples(7.5),
      priority: PRIO_MECH,
      nodeId: "sear_exciter",
      velocity: 0.44,
    });
    this.scheduleEvent({
      sample: rearSample + this.msToSamples(7.5),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.26,
    });
    if (twangAmt > 0.01) {
      this.scheduleEvent({
        sample: rearSample + this.msToSamples(4.0),
        priority: PRIO_MECH,
        nodeId: "buffer_exciter",
        velocity: 0.44 * twangAmt,
      });
    }

    // 4. Forward spring-release zip & optional top-round feed-lip strip tick.
    const zipMs = Math.max(m.pullRear + 28, m.releaseForward - 30);
    if (twangAmt > 0.01) {
      this.scheduleEvent({
        sample: t0 + this.msToSamples(zipMs),
        priority: PRIO_MECH,
        nodeId: "buffer_exciter",
        velocity: 0.24 * twangAmt,
      });
    }
    this.scheduleEvent({
      sample: t0 + this.msToSamples(zipMs + 2),
      priority: PRIO_MECH,
      nodeId: "sear_exciter",
      velocity: 0.16,
    });
    if (this.magInserted && this.magRounds > 0) {
      const feedTickMs = Math.max(m.pullRear + 36, m.releaseForward - 12);
      this.scheduleEvent({
        sample: t0 + this.msToSamples(feedTickMs),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.2,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(feedTickMs + 1.5),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.26,
      });
    }

    // 5. Heavy 2-stage forged-steel forward BCG slam ("KA-CHAK!") + +9.5 ms 7-lug lockup + buffer spring settle.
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
    this.actionLock = "bolt_release";
    const wasLocked = this.boltLockedOpen;
    this.postWeaponState();

    const m = this.getTimelines().boltReleaseMs;
    const twangAmt = clampNumber(this.tuneState.bufferTwang, 0.0, 1.0, 0.65);
    const t0 = this.sampleClock;

    // Crisp ping-pong bolt catch paddle slap + hollow aluminum upper-receiver palm thump.
    this.scheduleEvent({
      sample: t0 + this.msToSamples(m.paddleSlap),
      priority: PRIO_STATE,
      nodeId: "sear_exciter",
      velocity: 0.86,
      fxKind: "boltRelease",
      fxA: wasLocked ? 1 : 0,
    });
    this.scheduleEvent({
      sample: t0 + this.msToSamples(m.paddleSlap + 1.2),
      priority: PRIO_MECH,
      nodeId: "mag_exciter",
      velocity: 0.48,
    });
    this.scheduleEvent({
      sample: t0 + this.msToSamples(m.paddleSlap + 2.5),
      priority: PRIO_MECH,
      nodeId: "bolt_exciter",
      velocity: 0.24,
    });

    if (wasLocked) {
      if (this.magInserted && this.magRounds > 0) {
        const feedTickMs = Math.max(m.paddleSlap + 12, m.boltHome - 12);
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs),
          priority: PRIO_MECH,
          nodeId: "mag_exciter",
          velocity: 0.22,
        });
        this.scheduleEvent({
          sample: t0 + this.msToSamples(feedTickMs + 1.5),
          priority: PRIO_MECH,
          nodeId: "sear_exciter",
          velocity: 0.26,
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
    this.actionLock = "mag_eject";
    this.postWeaponState();

    const m = this.getTimelines().magEjectMs;
    const t0 = this.sampleClock;

    if (this.magInserted) {
      // Ejecting magazine: mag-release steel click -> hollow aluminum magwell-clearance rattle taps.
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease),
        priority: PRIO_STATE,
        nodeId: "sear_exciter",
        velocity: 0.72,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 2.2),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.2,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 22),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.34,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: 0.5,
        actionCode: ACTION_MAG_EJECT_TOGGLE,
        fxKind: "magEject",
        fxStrA: "ejected",
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut + 2),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.18,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut + 26),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.24,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magOut + 48),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.14,
      });
    } else {
      // Inserting magazine: magwell lip + guide taps -> heavy hollow seat ("CHUCK!") -> delayed steel catch snap (+10.5 ms "-tik!").
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.42,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 3.0),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.24,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 21),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.2,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 22.5),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.12,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 41),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.17,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magRelease + 42),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.14,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat),
        priority: PRIO_STATE,
        nodeId: "mag_exciter",
        velocity: 1.05,
        actionCode: ACTION_MAG_EJECT_TOGGLE,
        fxKind: "magEject",
        fxStrA: "inserted",
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat + 1.5),
        priority: PRIO_MECH,
        nodeId: "bolt_exciter",
        velocity: 0.46,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat + 10.5),
        priority: PRIO_MECH,
        nodeId: "sear_exciter",
        velocity: 0.86,
      });
      this.scheduleEvent({
        sample: t0 + this.msToSamples(m.magInsertSeat + 12.0),
        priority: PRIO_MECH,
        nodeId: "mag_exciter",
        velocity: 0.24,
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
        } else if (this.magInserted && this.magRounds === 0) {
          this.boltLockedOpen = true;
          this.chambered = false;
        } else {
          this.boltLockedOpen = false;
          this.chambered = false;
        }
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

    // 2. Cyclic fire-control progression (auto while held; 3-rd burst commits remaining rounds).
    if (
      this.actionLock === null &&
      this.fireMode !== "safe" &&
      ((this.fireMode === "auto" && this.triggerHeld) ||
        (this.fireMode === "burst" && this.burstRemaining > 0))
    ) {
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
