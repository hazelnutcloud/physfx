/**
 * Real-Time WebAudio `AudioWorkletProcessor` running `physfx_ffi.wasm` directly inside
 * the browser's dedicated audio rendering thread with zero hot-path allocations.
 */

import {
  PHYSFX_FORMAT_AUTO,
  computeStemCalibrationScale,
  instantiatePhysfxWasm,
} from "./physfx-wasm.js";

function nowMs() {
  return typeof performance !== "undefined" && typeof performance.now === "function"
    ? performance.now()
    : Date.now();
}

class PhysfxAudioWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.runtime = null;
    this.graph = null;
    this.meta = null;
    this.patchObj = null;
    this.activeOutputIndex = 0;
    this.activeOutputName = "main";
    this.stemScale = 1.0;
    this.stemIsPressure = false;
    this.masterGain = 0.85;
    this.muted = false;
    this.playing = true;

    // Remember user's active live RTPC tweaks so `replay` (`reset()`) preserves them!
    this.macroOverrides = new Map();
    this.nodeParamOverrides = new Map();

    // Pre-allocated fallback right buffer for mono AudioContext destinations (zero GC in process()).
    this.monoScratchR = new Float32Array(128);

    // Rolling audio-thread telemetry (~20 Hz messages to main thread).
    this.blocksSinceTelemetry = 0;
    this.accumRenderMs = 0;
    this.peakL = 0;
    this.peakR = 0;
    this.sumSqL = 0;
    this.sumSqR = 0;
    this.sampleAccum = 0;

    this.port.onmessage = (event) => this.handleMessage(event.data);
  }

  handleMessage(msg) {
    if (!msg || typeof msg !== "object") return;
    try {
      switch (msg.type) {
        case "initWasm": {
          this.runtime = instantiatePhysfxWasm(msg.wasmBytes);
          this.port.postMessage({
            type: "wasmReady",
            sampleRate,
          });
          break;
        }
        case "compile": {
          if (!this.runtime) {
            throw new Error("WASM runtime not initialized yet");
          }
          const nextGraph = this.runtime.createGraph(msg.patchText, {
            sampleRateOverride: Math.round(sampleRate),
            maxBlockSize: 64,
            seedOverride: msg.seedOverride ?? null,
            variationIndex: msg.variationIndex ?? 0,
            applyJitter: Boolean(msg.applyJitter),
            format: PHYSFX_FORMAT_AUTO,
          });
          const nextMeta = nextGraph.inspect();

          // Swap cleanly and destroy old graph.
          if (this.graph) {
            this.graph.destroy();
          }
          this.graph = nextGraph;
          this.meta = nextMeta;
          this.patchObj = msg.patchObj || null;
          this.macroOverrides.clear();
          this.nodeParamOverrides.clear();
          this.activeOutputIndex = nextMeta.mainOutputIndex;
          this.activeOutputName = "main";
          this.updateStemCalibration();
          this.playing = msg.autoPlay !== false;

          this.port.postMessage({
            type: "compiled",
            requestId: msg.requestId,
            meta: nextMeta,
          });
          break;
        }
        case "setMacro": {
          if (!this.graph) return;
          this.graph.setMacro(msg.slot, msg.value);
          this.macroOverrides.set(msg.slot, msg.value);
          break;
        }
        case "setNodeParam": {
          if (!this.graph) return;
          this.graph.setNodeParam(msg.handle, msg.value);
          this.nodeParamOverrides.set(msg.handle, msg.value);
          break;
        }
        case "triggerEvent": {
          if (!this.graph) return;
          this.graph.triggerEvent(
            msg.nodeIndex,
            msg.sampleOffset ?? 0,
            msg.velocity ?? 1.0,
            msg.tag ?? 0
          );
          this.playing = true;
          break;
        }
        case "replay": {
          if (!this.graph) return;
          this.graph.reset();
          // Re-apply active user RTPC sliders so tweaks persist cleanly across replays.
          for (const [slot, val] of this.macroOverrides.entries()) {
            try {
              this.graph.setMacro(slot, val);
            } catch (_) {
              // Ignore if out of range after patch change.
            }
          }
          for (const [handle, val] of this.nodeParamOverrides.entries()) {
            try {
              this.graph.setNodeParam(handle, val);
            } catch (_) {
              // Ignore if out of range.
            }
          }
          this.playing = true;
          break;
        }
        case "setOutput": {
          if (!this.meta) return;
          const out = this.meta.outputs.find((o) => o.index === msg.outputIndex);
          if (out) {
            this.activeOutputIndex = out.index;
            this.activeOutputName = out.name;
            this.updateStemCalibration();
          }
          break;
        }
        case "setMasterGain": {
          this.masterGain = Math.max(0.0, Math.min(4.0, Number(msg.gain) || 0.0));
          break;
        }
        case "setMuted": {
          this.muted = Boolean(msg.muted);
          break;
        }
        case "setPlaying": {
          this.playing = Boolean(msg.playing);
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

  updateStemCalibration() {
    const cal = computeStemCalibrationScale(this.patchObj, this.activeOutputName);
    this.stemScale = cal.scale;
    this.stemIsPressure = cal.isPressureStem;
    this.port.postMessage({
      type: "stemCalibration",
      outputName: this.activeOutputName,
      isPressureStem: cal.isPressureStem,
      micSplDb: cal.micSplDb,
    });
  }

  process(_inputs, outputs) {
    const outBus = outputs[0];
    if (!outBus || outBus.length === 0) return true;
    const outL = outBus[0];
    const outR = outBus.length > 1 ? outBus[1] : null;
    const frames = outL.length;

    if (!this.graph || !this.playing) {
      outL.fill(0);
      if (outR) outR.fill(0);
      return true;
    }

    const t0 = nowMs();
    let dstR = outR;
    if (!dstR) {
      if (this.monoScratchR.length < frames) {
        this.monoScratchR = new Float32Array(frames);
      }
      dstR = this.monoScratchR.subarray(0, frames);
    }
    const res = this.graph.renderOutputStereoPlanar(
      this.activeOutputIndex,
      outL,
      dstR,
      this.stemScale,
      this.stemIsPressure
    );
    const elapsedMs = nowMs() - t0;

    if (typeof res === "number" && res !== 0) {
      const err = this.runtime.lastError();
      outL.fill(0);
      if (outR) outR.fill(0);
      this.playing = false;
      this.port.postMessage({
        type: "error",
        code: err.code || res,
        message: `Audio thread stopped: ${err.message}`,
      });
      return true;
    }

    const gain = this.muted ? 0.0 : this.masterGain;
    const applySoftLimit = gain > 1.0;
    for (let i = 0; i < frames; i++) {
      let l = outL[i] * gain;
      let r = dstR[i] * gain;
      if (applySoftLimit) {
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

    // Emit live telemetry at ~20 Hz (every ~18 blocks at 48kHz / 128 frames).
    if (this.blocksSinceTelemetry >= 18) {
      const avgMs = this.accumRenderMs / this.blocksSinceTelemetry;
      const budgetMs = (frames / sampleRate) * 1000;
      const rmsL = Math.sqrt(this.sumSqL / Math.max(1, this.sampleAccum));
      const rmsR = Math.sqrt(this.sumSqR / Math.max(1, this.sampleAccum));
      const cursor = Number(this.runtime.ex.physfx_graph_sample_cursor(this.graph.ptr));

      this.port.postMessage({
        type: "telemetry",
        peakL: this.peakL,
        peakR: this.peakR,
        rmsL,
        rmsR,
        avgRenderUs: avgMs * 1000,
        cpuPct: (avgMs / budgetMs) * 100,
        sampleCursor: cursor,
        timeS: cursor / sampleRate,
      });

      this.blocksSinceTelemetry = 0;
      this.accumRenderMs = 0;
      this.peakL = 0;
      this.peakR = 0;
      this.sumSqL = 0;
      this.sumSqR = 0;
      this.sampleAccum = 0;
    }

    return true;
  }
}

registerProcessor("physfx-processor", PhysfxAudioWorkletProcessor);
