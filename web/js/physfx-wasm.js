/**
 * Zero-dependency ES module wrapper around `physfx_ffi.wasm` (`wasm32-unknown-unknown`).
 *
 * Works identically in browser main threads, `AudioWorkletGlobalScope`, and Node.js
 * (uses pure-JS UTF-8 codecs so it never depends on `TextEncoder`/`TextDecoder`).
 *
 * Zero heap allocations on the audio hot path (`processBlock`, `readOutputBlock`,
 * `renderOutputStereoPlanar`, `renderStemMixStereoPlanar`, `setMacro`, `setNodeParam`,
 * `triggerEvent`).
 */

export const PHYSFX_FORMAT_AUTO = 0;
export const PHYSFX_FORMAT_JSON = 1;
export const PHYSFX_FORMAT_TOML = 2;

/** Pure-JS UTF-8 encoder (safe inside Safari/Chromium AudioWorkletGlobalScope). */
export function encodeUtf8(str) {
  const out = [];
  for (let i = 0; i < str.length; i++) {
    let cp = str.charCodeAt(i);
    if (cp >= 0xd800 && cp <= 0xdbff && i + 1 < str.length) {
      const lo = str.charCodeAt(i + 1);
      if (lo >= 0xdc00 && lo <= 0xdfff) {
        cp = 0x10000 + ((cp - 0xd800) << 10) + (lo - 0xdc00);
        i++;
      }
    }
    if (cp <= 0x7f) {
      out.push(cp);
    } else if (cp <= 0x7ff) {
      out.push(0xc0 | (cp >> 6), 0x80 | (cp & 0x3f));
    } else if (cp <= 0xffff) {
      out.push(0xe0 | (cp >> 12), 0x80 | ((cp >> 6) & 0x3f), 0x80 | (cp & 0x3f));
    } else {
      out.push(
        0xf0 | (cp >> 18),
        0x80 | ((cp >> 12) & 0x3f),
        0x80 | ((cp >> 6) & 0x3f),
        0x80 | (cp & 0x3f)
      );
    }
  }
  return new Uint8Array(out);
}

/** Pure-JS UTF-8 decoder (safe inside AudioWorkletGlobalScope). */
export function decodeUtf8(bytes) {
  let out = "";
  let i = 0;
  const len = bytes.length;
  while (i < len) {
    const b0 = bytes[i++];
    if (b0 < 0x80) {
      out += String.fromCharCode(b0);
    } else if ((b0 & 0xe0) === 0xc0 && i < len) {
      const b1 = bytes[i++];
      out += String.fromCharCode(((b0 & 0x1f) << 6) | (b1 & 0x3f));
    } else if ((b0 & 0xf0) === 0xe0 && i + 1 < len) {
      const b1 = bytes[i++];
      const b2 = bytes[i++];
      out += String.fromCharCode(((b0 & 0x0f) << 12) | ((b1 & 0x3f) << 6) | (b2 & 0x3f));
    } else if ((b0 & 0xf8) === 0xf0 && i + 2 < len) {
      const b1 = bytes[i++];
      const b2 = bytes[i++];
      const b3 = bytes[i++];
      let cp = ((b0 & 0x07) << 18) | ((b1 & 0x3f) << 12) | ((b2 & 0x3f) << 6) | (b3 & 0x3f);
      cp -= 0x10000;
      out += String.fromCharCode(0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
    } else {
      out += "\ufffd";
    }
  }
  return out;
}

/** Instantiates a standalone (or wasm-bindgen-compatible) `physfx_ffi.wasm` module. */
export function instantiatePhysfxWasm(wasmBytes) {
  const bytes = wasmBytes instanceof Uint8Array ? wasmBytes : new Uint8Array(wasmBytes);
  const mod = new WebAssembly.Module(bytes);
  const imports = {};
  for (const imp of WebAssembly.Module.imports(mod)) {
    if (!imports[imp.module]) {
      imports[imp.module] = {};
    }
    imports[imp.module][imp.name] = () => 0;
  }
  const instance = new WebAssembly.Instance(mod, imports);
  return new PhysfxWasmRuntime(instance.exports);
}

/** High-level wrapper over a single instantiated `physfx_ffi.wasm` linear memory space. */
export class PhysfxWasmRuntime {
  constructor(exports) {
    this.ex = exports;
    const abi = this.ex.physfx_abi_version();
    if (abi !== 2) {
      throw new Error(`Unsupported physfx ABI version: ${abi}`);
    }
  }

  readCString(ptr) {
    if (!ptr) return "";
    const mem = new Uint8Array(this.ex.memory.buffer);
    let end = ptr;
    while (end < mem.length && mem[end] !== 0) end++;
    return decodeUtf8(mem.subarray(ptr, end));
  }

  lastError() {
    const code = this.ex.physfx_last_error_code();
    const message = this.readCString(this.ex.physfx_last_error_message());
    return { code, message };
  }

  withCString(str, fn) {
    const encoded = encodeUtf8(str + "\0");
    const ptr = this.ex.physfx_alloc(encoded.length);
    if (!ptr) throw new Error("WASM physfx_alloc failed for C string");
    try {
      new Uint8Array(this.ex.memory.buffer, ptr, encoded.length).set(encoded);
      return fn(ptr);
    } finally {
      this.ex.physfx_free(ptr, encoded.length);
    }
  }

  readStringOut(queryFn, cap = 256) {
    const ptr = this.ex.physfx_alloc(cap);
    if (!ptr) throw new Error("WASM physfx_alloc failed for string buffer");
    try {
      const len = queryFn(ptr, cap);
      if (len < 0) {
        const err = this.lastError();
        throw new Error(`physfx string query failed (${err.code}): ${err.message}`);
      }
      const actual = Math.min(len, cap - 1);
      return decodeUtf8(new Uint8Array(this.ex.memory.buffer, ptr, actual));
    } finally {
      this.ex.physfx_free(ptr, cap);
    }
  }

  /**
   * Compiles a patch JSON/TOML string into a live [`PhysfxWasmGraph`] handle.
   */
  createGraph(patchText, options = {}) {
    const {
      sampleRateOverride = 0,
      maxBlockSize = 128,
      seedOverride = null,
      variationIndex = 0,
      applyJitter = false,
      format = PHYSFX_FORMAT_AUTO,
    } = options;

    const patchBytes = encodeUtf8(patchText);
    const patchPtr = this.ex.physfx_alloc(patchBytes.length);
    const outGraphPtr = this.ex.physfx_alloc(4);
    if (!patchPtr || !outGraphPtr) {
      if (patchPtr) this.ex.physfx_free(patchPtr, patchBytes.length);
      if (outGraphPtr) this.ex.physfx_free(outGraphPtr, 4);
      throw new Error("WASM allocation failed during graph compile");
    }

    try {
      new Uint8Array(this.ex.memory.buffer, patchPtr, patchBytes.length).set(patchBytes);
      const rc = this.ex.physfx_graph_create_ex(
        patchPtr,
        patchBytes.length,
        sampleRateOverride >>> 0,
        maxBlockSize >>> 0,
        seedOverride !== null ? BigInt(seedOverride) : 0n,
        seedOverride !== null ? 1 : 0,
        variationIndex >>> 0,
        applyJitter ? 1 : 0,
        format & 0xff,
        outGraphPtr
      );
      if (rc !== 0) {
        const err = this.lastError();
        const e = new Error(err.message || `Graph compilation failed with code ${rc}`);
        e.exitCode = rc;
        throw e;
      }
      const graphPtr = new Uint32Array(this.ex.memory.buffer, outGraphPtr, 1)[0];
      return new PhysfxWasmGraph(this, graphPtr);
    } finally {
      this.ex.physfx_free(patchPtr, patchBytes.length);
      this.ex.physfx_free(outGraphPtr, 4);
    }
  }
}

/** Live compiled `physfx` DSP graph inside WebAssembly linear memory. */
export class PhysfxWasmGraph {
  constructor(runtime, ptr) {
    this.rt = runtime;
    this.ex = runtime.ex;
    this.ptr = ptr;
    this.maxBlockSize = this.ex.physfx_graph_max_block_size(ptr);
    this.leftPtr = this.ex.physfx_alloc(this.maxBlockSize * 4);
    this.rightPtr = this.ex.physfx_alloc(this.maxBlockSize * 4);
    this.scratchF64Ptr = this.ex.physfx_alloc(16);
    this._cachedMemBuf = null;
    this._cachedLeftView = null;
    this._cachedRightView = null;
  }

  _ensureAudioViews() {
    const buf = this.ex.memory.buffer;
    if (this._cachedMemBuf !== buf) {
      this._cachedMemBuf = buf;
      this._cachedLeftView = new Float32Array(buf, this.leftPtr, this.maxBlockSize);
      this._cachedRightView = new Float32Array(buf, this.rightPtr, this.maxBlockSize);
    }
  }

  destroy() {
    if (!this.ptr) return;
    this.ex.physfx_graph_destroy(this.ptr);
    this.ptr = 0;
    if (this.leftPtr) {
      this.ex.physfx_free(this.leftPtr, this.maxBlockSize * 4);
      this.leftPtr = 0;
    }
    if (this.rightPtr) {
      this.ex.physfx_free(this.rightPtr, this.maxBlockSize * 4);
      this.rightPtr = 0;
    }
    if (this.scratchF64Ptr) {
      this.ex.physfx_free(this.scratchF64Ptr, 16);
      this.scratchF64Ptr = 0;
    }
    this._cachedMemBuf = null;
    this._cachedLeftView = null;
    this._cachedRightView = null;
  }

  sampleCursor() {
    if (!this.ptr) return 0;
    return Number(this.ex.physfx_graph_sample_cursor(this.ptr));
  }

  inspect() {
    const sampleRate = this.ex.physfx_graph_sample_rate(this.ptr);
    const channels = this.ex.physfx_graph_channels(this.ptr);
    const durationS = this.ex.physfx_graph_duration_s(this.ptr);
    const pdcLatencySamples = this.ex.physfx_graph_pdc_latency_samples(this.ptr);
    const fundamentalRaw = this.ex.physfx_graph_fundamental_period_s(this.ptr);
    const arrivalRaw = this.ex.physfx_graph_physical_arrival_delay_s(this.ptr);

    const macroCount = this.ex.physfx_graph_macro_count(this.ptr);
    const macros = [];
    for (let slot = 0; slot < macroCount; slot++) {
      const name = this.rt.readStringOut((buf, cap) =>
        this.ex.physfx_graph_macro_name(this.ptr, slot, buf, cap)
      );
      this.ex.physfx_graph_macro_bounds(
        this.ptr,
        slot,
        this.scratchF64Ptr,
        this.scratchF64Ptr + 8
      );
      const bounds = new Float64Array(this.ex.memory.buffer, this.scratchF64Ptr, 2);
      const min = bounds[0];
      const max = bounds[1];
      this.ex.physfx_graph_macro_get(this.ptr, slot, this.scratchF64Ptr);
      const value = new Float64Array(this.ex.memory.buffer, this.scratchF64Ptr, 1)[0];
      macros.push({ slot, name, min, max, value, defaultValue: value });
    }

    const nodeCount = this.ex.physfx_graph_node_count(this.ptr);
    const nodes = [];
    for (let index = 0; index < nodeCount; index++) {
      const id = this.rt.readStringOut((buf, cap) =>
        this.ex.physfx_graph_node_name(this.ptr, index, buf, cap)
      );
      nodes.push({ index, id });
    }

    const nodeParamCount = this.ex.physfx_graph_node_param_count(this.ptr);
    const nodeParams = [];
    for (let handle = 0; handle < nodeParamCount; handle++) {
      const nodeId = this.rt.readStringOut((buf, cap) =>
        this.ex.physfx_graph_node_param_node_name(this.ptr, handle, buf, cap)
      );
      const name = this.rt.readStringOut((buf, cap) =>
        this.ex.physfx_graph_node_param_name(this.ptr, handle, buf, cap)
      );
      this.ex.physfx_graph_node_param_bounds(
        this.ptr,
        handle,
        this.scratchF64Ptr,
        this.scratchF64Ptr + 8
      );
      const bounds = new Float64Array(this.ex.memory.buffer, this.scratchF64Ptr, 2);
      const min = bounds[0];
      const max = bounds[1];
      this.ex.physfx_graph_node_param_get(this.ptr, handle, this.scratchF64Ptr);
      const value = new Float64Array(this.ex.memory.buffer, this.scratchF64Ptr, 1)[0];
      nodeParams.push({ handle, nodeId, name, min, max, value, defaultValue: value });
    }

    const outputCount = this.ex.physfx_graph_output_count(this.ptr);
    const outputs = [];
    let mainOutputIndex = 0;
    for (let index = 0; index < outputCount; index++) {
      const name = this.rt.readStringOut((buf, cap) =>
        this.ex.physfx_graph_output_name(this.ptr, index, buf, cap)
      );
      const outChannels = this.ex.physfx_graph_output_channels(this.ptr, index);
      if (name === "main") mainOutputIndex = index;
      outputs.push({ index, name, channels: outChannels });
    }

    return {
      sampleRate,
      channels,
      durationS,
      maxBlockSize: this.maxBlockSize,
      pdcLatencySamples,
      fundamentalPeriodS: fundamentalRaw > 0 ? fundamentalRaw : null,
      fundamentalHz: fundamentalRaw > 0 ? 1.0 / fundamentalRaw : null,
      physicalArrivalDelayS: arrivalRaw >= 0 ? arrivalRaw : null,
      macros,
      nodes,
      nodeParams,
      outputs,
      mainOutputIndex,
    };
  }

  reset() {
    const rc = this.ex.physfx_graph_reset(this.ptr);
    if (rc !== 0) throw new Error(this.rt.lastError().message);
  }

  setMacro(slot, value) {
    const rc = this.ex.physfx_graph_macro_set(this.ptr, slot, value);
    if (rc !== 0) throw new Error(this.rt.lastError().message);
  }

  setNodeParam(handle, value) {
    const rc = this.ex.physfx_graph_node_param_set(this.ptr, handle, value);
    if (rc !== 0) throw new Error(this.rt.lastError().message);
  }

  triggerEvent(nodeIndex, sampleOffset = 0, velocity = 1.0, tag = 0) {
    const rc = this.ex.physfx_graph_trigger_event(
      this.ptr,
      nodeIndex >>> 0,
      sampleOffset >>> 0,
      velocity,
      tag >>> 0
    );
    if (rc !== 0) throw new Error(this.rt.lastError().message);
  }

  /**
   * Advances the compiled DSP graph by `frames` (`<= maxBlockSize`) with zero allocations.
   * Returns C-ABI status code (`0` on success).
   */
  processBlock(frames) {
    return this.ex.physfx_graph_process_block(this.ptr, frames >>> 0);
  }

  /**
   * Reads `outputIndex` for the most recently processed block into internal WASM views
   * (`this._cachedLeftView`, `this._cachedRightView`) with zero allocations.
   */
  readOutputBlock(outputIndex, frames) {
    const rc = this.ex.physfx_graph_read_output_planar(
      this.ptr,
      outputIndex >>> 0,
      this.leftPtr,
      this.rightPtr,
      frames >>> 0
    );
    if (rc === 0) {
      this._ensureAudioViews();
    }
    return rc;
  }

  /**
   * Renders `frames` into planar stereo `Float32Array` slices (`outLeft`, `outRight`) from
   * a single `outputIndex` with zero allocations on the WASM hot path.
   * Returns `0` on success or non-zero C-ABI error code.
   */
  renderOutputStereoPlanar(outputIndex, outLeft, outRight, gainScale = 1.0, softClip = false) {
    const total = outLeft.length;
    let rendered = 0;
    while (rendered < total) {
      const chunk = Math.min(this.maxBlockSize, total - rendered);
      const rc = this.ex.physfx_graph_process_block(this.ptr, chunk);
      if (rc !== 0) return rc;
      const rrc = this.ex.physfx_graph_read_output_planar(
        this.ptr,
        outputIndex,
        this.leftPtr,
        this.rightPtr,
        chunk
      );
      if (rrc !== 0) return rrc;

      this._ensureAudioViews();
      const srcL = this._cachedLeftView;
      const srcR = this._cachedRightView;
      for (let i = 0; i < chunk; i++) {
        let l = srcL[i] * gainScale;
        let r = srcR[i] * gainScale;
        if (!Number.isFinite(l)) l = 0.0;
        if (!Number.isFinite(r)) r = 0.0;
        if (softClip) {
          l = Math.tanh(l);
          r = Math.tanh(r);
        } else {
          if (l > 1.0) l = 1.0;
          else if (l < -1.0) l = -1.0;
          if (r > 1.0) r = 1.0;
          else if (r < -1.0) r = -1.0;
        }
        outLeft[rendered + i] = l;
        outRight[rendered + i] = r;
      }
      rendered += chunk;
    }
    return 0;
  }

  /**
   * Processes the graph once per chunk and sums `stemCount` weighted output buses into
   * planar stereo `outLeft`/`outRight` with zero heap allocations on the audio hot path.
   *
   * Used for multi-stem solo/mute audition (`blast`, `mech`, `crack`, `shells`, `tail`).
   */
  renderStemMixStereoPlanar(
    outputIndices,
    stemWeights,
    stemCount,
    outLeft,
    outRight,
    calibrationScale = 1.0,
    softClip = true
  ) {
    const total = outLeft.length;
    if (stemCount <= 0) {
      // Still advance the graph clock so tails/state stay coherent when all stems are muted.
      let advanced = 0;
      while (advanced < total) {
        const chunk = Math.min(this.maxBlockSize, total - advanced);
        const rc = this.ex.physfx_graph_process_block(this.ptr, chunk);
        if (rc !== 0) return rc;
        advanced += chunk;
      }
      outLeft.fill(0);
      outRight.fill(0);
      return 0;
    }

    let rendered = 0;
    while (rendered < total) {
      const chunk = Math.min(this.maxBlockSize, total - rendered);
      const rc = this.ex.physfx_graph_process_block(this.ptr, chunk);
      if (rc !== 0) return rc;

      for (let i = 0; i < chunk; i++) {
        outLeft[rendered + i] = 0.0;
        outRight[rendered + i] = 0.0;
      }

      for (let s = 0; s < stemCount; s++) {
        const outIdx = outputIndices[s];
        const w = stemWeights[s];
        const rrc = this.ex.physfx_graph_read_output_planar(
          this.ptr,
          outIdx,
          this.leftPtr,
          this.rightPtr,
          chunk
        );
        if (rrc !== 0) return rrc;

        this._ensureAudioViews();
        const srcL = this._cachedLeftView;
        const srcR = this._cachedRightView;
        for (let i = 0; i < chunk; i++) {
          const sl = srcL[i];
          const sr = srcR[i];
          if (Number.isFinite(sl)) outLeft[rendered + i] += sl * w;
          if (Number.isFinite(sr)) outRight[rendered + i] += sr * w;
        }
      }

      for (let i = 0; i < chunk; i++) {
        let l = outLeft[rendered + i] * calibrationScale;
        let r = outRight[rendered + i] * calibrationScale;
        if (!Number.isFinite(l)) l = 0.0;
        if (!Number.isFinite(r)) r = 0.0;
        if (softClip) {
          l = Math.tanh(l);
          r = Math.tanh(r);
        } else {
          if (l > 1.0) l = 1.0;
          else if (l < -1.0) l = -1.0;
          if (r > 1.0) r = 1.0;
          else if (r < -1.0) r = -1.0;
        }
        outLeft[rendered + i] = l;
        outRight[rendered + i] = r;
      }

      rendered += chunk;
    }
    return 0;
  }

  /**
   * Deterministic offline render of the full patch duration (with exact PDC latency drain)
   * encoded into a standard PCM16 stereo RIFF/WAV `Uint8Array`.
   */
  renderOfflineWavBytes(outputIndex, gainScale = 1.0, softClip = false) {
    const sr = this.ex.physfx_graph_sample_rate(this.ptr);
    const pdc = this.ex.physfx_graph_pdc_latency_samples(this.ptr);
    const durationS = this.ex.physfx_graph_duration_s(this.ptr);
    const targetFrames = Math.max(1, Math.round(durationS * sr));
    const totalFrames = targetFrames + pdc;

    const left = new Float32Array(targetFrames);
    const right = new Float32Array(targetFrames);
    let rendered = 0;
    while (rendered < totalFrames) {
      const chunk = Math.min(this.maxBlockSize, totalFrames - rendered);
      const rc = this.ex.physfx_graph_process_block(this.ptr, chunk);
      if (rc !== 0) throw new Error(this.rt.lastError().message);
      const rrc = this.ex.physfx_graph_read_output_planar(
        this.ptr,
        outputIndex,
        this.leftPtr,
        this.rightPtr,
        chunk
      );
      if (rrc !== 0) throw new Error(this.rt.lastError().message);

      const blockEnd = rendered + chunk;
      if (blockEnd > pdc) {
        const keepStart = Math.max(0, pdc - rendered);
        const dstStart = rendered + keepStart - pdc;
        const srcL = new Float32Array(this.ex.memory.buffer, this.leftPtr, chunk);
        const srcR = new Float32Array(this.ex.memory.buffer, this.rightPtr, chunk);
        for (let i = keepStart; i < chunk; i++) {
          let l = srcL[i] * gainScale;
          let r = srcR[i] * gainScale;
          if (!Number.isFinite(l)) l = 0.0;
          if (!Number.isFinite(r)) r = 0.0;
          if (softClip) {
            l = Math.tanh(l);
            r = Math.tanh(r);
          }
          left[dstStart + (i - keepStart)] = l;
          right[dstStart + (i - keepStart)] = r;
        }
      }
      rendered = blockEnd;
    }

    return encodeStereoPcm16Wav(left, right, sr);
  }
}

/** Encodes planar stereo `Float32Array` channels into a standard PCM16 RIFF/WAV byte array. */
export function encodeStereoPcm16Wav(left, right, sampleRate) {
  const numFrames = left.length;
  const numChannels = 2;
  const bytesPerSample = 2;
  const dataBytes = numFrames * numChannels * bytesPerSample;
  const buf = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buf);

  const writeStr = (offset, s) => {
    for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
  view.setUint16(32, numChannels * bytesPerSample, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let off = 44;
  for (let i = 0; i < numFrames; i++) {
    const cl = Math.max(-1.0, Math.min(1.0, left[i]));
    const cr = Math.max(-1.0, Math.min(1.0, right[i]));
    view.setInt16(off, Math.round(cl * 32767), true);
    view.setInt16(off + 2, Math.round(cr * 32767), true);
    off += 4;
  }

  return new Uint8Array(buf);
}

/**
 * Extracts reference `mic_sensitivity_spl_db` from a patch's `GameFeelMaster` node (or
 * live override / macro default) so auditioning raw `PressurePa` stems (`blast`, `mech`,
 * `crack`, `shells`, `tail`) maps cleanly to calibrated `LineDbfs`.
 */
export function computeStemCalibrationScale(patchObj, outputName, micSplDbOverride = null) {
  if (!patchObj && micSplDbOverride === null) {
    return { scale: 1.0, isPressureStem: false, micSplDb: null };
  }
  if (outputName === "main") {
    return { scale: 1.0, isPressureStem: false, micSplDb: null };
  }
  const endpoint = patchObj?.outputs?.[outputName];
  if (typeof endpoint === "string") {
    const [nodeId] = endpoint.split(".");
    const node = patchObj.nodes?.[nodeId];
    if (node?.type === "GameFeelMaster") {
      return { scale: 1.0, isPressureStem: false, micSplDb: null };
    }
  }

  let splDb = 132.0;
  if (typeof micSplDbOverride === "number" && Number.isFinite(micSplDbOverride)) {
    splDb = micSplDbOverride;
  } else if (patchObj) {
    let found = false;
    for (const node of Object.values(patchObj.nodes || {})) {
      if (node?.type === "GameFeelMaster") {
        const val = node.params?.mic_sensitivity_spl_db;
        if (typeof val === "number" && Number.isFinite(val)) {
          splDb = val;
          found = true;
        }
        break;
      }
    }
    if (!found) {
      const macroDefault = patchObj.macros?.mic_sensitivity_spl_db?.default;
      if (typeof macroDefault === "number" && Number.isFinite(macroDefault)) {
        splDb = macroDefault;
      }
    }
  }

  const refPa = 20e-6 * Math.pow(10, splDb / 20);
  return { scale: 1.0 / refPa, isPressureStem: true, micSplDb: splDb };
}
