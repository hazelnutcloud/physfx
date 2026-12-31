// Node.js harness instantiating the real compiled `physfx_ffi.wasm` (`wasm32-unknown-unknown`)
// binary, exercising live RTPC control + 128-frame AudioWorklet-style rendering + reset, and
// emitting the exact IEEE-754 FNV-1a bit hash for cross-ISA bit-identity verification.

import { readFileSync } from "node:fs";

const [, , wasmPath, patchPath] = process.argv;
if (!wasmPath || !patchPath) {
  console.error("usage: node wasm_harness.mjs <physfx_ffi.wasm> <patch.physfx.json>");
  process.exit(2);
}

const wasmBytes = readFileSync(wasmPath);
const patchBytes = readFileSync(patchPath);

const mod = new WebAssembly.Module(wasmBytes);
const imports = {};
for (const imp of WebAssembly.Module.imports(mod)) {
  if (!imports[imp.module]) {
    imports[imp.module] = {};
  }
  imports[imp.module][imp.name] = () => 0;
}

const instance = new WebAssembly.Instance(mod, imports);
const ex = instance.exports;

function readCString(ptr) {
  const mem = new Uint8Array(ex.memory.buffer);
  let end = ptr;
  while (mem[end] !== 0) end++;
  return new TextDecoder().decode(mem.subarray(ptr, end));
}

function allocCString(str) {
  const encoded = new TextEncoder().encode(str + "\0");
  const ptr = ex.physfx_alloc(encoded.length);
  new Uint8Array(ex.memory.buffer, ptr, encoded.length).set(encoded);
  return { ptr, len: encoded.length };
}

function fnv1aF32Bits(f32Array) {
  const u32 = new Uint32Array(f32Array.buffer, f32Array.byteOffset, f32Array.length);
  let hash = 0xcbf29ce484222325n;
  const prime = 0x0100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < u32.length; i++) {
    const bits = u32[i];
    for (let b = 0; b < 4; b++) {
      hash ^= BigInt((bits >>> (b * 8)) & 0xff);
      hash = (hash * prime) & mask;
    }
  }
  return hash;
}

if (ex.physfx_abi_version() !== 2) {
  throw new Error(`unexpected ABI version: ${ex.physfx_abi_version()}`);
}

// Copy patch bytes into WASM linear memory and create compiled graph.
const patchPtr = ex.physfx_alloc(patchBytes.length);
new Uint8Array(ex.memory.buffer, patchPtr, patchBytes.length).set(patchBytes);
const outGraphPtr = ex.physfx_alloc(4);

const rc = ex.physfx_graph_create_ex(
  patchPtr,
  patchBytes.length,
  0,   // sample_rate_override (use patch default)
  64,  // max_block_size
  0n,  // seed_override
  0,   // has_seed_override
  0,   // variation_index
  0,   // apply_jitter
  1,   // PHYSFX_FORMAT_JSON
  outGraphPtr
);
ex.physfx_free(patchPtr, patchBytes.length);

if (rc !== 0) {
  const msg = readCString(ex.physfx_last_error_message());
  throw new Error(`physfx_graph_create_ex failed (${rc}): ${msg}`);
}

const graphPtr = new Uint32Array(ex.memory.buffer, outGraphPtr, 1)[0];
ex.physfx_free(outGraphPtr, 4);

const sr = ex.physfx_graph_sample_rate(graphPtr);
const ch = ex.physfx_graph_channels(graphPtr);
const pdc = ex.physfx_graph_pdc_latency_samples(graphPtr);

// Render 1024 stereo frames in 128-frame AudioWorklet quanta.
const totalFrames = 1024;
const pcmBytes = totalFrames * 2 * 4;
const pcmPtr = ex.physfx_alloc(pcmBytes);

for (let frame = 0; frame < totalFrames; frame += 128) {
  const r = ex.physfx_graph_render_interleaved(graphPtr, pcmPtr + frame * 2 * 4, 2, 128);
  if (r !== 0) {
    throw new Error(`render_interleaved failed (${r}): ${readCString(ex.physfx_last_error_message())}`);
  }
}

const pcmView1 = new Float32Array(ex.memory.buffer, pcmPtr, totalFrames * 2);
const hash1 = fnv1aF32Bits(pcmView1);

// Reset and re-render to verify bit-identical determinism inside WASM.
if (ex.physfx_graph_reset(graphPtr) !== 0) {
  throw new Error("reset failed");
}
for (let frame = 0; frame < totalFrames; frame += 128) {
  const r = ex.physfx_graph_render_interleaved(graphPtr, pcmPtr + frame * 2 * 4, 2, 128);
  if (r !== 0) {
    throw new Error(`re-render failed (${r})`);
  }
}
const pcmView2 = new Float32Array(ex.memory.buffer, pcmPtr, totalFrames * 2);
const hash2 = fnv1aF32Bits(pcmView2);
if (hash1 !== hash2) {
  throw new Error(`WASM reset hash mismatch: ${hash1.toString(16)} != ${hash2.toString(16)}`);
}

// Also verify live macro set + live event trigger inside WASM.
const macroStr = allocCString("cinematic_punch");
const slotPtr = ex.physfx_alloc(4);
if (ex.physfx_graph_macro_slot(graphPtr, macroStr.ptr, slotPtr) !== 0) {
  throw new Error("macro_slot failed in WASM");
}
const slot = new Uint16Array(ex.memory.buffer, slotPtr, 1)[0];
ex.physfx_free(macroStr.ptr, macroStr.len);
ex.physfx_free(slotPtr, 4);

const nodeStr = allocCString("muzzle_blast");
const nodeIdxPtr = ex.physfx_alloc(4);
if (ex.physfx_graph_node_index(graphPtr, nodeStr.ptr, nodeIdxPtr) !== 0) {
  throw new Error("node_index failed in WASM");
}
const nodeIdx = new Uint32Array(ex.memory.buffer, nodeIdxPtr, 1)[0];
ex.physfx_free(nodeStr.ptr, nodeStr.len);
ex.physfx_free(nodeIdxPtr, 4);

if (ex.physfx_graph_macro_set(graphPtr, slot, 0.9) !== 0) {
  throw new Error("macro_set failed in WASM");
}
if (ex.physfx_graph_trigger_event(graphPtr, nodeIdx, 12, 0.85, 1) !== 0) {
  throw new Error("trigger_event failed in WASM");
}
if (ex.physfx_graph_render_interleaved(graphPtr, pcmPtr, 2, 128) !== 0) {
  throw new Error("post-trigger render failed in WASM");
}

ex.physfx_free(pcmPtr, pcmBytes);
ex.physfx_graph_destroy(graphPtr);

console.log(`HASH=${hash1.toString(16).padStart(16, "0")} PDC=${pdc} SR=${sr} CH=${ch}`);
