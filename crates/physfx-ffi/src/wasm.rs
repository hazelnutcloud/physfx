//! Ergonomic WebAssembly (`wasm-bindgen`) JS/TS bindings over [`physfx_graph::CompiledGraph`]
//! for web browsers, WebAudio `AudioWorkletProcessor`s, and Node.js runtimes.

use std::collections::BTreeMap;

use physfx_core::signal::{ChannelCount, DEFAULT_BLOCK_SIZE};
use physfx_graph::{CompileOptions, CompiledGraph, NodeParamHandle};
use wasm_bindgen::prelude::*;

use crate::c_api::{
    PHYSFX_ABI_VERSION, PHYSFX_FORMAT_JSON, PHYSFX_FORMAT_TOML, copy_slice_to_interleaved,
    copy_slice_to_planar, parse_patch_with_format, shared_registry,
};

/// Returns the `physfx` runtime ABI version (`2`).
#[wasm_bindgen(js_name = abiVersion)]
pub fn wasm_abi_version() -> u32 {
    PHYSFX_ABI_VERSION
}

/// Real-time compiled `physfx` audio graph exposed to JavaScript / TypeScript / WebAudio.
#[wasm_bindgen(js_name = PhysfxGraph)]
pub struct WasmPhysfxGraph {
    inner: CompiledGraph,
}

#[wasm_bindgen(js_class = PhysfxGraph)]
impl WasmPhysfxGraph {
    /// Compiles a `.physfx.json` patch with optional sample-rate override, max block size,
    /// deterministic seed override, variation index, and jitter flag.
    #[wasm_bindgen(js_name = fromJson)]
    pub fn from_json(
        patch_json: &str,
        sample_rate_override: Option<u32>,
        max_block_size: Option<u32>,
        seed_override: Option<u64>,
        variation_index: Option<u32>,
        apply_jitter: Option<bool>,
    ) -> Result<WasmPhysfxGraph, String> {
        Self::compile_inner(
            patch_json,
            PHYSFX_FORMAT_JSON,
            sample_rate_override,
            max_block_size,
            seed_override,
            variation_index.unwrap_or(0),
            apply_jitter.unwrap_or(false),
        )
    }

    /// Compiles a `.toml` patch with optional real-time runtime overrides.
    #[wasm_bindgen(js_name = fromToml)]
    pub fn from_toml(
        patch_toml: &str,
        sample_rate_override: Option<u32>,
        max_block_size: Option<u32>,
        seed_override: Option<u64>,
        variation_index: Option<u32>,
        apply_jitter: Option<bool>,
    ) -> Result<WasmPhysfxGraph, String> {
        Self::compile_inner(
            patch_toml,
            PHYSFX_FORMAT_TOML,
            sample_rate_override,
            max_block_size,
            seed_override,
            variation_index.unwrap_or(0),
            apply_jitter.unwrap_or(false),
        )
    }

    fn compile_inner(
        text: &str,
        format: u8,
        sample_rate_override: Option<u32>,
        max_block_size: Option<u32>,
        seed_override: Option<u64>,
        variation_index: u32,
        apply_jitter: bool,
    ) -> Result<WasmPhysfxGraph, String> {
        let patch = parse_patch_with_format(text, format).map_err(|e| e.to_string())?;
        let compile_opts = CompileOptions {
            macro_overrides: BTreeMap::new(),
            variation_index,
            apply_jitter,
            seed_override,
            sample_rate_override: sample_rate_override.filter(|&sr| sr > 0),
            max_block_size: max_block_size
                .filter(|&b| b > 0)
                .map_or(DEFAULT_BLOCK_SIZE, |b| b as usize),
        };
        let inner = CompiledGraph::compile_with_options(&patch, shared_registry(), &compile_opts)
            .map_err(|e| e.to_string())?;
        Ok(WasmPhysfxGraph { inner })
    }

    #[wasm_bindgen(getter, js_name = sampleRate)]
    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate().as_u32()
    }

    #[wasm_bindgen(getter)]
    pub fn channels(&self) -> u32 {
        self.inner.channels().as_usize() as u32
    }

    #[wasm_bindgen(getter, js_name = durationS)]
    pub fn duration_s(&self) -> f64 {
        self.inner.duration_s()
    }

    #[wasm_bindgen(getter, js_name = maxBlockSize)]
    pub fn max_block_size(&self) -> u32 {
        self.inner.max_block_size() as u32
    }

    #[wasm_bindgen(getter, js_name = totalPdcLatencySamples)]
    pub fn total_pdc_latency_samples(&self) -> u32 {
        self.inner.total_pdc_latency_samples() as u32
    }

    #[wasm_bindgen(getter, js_name = sampleCursor)]
    pub fn sample_cursor(&self) -> u64 {
        self.inner.sample_cursor()
    }

    #[wasm_bindgen(js_name = fundamentalPeriodS)]
    pub fn fundamental_period_s(&self) -> Option<f64> {
        self.inner.fundamental_period_s()
    }

    #[wasm_bindgen(js_name = physicalArrivalDelayS)]
    pub fn physical_arrival_delay_s(&self) -> Option<f64> {
        self.inner.physical_arrival_delay_s()
    }

    #[wasm_bindgen(js_name = macroCount)]
    pub fn macro_count(&self) -> u32 {
        self.inner.macro_count() as u32
    }

    #[wasm_bindgen(js_name = macroName)]
    pub fn macro_name(&self, slot: u16) -> Option<String> {
        self.inner.macro_name(slot).map(str::to_string)
    }

    #[wasm_bindgen(js_name = macroSlot)]
    pub fn macro_slot(&self, name: &str) -> Option<u16> {
        self.inner.macro_slot(name)
    }

    #[wasm_bindgen(js_name = macroMin)]
    pub fn macro_min(&self, slot: u16) -> Option<f64> {
        self.inner.macro_bounds(slot).map(|(min, _)| min)
    }

    #[wasm_bindgen(js_name = macroMax)]
    pub fn macro_max(&self, slot: u16) -> Option<f64> {
        self.inner.macro_bounds(slot).map(|(_, max)| max)
    }

    #[wasm_bindgen(js_name = getMacro)]
    pub fn get_macro(&self, slot: u16) -> Option<f64> {
        self.inner.macro_value(slot)
    }

    #[wasm_bindgen(js_name = setMacro)]
    pub fn set_macro(&mut self, slot: u16, value: f64) -> Result<(), String> {
        self.inner
            .set_macro_by_slot(slot, value)
            .map_err(|e| e.to_string())
    }

    #[wasm_bindgen(js_name = nodeCount)]
    pub fn node_count(&self) -> u32 {
        self.inner.node_count() as u32
    }

    #[wasm_bindgen(js_name = nodeName)]
    pub fn node_name(&self, node_index: u32) -> Option<String> {
        self.inner.node_name(node_index as usize).map(str::to_string)
    }

    #[wasm_bindgen(js_name = nodeIndex)]
    pub fn node_index(&self, node_id: &str) -> Option<u32> {
        self.inner.node_index(node_id).map(|i| i as u32)
    }

    #[wasm_bindgen(js_name = nodeParamHandle)]
    pub fn node_param_handle(&self, node_id: &str, param_name: &str) -> Option<u32> {
        self.inner
            .node_param_handle(node_id, param_name)
            .map(NodeParamHandle::as_u32)
    }

    #[wasm_bindgen(js_name = getNodeParam)]
    pub fn get_node_param(&self, handle: u32) -> Option<f64> {
        self.inner
            .node_param_value(NodeParamHandle::from_raw(handle))
    }

    #[wasm_bindgen(js_name = setNodeParam)]
    pub fn set_node_param(&mut self, handle: u32, value: f64) -> Result<(), String> {
        self.inner
            .set_node_param_by_handle(NodeParamHandle::from_raw(handle), value)
            .map_err(|e| e.to_string())
    }

    #[wasm_bindgen(js_name = triggerEvent)]
    pub fn trigger_event(
        &mut self,
        node_index: u32,
        sample_offset: u32,
        velocity: f64,
        tag: u32,
    ) -> Result<(), String> {
        self.inner
            .trigger_event(node_index as usize, sample_offset as usize, velocity, tag)
            .map_err(|e| e.to_string())
    }

    #[wasm_bindgen(js_name = outputCount)]
    pub fn output_count(&self) -> u32 {
        self.inner.output_count() as u32
    }

    #[wasm_bindgen(js_name = outputName)]
    pub fn output_name(&self, output_index: u32) -> Option<String> {
        self.inner
            .output_name(output_index as usize)
            .map(str::to_string)
    }

    #[wasm_bindgen(js_name = outputIndex)]
    pub fn output_index(&self, name: &str) -> Option<u32> {
        self.inner.output_index(name).map(|i| i as u32)
    }

    #[wasm_bindgen(js_name = outputChannels)]
    pub fn output_channels(&self, output_index: u32) -> Option<u32> {
        self.inner
            .output_channels(output_index as usize)
            .map(|c| c.as_usize() as u32)
    }

    #[wasm_bindgen(js_name = processBlock)]
    pub fn process_block(&mut self, frames: u32) -> Result<(), String> {
        self.inner
            .process_block(frames as usize)
            .map_err(|e| e.to_string())
    }

    #[wasm_bindgen(js_name = copyOutputPlanar)]
    pub fn copy_output_planar(
        &self,
        output_index: u32,
        out_left: &mut [f32],
        out_right: Option<Vec<f32>>,
    ) -> Result<Option<Vec<f32>>, String> {
        let slice = self
            .inner
            .output_by_index(output_index as usize)
            .ok_or_else(|| format!("output_index {output_index} out of bounds"))?;
        let frames = slice.frames();
        if out_left.len() < frames {
            return Err(format!(
                "out_left length {} < last block frames {frames}",
                out_left.len()
            ));
        }
        let mut right = out_right;
        if let Some(r) = right.as_ref()
            && r.len() < frames
        {
            return Err(format!(
                "out_right length {} < last block frames {frames}",
                r.len()
            ));
        }
        copy_slice_to_planar(slice, &mut out_left[..frames], right.as_deref_mut());
        Ok(right)
    }

    #[wasm_bindgen(js_name = copyOutputInterleaved)]
    pub fn copy_output_interleaved(
        &self,
        output_index: u32,
        out_interleaved: &mut [f32],
        out_channels: u32,
    ) -> Result<(), String> {
        let ch = parse_channel_count(out_channels)?;
        let slice = self
            .inner
            .output_by_index(output_index as usize)
            .ok_or_else(|| format!("output_index {output_index} out of bounds"))?;
        let needed = slice
            .frames()
            .checked_mul(ch.as_usize())
            .ok_or_else(|| "interleaved sample count overflow".to_string())?;
        if out_interleaved.len() < needed {
            return Err(format!(
                "out_interleaved length {} < required {needed}",
                out_interleaved.len()
            ));
        }
        copy_slice_to_interleaved(slice, &mut out_interleaved[..needed], ch);
        Ok(())
    }

    /// Processes an arbitrary host callback buffer (e.g., 128-frame WebAudio AudioWorklet quantum)
    /// into interleaved `f32` samples with zero heap allocations on the DSP hot path.
    #[wasm_bindgen(js_name = renderInterleaved)]
    pub fn render_interleaved(
        &mut self,
        out_interleaved: &mut [f32],
        out_channels: u32,
    ) -> Result<(), String> {
        let ch = parse_channel_count(out_channels)?;
        let ch_usize = ch.as_usize();
        if !out_interleaved.len().is_multiple_of(ch_usize) {
            return Err(format!(
                "out_interleaved length {} is not a multiple of out_channels ({ch_usize})",
                out_interleaved.len()
            ));
        }
        let total = out_interleaved.len() / ch_usize;
        let max_blk = self.inner.max_block_size();
        let mut rendered = 0usize;
        while rendered < total {
            let chunk = max_blk.min(total - rendered);
            self.inner.process_block(chunk).map_err(|e| e.to_string())?;
            let offset = rendered * ch_usize;
            copy_slice_to_interleaved(
                self.inner.main_output(),
                &mut out_interleaved[offset..offset + chunk * ch_usize],
                ch,
            );
            rendered += chunk;
        }
        Ok(())
    }

    /// Processes an arbitrary planar stereo/mono AudioWorklet quantum directly into `out_left`
    /// and `out_right` `Float32Array` buffers without extra copies.
    #[wasm_bindgen(js_name = renderStereoPlanar)]
    pub fn render_stereo_planar(
        &mut self,
        out_left: &mut [f32],
        out_right: &mut [f32],
    ) -> Result<(), String> {
        if out_left.len() != out_right.len() {
            return Err(format!(
                "out_left ({}) and out_right ({}) lengths must match",
                out_left.len(),
                out_right.len()
            ));
        }
        let total = out_left.len();
        let max_blk = self.inner.max_block_size();
        let mut rendered = 0usize;
        while rendered < total {
            let chunk = max_blk.min(total - rendered);
            self.inner.process_block(chunk).map_err(|e| e.to_string())?;
            copy_slice_to_planar(
                self.inner.main_output(),
                &mut out_left[rendered..rendered + chunk],
                Some(&mut out_right[rendered..rendered + chunk]),
            );
            rendered += chunk;
        }
        Ok(())
    }

    /// Resets all node states, PDC delay lines, event cursors, live events, and dynamic params
    /// deterministically back to sample 0 with zero heap allocations.
    pub fn reset(&mut self) {
        self.inner.reset();
    }
}

fn parse_channel_count(out_channels: u32) -> Result<ChannelCount, String> {
    match out_channels {
        1 => Ok(ChannelCount::Mono),
        2 => Ok(ChannelCount::Stereo),
        other => Err(format!(
            "out_channels must be 1 (mono) or 2 (stereo), got {other}"
        )),
    }
}
