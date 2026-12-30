//! Deterministic, domain-separated per-node PRNG (`ChaCha8Rng` + `BLAKE3`).

use crate::math::{cos, ln, sin, sqrt, TAU};
use rand_chacha::ChaCha8Rng;
use rand_core::{RngCore, SeedableRng};

/// Deterministic PRNG isolated to a single graph node or jitter target.
///
/// Seeds are derived using length-prefixed domain separation in `BLAKE3` so editing
/// unrelated nodes never shifts random sequences elsewhere in the patch.
#[derive(Clone, Debug)]
pub struct NodeRng {
    inner: ChaCha8Rng,
    normal_spare: Option<f64>,
}

impl NodeRng {
    /// Derives a deterministic 256-bit seed using length-prefixed BLAKE3 hashing:
    /// `blake3(global_seed_le || len(domain) || domain || len(key) || key || variation_index_le)`.
    pub fn derive_seed(global_seed: u64, domain: &str, key: &str, variation_index: u32) -> [u8; 32] {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&global_seed.to_le_bytes());
        hasher.update(&(domain.len() as u64).to_le_bytes());
        hasher.update(domain.as_bytes());
        hasher.update(&(key.len() as u64).to_le_bytes());
        hasher.update(key.as_bytes());
        hasher.update(&variation_index.to_le_bytes());
        *hasher.finalize().as_bytes()
    }

    /// Creates a deterministic PRNG for a specific DSP node instance.
    pub fn for_node(global_seed: u64, node_id: &str, variation_index: u32) -> Self {
        let seed = Self::derive_seed(global_seed, "node", node_id, variation_index);
        Self::from_seed(seed)
    }

    /// Creates a deterministic PRNG for a specific variation jitter target path.
    pub fn for_jitter(global_seed: u64, target_path: &str, variation_index: u32) -> Self {
        let seed = Self::derive_seed(global_seed, "jitter", target_path, variation_index);
        Self::from_seed(seed)
    }

    /// Creates a deterministic PRNG directly from a 256-bit seed.
    pub fn from_seed(seed: [u8; 32]) -> Self {
        Self {
            inner: ChaCha8Rng::from_seed(seed),
            normal_spare: None,
        }
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        self.inner.next_u32()
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.inner.next_u64()
    }

    /// Uniform `f64` in `[0.0, 1.0)` using 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Uniform `f32` in `[0.0, 1.0)` using 24 bits of precision.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        const SCALE: f32 = 1.0 / ((1u32 << 24) as f32);
        ((self.next_u32() >> 8) as f32) * SCALE
    }

    /// Uniform `f64` in `[-1.0, 1.0)`.
    #[inline]
    pub fn next_bipolar_f64(&mut self) -> f64 {
        self.next_f64() * 2.0 - 1.0
    }

    /// Uniform `f64` in `[min, max)`.
    #[inline]
    pub fn next_range_f64(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }

    /// Standard normal `N(0, 1)` sample via deterministic Box-Muller (`libm`).
    pub fn next_normal_f64(&mut self) -> f64 {
        if let Some(spare) = self.normal_spare.take() {
            return spare;
        }
        // Avoid ln(0.0) deterministically.
        let mut u1 = self.next_f64();
        if u1 < 1.0e-300 {
            u1 = 1.0e-300;
        }
        let u2 = self.next_f64();
        let r = sqrt(-2.0 * ln(u1));
        let theta = TAU * u2;
        self.normal_spare = Some(r * sin(theta));
        r * cos(theta)
    }

    /// Exponential inter-arrival time with rate $\lambda > 0$ (useful for Poisson streams).
    #[inline]
    pub fn next_exponential_f64(&mut self, rate: f64) -> f64 {
        if rate <= 0.0 {
            return f64::INFINITY;
        }
        let mut u = 1.0 - self.next_f64();
        if u < 1.0e-300 {
            u = 1.0e-300;
        }
        -ln(u) / rate
    }
}
