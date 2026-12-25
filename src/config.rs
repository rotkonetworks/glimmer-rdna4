/// Verified Muse-Glimmer-1.5-30B architecture constants.
/// Hybrid 52-layer attention: 39 sliding-window (2,048 tok) + 13 global layers.
#[derive(Debug, Clone, Copy)]
pub struct GlimmerConfig {
    pub total_layers: usize,
    pub global_layers: usize,
    pub sliding_layers: usize,
    pub sliding_window: usize,
    pub q_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
}

impl GlimmerConfig {
    pub const fn v1_5_30b() -> Self {
        Self {
            total_layers: 52,
            global_layers: 13,
            sliding_layers: 39,
            sliding_window: 2_048,
            q_heads: 32,
            kv_heads: 2,
            head_dim: 128,
        }
    }

    /// Bytes per token across all 13 global attention layers (K + V).
    pub fn global_kv_bytes_per_token(&self, kv_bits: usize) -> f64 {
        let elements_per_token = (self.global_layers * self.kv_heads * self.head_dim * 2) as f64;
        elements_per_token * (kv_bits as f64 / 8.0)
    }

    /// Fixed ring-buffer bytes for all 39 sliding-window layers at `kv_bits`.
    pub fn sliding_kv_bytes(&self, kv_bits: usize) -> f64 {
        let elements =
            (self.sliding_layers * self.sliding_window * self.kv_heads * self.head_dim * 2) as f64;
        elements * (kv_bits as f64 / 8.0)
    }

    /// Total KV cache bytes for `ctx` tokens across `slots` concurrent sequences.
    pub fn total_kv_bytes(&self, ctx: usize, kv_bits: usize, slots: usize) -> f64 {
        let global = self.global_kv_bytes_per_token(kv_bits) * (ctx as f64);
        let sliding = self.sliding_kv_bytes(kv_bits) * (slots as f64);
        global + sliding
    }
}
