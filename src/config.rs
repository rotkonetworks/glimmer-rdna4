use modgrad_transformer::kv_cache::HybridKvBudget;

/// Verified Muse-Glimmer-1.5-30B architecture constants.
/// Hybrid 52-layer attention: 39 sliding-window (2,048 tok) + 13 global layers.
pub struct GlimmerConfig;

impl GlimmerConfig {
    pub const fn v1_5_30b() -> HybridKvBudget {
        HybridKvBudget {
            total_layers: 52,
            global_layers: 13,
            sliding_layers: 39,
            sliding_window: 2_048,
            q_heads: 32,
            kv_heads: 2,
            head_dim: 128,
        }
    }
}
