/// Warm KV prefix slot matcher for gamb's frozen system prompt + FROZEN_FEAT_INDEX.
/// Matches the longest shared token prefix so repeated agent turns skip static prefill.
#[derive(Debug, Clone)]
pub struct PrefixSlot {
    pub slot_id: usize,
    pub tokens: Vec<u32>,
}

#[derive(Debug, Default)]
pub struct PrefixCache {
    slots: Vec<PrefixSlot>,
}

impl PrefixCache {
    pub fn with_slots(num_slots: usize) -> Self {
        let slots = (0..num_slots)
            .map(|slot_id| PrefixSlot {
                slot_id,
                tokens: Vec::new(),
            })
            .collect();
        Self { slots }
    }

    /// Returns `(slot_id, matched_prefix_tokens)` for the best warm KV slot.
    pub fn best_match(&self, prompt: &[u32]) -> (usize, usize) {
        let mut best = (0, 0);
        for slot in &self.slots {
            let shared = slot
                .tokens
                .iter()
                .zip(prompt.iter())
                .take_while(|(a, b)| a == b)
                .count();
            if shared > best.1 {
                best = (slot.slot_id, shared);
            }
        }
        best
    }

    pub fn update_slot(&mut self, slot_id: usize, tokens: Vec<u32>) {
        if let Some(slot) = self.slots.iter_mut().find(|s| s.slot_id == slot_id) {
            slot.tokens = tokens;
        }
    }
}
