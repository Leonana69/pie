use anyhow::Result;

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use crate::model::loras::Set;

impl pie::inferlet::loras::Host for ProcessCtx {
    async fn merge(
        &mut self,
        loras: Vec<pie::inferlet::loras::Lora>,
    ) -> Result<Result<(), String>> {
        self.hold(loras, Vec::new()).await
    }

    async fn hold(
        &mut self,
        loras: Vec<pie::inferlet::loras::Lora>,
        fills: Vec<pie::inferlet::loras::Fill>,
    ) -> Result<Result<(), String>> {
        if self.weights_read().is_some() {
            return Ok(Err(
                "merge: this process reads the weights already; ask once, before its first \
                 pipeline, working set or pass"
                    .to_string(),
            ));
        }
        // State handed on is read by a process of its own, which asks for no
        // LoRAs: it would go on from what other weights computed.
        if !(loras.is_empty() && fills.is_empty()) && self.handles().is_some() {
            return Ok(Err(
                "[invalid_request] a launch lent handles, or that gives any, reads the \
                 model's own weights: it merges no LoRA and lays no ControlNet"
                    .to_string(),
            ));
        }
        let asked: Vec<(String, f32)> = (loras.into_iter())
            .map(|lora| (lora.name, lora.strength))
            .collect();
        let fills: Vec<(String, String)> = (fills.into_iter())
            .map(|fill| (fill.slot, fill.name))
            .collect();
        let set = match Set::asked(&asked, &fills) {
            Ok(set) => set,
            Err(why) => return Ok(Err(format!("[invalid_request] {why}"))),
        };
        Ok(crate::inferlet::process::read_weights(self, set)
            .await
            .map_err(|why| format!("{why:#}")))
    }
}
