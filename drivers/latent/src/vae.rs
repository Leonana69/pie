//! The VAE a request names (`vae`), to decode its pictures by and to encode
//! those it reads, in place of the model's own.
//!
//! A model that holds others beside its own states the `slots` they are laid in
//! (its meta's `vaes`), each a value of its switch `vae`. An instance serves one
//! request, so every lane of its VAE's readings ([`crate::on`]) takes the one
//! asked for.

use std::cell::RefCell;

use compat::ApiError;
use inferlet::latent::prelude::*;
use serde_json::Value;

use crate::slots::Fill;

/// The key a request names one by, and the switch that turns it on.
const VAE: &str = "vae";

thread_local! {
    static SLOT: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// The first slot `meta` states for a VAE beside the model's own.
fn slot(meta: &Value) -> Option<&str> {
    meta.pointer("/vaes/slots/0")?.as_str()
}

/// What lays the VAE `named`, and has every lane from here on read it; `None`
/// where a request names none.
pub fn open<'a>(
    named: Option<&'a str>,
    meta: &'a Value,
) -> std::result::Result<Option<Fill<'a>>, ApiError> {
    let Some(name) = named else {
        return Ok(None);
    };
    let slot = slot(meta).ok_or_else(|| {
        ApiError::openai(
            "this model decodes by its own VAE alone: it is served for no other (`-a vaes=1`)",
            Some(VAE),
        )
    })?;
    SLOT.with(|held| *held.borrow_mut() = Some(slot.to_string()));
    Ok(Some(Fill {
        key: VAE,
        slot,
        name,
        reads: None,
    }))
}

/// Turns the one asked for on for lane `at` of `pass`, one of `reading`.
pub fn on(pass: &ForwardPass, at: u32, reading: &str) -> Result<()> {
    if !reading.starts_with("vae.") {
        return Ok(());
    }
    SLOT.with(|held| match held.borrow().as_deref() {
        Some(slot) => pass.switch(at, VAE, slot),
        None => Ok(()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_vae_is_laid_in_the_slot_the_model_states() {
        let meta = json!({"vaes": {"slots": ["vaes.0"]}});
        assert_eq!(open(None, &json!({})).unwrap(), None);
        let fill = open(Some("soft"), &meta).unwrap().unwrap();
        assert_eq!((fill.slot, fill.name), ("vaes.0", "soft"));
        let refused = open(Some("soft"), &json!({})).unwrap_err();
        assert_eq!(refused.body["error"]["param"], "vae");
    }
}
