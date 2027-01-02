//! A VAE by itself, told from its weights: one a latent image model holds beside
//! its own (`vaes`, `models/lib/vae.poem`), for a picture to be decoded by.

use anyhow::{Result, bail};

use checkpoint::file::{Metadata, RawTensor};

use poem::Arg;

use crate::slot::Kind;

pub const KIND: Kind = Kind {
    name: "vaes",
    one: "a VAE",
    none: "no VAE",
    with: None,
    alike: false,
    opens: |_| Arg::Int(1),
    is: is_vae,
    plain,
    made_for,
    reads: |_, _| Ok(Vec::new()),
};

/// Where a file keeps a VAE's weights: its own, or one cut out of a model's.
const KEPT_AT: &[&str] = &["", "vae.", "first_stage_model."];

/// What reads the latents first, as most name it and as Wan's and Qwen-Image's
/// do.
const FIRST: &[&str] = &["decoder.conv_in.weight", "decoder.conv1.weight"];

/// The first weight of the decoder `metadata` describes, and where it is kept.
fn first(metadata: &Metadata) -> Option<(&'static str, &RawTensor)> {
    KEPT_AT.iter().find_map(|at| {
        let first = metadata.weights().find(|raw| {
            let name = raw.name.strip_prefix(at);
            // (a picture's is a convolution of two axes, a clip's of three)
            name.is_some_and(|name| FIRST.contains(&name)) && matches!(raw.shape.len(), 4 | 5)
        });
        Some((*at, first?))
    })
}

/// Whether what `metadata` describes is a VAE by itself: most of it is, where
/// beside one in a model's file most is the model.
fn is_vae(metadata: &Metadata) -> bool {
    let Some((at, _)) = first(metadata) else {
        return false;
    };
    let own = metadata.weights().filter(|raw| {
        let name = raw.name.strip_prefix(at);
        name.is_some_and(|name| name.starts_with("decoder.") || name.starts_with("encoder."))
    });
    2 * own.count() >= metadata.weights().count()
}

fn made_for(metadata: &Metadata) -> Option<String> {
    let channels = first(metadata)?.1.shape.get(1)?;
    Some(format!("latents of {channels} channels"))
}

fn plain(metadata: &Metadata) -> Result<()> {
    let encodes = metadata.weights().any(|raw| raw.name.contains("encoder."));
    if !encodes {
        bail!("it is the decoder of a VAE alone, and pie lays one with its encoder");
    }
    Ok(())
}
