//! An IP-Adapter for a diffusion model and the image encoder it reads a picture
//! by, two files that are laid in one slot (`look`, `models/lib/look.poem`). The
//! plain kind is read, whose rows are one linear over a picture's embedding;
//! which encoder makes that is told from its width.

use anyhow::{Result, bail};

use checkpoint::file::Metadata;
use poem::Arg;

use crate::slot::{Kind, With};

pub const KIND: Kind = Kind {
    name: "look",
    one: "an IP-Adapter",
    none: "no IP-Adapter",
    with: Some(With {
        is: is_encoder,
        fits: |program, adapter| {
            let meta: serde_json::Value = serde_json::from_str(&program.meta()).unwrap_or_default();
            prompt_width(adapter).is_some_and(|width| meta["look"]["width"] == width)
        },
    }),
    alike: false,
    opens: |metadata| Arg::Str(encoder_of(metadata).map_or("", |it| it.argument).into()),
    is: is_adapter,
    plain,
    made_for,
    reads: |_, _| Ok(Vec::new()),
};

/// An image encoder an adapter's rows are made by.
struct Encoder {
    /// As a program's argument `look` names it (`models/lib/look.poem`'s
    /// `LOOKS`).
    argument: &'static str,
    title: &'static str,
    /// The width it embeds a picture at, and that of its layers.
    embeds: i64,
    hidden: i64,
}

const ENCODERS: [Encoder; 2] = [
    Encoder {
        argument: "bigg",
        title: "CLIP ViT-bigG/14",
        embeds: 1280,
        hidden: 1664,
    },
    Encoder {
        argument: "vit_h",
        title: "CLIP ViT-H/14",
        embeds: 1024,
        hidden: 1280,
    },
];

/// What an adapter of the plain kind makes its rows of a picture by, and where an
/// encoder keeps what embeds one.
const PROJECTION: &str = "image_proj.proj.weight";
const EMBEDS: &str = "visual_projection.weight";

fn shape_of<'a>(metadata: &'a Metadata, name: &str) -> Option<&'a [i64]> {
    (metadata.weights())
        .find(|raw| raw.name == name)
        .map(|raw| raw.shape.as_slice())
}

fn is_adapter(metadata: &Metadata) -> bool {
    (metadata.weights()).any(|raw| raw.name.starts_with("ip_adapter."))
}

/// The encoder the adapter `metadata` describes reads a picture by, or the one
/// it is.
fn encoder_of(metadata: &Metadata) -> Option<&'static Encoder> {
    let width = match shape_of(metadata, PROJECTION) {
        Some(&[_, width]) => width,
        Some(_) => return None,
        None => *shape_of(metadata, EMBEDS)?.first()?,
    };
    ENCODERS.iter().find(|encoder| encoder.embeds == width)
}

/// Whether what `metadata` describes is an image encoder adapters read by, and
/// nothing else: a CLIP's half that reads pictures.
fn is_encoder(metadata: &Metadata) -> bool {
    let embeds = shape_of(metadata, EMBEDS);
    let known = |encoder: &Encoder| embeds == Some(&[encoder.embeds, encoder.hidden]);
    ENCODERS.iter().any(known)
        && !(metadata.weights()).any(|raw| raw.name.starts_with("text_model."))
}

/// How wide a prompt the model reads that the adapter `metadata` describes was
/// made for.
fn prompt_width(metadata: &Metadata) -> Option<i64> {
    shape_of(metadata, "ip_adapter.1.to_k_ip.weight")?
        .get(1)
        .copied()
}

fn made_for(metadata: &Metadata) -> Option<String> {
    let width = u64::try_from(prompt_width(metadata)?).unwrap_or(0);
    Some(crate::control::family(width))
}

/// Refuses an adapter of another kind, which holds the same keys and values and
/// reads a picture another way, and one without the encoder it was trained with.
fn plain(metadata: &Metadata) -> Result<()> {
    let Some(projection) = shape_of(metadata, PROJECTION) else {
        bail!(
            "it is an IP-Adapter of another kind (Plus or FaceID): pie reads the plain one, whose \
             `image_proj.proj` is one linear over a picture's embedding"
        );
    };
    let Some(encoder) = encoder_of(metadata) else {
        let read: Vec<_> = ENCODERS.iter().map(|encoder| encoder.title).collect();
        bail!(
            "it is an IP-Adapter that reads a picture embedded {} wide, and pie embeds one by {}",
            projection.last().unwrap_or(&0),
            read.join(" or ")
        );
    };
    match shape_of(metadata, EMBEDS) {
        Some(held) if held == [encoder.embeds, encoder.hidden] => Ok(()),
        None => bail!(
            "it is an IP-Adapter, which is read with the image encoder it was trained with, {}: \
             name its file by `--parts`",
            encoder.title
        ),
        Some(_) => bail!(
            "it is an IP-Adapter that reads a picture by {}, and `--parts` names another image \
             encoder",
            encoder.title
        ),
    }
}
