//! The pictures a request is told its lines, its pose or its depth by
//! (`control`): a ControlNet's.
//!
//! A model drawn under some states it (its meta's `control`): the `slots` each
//! picture's ControlNet is laid in, one of the files the deployment keeps for
//! its slots (`[slots] folder`), and the `hint` each makes of a picture, so many `channels` a
//! cell of `compression` pixels a side. Its `control` reading turns a picture's
//! pixels into that hint, once; a `denoise` lane under the control is given it
//! at every step, by its switch (`control_1`), beside how strongly it counts.
//! Of one that reads many kinds of picture (a union), the reading
//! `control_union`, told which this is (`control_1_kind`, a place in the
//! `kinds` the meta names) and that hint's mean (`control_1_mean`), makes what
//! is added to each of its cells (`control_1_shift`), and what the lane under
//! it adds to its timestep's embedding (`control_1_given`, zeros under any
//! other).
//! A step outside the part of the drawing a control is asked for turns the
//! switch off, and takes no longer than one of no control.

use std::collections::BTreeMap;

use compat::ApiError;
use compat::images::ImageRequest;
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames};
use serde_json::Value;

use crate::{Failed, on, reference};

/// The reading that makes a picture's hint, and the key a request asks by.
const CONTROL: &str = "control";

/// The reading that makes what a union shifts that hint by.
const UNION: &str = "control_union";

fn refused(why: impl Into<String>) -> ApiError {
    ApiError::openai(why, Some(CONTROL))
}

/// The switch that turns the `at`-th control on for a lane.
fn switch(at: usize) -> String {
    format!("control_{}", at + 1)
}

/// What a model states of the controls it is drawn under.
#[derive(Debug, PartialEq)]
struct Stated {
    slots: Vec<String>,
    channels: u32,
    compression: u32,
    /// Where a union that reads many kinds of picture keeps each, by name.
    kinds: BTreeMap<String, i32>,
    /// How wide what a union gives a lane beside its hint is; `None` where the
    /// model is drawn under none.
    given: Option<u32>,
}

impl Stated {
    /// `meta`'s `control`; `None` where it states none.
    fn of(meta: &Value) -> std::result::Result<Option<Stated>, String> {
        let Some(control) = meta.get(CONTROL) else {
            return Ok(None);
        };
        let count = |at: &Value, key: &str| {
            (at.get(key).and_then(Value::as_u64))
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("the model's `control` states no `{key}`"))
        };
        let hint = &control["hint"];
        let slots: Vec<String> = (control["slots"].as_array().into_iter().flatten())
            .filter_map(|slot| slot.as_str().map(str::to_string))
            .collect();
        if slots.is_empty() {
            return Err("the model's `control` states no `slots`".into());
        }
        let kinds = match control.get("kinds") {
            None => BTreeMap::new(),
            Some(kinds) => serde_json::from_value(kinds.clone()).map_err(|why| {
                format!("the model's `control` states its `kinds` wrongly: {why}")
            })?,
        };
        Ok(Some(Stated {
            slots,
            given: match kinds.is_empty() {
                true => None,
                false => Some(count(control, "given")?),
            },
            kinds,
            channels: count(hint, "channels")?,
            compression: count(hint, "compression")?,
        }))
    }
}

impl Stated {
    /// Why no picture of the kind `kind` is read.
    fn no_kind(&self, kind: &str) -> String {
        if self.kinds.is_empty() {
            return format!(
                "names a picture's `kind`, `{kind}`: a ControlNet of this model draws by one \
                 kind, the one it was made for"
            );
        }
        let kinds: Vec<_> = self.kinds.keys().map(|kind| format!("`{kind}`")).collect();
        format!(
            "names a picture's `kind`, `{kind}`, which is none a ControlNet of this model draws \
             by: {}",
            kinds.join(", ")
        )
    }
}

/// A picture a request is told what to draw by, as sent.
struct Asked {
    name: String,
    /// What it is, of the kinds its ControlNet reads, and that one's place.
    kind: Option<(String, i32)>,
    picture: Frames,
    strength: f32,
    /// The part of the drawing's steps it counts in, from 0 to 1.
    over: (f32, f32),
}

/// All those of a request.
pub struct Opened {
    asked: Vec<Asked>,
    stated: Stated,
}

/// The pictures `req` is told what to draw by; `None` where it names none. A
/// model that holds no control refuses them before any is fetched.
pub async fn open(
    req: &ImageRequest,
    body: &inferlet::serve::Blob,
    meta: &Value,
) -> std::result::Result<Option<Opened>, Failed> {
    if req.controls.is_empty() {
        return Ok(None);
    }
    let stated = Stated::of(meta)?.ok_or_else(|| {
        refused(
            "this model is told nothing by a picture: it is served for no ControlNet (`-a \
             control=1` for one)",
        )
    })?;
    let (asked, most) = (req.controls.len(), stated.slots.len());
    if asked > most {
        let why = format!("`control` names {asked} pictures, and this model is served for {most}");
        return Err(refused(why).into());
    }
    let mut asked = Vec::new();
    for control in &req.controls {
        let kind = match &control.kind {
            None => None,
            Some(kind) => match stated.kinds.get(kind) {
                Some(&at) => Some((kind.clone(), at)),
                None => return Err(refused(format!("`control` {}", stated.no_kind(kind))).into()),
            },
        };
        asked.push(Asked {
            name: control.name.clone(),
            kind,
            picture: (reference::decoded(&control.picture, body, false).await)
                .map_err(|why| refused(format!("a picture of `control`: {why}")))?,
            strength: control.strength,
            over: (control.start, control.end),
        });
    }
    Ok(Some(Opened { asked, stated }))
}

impl Opened {
    pub fn pictures(&self) -> usize {
        self.asked.len()
    }

    /// Has the ControlNet of each laid in the slot that is its.
    pub fn lay(&self) -> std::result::Result<(), ApiError> {
        let fills = (self.asked.iter().zip(&self.stated.slots)).map(|(asked, slot)| {
            let kind = asked.kind.as_ref().map(|(kind, _)| kind.as_str());
            (slot.as_str(), asked.name.as_str(), kind)
        });
        inferlet::model::lay(fills).map_err(refused)
    }

    /// The size drawn under the first of them where the request names none: as
    /// many pixels as `most` in its shape, each side a multiple of `multiple`.
    pub fn size(&self, most: u64, multiple: u32) -> (u32, u32) {
        let picture = &self.asked[0].picture;
        reference::scaled(picture.width(), picture.height(), most as f64, multiple)
    }

    /// What they are over a latent of `height` by `width` before any is read,
    /// their hints stand-ins: what a pass of that size is weighed with.
    pub fn weighed(&self, height: u32, width: u32) -> Vec<Control> {
        let shape = [1, height, width, self.stated.channels];
        (self.asked.iter().enumerate())
            .map(|(at, asked)| Control {
                hint: Channel::new(shape, dtype::f32),
                given: self.stated.given.map(nothing),
                strength: Channel::from([asked.strength]),
                over: asked.over,
                switch: switch(at),
            })
            .collect()
    }

    /// Each one's hint for a picture of `size`, laid over it as a picture
    /// started from is.
    pub fn read(
        self,
        pipe: &Pipeline,
        size: (u32, u32),
    ) -> std::result::Result<Vec<Control>, Failed> {
        let Stated {
            channels,
            compression,
            given,
            ..
        } = self.stated;
        let mut controls = Vec::new();
        for (at, asked) in self.asked.into_iter().enumerate() {
            let picture = covering(&asked.picture, size)?;
            let cells = [size.1 / compression, size.0 / compression, channels];
            let hint = hint(pipe, at, &picture, cells)?;
            let (hint, given) = match (asked.kind, given) {
                (Some((_, kind)), Some(wide)) => {
                    let (hint, given) = union(pipe, at, &hint, cells, kind, wide)?;
                    (hint, Some(given))
                }
                (_, given) => (hint, given.map(nothing)),
            };
            controls.push(Control {
                hint,
                given,
                strength: Channel::from([asked.strength]),
                over: asked.over,
                switch: switch(at),
            });
        }
        Ok(controls)
    }
}

/// What the denoise loop reads of one: its hint, how strongly it counts, and
/// the part of the steps it does in.
pub struct Control {
    hint: Channel,
    /// What the lane adds to its timestep's embedding, where the model may be
    /// drawn under a union: zeros under any other.
    given: Option<Channel>,
    strength: Channel,
    over: (f32, f32),
    switch: String,
}

impl Control {
    /// Whether step `step` of `steps` is drawn under it: one that begins no
    /// sooner than its part does, and ends no later.
    pub fn counts(&self, step: u32, steps: u32) -> bool {
        within(self.over, step, steps)
    }

    /// Turns it on for lane `at` of `pass`.
    pub fn on(&self, pass: &ForwardPass, at: u32) -> Result<()> {
        pass.switch(at, &self.switch, "on")
    }

    /// Gives lane `at`, of the latents it is drawn over, what it reads.
    pub fn bind(&self, pass: &ForwardPass, at: u32) -> Result<()> {
        pass.input(at, &format!("{}_hint", self.switch), &self.hint)?;
        if let Some(given) = &self.given {
            pass.input(at, &format!("{}_given", self.switch), given)?;
        }
        pass.input(at, &format!("{}_strength", self.switch), &self.strength)
    }
}

/// `picture` over a drawing of `width` by `height`: as large as covers it, and
/// cut to it about its middle.
fn covering(picture: &Frames, (width, height): (u32, u32)) -> std::result::Result<Frames, String> {
    let (w, h) = (f64::from(picture.width()), f64::from(picture.height()));
    let scale = (f64::from(width) / w).max(f64::from(height) / h);
    let across = ((w * scale).round() as u32).max(width);
    let down = ((h * scale).round() as u32).max(height);
    let picture = picture.resize(across, down, Filter::Lanczos)?;
    if (across, down) == (width, height) {
        return Ok(picture);
    }
    let (left, top) = ((across - width) / 2, (down - height) / 2);
    picture.crop(left as i32, top as i32, width, height, (0, 0, 0))
}

fn within((from, to): (f32, f32), step: u32, steps: u32) -> bool {
    // (a step's bound a request writes as a fraction lands on it)
    const SLACK: f32 = 1e-4;
    let at = |step: u32| step as f32 / steps.max(1) as f32;
    at(step) + SLACK >= from && at(step + 1) <= to + SLACK
}

/// What a lane adds to its timestep's embedding, `wide`, under a control that
/// gives it nothing.
fn nothing(wide: u32) -> Channel {
    Channel::from_shaped([wide], vec![0.0f32; wide as usize])
}

/// What the `at`-th control, a union, makes of the `hint` it read of a picture
/// of the kind `kind`, and what it gives the lane beside, so `wide`.
fn union(
    pipe: &Pipeline,
    at: usize,
    hint: &Channel,
    [height, width, channels]: [u32; 3],
    kind: i32,
    wide: u32,
) -> std::result::Result<(Channel, Channel), Failed> {
    let pass = ForwardPass::new();
    on(&pass, 0, UNION, "latents")?;
    let control = switch(at);
    pass.switch(0, &control, "on")?;
    let row = Channel::from_shaped([1, 1], vec![kind]);
    pass.input(0, &format!("{control}_kind"), &row)?;
    let (hint, cells) = (*hint, height * width);
    let mean = Channel::new([channels], dtype::f32).queued();
    pass.prologue(move || {
        let columns = transpose(reshape(hint.read(), [cells, channels]));
        mean.put(reduce_sum(columns) * (1.0 / cells as f32));
    });
    pass.input(0, &format!("{control}_mean"), &mean)?;
    let shape = [1, height, width, channels];
    let made = Channel::new(shape, dtype::f32).queued();
    let given = Channel::new([wide], dtype::f32).queued();
    pass.epilogue(move || {
        let shift = intrinsics::output(0, &format!("{control}_shift"));
        made.put(hint.read() + broadcast(reshape(shift, [1, 1, 1, channels]), shape));
        let row = intrinsics::output(0, &format!("{control}_given"));
        given.put(reshape(row, [wide]));
    });
    pass.submit(pipe)?;
    Ok((made, given))
}

/// What the `at`-th control reads of `picture`, `[1, height, width, channels]`.
fn hint(
    pipe: &Pipeline,
    at: usize,
    picture: &Frames,
    [height, width, channels]: [u32; 3],
) -> std::result::Result<Channel, Failed> {
    let pixels = Channel::seeded([1, picture.height(), picture.width(), 3], dtype::f32);
    pixels.set_frames(picture)?;
    let pass = ForwardPass::new();
    on(&pass, 0, CONTROL, "latents")?;
    let control = switch(at);
    pass.switch(0, &control, "on")?;
    pass.input(0, "pixels", &pixels)?;
    let hint = Channel::new([1, height, width, channels], dtype::f32).queued();
    pass.epilogue(move || {
        hint.put(reshape(
            intrinsics::output_rows(0, &format!("{control}_hint"), height * width),
            [1, height, width, channels],
        ));
    });
    pass.submit(pipe)?;
    Ok(hint)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_control_counts_in_the_steps_of_its_part() {
        let steps = |over| -> Vec<u32> { (0..10).filter(|&k| within(over, k, 10)).collect() };
        assert_eq!(steps((0.0, 1.0)), (0..10).collect::<Vec<_>>());
        assert_eq!(steps((0.0, 0.6)), (0..6).collect::<Vec<_>>());
        assert_eq!(steps((0.3, 0.6)), [3, 4, 5]);
        assert_eq!(steps((0.25, 0.55)), [3, 4]);
    }

    #[test]
    fn a_model_states_the_controls_it_is_drawn_under() {
        assert_eq!(Stated::of(&json!({})), Ok(None));
        let mut meta = json!({"control": {
            "slots": ["control.0", "control.1"],
            "hint": {"channels": 320, "compression": 8},
            "kinds": {"pose": 0, "depth": 1}, "given": 1280,
        }});
        let want = Stated {
            slots: vec!["control.0".into(), "control.1".into()],
            channels: 320,
            compression: 8,
            kinds: BTreeMap::from([("depth".into(), 1), ("pose".into(), 0)]),
            given: Some(1280),
        };
        let why = want.no_kind("tile");
        assert!(
            why.contains("`tile`") && why.ends_with("`depth`, `pose`"),
            "{why}"
        );
        assert_eq!(Stated::of(&meta), Ok(Some(want)));
        meta["control"]["hint"] = json!({});
        assert!(Stated::of(&meta).unwrap_err().contains("channels"));
    }
}
