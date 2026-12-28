//! The pictures a request is told its lines, its pose or its depth by
//! (`control`): a ControlNet's.
//!
//! A model drawn under some states it (its meta's `control`): the `slots` each
//! picture's ControlNet is laid in, one of the files the deployment reads its
//! LoRAs from, and the `hint` each makes of a picture, so many `channels` a
//! cell of `compression` pixels a side. Its `control` reading turns a picture's
//! pixels into that hint, once; a `denoise` lane under the control is given it
//! at every step, by its switch (`control_1`), beside how strongly it counts.
//! A step outside the part of the drawing a control is asked for turns the
//! switch off, and takes no longer than one of no control.

use compat::ApiError;
use compat::images::ImageRequest;
use inferlet::latent::prelude::*;
use inferlet::media::{Filter, Frames};
use serde_json::Value;

use crate::{Failed, on, start};

/// The reading that makes a picture's hint, and the key a request asks by.
const CONTROL: &str = "control";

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
        Ok(Some(Stated {
            slots,
            channels: count(hint, "channels")?,
            compression: count(hint, "compression")?,
        }))
    }
}

/// A picture a request is told what to draw by, as sent.
struct Asked {
    name: String,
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
) -> std::result::Result<Option<Opened>, Failed> {
    if req.controls.is_empty() {
        return Ok(None);
    }
    let stated = Stated::of(&inferlet::meta::meta_value()?)?.ok_or_else(|| {
        refused(
            "this model is told nothing by a picture: it is served for no ControlNet (`-a \
             controls=1` for one)",
        )
    })?;
    let (asked, most) = (req.controls.len(), stated.slots.len());
    if asked > most {
        let why = format!("`control` names {asked} pictures, and this model is served for {most}");
        return Err(refused(why).into());
    }
    let mut asked = Vec::new();
    for control in &req.controls {
        asked.push(Asked {
            name: control.name.clone(),
            picture: start::decoded(&control.picture, CONTROL, body).await?,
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

    /// The ControlNet of each, and the slot it is laid in.
    pub fn fills(&self) -> Vec<inferlet::loras::Fill> {
        (self.asked.iter().zip(&self.stated.slots))
            .map(|(asked, slot)| inferlet::loras::Fill {
                slot: slot.clone(),
                name: asked.name.clone(),
            })
            .collect()
    }

    /// The size drawn under the first of them where the request names none
    /// ([`compat::start::size_of`]).
    pub fn size(&self, most: u64, multiple: u32) -> (u32, u32) {
        let picture = &self.asked[0].picture;
        compat::start::size_of((picture.width(), picture.height()), most, multiple)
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
            ..
        } = self.stated;
        let mut controls = Vec::new();
        for (at, asked) in self.asked.into_iter().enumerate() {
            let picture = start::covering(asked.picture, size, Filter::Lanczos)?;
            let cells = [size.1 / compression, size.0 / compression, channels];
            controls.push(Control {
                hint: hint(pipe, at, &picture, cells)?,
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
    strength: Channel,
    over: (f32, f32),
    switch: String,
}

impl Control {
    /// It over a latent of `height` by `width`, its hint a stand-in: what a
    /// pass of that size is weighed with, and nothing is drawn by.
    pub fn sized(&self, height: u32, width: u32) -> Control {
        let shape = self.hint.shape();
        let channels = shape.dims().last().copied().unwrap_or(1);
        Control {
            hint: Channel::new([1, height, width, channels], dtype::f32),
            strength: self.strength,
            over: self.over,
            switch: self.switch.clone(),
        }
    }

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
        pass.input(at, &format!("{}_strength", self.switch), &self.strength)
    }
}

fn within((from, to): (f32, f32), step: u32, steps: u32) -> bool {
    // (a step's bound a request writes as a fraction lands on it)
    const SLACK: f32 = 1e-4;
    let at = |step: u32| step as f32 / steps.max(1) as f32;
    at(step) + SLACK >= from && at(step + 1) <= to + SLACK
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
        }});
        let want = Stated {
            slots: vec!["control.0".into(), "control.1".into()],
            channels: 320,
            compression: 8,
        };
        assert_eq!(Stated::of(&meta), Ok(Some(want)));
        meta["control"]["hint"] = json!({});
        assert!(Stated::of(&meta).unwrap_err().contains("channels"));
    }
}
