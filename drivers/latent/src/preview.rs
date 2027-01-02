//! Pictures shown while they are drawn, to a request that streams them
//! ([`compat::partial`]).
//!
//! At a step it is shown at, the picture is what the denoiser makes of it
//! then, its sample less the noise it says is left (`x - sigma * v`), each of
//! its latents a pixel by the colours the model states (`latent.preview`,
//! [`inferlet::preview`]). The step's own pass mixes them, into a ring of its
//! own that holds as many as it is sent for: the loop's passes are all sent
//! ahead of the first that is read, so none waits for its client. A model that
//! states no colours is drawn as any, and shows nothing on the way.

use std::cell::RefCell;

use compat::ApiError;
use compat::partial::{self, Events, Partials};
use inferlet::Response;
use inferlet::frames::{Frames, ImageFormat};
use inferlet::latent::prelude::*;
use inferlet::preview::Preview;
use inferlet::serve::SseStream;

use crate::{Drawn, Failed};

/// A request's stream: begun with its first event, so that whatever is
/// refused before it is a plain answer of its own status.
pub struct Stream {
    asked: Partials,
    events: Events,
    out: Option<SseStream>,
    /// The size drawn.
    pub size: (u32, u32),
    /// When one was last shown, in nanoseconds of the host's own clock.
    last: Option<u64>,
    sent: u32,
}

/// What a loop keeps of its steps for a stream.
pub struct Shown {
    /// For each pass built, each item's: `[rows, 3]` of the colours in
    /// [-1, 1]. (A channel the host reads is one pass's. Every pass keeps
    /// them, at steps no client is shown too: other passes for those would be
    /// more than the loop's own channels bind.)
    rings: RefCell<Vec<Vec<Channel>>>,
    /// For each evaluation sent, whose rings it keeps them in.
    sent: RefCell<Vec<usize>>,
    items: u32,
    factors: Channel,
    bias: Channel,
    /// `[height, width]` in latents.
    cells: [u32; 2],
    /// For each evaluation of the loop, the step it ends, where that is shown.
    steps: Vec<Option<u32>>,
    of: u32,
}

impl Stream {
    pub fn new(asked: Partials, events: Events) -> Stream {
        Stream {
            asked,
            events,
            out: None,
            size: (0, 0),
            last: None,
            sent: 0,
        }
    }

    /// What a loop of `evaluations`, over `steps` steps of `items` latents of
    /// `[height, width, channels]`, is to keep; `None` where it shows nothing.
    pub fn shown(
        &self,
        [height, width, channels]: [u32; 3],
        items: u32,
        steps: u32,
        evaluations: u32,
    ) -> std::result::Result<Option<Shown>, String> {
        let Some(colours) = Preview::of(&inferlet::meta::meta_value()?, channels)? else {
            return Ok(None);
        };
        let ended = ends(steps, evaluations);
        let shows = ended.map(|step| step.filter(|&step| self.asked.shows(step, steps)));
        let steps_shown: Vec<Option<u32>> = shows.collect();
        if steps_shown.iter().all(Option::is_none) {
            return Ok(None);
        }
        Ok(Some(Shown {
            rings: RefCell::default(),
            sent: RefCell::default(),
            items,
            factors: Channel::from_shaped([channels, 3], colours.factors.concat()),
            bias: Channel::from_shaped([1, 3], colours.bias.to_vec()),
            cells: [height, width],
            steps: steps_shown,
            of: steps,
        }))
    }

    fn send(&mut self, event: &serde_json::Value) -> std::result::Result<(), Failed> {
        let out = match &mut self.out {
            Some(out) => out,
            None => {
                let opened = Response::sse().map_err(|_| "the host opens no stream")?;
                self.out.insert(opened)
            }
        };
        out.send_json(event["type"].as_str(), event);
        Ok(())
    }

    /// Reads what evaluation `at` kept, once it is there, and sends it where
    /// it is time to.
    pub async fn show(&mut self, shown: &Shown, at: usize) -> std::result::Result<(), Failed> {
        let rings = shown.kept(at).ok_or("a step kept no preview")?;
        let mut seen = Vec::with_capacity(rings.len());
        for ring in &rings {
            seen.push(ring.take_host::<Vec<f32>>().await?);
        }
        let Some(step) = shown.steps.get(at).copied().flatten() else {
            return Ok(());
        };
        let now = inferlet::monotonic_now_ns();
        if let (Partials::Every(seconds), Some(last)) = (self.asked, self.last)
            && (now.saturating_sub(last) as f32) < seconds * 1e9
        {
            return Ok(());
        }
        self.last = Some(now);
        let [height, width] = shown.cells;
        for (item, colours) in seen.iter().enumerate() {
            let rgb: Vec<u8> = (soft(colours, height as usize, width as usize).into_iter())
                .map(byte)
                .collect();
            let picture = Frames::from_rgb8(&rgb, width, height, 1, 0.0)?;
            let png = picture.encode(ImageFormat::Png, None)?.bytes();
            let of = (step, shown.of);
            let event = (self.events).partial(&png, self.size, item as u32, self.sent, of);
            self.send(&event)?;
        }
        self.sent += 1;
        Ok(())
    }

    /// Ends with the pictures `drawn`, at the request's `seed`.
    pub fn finish(mut self, drawn: &Drawn, seed: u32) -> std::result::Result<Response, Response> {
        let trace = (drawn.trace.as_ref()).map(serde_json::to_value);
        let trace = trace.transpose().map_err(|e| e.to_string())?;
        for (at, png) in drawn.pngs.iter().enumerate() {
            let mut event = self.events.completed(png, drawn.size, at as u32);
            event["seed"] = seed.into();
            if let Some(trace) = &trace {
                event["trace"] = trace.clone();
            }
            self.send(&event).map_err(Failed::into_error)?;
        }
        Ok(self
            .out
            .map_or_else(|| Response::empty(200), SseStream::finish))
    }

    /// Ends with `error`: its own answer where nothing is sent yet.
    pub fn fail(self, error: ApiError) -> std::result::Result<Response, Response> {
        let Some(mut out) = self.out else {
            return Err(error.into());
        };
        out.send_json(Some("error"), &partial::failed(&error));
        Ok(out.finish())
    }
}

impl Shown {
    /// For the epilogue of a pass being built: keeps `item`'s `denoised`
    /// latent, `[rows, channels]`, of as many steps as the pass is `sends`
    /// for.
    pub fn keep(&self, sends: u32) -> impl Fn(u32, &Tensor) + 'static + use<> {
        let [height, width] = self.cells;
        let ring = |_| Channel::new([height * width, 3], dtype::f32).capacity(sends);
        let rings: Vec<Channel> = (0..self.items).map(ring).collect();
        self.rings.borrow_mut().push(rings.clone());
        let (factors, bias) = (self.factors, self.bias);
        move |item, denoised| {
            let ring = rings[item as usize];
            let seen = matmul(denoised, factors.read());
            ring.put(&seen + &broadcast(bias.read(), ring.shape()));
        }
    }

    /// The pass built last.
    pub fn newest(&self) -> usize {
        self.rings.borrow().len().saturating_sub(1)
    }

    /// The next evaluation is sent, by the pass `by`.
    pub fn sent(&self, by: usize) {
        self.sent.borrow_mut().push(by);
    }

    fn kept(&self, at: usize) -> Option<Vec<Channel>> {
        let by = self.sent.borrow().get(at).copied()?;
        self.rings.borrow().get(by).cloned()
    }
}

/// The step each of `evaluations` ends, of `steps`, counted from 1: a solver
/// that evaluates twice a step ends one with its second, and the last step
/// with the last evaluation it makes.
fn ends(steps: u32, evaluations: u32) -> impl Iterator<Item = Option<u32>> {
    let each = evaluations.div_ceil(steps.max(1)).max(1);
    (1..=evaluations).map(move |k| match k {
        _ if k == evaluations => Some(steps),
        _ => k.is_multiple_of(each).then_some(k / each),
    })
}

/// `colours`, `height` rows of `width`, each averaged with those around it (1,
/// 2, 1 each way): a latent holds more than its colour, which shows as a grain
/// from one to the next.
fn soft(colours: &[f32], height: usize, width: usize) -> Vec<f32> {
    let at = |y: usize, x: usize, c: usize| colours[(y * width + x) * 3 + c];
    let near = |i: usize, end: usize| [i.saturating_sub(1), i, i, (i + 1).min(end - 1)];
    let mut out = Vec::with_capacity(colours.len());
    for y in 0..height {
        for x in 0..width {
            for c in 0..3 {
                let sum = near(y, height).map(|y| near(x, width).map(|x| at(y, x, c)));
                out.push(sum.iter().flatten().sum::<f32>() / 16.0);
            }
        }
    }
    out
}

/// A colour in [-1, 1] as a byte.
fn byte(colour: f32) -> u8 {
    ((colour + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_of_two_evaluations_is_shown_once() {
        let of = |steps, evaluations| ends(steps, evaluations).collect::<Vec<_>>();
        assert_eq!(of(3, 3), [Some(1), Some(2), Some(3)]);
        assert_eq!(of(2, 4), [None, Some(1), None, Some(2)]);
        // (one that lands its last step in one evaluation)
        assert_eq!(of(3, 5), [None, Some(1), None, Some(2), Some(3)]);
    }

    #[test]
    fn a_colour_is_averaged_with_those_around_it() {
        assert_eq!(soft(&[0.5; 18], 2, 3), [0.5; 18]);
        // one row of three: a light in its middle
        let row = [[0.0; 3], [1.0; 3], [0.0; 3]].concat();
        let spread = [[0.25; 3], [0.5; 3], [0.25; 3]].concat();
        assert_eq!(soft(&row, 1, 3), spread);
    }

    #[test]
    fn a_colour_past_its_range_is_its_end() {
        assert_eq!([-2.0, -1.0, 0.0, 1.0, 3.0].map(byte), [0, 0, 128, 255, 255]);
    }
}
