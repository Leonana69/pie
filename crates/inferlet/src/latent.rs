use crate::eta::{
    Channel, ForwardPass, Pipeline, broadcast, gather, max_elem, min_elem, normal, reduce_sum,
    reshape, sqrt,
};
use crate::model::{ScheduleFact, ScheduleKind, Solver};
use crate::pieces::{Mark, Pieces};
use eta_dsl::Tensor;

mod conditions;
pub use conditions::conditioned;

pub mod prelude {
    pub use super::{
        Ancestral, DenoiseLoop, Dpm2m, Dpm2mChannels, KDpm2m, KSteps, PromptTemplate, ReadSchedule,
        SamplingSchedule, Trace, TrainedSigmas, UniPc, apg, at, cfg_combine, conditioned, cut,
        cut_prompt, dynamic_shift, euler_step, noise, rng_state,
    };
    pub use crate::eta::prelude::*;
}

/// How a model's text encoder reads a prompt: the text its release writes
/// around one, and how many rows of its own it cuts from the encoder's output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptTemplate {
    before: String,
    after: String,
    /// The leading rows of the encoder's output the denoiser does not read.
    pub drop: u32,
}

impl Default for PromptTemplate {
    /// The prompt's text alone.
    fn default() -> Self {
        Self {
            before: String::new(),
            after: String::new(),
            drop: 0,
        }
    }
}

impl PromptTemplate {
    /// `pattern` is text with one `{}` where the prompt goes.
    pub fn new(pattern: &str, drop: u32) -> Result<Self, String> {
        match pattern.split_once("{}") {
            Some((before, after)) if !after.contains("{}") => Ok(Self {
                before: before.into(),
                after: after.into(),
                drop,
            }),
            _ => Err(format!(
                "a prompt's template is a pattern with one `{{}}` where the prompt goes, not \
                 {pattern:?}"
            )),
        }
    }

    /// `prompt` as the template writes it, its text the request's.
    #[must_use]
    pub fn pieces(&self, prompt: &str) -> Pieces {
        let mut pieces = Pieces::new();
        self.write(&mut pieces, prompt, |_| ());
        pieces
    }

    /// Writes [`pieces`](PromptTemplate::pieces) after what `pieces` holds,
    /// what `ahead` writes (an edit's pictures) before the prompt's text.
    pub fn write(&self, pieces: &mut Pieces, prompt: &str, ahead: impl FnOnce(&mut Pieces)) {
        pieces.control(&self.before);
        ahead(pieces);
        pieces.data(prompt).control(&self.after);
    }

    /// The tokens the text encoder reads, in those its model states as roles:
    /// one `bos` first (a pattern may have written it), and `eos` last where
    /// the pattern writes nothing after the prompt (T5 reads the text alone).
    /// A role the model does not state adds nothing.
    ///
    /// # Errors
    ///
    /// What `encode` fails with.
    pub fn tokens<E>(
        &self,
        prompt: &str,
        (bos, eos): (Option<u32>, Option<u32>),
        encode: impl FnMut(&[(Mark, &str)]) -> Result<Vec<u32>, E>,
    ) -> Result<Vec<u32>, E> {
        let written = self.pieces(prompt).try_encode(encode)?.tokens;
        let first = written.first().copied();
        let mut ids: Vec<u32> = bos.filter(|&bos| first != Some(bos)).into_iter().collect();
        ids.extend(written);
        if self.after.is_empty() {
            ids.extend(eos);
        }
        Ok(ids)
    }

    /// The tokens the template writes after the prompt ([`tokens`]'s last):
    /// its text after the prompt, else the `eos` it ends with.
    ///
    /// # Errors
    ///
    /// What `encode` fails with.
    ///
    /// [`tokens`]: PromptTemplate::tokens
    pub fn suffix<E>(
        &self,
        eos: Option<u32>,
        mut encode: impl FnMut(&[(Mark, &str)]) -> Result<Vec<u32>, E>,
    ) -> Result<Vec<u32>, E> {
        if self.after.is_empty() {
            return Ok(eos.into_iter().collect());
        }
        encode(&[(Mark::Control, &self.after)])
    }
}

/// `ids`, ending in `suffix`, cut to at most `tokens` ids by the prompt's
/// own before it, as a release's tokenizer truncates the prompt and then
/// writes its template's suffix whole.
///
/// # Errors
///
/// `ids` do not end in `suffix`, or `suffix` alone is `tokens` or more.
pub fn cut_prompt(mut ids: Vec<u32>, tokens: u32, suffix: &[u32]) -> Result<Vec<u32>, String> {
    let tokens = tokens as usize;
    if ids.len() <= tokens {
        return Ok(ids);
    }
    if !ids.ends_with(suffix) || suffix.len() >= tokens {
        return Err(format!(
            "a prompt cut at {tokens} tokens keeps its template's {} after it, which its ids \
             do not end in or which leave no room",
            suffix.len()
        ));
    }
    ids.truncate(tokens - suffix.len());
    ids.extend_from_slice(suffix);
    Ok(ids)
}

/// `ids` cut to at most `tokens` ids, as a release's tokenizer truncates:
/// a cut keeps the `eos` the ids ended with.
#[must_use]
pub fn cut(mut ids: Vec<u32>, tokens: u32, eos: Option<u32>) -> Vec<u32> {
    let tokens = tokens as usize;
    if ids.len() > tokens {
        let ends = eos.filter(|&eos| ids.last() == Some(&eos));
        ids.truncate(tokens - usize::from(ends.is_some()));
        ids.extend(ends);
    }
    ids
}

/// What a sampler hands the host, recorded on request (`"trace": true`)
/// so two samplers can be held to the same inputs byte for byte: the
/// latent's shape, each image's noise seed, the schedule, the guidance,
/// each prompt's tokens, what the denoiser reads and every pass in order.
/// Each float is written as its bits (hex), so the record reads the same
/// however it is serialized.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct Trace {
    pub latent: Vec<u32>,
    pub seeds: Vec<u32>,
    #[serde(serialize_with = "bits")]
    pub timesteps: Vec<f32>,
    #[serde(serialize_with = "bits")]
    pub sigmas: Vec<f32>,
    #[serde(serialize_with = "bit")]
    pub guidance: f32,
    pub cfg: bool,
    pub prompts: Vec<Vec<u32>>,
    pub denoise_inputs: Vec<String>,
    pub passes: Vec<String>,
}

fn bit<S: serde::Serializer>(x: &f32, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_str(&format!("{:08x}", x.to_bits()))
}

fn bits<S: serde::Serializer>(xs: &[f32], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(xs.iter().map(|x| format!("{:08x}", x.to_bits())))
}

/// The noise levels a sampler steps through, whatever integrates them (a
/// flow's Euler steps, DPM-Solver over a diffusion's sigmas): `sigmas`,
/// descending to a final 0, and the timestep the model reads at each.
#[derive(Clone, Debug, PartialEq)]
pub struct SamplingSchedule {
    pub sigmas: Vec<f32>,
    pub train_steps: u32,
    /// The timestep of each sigma as the model states it (its `schedule`
    /// reading's `timesteps`), one a sigma; empty where it states none and
    /// a timestep is the sigma times `train_steps`.
    pub timesteps: Vec<f32>,
    /// The expert each step fires (its `schedule` reading's `expert`): 0
    /// the `denoise` reading, `k` the `denoise_{k+1}`; empty where the
    /// model states one expert.
    pub experts: Vec<u32>,
}

/// `grid` with the middle of each two neighbours between them.
#[must_use]
pub fn halved(grid: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(grid.len() * 2);
    for (i, &x) in grid.iter().enumerate() {
        out.push(x);
        out.extend(grid.get(i + 1).map(|next| (x + next) / 2.0));
    }
    out
}

impl SamplingSchedule {
    pub fn from_model(steps: u32, rows: Option<u32>) -> Result<SamplingSchedule, String> {
        let Some(schedule) = crate::model::schedule()? else {
            return Err("this model states no schedule; nothing here denoises".to_string());
        };
        SamplingSchedule::from_schedule(&schedule, steps, rows)
    }

    pub fn from_schedule(
        fact: &ScheduleFact,
        steps: u32,
        rows: Option<u32>,
    ) -> Result<SamplingSchedule, String> {
        if fact.kind != ScheduleKind::Flow {
            return Err(format!(
                "a schedule built from its fact here is a flow's; this model's is {:?}",
                fact.kind
            ));
        }
        let steps = steps.max(1);
        let mut sigmas: Vec<f32> = if fact.pinned_sigmas.is_empty() {
            let raw: Vec<f32> = (0..steps).map(|i| 1.0 - i as f32 / steps as f32).collect();
            let shift = match rows {
                Some(rows) if fact.shift > 0.0 => dynamic_shift(rows, fact.shift),
                _ => fact.shift,
            };
            raw.into_iter()
                .map(|sigma| shift_sigma(sigma, shift))
                .collect()
        } else {
            resample(&fact.pinned_sigmas, steps as usize)
        };
        sigmas.push(0.0);
        Ok(SamplingSchedule {
            sigmas,
            train_steps: fact.train_steps.max(1),
            timesteps: Vec::new(),
            experts: Vec::new(),
        })
    }

    /// The model's own schedule for `steps` steps over a latent of `cells`
    /// cells, fired from its `schedule` reading (the model computes it: a
    /// row of `sigmas`, and of `timesteps` where it states them, as wide as
    /// the lane's outputs); the stated schedule fact where the model has no
    /// such reading.
    pub async fn of_model(steps: u32, cells: u32) -> Result<SamplingSchedule, String> {
        let fact = crate::model::schedule()?;
        match (schedule_sigmas(steps, cells).await?, fact) {
            // The model's timesteps need no train steps of the host's.
            (Some(read), fact) if !read.timesteps.is_empty() => Ok(SamplingSchedule {
                sigmas: read.sigmas,
                train_steps: fact.map_or(1, |fact| fact.train_steps.max(1)),
                timesteps: read.timesteps,
                experts: read.experts,
            }),
            (Some(read), Some(fact)) => Ok(SamplingSchedule {
                sigmas: read.sigmas,
                train_steps: fact.train_steps.max(1),
                timesteps: Vec::new(),
                experts: read.experts,
            }),
            (Some(_), None) => Err(
                "this model's `schedule` reads out no `timesteps` and it states no train steps"
                    .to_string(),
            ),
            (None, Some(fact)) => SamplingSchedule::from_schedule(&fact, steps, None),
            (None, None) => Err("this model states no schedule; nothing here denoises".to_string()),
        }
    }

    /// The schedule from step `from` on: a partial denoise (img2img's
    /// strength) runs its last steps, sigmas and timesteps alike.
    #[must_use]
    pub fn skip(&self, from: usize) -> SamplingSchedule {
        let from = from.min(self.sigmas.len().saturating_sub(1));
        SamplingSchedule {
            sigmas: self.sigmas[from..].to_vec(),
            train_steps: self.train_steps,
            timesteps: self
                .timesteps
                .get(from..)
                .map_or_else(Vec::new, <[f32]>::to_vec),
            experts: self
                .experts
                .get(from..)
                .map_or_else(Vec::new, <[u32]>::to_vec),
        }
    }

    /// The last `run` steps, the first of them begun where `strength` falls
    /// (a fraction of the way from the picture to noise), not at the whole
    /// step nearest it: the last of 4 steps would stand for every strength
    /// under 0.375. The steps after it stay the model's own, and a strength
    /// that is a whole step begins at that step. `trained` reads an epsilon
    /// model's sigma at the timestep the strength falls on; a flow's shift is
    /// read between the two steps beside it.
    #[must_use]
    pub fn begun(
        &self,
        run: u32,
        strength: f32,
        trained: Option<&TrainedSigmas>,
    ) -> SamplingSchedule {
        const WHOLE: f64 = 1e-3;
        let steps = self.steps();
        let from = steps.saturating_sub(run);
        let mut sched = self.skip(from as usize);
        let (n, strength) = (f64::from(steps), f64::from(strength));
        let at = n * (1.0 - strength);
        if strength <= 0.0 || at < 0.0 || (at - f64::from(from)).abs() < WHOLE {
            return sched;
        }
        let low = at.floor() as u32;
        let along = at - f64::from(low);
        let between = |low: f64, high: f64| low + along * (high - low);
        let sigma = if let Some(trained) = trained {
            let ends = [low, low + 1].map(|i| f64::from(self.timestep(i)));
            let t = between(ends[0], ends[1]);
            if let Some(first) = sched.timesteps.first_mut() {
                *first = t as f32;
            }
            flow_of(trained.sigma(t))
        } else {
            let logit = |s: f64| (s / (1.0 - s)).ln();
            // (neither end of a schedule has a shift: noise alone, and none)
            let shift = |i: u32| {
                let sigma = f64::from(*self.sigmas.get(i as usize)?);
                let inside = 0 < i && i < steps && 0.0 < sigma && sigma < 1.0;
                inside.then(|| logit(sigma) - logit(1.0 - f64::from(i) / n))
            };
            let shift = match (shift(low), shift(low + 1)) {
                (Some(low), Some(high)) => between(low, high),
                (one, other) => one.or(other).unwrap_or(0.0),
            };
            let sigma = 1.0 / (1.0 + (-shift - logit(strength)).exp());
            if let Some(first) = sched.timesteps.first_mut() {
                let ends = [low, low + 1].map(|i| {
                    let sigma = self.sigmas.get(i as usize).copied().unwrap_or(0.0);
                    (f64::from(sigma), f64::from(self.timestep(i)))
                });
                let part = (ends[0].0 - sigma) / (ends[0].0 - ends[1].0);
                *first = (ends[0].1 + part * (ends[1].1 - ends[0].1)) as f32;
            }
            sigma as f32
        };
        if let Some(first) = sched.sigmas.first_mut() {
            *first = sigma;
        }
        sched
    }

    /// The schedule a two-stage solver evaluates: each step cut half way
    /// along, both halves its expert's.
    #[must_use]
    pub fn halved(&self) -> SamplingSchedule {
        SamplingSchedule {
            sigmas: halved(&self.sigmas),
            train_steps: self.train_steps,
            timesteps: halved(&self.timesteps),
            experts: self.experts.iter().flat_map(|&k| [k, k]).collect(),
        }
    }

    /// The reading step `i` fires: `denoise` for expert 0 (and where the
    /// model states one expert), `denoise_{k+1}` for expert `k`.
    #[must_use]
    pub fn reading(&self, i: u32) -> String {
        match self.experts.get(i as usize) {
            None | Some(0) => "denoise".to_string(),
            Some(k) => format!("denoise_{}", k + 1),
        }
    }

    #[must_use]
    pub fn from_sigmas(mut sigmas: Vec<f32>, train_steps: u32) -> SamplingSchedule {
        if sigmas.last().is_none_or(|&last| last != 0.0) {
            sigmas.push(0.0);
        }
        SamplingSchedule {
            sigmas,
            train_steps: train_steps.max(1),
            timesteps: Vec::new(),
            experts: Vec::new(),
        }
    }

    #[must_use]
    pub fn steps(&self) -> u32 {
        u32::try_from(self.sigmas.len().saturating_sub(1)).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub fn dt(&self, i: u32) -> f32 {
        let i = i as usize;
        match (self.sigmas.get(i), self.sigmas.get(i + 1)) {
            (Some(&from), Some(&to)) => to - from,
            _ => 0.0,
        }
    }

    #[must_use]
    pub fn dts(&self) -> Vec<f32> {
        (0..self.steps()).map(|i| self.dt(i)).collect()
    }

    #[must_use]
    pub fn timestep(&self, i: u32) -> f32 {
        if let Some(&t) = self.timesteps.get(i as usize) {
            return t;
        }
        self.sigmas.get(i as usize).copied().unwrap_or(0.0) * self.train_steps as f32
    }

    #[must_use]
    pub fn timesteps(&self) -> Vec<f32> {
        (0..self.steps()).map(|i| self.timestep(i)).collect()
    }

    #[must_use]
    pub fn handover(&self, boundary: f32) -> u32 {
        self.sigmas[..self.sigmas.len().saturating_sub(1)]
            .iter()
            .position(|&sigma| sigma <= boundary)
            .map_or(self.steps(), |i| i as u32)
    }
}

/// What a model's `schedule` reading computes for one schedule: `steps + 1`
/// sigmas, the timestep of each where the reading states `timesteps`, and
/// the expert each step fires where it states `expert` (each empty where
/// it does not).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadSchedule {
    pub sigmas: Vec<f32>,
    pub timesteps: Vec<f32>,
    pub experts: Vec<u32>,
}

/// The most steps the model's `schedule` reading holds: its `sigmas` row,
/// one column a step and the terminal 0; `None` where it states no such
/// reading (a stated schedule fact resamples to any count).
#[must_use]
pub fn most_steps() -> Option<u32> {
    let lane = crate::model::lane_of(&[("reading", "schedule")]).ok()?;
    (lane.outputs.iter())
        .find(|o| o.name == "sigmas")
        .map(|o| o.width.saturating_sub(1))
}

/// The schedule the model's `schedule` reading computes for `steps` steps
/// over a latent of `cells` cells, or `None` when the model has no such
/// reading. One row of `sigmas` (and of `timesteps`, where stated), as wide
/// as the lane's output states, holds it: columns `0..steps` the schedule,
/// column `steps` its terminal 0. A count of steps the row cannot hold is
/// refused, naming that width.
pub async fn schedule_sigmas(steps: u32, cells: u32) -> Result<Option<ReadSchedule>, String> {
    read_schedule(steps, cells, None).await
}

/// The grid of its own a stream of the denoiser steps on, where the
/// model's `schedule` reading reads one out for it (`<stream>.sigmas`, and
/// `<stream>.timesteps` where stated: a joint model's audio at a shift of
/// its own), as [`schedule_sigmas`] reads the model's; `None` where it
/// reads none, the stream stepping on the model's grid.
pub async fn stream_schedule_sigmas(
    stream: &str,
    steps: u32,
    cells: u32,
) -> Result<Option<ReadSchedule>, String> {
    read_schedule(steps, cells, Some(stream)).await
}

async fn read_schedule(
    steps: u32,
    cells: u32,
    stream: Option<&str>,
) -> Result<Option<ReadSchedule>, String> {
    let Ok(lane) = crate::model::lane_of(&[("reading", "schedule")]) else {
        return Ok(None);
    };
    let named = |name: &str| stream.map_or_else(|| name.to_string(), |s| format!("{s}.{name}"));
    let width_of = |name: &str| {
        let name = named(name);
        lane.outputs
            .iter()
            .find(|o| o.name == name)
            .map(|o| o.width)
    };
    let width = match (width_of("sigmas"), stream) {
        (Some(width), _) => width,
        (None, Some(_)) => return Ok(None),
        (None, None) => return Err("the `schedule` reading reads out no `sigmas`".into()),
    };
    let stated = |name: &str| match width_of(name) {
        None => Ok(false),
        Some(w) if w == width => Ok(true),
        Some(w) => Err(format!(
            "the `schedule` reading's `{name}` is {w} wide and its `sigmas` {width}"
        )),
    };
    let timesteps = stated("timesteps")?;
    // The experts a step fires are the model's, not a stream's.
    let experts = stream.is_none() && stated("expert")?;
    let steps = steps.max(1);
    if steps >= width {
        return Err(format!(
            "{steps} steps: this model's schedule holds at most {} (`sigmas` is {width} wide)",
            width - 1
        ));
    }
    let row = |x: f32| {
        let ch = Channel::new([1, 1], crate::eta::dtype::f32);
        ch.put([x]);
        ch
    };
    let pass = ForwardPass::new();
    pass.release_on_drop();
    pass.switch(0, "reading", "schedule")?;
    pass.input(0, "steps", &row(steps as f32))?;
    // A schedule whose shift is fixed reads no extent, and its lane none.
    if lane.inputs.iter().any(|i| i.name == "latent_cells") {
        pass.input(0, "latent_cells", &row(cells as f32))?;
    }
    let sig = Channel::new([1, width], crate::eta::dtype::f32);
    let ts = timesteps.then(|| Channel::new([1, width], crate::eta::dtype::f32));
    let ex = experts.then(|| Channel::new([1, width], crate::eta::dtype::f32));
    let (sigmas_at, timesteps_at) = (named("sigmas"), named("timesteps"));
    pass.epilogue(move || {
        sig.put(crate::eta::intrinsics::output_rows(0, &sigmas_at, 1));
        if let Some(ts) = ts {
            ts.put(crate::eta::intrinsics::output_rows(0, &timesteps_at, 1));
        }
        if let Some(ex) = ex {
            ex.put(crate::eta::intrinsics::output_rows(0, "expert", 1));
        }
    });
    let pipe = Pipeline::new();
    pass.submit(&pipe)?;
    let take = |ch: Channel| async move {
        let row: Vec<f32> = ch.take_host().await?;
        ch.release();
        Ok::<_, String>(row[..=steps as usize].to_vec())
    };
    let sigmas = take(sig).await?;
    let timesteps = match ts {
        Some(ts) => take(ts).await?,
        None => Vec::new(),
    };
    // An expert per step: the row's first `steps` columns, as whole numbers.
    let experts = match ex {
        Some(ex) => take(ex).await?[..steps as usize]
            .iter()
            .map(|&k| k.round().max(0.0) as u32)
            .collect(),
        None => Vec::new(),
    };
    Ok(Some(ReadSchedule {
        sigmas,
        timesteps,
        experts,
    }))
}

fn shift_sigma(sigma: f32, shift: f32) -> f32 {
    if shift <= 0.0 || shift == 1.0 {
        return sigma;
    }
    shift * sigma / (1.0 + (shift - 1.0) * sigma)
}

#[must_use]
pub fn dynamic_shift(rows: u32, base_mu: f32) -> f32 {
    // The flow-match resolution-dependent shift line (diffusers'
    // `calculate_shift`): `mu` runs from `base_mu` at 256 rows to 1.15 at 4096.
    const BASE_ROWS: f32 = 256.0;
    const MAX_ROWS: f32 = 4096.0;
    const MAX_MU: f32 = 1.15;
    let slope = (MAX_MU - base_mu) / (MAX_ROWS - BASE_ROWS);
    let mu = slope * rows as f32 + (base_mu - slope * BASE_ROWS);
    mu.exp()
}

fn resample(pinned: &[f32], steps: usize) -> Vec<f32> {
    if pinned.len() == steps || pinned.len() < 2 {
        return pinned.to_vec();
    }
    (0..steps)
        .map(|i| {
            let at = i as f32 * (pinned.len() - 1) as f32 / (steps.max(2) - 1) as f32;
            let lo = at.floor() as usize;
            let hi = (lo + 1).min(pinned.len() - 1);
            let frac = at - lo as f32;
            pinned[lo] * (1.0 - frac) + pinned[hi] * frac
        })
        .collect()
}

pub fn euler_step(x: &Tensor, v: &Tensor, dt: &Tensor) -> Tensor {
    let shape = x.shape();
    x + &(v * &broadcast(dt, shape))
}

pub fn cfg_combine(cond: &Tensor, uncond: &Tensor, s: &Tensor) -> Tensor {
    let shape = cond.shape();
    uncond + &(&(cond - uncond) * &broadcast(s, shape))
}

pub fn apg(cond: &Tensor, uncond: &Tensor, s: f32, eta: f32, norm_threshold: f32) -> Tensor {
    let shape = cond.shape();
    let rows = shape.dims()[0];
    let per_row = |x: &Tensor| broadcast(reshape(x, [rows, 1]), shape);
    let mut diff = cond - uncond;
    if norm_threshold > 0.0 {
        let norm = sqrt(reduce_sum(&(&diff * &diff)));
        let scale = min_elem(
            &(&Tensor::constant(norm_threshold) / &max_elem(&norm, 1e-12f32)),
            1.0f32,
        );
        diff = &diff * &per_row(&scale);
    }
    let dot = reduce_sum(&(&diff * cond));
    let cond_sq = max_elem(reduce_sum(&(cond * cond)), 1e-12f32);
    let parallel = cond * &per_row(&(&dot / &cond_sq));
    let orthogonal = &diff - &parallel;
    let guidance = &orthogonal + &(&parallel * eta);
    cond + &(&guidance * (s - 1.0))
}

#[must_use]
pub fn rng_state(seed: u32) -> [u32; 2] {
    [seed, 0]
}

pub fn noise(shape: impl eta_dsl::IntoShape, seed: &Tensor) -> Tensor {
    normal(seed, shape)
}

pub fn at(vector: &Tensor, index: &Tensor) -> Tensor {
    gather(vector, reshape(index, [1]))
}

/// A denoising loop's clock: one pass a step, [`DenoiseLoop::drive`] its epilogue.
pub struct DenoiseLoop {
    pipe: Pipeline,
    step: Channel,
    timestep: Channel,
    ts: Channel,
    dts: Channel,
    fires: u32,
}

impl DenoiseLoop {
    #[must_use]
    pub fn new(sched: &SamplingSchedule) -> DenoiseLoop {
        let mut ts = vec![sched.timestep(0)];
        ts.extend(sched.timesteps());
        ts.push(0.0);
        let mut dts = vec![0.0];
        dts.extend(sched.dts());
        dts.push(0.0);
        DenoiseLoop {
            pipe: Pipeline::new(),
            step: Channel::from([0u32]),
            timestep: Channel::from([ts[0]]),
            ts: Channel::from(ts),
            dts: Channel::from(dts),
            fires: sched.steps() + 1,
        }
    }

    #[must_use]
    pub fn fires(&self) -> u32 {
        self.fires
    }

    /// The timestep this fire runs at, the `timestep` input of every lane.
    #[must_use]
    pub fn timestep(&self) -> Channel {
        self.timestep
    }

    /// The step each fire takes.
    #[must_use]
    pub fn dts(&self) -> Channel {
        self.dts
    }

    /// `pass`'s epilogue: `body(k)` at fire `k`, then the clock moves on.
    pub fn drive(&self, pass: &ForwardPass, body: impl Fn(&Tensor) + 'static) {
        let (step, timestep, ts) = (self.step, self.timestep, self.ts);
        pass.epilogue(move || {
            let k = step.take();
            body(&k);
            let next = &k + 1u32;
            timestep.take();
            timestep.put(at(&ts.read(), &next));
            step.put(&next);
        });
    }

    pub fn fire(&self, pass: &ForwardPass) -> Result<(), String> {
        pass.submit(&self.pipe)
    }

    pub fn close(&self) {
        self.pipe.close();
    }
}

impl Drop for DenoiseLoop {
    fn drop(&mut self) {
        [self.step, self.timestep, self.ts, self.dts]
            .into_iter()
            .for_each(Channel::release);
    }
}

/// Euler ancestral steps (k-diffusion's `sample_euler_ancestral`, its `eta`
/// at 1) over a flow's sigmas, as per-step scalar tables: step `k` lands `x`
/// on `keep[k] · x + toward[k] · v + noise[k] · n`, `v` the velocity at
/// `sigmas[k]` and `n` unit noise of the step's own. k-diffusion's step runs
/// over `σ = s / (1 - s)`, whose `x` is the flow's over `1 - s`: from `σ`
/// it steps to `σ_down = σ'² / σ` and adds `σ' · sqrt(1 - (σ' / σ)²)` of
/// noise to stand at `σ'`. A step onto 0 adds none; one from pure noise (`s`
/// 1, `σ` past every number) keeps the denoised alone.
#[derive(Clone, Debug, PartialEq)]
pub struct Ancestral {
    pub keep: Vec<f32>,
    pub toward: Vec<f32>,
    pub noise: Vec<f32>,
}

impl Ancestral {
    /// The tables over `sigmas` (descending, ending in 0).
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "a table is read at the f32 the guest computes in"
    )]
    pub fn of(sigmas: &[f32]) -> Ancestral {
        let steps = sigmas.len().saturating_sub(1);
        let mut t = Ancestral {
            keep: Vec::with_capacity(steps),
            toward: Vec::with_capacity(steps),
            noise: Vec::with_capacity(steps),
        };
        for pair in sigmas.windows(2) {
            let (s, next) = (f64::from(pair[0]), f64::from(pair[1]));
            // (`σ' / σ`, and `σ_down / σ'` the same)
            let ratio = if s > 0.0 && next < 1.0 {
                next * (1.0 - s) / (s * (1.0 - next))
            } else {
                0.0
            };
            let down = next * ratio;
            t.keep.push((1.0 - next + down) as f32);
            t.toward.push((down * (1.0 - s) - (1.0 - next) * s) as f32);
            t.noise
                .push((next * (1.0 - ratio * ratio).max(0.0).sqrt()) as f32);
        }
        t
    }
}

/// The sigmas an epsilon model was trained at, one a timestep, as its betas
/// make them (`sampling.betas`): what stands between them is read as
/// k-diffusion's `DiscreteSchedule` and the model's own `denoise` do, the
/// log of the sigma a line between two whole timesteps.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainedSigmas {
    logs: Vec<f64>,
}

impl TrainedSigmas {
    /// Those of the betas `meta` states; `None` where it states none.
    ///
    /// # Errors
    ///
    /// Betas of a kind not read here, or without their numbers.
    pub fn of(meta: &serde_json::Value) -> Result<Option<TrainedSigmas>, String> {
        let betas = &meta["sampling"]["betas"];
        if betas.is_null() {
            return Ok(None);
        }
        let number = |key: &str| {
            (betas[key].as_f64()).ok_or_else(|| format!("`sampling.betas` states no `{key}`"))
        };
        if betas["kind"] != "scaled_linear" {
            return Err(format!(
                "`sampling.betas` are `scaled_linear`, not {}",
                betas["kind"]
            ));
        }
        let (start, end) = (number("start")?.sqrt(), number("end")?.sqrt());
        let steps = (betas["train_steps"].as_u64())
            .and_then(|steps| u32::try_from(steps).ok())
            .filter(|&steps| steps > 1)
            .ok_or("`sampling.betas` states no `train_steps`")?;
        let mut kept = 1.0;
        let logs = (0..steps)
            .map(|i| {
                let root = start + (end - start) * f64::from(i) / f64::from(steps - 1);
                kept *= 1.0 - root * root;
                ((1.0 - kept) / kept).ln() / 2.0
            })
            .collect();
        Ok(Some(TrainedSigmas { logs }))
    }

    /// The timestep `sigma` stands at, the first or the last past either end.
    #[must_use]
    pub fn timestep(&self, sigma: f64) -> f64 {
        let log = sigma.ln();
        let above = self.logs.partition_point(|&held| held < log);
        if above == 0 {
            return 0.0;
        }
        let Some(&high) = self.logs.get(above) else {
            return (self.logs.len() - 1) as f64;
        };
        let low = self.logs[above - 1];
        (above - 1) as f64 + (log - low) / (high - low)
    }

    /// The sigma at `timestep`, the first's or the last's past either end.
    #[must_use]
    pub fn sigma(&self, timestep: f64) -> f64 {
        let last = self.logs.len().saturating_sub(1);
        let t = timestep.clamp(0.0, last as f64);
        let low = t.floor() as usize;
        let held = |i: usize| self.logs.get(i.min(last)).copied().unwrap_or(0.0);
        (held(low) + (t - low as f64) * (held(low + 1) - held(low))).exp()
    }

    /// The schedule of `steps` steps Karras et al. space from the last
    /// trained sigma to the first (k-diffusion's `get_sigmas_karras`, its
    /// `rho` 7), a flow's: denser towards the picture than the timesteps are.
    #[must_use]
    pub fn karras(&self, steps: u32) -> SamplingSchedule {
        const RHO: f64 = 7.0;
        let end = |log: Option<&f64>| (log.copied().unwrap_or(0.0) / RHO).exp();
        let (most, least) = (end(self.logs.last()), end(self.logs.first()));
        let sigmas = (0..steps.max(1)).map(|i| {
            let along = f64::from(i) / f64::from(steps.max(2) - 1);
            (most + along * (least - most)).powf(RHO)
        });
        let mut sched = SamplingSchedule {
            sigmas: Vec::new(),
            train_steps: u32::try_from(self.logs.len()).unwrap_or(u32::MAX),
            timesteps: Vec::new(),
            experts: Vec::new(),
        };
        for sigma in sigmas {
            sched.sigmas.push(flow_of(sigma));
            sched.timesteps.push(self.timestep(sigma) as f32);
        }
        sched.sigmas.push(0.0);
        sched.timesteps.push(0.0);
        sched
    }
}

/// `σ` as a flow's sigma, `σ / (1 + σ)`, and a flow's as `σ`.
fn flow_of(sigma: f64) -> f32 {
    (sigma / (1.0 + sigma)) as f32
}

fn sigma_of(flow: f32) -> f64 {
    let s = f64::from(flow);
    s / (1.0 - s)
}

/// The evaluations `solver` makes of `sched`, where they are more than its
/// steps: the midpoint rule's half way along each; the stochastic
/// DPM-Solver++'s half way between the logs of its two sigmas, at the
/// timestep `trained` reads there; an ancestral 2S's at the sigma the step
/// lands on, which is half way to the one it steps down to. The last two
/// evaluate the step onto 0 once.
///
/// # Errors
///
/// A solver whose half way needs the trained sigmas of a model stating none.
pub fn evaluations(
    solver: Solver,
    sched: &SamplingSchedule,
    trained: Option<&TrainedSigmas>,
) -> Result<Option<SamplingSchedule>, String> {
    let half_way: &dyn Fn(usize) -> Result<(f32, f32), String> = match solver {
        Solver::Midpoint => return Ok(Some(sched.halved())),
        Solver::Dpmpp2sAncestral => &|i| Ok((sched.sigmas[i + 1], sched.timestep(i as u32 + 1))),
        Solver::DpmppSde => &|i| {
            let trained = trained.ok_or(
                "a stochastic DPM-Solver++ steps through sigmas between those of its schedule, \
                 and this model states none it was trained at (`sampling.betas`)",
            )?;
            let sigma = (sigma_of(sched.sigmas[i]) * sigma_of(sched.sigmas[i + 1])).sqrt();
            Ok((flow_of(sigma), trained.timestep(sigma) as f32))
        },
        _ => return Ok(None),
    };
    let steps = sched.steps() as usize;
    let mut out = SamplingSchedule {
        sigmas: Vec::with_capacity(2 * steps),
        train_steps: sched.train_steps,
        timesteps: Vec::with_capacity(2 * steps),
        experts: Vec::new(),
    };
    for i in 0..steps {
        let own = (sched.sigmas[i], sched.timestep(i as u32));
        let half = (i + 1 < steps).then(|| half_way(i)).transpose()?;
        for (sigma, timestep) in std::iter::once(own).chain(half) {
            out.sigmas.push(sigma);
            out.timesteps.push(timestep);
            out.experts.extend(sched.experts.get(i));
        }
    }
    out.sigmas.push(0.0);
    out.timesteps.push(0.0);
    Ok(Some(out))
}

/// The steps k-diffusion takes with noise and more than one evaluation, over
/// a flow's sigmas, as scalar tables an entry an evaluation ([`evaluations`]):
/// evaluation `k` lands the sample on `x · x_k + start · x_{k-1} + now · D_k
/// + before · D_{k-1} + older · D_{k-2} + fresh · n_k + held · n_{k-1}`, `x_k`
/// the sample it read, `D_k` what it denoised it to and `n_k` its unit noise.
/// k-diffusion's run over `σ = s / (1 - s)`, whose `x` is the flow's over
/// `1 - s`. The step onto 0 lands on the denoised.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct KSteps {
    pub x: Vec<f32>,
    pub start: Vec<f32>,
    pub now: Vec<f32>,
    pub before: Vec<f32>,
    pub older: Vec<f32>,
    pub fresh: Vec<f32>,
    pub held: Vec<f32>,
}

/// An entry of each of [`KSteps`]' tables, over `σ`.
#[derive(Clone, Copy, Default)]
struct KStep {
    x: f64,
    start: f64,
    now: f64,
    before: f64,
    older: f64,
    fresh: f64,
    held: f64,
}

impl KSteps {
    /// The tables of `solver` over the steps of `sigmas` (descending, ending
    /// in 0); `None` for a solver that has tables of its own.
    ///
    /// # Errors
    ///
    /// Sigmas from pure noise (`s` 1), whose `σ` is past every number.
    pub fn of(solver: Solver, sigmas: &[f32]) -> Result<Option<KSteps>, String> {
        let of_step: fn(&[f64], usize, &mut KSteps) = match solver {
            Solver::DpmppSde => KSteps::sde,
            Solver::Dpmpp2sAncestral => KSteps::ancestral_2s,
            Solver::Dpmpp2mSde => KSteps::sde_2m,
            Solver::Dpmpp3mSde => KSteps::sde_3m,
            _ => return Ok(None),
        };
        if sigmas.first().is_some_and(|&first| first >= 1.0) {
            return Err(format!(
                "{solver:?} steps from a noise's sigma, and this schedule starts at pure noise"
            ));
        }
        let sigmas: Vec<f64> = sigmas.iter().map(|&s| sigma_of(s)).collect();
        let mut tables = KSteps::default();
        for (i, pair) in sigmas.windows(2).enumerate() {
            if pair[1] > 0.0 {
                of_step(&sigmas, i, &mut tables);
            } else {
                let denoised = KStep {
                    now: 1.0,
                    ..KStep::default()
                };
                tables.push(pair[0], pair[0], 0.0, denoised);
            }
        }
        Ok(Some(tables))
    }

    /// An evaluation at `at` of a step from `from`, landing at `to`.
    fn push(&mut self, from: f64, at: f64, to: f64, step: KStep) {
        let landed = 1.0 + to;
        self.x.push((step.x * (1.0 + at) / landed) as f32);
        self.start.push((step.start * (1.0 + from) / landed) as f32);
        self.now.push((step.now / landed) as f32);
        self.before.push((step.before / landed) as f32);
        self.older.push((step.older / landed) as f32);
        self.fresh.push((step.fresh / landed) as f32);
        self.held.push((step.held / landed) as f32);
    }

    fn sde(sigmas: &[f64], i: usize, tables: &mut KSteps) {
        let (from, to) = (sigmas[i], sigmas[i + 1]);
        let half = (from * to).sqrt();
        let (kept, up) = ancestral(from, half);
        let first = KStep {
            x: kept,
            now: 1.0 - kept,
            fresh: up,
            ..KStep::default()
        };
        tables.push(from, from, half, first);
        // One path of noise runs through the step, over its sigmas: the whole
        // step's is its first half's, then the rest's.
        let (kept, up) = ancestral(from, to);
        let second = KStep {
            start: kept,
            now: 1.0 - kept,
            held: up * ((from - half) / (from - to)).sqrt(),
            fresh: up * ((half - to) / (from - to)).sqrt(),
            ..KStep::default()
        };
        tables.push(from, half, to, second);
    }

    fn ancestral_2s(sigmas: &[f64], i: usize, tables: &mut KSteps) {
        let (from, to) = (sigmas[i], sigmas[i + 1]);
        let first = KStep {
            x: to / from,
            now: 1.0 - to / from,
            ..KStep::default()
        };
        tables.push(from, from, to, first);
        let (kept, up) = ancestral(from, to);
        let second = KStep {
            start: kept,
            now: 1.0 - kept,
            fresh: up,
            ..KStep::default()
        };
        tables.push(from, to, to, second);
    }

    fn sde_2m(sigmas: &[f64], i: usize, tables: &mut KSteps) {
        let (from, to) = (sigmas[i], sigmas[i + 1]);
        let mut step = KStep::multistep(from, to);
        if i > 0 {
            let ratio = (sigmas[i - 1] / from).ln() / (from / to).ln();
            let slope = step.now / (2.0 * ratio);
            step.now += slope;
            step.before = -slope;
        }
        tables.push(from, from, to, step);
    }

    fn sde_3m(sigmas: &[f64], i: usize, tables: &mut KSteps) {
        let (from, to) = (sigmas[i], sigmas[i + 1]);
        let mut step = KStep::multistep(from, to);
        let h = (from / to).ln();
        // The slopes of the denoised are taken at `phi_2`, the second at
        // `phi_3`, over twice the step (`eta` 1).
        let phi_2 = (-2.0 * h).exp_m1() / (2.0 * h) + 1.0;
        let phi_3 = phi_2 / (2.0 * h) - 0.5;
        if i > 1 {
            let r0 = (sigmas[i - 1] / from).ln() / h;
            let r1 = (sigmas[i - 2] / sigmas[i - 1]).ln() / h;
            // (what each of `D_k - D_{k-1}` and `D_{k-1} - D_{k-2}` weighs)
            let bend = (phi_2 * r0 - phi_3) / (r0 + r1);
            let (last, before) = ((phi_2 + bend) / r0, -bend / r1);
            step.now += last;
            step.before = before - last;
            step.older = -before;
        } else if i > 0 {
            let slope = phi_2 * h / (sigmas[i - 1] / from).ln();
            step.now += slope;
            step.before = -slope;
        }
        tables.push(from, from, to, step);
    }
}

impl KStep {
    /// A stochastic DPM-Solver++'s first order step at `eta` 1.
    fn multistep(from: f64, to: f64) -> KStep {
        let (kept, up) = ancestral(from, to);
        KStep {
            x: kept,
            now: 1.0 - kept,
            fresh: up,
            ..KStep::default()
        }
    }
}

/// What a step from `from` to `to` at `eta` 1 keeps of its sample, and the
/// noise it adds: it steps down to `to² / from`, and back up to `to`.
fn ancestral(from: f64, to: f64) -> (f64, f64) {
    let ratio = to / from;
    (ratio * ratio, to * (1.0 - ratio * ratio).max(0.0).sqrt())
}

/// DPM-Solver++ 2M over a flow schedule, as per-fire scalar tables indexed
/// by `DenoiseLoop`'s fire `k` (fire 0 is the seed and steps nowhere; fire
/// `k` steps from `sigmas[k-1]` to `sigmas[k]`). With `x0 = x - sigma_s * v`
/// the update is `x <- ratio * x + gain * D`, `D = (1 + mix) * x0 - mix *
/// x0_prev`; the first step and the step onto sigma 0 are first order.
#[derive(Clone, Debug, PartialEq)]
pub struct Dpm2m {
    pub sigma_s: Vec<f32>,
    pub ratio: Vec<f32>,
    pub gain: Vec<f32>,
    pub mix: Vec<f32>,
}

impl Dpm2m {
    #[must_use]
    pub fn of(sched: &SamplingSchedule) -> Dpm2m {
        let s = &sched.sigmas;
        let lambda = |sigma: f32| ((1.0 - sigma).max(1e-12) / sigma.max(1e-12)).ln();
        let mut tables = Dpm2m {
            sigma_s: vec![s.first().copied().unwrap_or(1.0)],
            ratio: vec![0.0],
            gain: vec![0.0],
            mix: vec![0.0],
        };
        let mut h_prev: Option<f32> = None;
        for k in 1..s.len() {
            let (ss, st) = (s[k - 1], s[k]);
            let (alpha_s, alpha_t) = (1.0 - ss, 1.0 - st);
            let e = if st <= 0.0 {
                0.0
            } else {
                (st * alpha_s) / (ss * alpha_t)
            };
            let h = if st <= 0.0 {
                f32::INFINITY
            } else {
                lambda(st) - lambda(ss)
            };
            tables.sigma_s.push(ss);
            tables.ratio.push(if ss > 0.0 { st / ss } else { 0.0 });
            tables.gain.push(-alpha_t * (e - 1.0));
            tables.mix.push(match h_prev {
                Some(hp) if h.is_finite() && hp.is_finite() && hp != 0.0 => h / (2.0 * hp),
                _ => 0.0,
            });
            h_prev = Some(h);
        }
        tables
    }

    #[must_use]
    pub fn channels(&self) -> Dpm2mChannels {
        Dpm2mChannels {
            sigma_s: Channel::from(self.sigma_s.clone()),
            ratio: Channel::from(self.ratio.clone()),
            gain: Channel::from(self.gain.clone()),
            mix: Channel::from(self.mix.clone()),
        }
    }
}

#[derive(Clone, Copy)]
pub struct Dpm2mChannels {
    pub sigma_s: Channel,
    pub ratio: Channel,
    pub gain: Channel,
    pub mix: Channel,
}

/// DPM-Solver++ 2M (k-diffusion's `sample_dpmpp_2m`) over a variance-
/// exploding sigma schedule, for a model preconditioned at `sigma_data`
/// (k-diffusion's `VDenoiser`), as per-step scalar tables:
/// step `k` runs the model on `c_in[k] · x` at `sigmas[k]`, reads the
/// denoised `D = c_skip[k] · x + c_out[k] · F`, and lands on `sigmas[k + 1]`
/// as `x <- ratio[k] · x + gain[k] · ((1 + mix[k]) · D - mix[k] · D_prev)`.
/// The first step and the step onto sigma 0 are first order. `c_in` holds
/// one entry past the last step (its sigma's, 0's), so a step can scale
/// the next one's input.
#[derive(Clone, Debug, PartialEq)]
pub struct KDpm2m {
    pub c_in: Vec<f32>,
    pub c_skip: Vec<f32>,
    pub c_out: Vec<f32>,
    pub ratio: Vec<f32>,
    pub gain: Vec<f32>,
    pub mix: Vec<f32>,
    /// The standard deviation of the noise a sample starts from:
    /// `sqrt(sigmas[0]² + sigma_data²)` (the scheduler's `init_noise_sigma`).
    pub init: f32,
}

impl KDpm2m {
    /// The tables over `sigmas` (descending, ending in 0) for a model of
    /// prediction `kind`, v.
    ///
    /// # Errors
    ///
    /// A flow schedule, which integrates its velocity instead.
    pub fn of(sigmas: &[f32], sigma_data: f32, kind: ScheduleKind) -> Result<KDpm2m, String> {
        let sign = match kind {
            ScheduleKind::V => -1.0,
            ScheduleKind::Flow => {
                return Err("DPM-Solver++ over sigmas preconditions a v model; a \
                            flow model integrates its velocity"
                    .into());
            }
        };
        let sd2 = sigma_data * sigma_data;
        let steps = sigmas.len().saturating_sub(1);
        let mut t = KDpm2m {
            c_in: sigmas.iter().map(|s| 1.0 / (s * s + sd2).sqrt()).collect(),
            c_skip: Vec::with_capacity(steps),
            c_out: Vec::with_capacity(steps),
            ratio: Vec::with_capacity(steps),
            gain: Vec::with_capacity(steps),
            mix: Vec::with_capacity(steps),
            init: sigmas.first().map_or(1.0, |s| (s * s + sd2).sqrt()),
        };
        let mut h_prev: Option<f32> = None;
        for k in 0..steps {
            let (s, next) = (sigmas[k], sigmas[k + 1]);
            t.c_skip.push(sd2 / (s * s + sd2));
            t.c_out.push(sign * s * sigma_data / (s * s + sd2).sqrt());
            let ratio = if s > 0.0 { next / s } else { 0.0 };
            t.ratio.push(ratio);
            t.gain.push(1.0 - ratio);
            // (h = log(sigma / sigma'), infinite onto sigma 0)
            let h = if next > 0.0 {
                (s / next).ln()
            } else {
                f32::INFINITY
            };
            t.mix.push(match h_prev {
                Some(hp) if h.is_finite() && hp.is_finite() && hp != 0.0 => h / (2.0 * hp),
                _ => 0.0,
            });
            h_prev = Some(h);
        }
        Ok(t)
    }
}

/// UniPC (diffusers' `UniPCMultistepScheduler`, `predict_x0`) over a flow's
/// sigmas, as per-step scalar tables over the denoised `D = x - sigma · v`
/// of the sample `x` the model read at `sigmas[k]`. Step `k` first corrects
/// that sample (UniC, from the last corrected sample `x_c'` and the last two
/// denoised), `x_c = keep[k] · x + last[k] · x_c' + d1[k] · D_{k-1} +
/// d2[k] · D_{k-2} + now[k] · D_k` (`x` itself at step 0), then predicts
/// the sample at `sigmas[k + 1]` (UniP), `x <- px[k] · x_c + pnow[k] · D_k +
/// pd1[k] · D_{k-1}`. Each step's order is the config's, lowered for the
/// first steps (warmup) and, under `lower_order_final`, the last.
#[derive(Clone, Debug, PartialEq)]
pub struct UniPc {
    pub keep: Vec<f32>,
    pub last: Vec<f32>,
    pub d1: Vec<f32>,
    pub d2: Vec<f32>,
    pub now: Vec<f32>,
    pub px: Vec<f32>,
    pub pnow: Vec<f32>,
    pub pd1: Vec<f32>,
}

impl UniPc {
    /// The tables over `sigmas` (descending, ending in 0) for a solver of
    /// `order` (1 or 2), of `B(h) = e^h - 1` where `bh2` and `h` otherwise.
    #[must_use]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "the tables are computed in f64 and stepped at the f32 the guest computes in"
    )]
    pub fn of(sigmas: &[f32], order: u32, bh2: bool, lower_order_final: bool) -> UniPc {
        let sigma = |i: usize| f64::from(sigmas[i]);
        // (lambda = log(alpha / sigma), alpha = 1 - sigma: infinite at 0)
        let lambda = |i: usize| {
            let s = sigma(i);
            if s <= 0.0 {
                f64::INFINITY
            } else {
                (1.0 - s).ln() - s.ln()
            }
        };
        let steps = sigmas.len().saturating_sub(1);
        let zeros = || vec![0.0f32; steps];
        let mut t = UniPc {
            keep: zeros(),
            last: zeros(),
            d1: zeros(),
            d2: zeros(),
            now: zeros(),
            px: zeros(),
            pnow: zeros(),
            pd1: zeros(),
        };
        // One step from `s` to `t`: its `h`, `-h`, `h phi_1(-h)` and `B(h)`.
        let step = |s: usize, t: usize| {
            let h = lambda(t) - lambda(s);
            let hh = -h;
            let phi = hh.exp_m1();
            (h, hh, phi, if bh2 { phi } else { hh })
        };
        let mut orders: Vec<usize> = Vec::with_capacity(steps);
        for k in 0..steps {
            let mut o = (order as usize).min(k + 1);
            if lower_order_final {
                o = o.min(steps - k);
            }
            orders.push(o);
            // UniP, from `sigmas[k]` to `sigmas[k + 1]`.
            let (h, _, phi, b) = step(k, k + 1);
            let alpha = 1.0 - sigma(k + 1);
            t.px[k] = (sigma(k + 1) / sigma(k)) as f32;
            if o == 1 {
                t.pnow[k] = (-alpha * phi) as f32;
            } else {
                let rk = (lambda(k - 1) - lambda(k)) / h;
                t.pnow[k] = (-alpha * phi + alpha * b * 0.5 / rk) as f32;
                t.pd1[k] = (-alpha * b * 0.5 / rk) as f32;
            }
            // UniC, of the step that landed here, at the order it took.
            if k == 0 {
                t.keep[k] = 1.0;
                continue;
            }
            let (h, hh, phi, b) = step(k - 1, k);
            let alpha = 1.0 - sigma(k);
            let (r0, rl, rk) = if orders[k - 1] == 1 {
                (0.0, 0.5, 1.0)
            } else {
                let rk = (lambda(k - 2) - lambda(k - 1)) / h;
                // (R = [[1, 1], [rk, 1]], b_i = h phi_i(-h) i! / B(h))
                let b1 = (phi / hh - 1.0) / b;
                let b2 = ((phi / hh - 1.0) / hh - 0.5) * 2.0 / b;
                let r0 = (b1 - b2) / (1.0 - rk);
                (r0, b1 - r0, rk)
            };
            t.last[k] = (sigma(k) / sigma(k - 1)) as f32;
            t.d1[k] = (-alpha * phi + alpha * b * r0 / rk + alpha * b * rl) as f32;
            t.d2[k] = (-alpha * b * r0 / rk) as f32;
            t.now[k] = (-alpha * b * rl) as f32;
        }
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A token a character, its code point.
    fn chars(run: &[(Mark, &str)]) -> Result<Vec<u32>, ()> {
        Ok(run
            .iter()
            .flat_map(|(_, text)| text.chars().map(u32::from))
            .collect())
    }

    // diffusers' UniPCMultistepScheduler of Wan 2.1's config (flow sigmas,
    // shift 3, order 2, bh2, lower order final) over 6 steps, stepping
    // `v = 0.7 sin(3x) + 0.1 k - 0.2 x`, lands where its tables do.
    #[test]
    fn unipc_steps_as_the_release_scheduler_does() {
        let sigmas = [
            0.999_999,
            0.937_570_3,
            0.857_326_5,
            0.750_374_8,
            0.600_719_45,
            0.376_404_5,
            0.0,
        ];
        let t = UniPc::of(&sigmas, 2, true, true);
        let model = |x: f64, k: usize| 0.7 * (3.0 * x).sin() + 0.1 * k as f64 - 0.2 * x;
        let landed: Vec<f64> = [0.3f64, -1.2, 0.8]
            .iter()
            .map(|&x0| {
                let (mut x, mut last, mut d1, mut d2) = (x0, 0.0, 0.0, 0.0);
                for k in 0..6 {
                    let c = |table: &[f32]| f64::from(table[k]);
                    let d = x - f64::from(sigmas[k]) * model(x, k);
                    let xc = c(&t.keep) * x
                        + c(&t.last) * last
                        + c(&t.d1) * d1
                        + c(&t.d2) * d2
                        + c(&t.now) * d;
                    x = c(&t.px) * xc + c(&t.pnow) * d + c(&t.pd1) * d1;
                    (last, d2, d1) = (xc, d1, d);
                }
                x
            })
            .collect();
        for (got, want) in landed.iter().zip([-0.199_317, -2.403_788, -0.089_892]) {
            assert!((got - want).abs() < 1e-4, "{landed:?}");
        }
    }

    #[test]
    fn a_solver_is_the_one_its_release_states() {
        let of = |meta: serde_json::Value| crate::meta::Solver::of(&meta);
        assert_eq!(of(serde_json::json!({})), Ok(crate::meta::Solver::Euler));
        assert_eq!(
            of(serde_json::json!({"sampling": {"solver": "dpmpp_2m"}})),
            Ok(crate::meta::Solver::Dpmpp2m)
        );
        assert_eq!(
            of(serde_json::json!({"sampling": {"solver": "euler_ancestral"}})),
            Ok(crate::meta::Solver::EulerAncestral)
        );
        let unipc = serde_json::json!({"sampling": {"solver": {
            "kind": "unipc", "order": 2, "variant": "bh2", "lower_order_final": true
        }}});
        assert_eq!(
            of(unipc),
            Ok(crate::meta::Solver::UniPc {
                order: 2,
                bh2: true,
                lower_order_final: true
            })
        );
        let unstated = serde_json::json!({"sampling": {"solver": {"kind": "unipc", "order": 2}}});
        assert!(of(unstated).unwrap_err().contains("`variant`"));
        assert!(of(serde_json::json!({"sampling": {"solver": "ddim"}})).is_err());
    }

    #[test]
    fn a_request_may_name_the_release_s_solver_and_those_the_model_states() {
        use crate::meta::Sampler;
        let offered = |sampling: serde_json::Value| {
            Solver::offered(&serde_json::json!({ "sampling": sampling }))
        };
        let sampler = |name: &str, solver, karras| (name.to_string(), Sampler { solver, karras });
        let named = |name: &str, solver| sampler(name, solver, false);
        assert_eq!(
            Solver::offered(&serde_json::json!({})),
            Ok(vec![named("euler", Solver::Euler)])
        );
        // The release's own first, once.
        assert_eq!(
            offered(serde_json::json!({"solvers": [
                "dpmpp_2m", "euler", "euler_ancestral", "dpmpp_2m_karras", "dpmpp_sde",
                "dpmpp_2m_sde", "dpmpp_3m_sde_karras", "dpmpp_2s_ancestral"
            ]})),
            Ok(vec![
                named("euler", Solver::Euler),
                named("dpmpp_2m", Solver::Dpmpp2m),
                named("euler_ancestral", Solver::EulerAncestral),
                sampler("dpmpp_2m_karras", Solver::Dpmpp2m, true),
                named("dpmpp_sde", Solver::DpmppSde),
                named("dpmpp_2m_sde", Solver::Dpmpp2mSde),
                sampler("dpmpp_3m_sde_karras", Solver::Dpmpp3mSde, true),
                named("dpmpp_2s_ancestral", Solver::Dpmpp2sAncestral),
            ])
        );
        let unipc = serde_json::json!({
            "kind": "unipc", "order": 2, "variant": "bh2", "lower_order_final": true
        });
        let own = offered(serde_json::json!({ "solver": unipc })).unwrap();
        assert_eq!(own[0].0, "unipc");
        for wrong in [
            serde_json::json!("euler"),
            serde_json::json!(["ddim"]),
            serde_json::json!(["ddim_karras"]),
            serde_json::json!(["unipc"]),
            serde_json::json!([1]),
        ] {
            let refused = offered(serde_json::json!({ "solvers": wrong })).unwrap_err();
            assert!(refused.contains("`sampling.solvers`"), "{refused}");
        }
    }

    // k-diffusion 0.1.1's `sample_euler`, `sample_euler_ancestral` and
    // `sample_dpmpp_2m` over `σ = s / (1 - s)` of these flow sigmas, from
    // `z0 · (1 + σ_0)`, the denoised of `x` at `σ`
    // `0.5 sin(3 x / (1 + σ)) + 0.4 σ / (1 + σ)` and each ancestral step's
    // noise as stated, land where a flow's tables do.
    #[test]
    fn a_flow_steps_as_k_diffusion_s_solvers_do() {
        const SIGMAS: [f32; 6] = [0.93, 0.8, 0.62, 0.4, 0.15, 0.0];
        const NOISE: [[f64; 3]; 5] = [
            [0.5, -0.25, 1.0],
            [-1.5, 0.75, 0.1],
            [0.2, 0.4, -0.6],
            [1.1, -0.9, 0.3],
            [0.0; 3],
        ];
        let at = |table: &[f32], k: usize| f64::from(table[k]);
        let denoised = |x: f64, k: usize| 0.5 * (3.0 * x).sin() + 0.4 * at(&SIGMAS, k);
        let velocity = |x: f64, k: usize| (x - denoised(x, k)) / at(&SIGMAS, k);
        let close = |got: [f64; 3], want: [f64; 3]| {
            for (got_, want_) in got.iter().zip(want) {
                assert!((got_ - want_).abs() < 1e-5, "{got:?}, not {want:?}");
            }
        };
        let start = [0.3f64, -1.2, 0.8];

        let t = Ancestral::of(&SIGMAS);
        let mut i = 0;
        let ancestral = start.map(|mut x| {
            for (k, noise) in NOISE.iter().enumerate() {
                x = at(&t.keep, k) * x
                    + at(&t.toward, k) * velocity(x, k)
                    + at(&t.noise, k) * noise[i];
            }
            i += 1;
            x
        });
        close(ancestral, [0.216_652_028, 0.545_037_091, 0.557_688_684]);

        let t = Dpm2m::of(&SamplingSchedule::from_sigmas(SIGMAS.to_vec(), 1));
        let dpm = start.map(|mut x| {
            let mut last = 0.0;
            for k in 0..5 {
                let d = x - at(&SIGMAS, k) * velocity(x, k);
                let blended = d + at(&t.mix, k + 1) * (d - last);
                x = at(&t.ratio, k + 1) * x + at(&t.gain, k + 1) * blended;
                last = d;
            }
            x
        });
        close(dpm, [0.552_553_099, -0.439_401_825, 0.542_327_438]);
    }

    /// SDXL's betas, and SD 1.5's.
    fn trained() -> TrainedSigmas {
        let betas = serde_json::json!({
            "kind": "scaled_linear", "start": 0.00085, "end": 0.012, "train_steps": 1000
        });
        TrainedSigmas::of(&serde_json::json!({"sampling": {"betas": betas}}))
            .unwrap()
            .unwrap()
    }

    // k-diffusion 0.1.1's `sample_dpmpp_sde`, `sample_dpmpp_2m_sde`,
    // `sample_dpmpp_3m_sde` and `sample_dpmpp_2s_ancestral` at their defaults
    // over these `σ`, from 0.7 of the first, the denoised of `x` at `σ`
    // `0.8 tanh(0.3 x) + 0.1 sin σ`, their noise the path
    // `sin 3σ + 0.5 cos 7σ + 0.2 σ` over its interval's root: the sample
    // each step lands on, and the sigmas evaluated.
    #[test]
    fn a_flow_steps_with_noise_as_k_diffusion_s_solvers_do() {
        const SIGMAS: [f64; 7] = [14.6146, 6.0, 2.5, 1.0, 0.3, 0.0292, 0.0];
        let path = |s: f64| (3.0 * s).sin() + 0.5 * (7.0 * s).cos() + 0.2 * s;
        let noise = |from: f64, to: f64| (path(to) - path(from)) / (from - to).abs().sqrt();
        let sched = SamplingSchedule::from_sigmas(SIGMAS.map(flow_of).to_vec(), 1);
        let cases: [(Solver, [f64; 6]); 4] = [
            (
                Solver::DpmppSde,
                [
                    -2.563_184_517,
                    0.673_499_606,
                    -0.844_072_428,
                    -0.144_007_055,
                    0.007_762_643,
                    0.004_782_616,
                ],
            ),
            (
                Solver::Dpmpp2mSde,
                [
                    -2.080_871_281,
                    0.275_751_459,
                    -0.208_524_588,
                    -0.086_003_231,
                    -0.016_627_016,
                    -0.001_070_866,
                ],
            ),
            (
                Solver::Dpmpp3mSde,
                [
                    -2.080_871_281,
                    0.122_555_243,
                    0.534_288_353,
                    0.003_314_858,
                    -0.781_485_746,
                    -0.181_274_564,
                ],
            ),
            (
                Solver::Dpmpp2sAncestral,
                [
                    -2.248_997_374,
                    1.003_573_678,
                    -0.274_296_877,
                    -0.056_439_244,
                    0.004_040_498,
                    0.003_889_304,
                ],
            ),
        ];
        for (solver, want) in cases {
            let t = KSteps::of(solver, &sched.sigmas).unwrap().unwrap();
            let read = evaluations(solver, &sched, Some(&trained())).unwrap();
            let two = read.is_some();
            let read = read.unwrap_or_else(|| sched.clone());
            assert_eq!(t.x.len(), read.steps() as usize, "{solver:?}");
            let at: Vec<f64> = read.sigmas.iter().map(|&s| sigma_of(s)).collect();
            let (mut x, mut last, mut landed) = (0.7 * SIGMAS[0] / (1.0 + SIGMAS[0]), 0.0, vec![]);
            let (mut before, mut older, mut held) = (0.0, 0.0, 0.0);
            for k in 0..t.x.len() {
                let sigma = at[k];
                let now = 0.8 * (0.3 * x * (1.0 + sigma)).tanh() + 0.1 * sigma.sin();
                // (an ancestral 2S's noise is its whole step's)
                let from = if solver == Solver::Dpmpp2sAncestral && k % 2 == 1 {
                    at[k - 1]
                } else {
                    sigma
                };
                let fresh = if at[k + 1] < from {
                    noise(from, at[k + 1])
                } else {
                    0.0
                };
                let to = [
                    (&t.x, x),
                    (&t.start, last),
                    (&t.now, now),
                    (&t.before, before),
                    (&t.older, older),
                    (&t.fresh, fresh),
                    (&t.held, held),
                ]
                .iter()
                .map(|(table, of)| f64::from(table[k]) * of)
                .sum();
                (last, x, older, before, held) = (x, to, before, now, fresh);
                if !two || k % 2 == 1 || k + 1 == t.x.len() {
                    landed.push(x * (1.0 + at[k + 1]));
                }
            }
            assert_eq!(landed.len(), want.len(), "{solver:?}");
            for (got, want) in landed.iter().zip(want) {
                assert!(
                    (got - want).abs() < 2e-5,
                    "{solver:?}: {landed:?}, not {want:?}"
                );
            }
        }
        // From pure noise there is no `σ` to step from.
        assert!(KSteps::of(Solver::DpmppSde, &[1.0, 0.5, 0.0]).is_err());
        assert_eq!(KSteps::of(Solver::Euler, &[0.9, 0.5, 0.0]), Ok(None));
    }

    // k-diffusion 0.1.1's `DiscreteSchedule` and `get_sigmas_karras` over
    // the same betas.
    #[test]
    fn a_sigma_between_the_trained_ones_is_read_as_k_diffusion_does() {
        let trained = trained();
        for (sigma, timestep) in [
            (14.0, 991.884_418),
            (5.0, 795.173_078),
            (0.5, 169.314_771),
            (0.03, 0.080_863),
            (20.0, 999.0),
            (0.01, 0.0),
        ] {
            let got = trained.timestep(sigma);
            assert!(
                (got - timestep).abs() < 1e-3,
                "{sigma}: {got}, not {timestep}"
            );
        }
        let sched = trained.karras(6);
        assert_eq!((sched.steps(), sched.timesteps.len()), (6, 7));
        let want = [
            14.614_642, 6.082_156, 2.232_160, 0.692_573, 0.169_758, 0.029_167, 0.0,
        ];
        for (got, want) in sched.sigmas.iter().map(|&s| sigma_of(s)).zip(want) {
            assert!((got - want).abs() < 2e-5, "{got}, not {want}");
        }
        assert!((sched.timesteps[0] - 999.0).abs() < 1e-3);
        assert!(sched.timesteps[5].abs() < 1e-3);
        assert_eq!(trained.karras(1).steps(), 1);
        // Half way along a step is read between two whole timesteps; the
        // step onto 0 is one evaluation.
        let read = evaluations(Solver::DpmppSde, &sched, Some(&trained))
            .unwrap()
            .unwrap();
        assert_eq!((read.steps(), read.timesteps.len()), (11, 12));
        assert!(
            (trained.timestep((14.614_642f64 * 6.082_156).sqrt()) - f64::from(read.timesteps[1]))
                .abs()
                < 1e-3
        );
        assert!(evaluations(Solver::DpmppSde, &sched, None).is_err());
        let read = evaluations(Solver::Dpmpp2sAncestral, &sched, None)
            .unwrap()
            .unwrap();
        assert_eq!(read.sigmas[1..3], [sched.sigmas[1]; 2]);
        assert_eq!(read.timesteps[1..3], [sched.timesteps[1]; 2]);
        // A model states its betas whole, or none.
        let of = |sampling: serde_json::Value| {
            TrainedSigmas::of(&serde_json::json!({ "sampling": sampling }))
        };
        assert_eq!(of(serde_json::json!({})), Ok(None));
        for wrong in [
            serde_json::json!({"kind": "cosine"}),
            serde_json::json!({"kind": "scaled_linear", "start": 0.1, "end": 0.2}),
        ] {
            assert!(of(serde_json::json!({ "betas": wrong })).is_err());
        }
    }

    #[test]
    fn an_ancestral_step_from_pure_noise_keeps_the_denoised_alone() {
        let t = Ancestral::of(&[1.0, 0.75, 0.0]);
        // `x - v` is the denoised: 0.25 of it, and 0.75 of fresh noise.
        assert_eq!((t.keep[0], t.toward[0], t.noise[0]), (0.25, -0.25, 0.75));
        // The step onto 0 lands on the denoised and adds none.
        assert_eq!((t.keep[1], t.toward[1], t.noise[1]), (1.0, -0.75, 0.0));
    }

    #[test]
    fn a_prompt_ends_as_its_template_does_or_in_one_stated_eos() {
        let bare = PromptTemplate::default();
        let eos = (None, Some(1));
        assert_eq!(PromptTemplate::new("{}", 0).unwrap(), bare);
        assert_eq!(bare.tokens("ab", eos, chars).unwrap(), [97, 98, 1]);
        assert_eq!(bare.tokens("", eos, chars).unwrap(), [1]);
        assert_eq!(bare.tokens("ab", (None, None), chars).unwrap(), [97, 98]);
        let turn = PromptTemplate::new("<{}>", 0).unwrap();
        assert_eq!(turn.tokens("ab", eos, chars).unwrap(), [60, 97, 98, 62]);
    }

    #[test]
    fn a_prompt_past_its_encoders_tokens_is_cut_keeping_its_eos() {
        // 129 tokens and an eos, cut to 128: the first 127, then the eos.
        let ids: Vec<u32> = (2..131).chain([1]).collect();
        assert_eq!(ids.len(), 130);
        let kept = cut(ids.clone(), 128, Some(1));
        assert_eq!(kept.len(), 128);
        assert_eq!(kept[..127], ids[..127]);
        assert_eq!(kept[127], 1);
        // No eos stated: the first 128.
        assert_eq!(cut(ids.clone(), 128, None), ids[..128]);
        // Within the limit: as it was.
        assert_eq!(cut(ids.clone(), 130, Some(1)), ids);
    }

    #[test]
    fn a_prompt_cut_keeps_the_template_s_suffix_and_totals_the_cut() {
        // krea2's: 34 rows of template, a 600-token prompt, 5 of suffix, cut at 546.
        let suffix = [151_645, 198, 151_644, 77_091, 198];
        let ids: Vec<u32> = (0..34).chain(1000..1600).chain(suffix).collect();
        let cut = cut_prompt(ids.clone(), 546, &suffix).unwrap();
        assert_eq!(cut.len(), 546);
        assert!(cut.ends_with(&suffix));
        assert_eq!(cut[..541], ids[..541]);
        // A prompt within the cut is as it was; ids not ending in the suffix are refused.
        assert_eq!(
            cut_prompt(ids[..100].to_vec(), 546, &[]).unwrap(),
            ids[..100]
        );
        assert!(cut_prompt(ids[..600].to_vec(), 546, &suffix).is_err());
    }

    #[test]
    fn dpm_solver_preconditions_a_v_model_and_lands_on_zero_first_order() {
        let t = KDpm2m::of(&[4.0, 2.0, 1.0, 0.0], 1.0, ScheduleKind::V).unwrap();
        assert!((t.init - 17f32.sqrt()).abs() < 1e-6);
        assert!((t.c_in[0] - 1.0 / 17f32.sqrt()).abs() < 1e-6);
        assert_eq!(t.c_in.len(), 4);
        assert!((t.c_skip[1] - 0.2).abs() < 1e-6);
        assert!((t.c_out[1] + 2.0 / 5f32.sqrt()).abs() < 1e-6);
        assert_eq!(t.ratio, vec![0.5, 0.5, 0.0]);
        assert_eq!(t.gain, vec![0.5, 0.5, 1.0]);
        // Equal log-steps mix half the last denoised in; the first step and
        // the one onto sigma 0 none.
        assert_eq!(t.mix, vec![0.0, 0.5, 0.0]);
        assert!(KDpm2m::of(&[1.0, 0.0], 1.0, ScheduleKind::Flow).is_err());
    }

    #[test]
    fn latent_every_case() {
        a_flow_schedule_ends_at_zero_and_steps_downhill();
        a_shift_bends_the_sigmas_up();
        pinned_sigmas_are_taken_and_resampled();
        the_dynamic_shift_interpolates_mu();
        a_start_begins_where_its_strength_says();
        an_epsilon_start_reads_the_sigma_of_its_timestep();
    }

    fn a_start_begins_where_its_strength_says() {
        // FLUX.2 klein's 4 steps, their shift `e^2.29`: `t` of the way is
        // `e / (e + 1/t - 1)`.
        let shifted = |t: f32| {
            if t > 0.0 {
                9.9 / (9.9 + 1.0 / t - 1.0)
            } else {
                0.0
            }
        };
        let grid = [1.0, 0.75, 0.5, 0.25, 0.0].map(shifted).to_vec();
        let sched = SamplingSchedule::from_sigmas(grid, 1000);
        let near = |a: f32, b: f32| assert!((a - b).abs() < 1e-4, "{a} is not {b}");
        for (run, strength) in [
            (1, 0.05),
            (1, 0.35),
            (2, 0.4),
            (2, 0.6),
            (3, 0.65),
            (4, 0.95),
        ] {
            let begun = sched.begun(run, strength, None);
            assert_eq!(begun.steps(), run);
            near(begun.sigmas[0], shifted(strength));
            near(begun.timestep(0), shifted(strength) * 1000.0);
            assert_eq!(begun.sigmas[1..], sched.sigmas[(5 - run as usize)..]);
            assert!(begun.dts().iter().all(|&dt| dt < 0.0), "{:?}", begun.sigmas);
        }
        // A whole step is that step to the bit, and so is all of them.
        for (run, strength) in [(1, 0.25), (2, 0.5), (3, 0.75), (4, 1.0)] {
            assert_eq!(
                sched.begun(run, strength, None),
                sched.skip(4 - run as usize)
            );
        }
        // Timesteps the model states are read between its own.
        let stated = SamplingSchedule {
            timesteps: sched.sigmas.iter().map(|s| s * 10.0).collect(),
            ..sched.clone()
        };
        let begun = stated.begun(1, 0.05, None);
        near(begun.timestep(0), shifted(0.05) * 10.0);
        // One step alone has no shift to read.
        let one = SamplingSchedule::from_sigmas(vec![1.0], 1000);
        near(one.begun(1, 0.3, None).sigmas[0], 0.3);
    }

    fn an_epsilon_start_reads_the_sigma_of_its_timestep() {
        let betas = serde_json::json!({"sampling": {"betas": {
            "kind": "scaled_linear", "start": 0.00085, "end": 0.012, "train_steps": 1000}}});
        let trained = TrainedSigmas::of(&betas).unwrap().unwrap();
        for t in [0.0, 12.5, 999.0] {
            assert!((trained.timestep(trained.sigma(t)) - t).abs() < 1e-6);
        }
        assert_eq!(trained.sigma(-1.0), trained.sigma(0.0));
        assert_eq!(trained.sigma(2000.0), trained.sigma(999.0));
        let timesteps = [751.0, 501.0, 251.0, 1.0];
        let sched = SamplingSchedule {
            sigmas: (timesteps.iter().map(|&t| flow_of(trained.sigma(t))))
                .chain([0.0])
                .collect(),
            train_steps: 1000,
            timesteps: timesteps.iter().map(|&t| t as f32).chain([0.0]).collect(),
            experts: Vec::new(),
        };
        let begun = sched.begun(2, 0.6, Some(&trained));
        assert!((begun.timestep(0) - 351.0).abs() < 1e-3);
        assert!((begun.sigmas[0] - flow_of(trained.sigma(351.0))).abs() < 1e-6);
        assert_eq!(begun.timesteps[1..], sched.timesteps[3..]);
        assert_eq!(sched.begun(2, 0.5, Some(&trained)), sched.skip(2));
    }

    fn a_flow_schedule_ends_at_zero_and_steps_downhill() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            sigma_data: None,
            shift: 1.0,
            train_steps: 1000,
            boundary: None,
            pinned_sigmas: Vec::new(),
            stream_shifts: Vec::new(),
        };
        let sched = SamplingSchedule::from_schedule(&fact, 4, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.75, 0.5, 0.25, 0.0]);
        assert_eq!(sched.steps(), 4);
        assert_eq!(sched.dt(0), -0.25);
        assert_eq!(sched.timestep(0), 1000.0);
        assert_eq!(sched.dts().len(), 4);
    }

    fn a_shift_bends_the_sigmas_up() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            sigma_data: None,
            shift: 3.0,
            train_steps: 1000,
            boundary: Some(0.875),
            pinned_sigmas: Vec::new(),
            stream_shifts: Vec::new(),
        };
        let sched = SamplingSchedule::from_schedule(&fact, 4, None).unwrap();
        assert!(sched.sigmas[1] > 0.75, "{:?}", sched.sigmas);
        assert_eq!(sched.sigmas[0], 1.0);
        assert_eq!(*sched.sigmas.last().unwrap(), 0.0);
        assert!(sched.handover(0.875) >= 1);
    }

    fn pinned_sigmas_are_taken_and_resampled() {
        let fact = ScheduleFact {
            kind: ScheduleKind::Flow,
            sigma_data: None,
            shift: 1.0,
            train_steps: 1000,
            boundary: None,
            pinned_sigmas: vec![1.0, 0.5],
            stream_shifts: Vec::new(),
        };
        let sched = SamplingSchedule::from_schedule(&fact, 2, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.5, 0.0]);
        let sched = SamplingSchedule::from_schedule(&fact, 3, None).unwrap();
        assert_eq!(sched.sigmas, vec![1.0, 0.75, 0.5, 0.0]);
    }

    fn the_dynamic_shift_interpolates_mu() {
        assert!((dynamic_shift(256, 0.5) - 0.5f32.exp()).abs() < 1e-5);
        assert!((dynamic_shift(4096, 0.5) - 1.15f32.exp()).abs() < 1e-5);
    }
}
