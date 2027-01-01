# `latent` driver

Serves diffusion and latent-space models across image, audio, and video
endpoints.

## Endpoints

### `/v1/images/generations` & `/v1/images/edits`

- **Reference editing**: Models with a `reference` stream read input images as
  references. Oversized references are downscaled to fit the loaded context
  (min 256 px on the long edge), reported via `x-reference-smaller` /
  `reference_smaller`.
- **Img2img / inpainting**: Models without a `reference` stream (or requests
  with `strength`) denoise from the input image, restricted to transparent
  `mask` regions; the pixels the mask keeps are returned as they were sent, and
  where it is partly transparent the image changes by as much. On
  FLUX.2 `[klein]`, `mask` edits the first image while keeping all inputs as
  references.
- **Adapters**: `"model"` names an adapter served beside the model
  (`[[adapters]]`) to draw with; the model's own name, or none, draws without.
  `"loras": [{"name": "ink", "weight": 0.8}]` picks any of the files in the
  server's folder of them (`[[adapters]] folder`), all added together.
- **Sampling**: `sampler` names one of the samplers the model lists
  (`sampling.solvers`); a wrong name is a 400 that lists them. `clip_skip`
  counts, from the last layer (1), which one of a model's CLIP reads the prompt:
  SD 1.5 takes 1 to 4, SDXL 2 to 4.
- **Pictures to draw by**: Where the model is served with room for a ControlNet
  (`[model] args = { control = 1 }`), `"control": [{"name": "pose",
  "image_url": ..., "strength": 1, "start": 0, "end": 1}]` draws by a picture of
  lines, a pose or a depth. `name` is a ControlNet of the server's folder
  (`[slots] folder`, each written by `ztensor import`), `start` and `end` the
  part of the steps it counts in, and `kind` says what the picture is to a
  ControlNet that reads many kinds (a union): `pose`, `depth`, `lines`. Requests
  that name other files wait for one another.
- **Another VAE**: Where the model is served with room for one (`[model] args =
  { vaes = 1 }`), `"vae": "soft"` decodes a request's pictures, and encodes
  those it reads, by that VAE of the server's folder (`[slots] folder`) in place
  of the model's own.
- **The look of a picture**: Where the model is served with an image encoder to
  see one by (`[model] args = { look = "bigg" }`), `"look": [{"name": "anime",
  "image_url": ..., "strength": 0.6, "reads": "all"}]` draws in the look of up to
  four pictures, by an IP-Adapter of the server's folder (`[slots] folder`),
  imported with its encoder (`ztensor import ADAPTER --parts ENCODER`). `reads`
  is `all` of a picture, or its `style`.
- **Streaming**: With `stream: true` the reply is OpenAI's events. `partial_images`
  asks for up to three small previews (a pixel a latent), or `partial_every`
  for one every so many seconds (0: each step). A model shows previews if it
  states how its latent looks (`latent.preview`).
- **Super-resolution**: One-step restorers upscale the input image by the
  model's scale factor and ignore `prompt`.
- **Skip-layer guidance** (MOSS-Image, Stable Diffusion 3.5):
  - `"negative_skip_layers": [22]` overrides layers skipped in the
    unconditional pass (`[]` disables).
  - `"skip_layer_guidance": {"layers": [7, 8, 9], "scale": 2.5, "start": 0.01, "stop": 0.2}`
    adds a third pass per step pushing away from the layer-skipped prompt
    (off by default).

### `/v1/audio/generations`

- Generates audio from latent audio models. Supports `lyrics` (for singing
  models) and conditioning on an input WAV (`audio`).

### `/v1/videos/generations`

- Generates video clips, optionally conditioned on an input `video` or
  `first_frame` / `last_frame` images.
- **Automatic downscaling**: If `frames` or `size` exceed what the load can
  seat, length is trimmed first, then resolution, reported via
  `x-drawn-smaller` and `drawn_smaller`.
- **Default negative prompt**: When omitted and the release defines one, the
  default is applied (`x-negative-prompt: default`); pass `""` to disable.
- **Model-specific warnings**:
  - `x-made-for`: requested size differs from the model's trained resolutions.
  - `x-decoded-in-shorter-runs`: VAE decoded in shorter temporal chunks to fit
    memory.
