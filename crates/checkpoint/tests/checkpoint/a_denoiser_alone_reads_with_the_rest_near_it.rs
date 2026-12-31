use std::path::{Path, PathBuf};

use checkpoint::file::pieces::{Family, Pieces};
use checkpoint::file::snapshot::CONFIG;

const MOSS: &str = "model.diffusion_model.layers.0.proj.ffn_up_gate.weight";
const ANIMA: &str = "net.llm_adapter.blocks.0.cross_attn.q_proj.weight";
const QWEN_IMAGE: &str = "txt_in.text_norm.weight";
const TABLE: &str = "model.embed_tokens.weight";
const LAYER: &str = "model.layers.27.self_attn.q_norm.weight";

/// A safetensors file of `tensors`, its weights a hole.
fn file(at: PathBuf, tensors: &[(&str, &[u64])]) -> PathBuf {
    coded(at, tensors, "BF16", 2)
}

/// One whose weights are of `dtype`, `wide` bytes each.
fn coded(at: PathBuf, tensors: &[(&str, &[u64])], dtype: &str, wide: u64) -> PathBuf {
    let mut end = 0;
    let mut header = serde_json::Map::new();
    for (name, shape) in tensors {
        let from = end;
        end += shape.iter().product::<u64>() * wide;
        let row = serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [from, end]});
        header.insert((*name).to_string(), row);
    }
    let header = serde_json::to_vec(&header).unwrap();
    let bytes = [&(header.len() as u64).to_le_bytes()[..], &header].concat();
    std::fs::create_dir_all(at.parent().unwrap()).unwrap();
    std::fs::write(&at, &bytes).unwrap();
    let whole = std::fs::File::options().write(true).open(&at).unwrap();
    whole.set_len(bytes.len() as u64 + end).unwrap();
    at
}

fn qwen(at: PathBuf, width: u64) -> PathBuf {
    file(at, &[(TABLE, &[151_936, width]), (LAYER, &[128])])
}

fn vae(at: PathBuf) -> PathBuf {
    let gamma: (&str, &[u64]) = ("decoder.middle.0.residual.0.gamma", &[384, 1, 1, 1]);
    file(at, &[("decoder.conv1.weight", &[384, 16, 3, 3, 3]), gamma])
}

fn find(file: &Path) -> Result<Option<Pieces>, String> {
    Pieces::find(file, &[], &[file.to_path_buf()]).map_err(|lacking| lacking.to_string())
}

#[test]
fn a_moss_image_denoiser_reads_with_the_release_beside_it() {
    let dir = tempfile::tempdir().unwrap();
    let at = |path: &str| dir.path().join(path);
    let tune = file(at("tune.safetensors"), &[(MOSS, &[8, 4])]);
    let lacking = find(&tune).unwrap_err();
    for name in ["qwen3.5_9b", "flux2-vae_small", "were not found"] {
        assert!(lacking.contains(name), "{lacking}");
    }

    let write = |path: &str, text: &str| {
        std::fs::create_dir_all(at(path).parent().unwrap()).unwrap();
        std::fs::write(at(path), text).unwrap();
    };
    // Another family's, one whose VAE is not there, and a whole one.
    for (name, class) in [
        ("a", "FluxPipeline"),
        ("b", "MOSSImagePipeline"),
        ("c", "MOSSImagePipeline"),
    ] {
        let index = serde_json::json!({
            "_class_name": class,
            "text_encoder": ["transformers", "Qwen3_5Model"],
            "tokenizer": ["transformers", "Qwen2Tokenizer"],
            "transformer": ["pipeline_moss_image", "MOSSImageTransformer"],
            "vae": ["diffusers", "AutoencoderKLFlux2"],
        });
        write(&format!("{name}/model_index.json"), &index.to_string());
        write(&format!("{name}/tokenizer/tokenizer.json"), "{}");
        write(
            &format!("{name}/transformer/config.json"),
            r#"{"of": "dit"}"#,
        );
        let weights = "diffusion_pytorch_model.safetensors";
        file(
            at(&format!("{name}/transformer/{weights}")),
            &[("own", &[2])],
        );
        file(
            at(&format!("{name}/text_encoder/model.safetensors")),
            &[("reads", &[3])],
        );
        if name != "b" {
            file(at(&format!("{name}/vae/{weights}")), &[("decodes", &[5])]);
        }
    }
    let found = find(&tune).unwrap().unwrap();
    assert_eq!(found.release(), Some(at("c").as_path()));
    assert_eq!(found.rest(), [at("c")]);
    assert!(found.pieces().is_empty());
    let size = |path: &str| std::fs::metadata(at(path)).unwrap().len();
    let read = [
        "tune.safetensors",
        "c/text_encoder/model.safetensors",
        "c/vae/diffusion_pytorch_model.safetensors",
    ];
    assert_eq!(found.bytes(), read.map(size).iter().sum::<u64>());

    // The denoiser stands in place of the release's, whose configuration is its own.
    let metadata = found.metadata().unwrap();
    let mut names: Vec<_> = metadata.weights().map(|raw| raw.name.as_str()).collect();
    names.sort_unstable();
    let denoiser = format!("dit.{MOSS}");
    assert_eq!(names, [denoiser.as_str(), "te.reads", "vae.decodes"]);
    let opened = found.open().unwrap();
    let configs = opened.attributes().unwrap().get(CONFIG).unwrap();
    assert_eq!(
        configs.get("dit").unwrap().get("of").unwrap().as_text(),
        Some("dit")
    );

    // Named as a place to look, it is found from elsewhere too.
    let far = file(at("far/below/tune.safetensors"), &[(MOSS, &[8, 4])]);
    assert!(find(&far).is_err());
    let found = Pieces::find(&far, &[at("c")], &[]).unwrap().unwrap();
    assert_eq!(found.release(), Some(at("c").as_path()));
}

#[test]
fn a_moss_image_denoiser_reads_with_a_text_encoder_and_vae_of_their_own() {
    let dir = tempfile::tempdir().unwrap();
    let at = |path: &str| dir.path().join(path);
    let tune = file(at("draws/tune.safetensors"), &[(MOSS, &[8, 4])]);
    let decodes = |name: &str, width: u64| {
        let first: (&str, &[u64]) = ("decoder.conv_in.weight", &[width, 32, 3, 3]);
        file(at(name), &[("bn.running_mean", &[128]), first])
    };
    // FLUX.2's own VAE is another.
    decodes("vae/a.safetensors", 512);
    let vae = decodes("vae/b.safetensors", 384);
    let lacking = find(&tune).unwrap_err();
    assert!(
        lacking.contains("qwen3.5_9b") && !lacking.contains("vae"),
        "{lacking}"
    );
    let table = "model.language_model.embed_tokens.weight";
    let layer = "model.language_model.layers.31.self_attn.q_norm.weight";
    let encoder: [(&str, &[u64]); 2] = [(table, &[248_320, 4096]), (layer, &[256])];
    let reads = file(at("text_encoders/any.safetensors"), &encoder);
    let found = find(&tune).unwrap().unwrap();
    assert_eq!(found.rest(), [reads.clone(), vae.clone()]);
    assert_eq!(found.release(), None);
    let files: Vec<_> = found.pieces().iter().map(|(_, file)| *file).collect();
    assert_eq!(files, [&reads, &vae]);

    // A full release near it goes first, but not before files that are named.
    let write = |path: &str, text: &str| {
        std::fs::create_dir_all(at(path).parent().unwrap()).unwrap();
        std::fs::write(at(path), text).unwrap();
    };
    let index = serde_json::json!({
        "_class_name": "MOSSImagePipeline",
        "text_encoder": ["transformers", "Qwen3_5Model"],
        "tokenizer": ["transformers", "Qwen2Tokenizer"],
        "vae": ["diffusers", "AutoencoderKLFlux2"],
    });
    write("draws/full/model_index.json", &index.to_string());
    write("draws/full/tokenizer/tokenizer.json", "{}");
    let weights = "draws/full/vae/diffusion_pytorch_model.safetensors";
    file(at(weights), &[("decodes", &[5])]);
    let weights = "draws/full/text_encoder/model.safetensors";
    file(at(weights), &[("reads", &[3])]);
    let found = find(&tune).unwrap().unwrap();
    assert_eq!(found.release(), Some(at("draws/full").as_path()));
    let near = [tune.clone()];
    let named = [reads, vae];
    let found = Pieces::find(&tune, &named, &near).unwrap().unwrap();
    assert_eq!(found.rest(), named);
}

#[test]
fn an_anima_reads_with_the_text_encoder_and_vae_near_it() {
    let dir = tempfile::tempdir().unwrap();
    let at = |path: &str| dir.path().join(path);
    let tune = file(at("draws/tune.safetensors"), &[(ANIMA, &[8, 8])]);
    // A wider Qwen 3, one with more layers, and FLUX.1's VAE.
    qwen(at("draws/a.safetensors"), 2560);
    let more = "model.layers.28.self_attn.q_norm.weight";
    let deeper: [(&str, &[u64]); 3] = [(TABLE, &[151_936, 1024]), (LAYER, &[128]), (more, &[128])];
    file(at("draws/b.safetensors"), &deeper);
    file(
        at("draws/c.safetensors"),
        &[("decoder.conv_in.weight", &[512, 16, 3, 3])],
    );
    let lacking = find(&tune).unwrap_err();
    for name in ["qwen_3_06b_base", "qwen_image_vae", "were not found"] {
        assert!(lacking.contains(name), "{lacking}");
    }

    // Where ComfyUI keeps them, and then in a folder beside the file, which goes first.
    let decodes = vae(at("vae/any name.safetensors"));
    let lacking = find(&tune).unwrap_err();
    assert!(!lacking.contains("qwen_image_vae"), "{lacking}");
    let reads = qwen(at("text_encoders/any.safetensors"), 1024);
    let found = find(&tune).unwrap().unwrap();
    assert_eq!(found.rest(), [reads, decodes.clone()]);
    assert_eq!(found.release(), None);
    let metadata = found.metadata().unwrap();
    for name in [format!("dit.{ANIMA}"), format!("te.{TABLE}")] {
        assert!(metadata.tensor_by_name(&name).is_some(), "{name}");
    }
    let nearer = qwen(at("draws/Anima/qwen.safetensors"), 1024);
    let near = [tune.clone()];
    assert_eq!(
        find(&tune).unwrap().unwrap().rest(),
        [nearer.clone(), decodes]
    );

    // A file that is named goes before those near it.
    let named = [nearer, vae(at("other/vae.safetensors"))];
    vae(at("draws/Anima/a.safetensors"));
    let found = Pieces::find(&tune, &named, &near).unwrap().unwrap();
    assert_eq!(found.rest(), named);
}

#[test]
fn a_krea_2_reads_with_the_text_encoder_and_vae_near_it() {
    let dir = tempfile::tempdir().unwrap();
    let at = |path: &str| dir.path().join(path);
    let qwen: [(&str, &[u64]); 3] = [
        ("model.language_model.embed_tokens.weight", &[151_936, 2560]),
        (
            "model.language_model.layers.35.self_attn.q_norm.weight",
            &[128],
        ),
        ("model.visual.pos_embed.weight", &[2304, 1024]),
    ];
    // One made smaller is not read, so it is not taken for the one that is.
    coded(at("a/text_encoders/fp8.safetensors"), &qwen, "F8_E4M3", 1);
    let decodes = vae(at("a/vae/diffusion_pytorch_model.safetensors"));
    // As ComfyUI names what draws, and as its release does.
    for (nth, prefix) in ["model.diffusion_model.", ""].into_iter().enumerate() {
        let name = format!("{prefix}txtfusion.projector.weight");
        let tune = file(at(&format!("b/{nth}.safetensors")), &[(&name, &[12, 1])]);
        let lacking = Pieces::find(&tune, &[], &[at("a")]).unwrap_err();
        assert_eq!(lacking.family.entry, "krea2.poem");
        let found: Vec<_> = (lacking.pieces.iter())
            .map(|(piece, file)| (piece.name, file.clone()))
            .collect();
        let lacks = ("qwen3vl_4b_bf16.safetensors", None);
        let has = ("qwen_image_vae.safetensors", Some(decodes.clone()));
        assert_eq!(found, [lacks, has]);

        let reads = file(at("c/text_encoder/model.safetensors"), &qwen);
        let whole = Pieces::find(&tune, &[], &[at("a"), at("c")]).unwrap();
        let whole = whole.unwrap();
        let files: Vec<_> = whole.pieces().iter().map(|(_, file)| *file).collect();
        assert_eq!(files, [&reads, &decodes]);
        let named = whole.metadata().unwrap();
        assert!(named.tensor_by_name(&format!("dit.{name}")).is_some());
        std::fs::remove_file(reads).unwrap();
    }
    // An Anima draws by the same VAE.
    let vaes = Family::all().iter().filter(|family| {
        let mut pieces = family.pieces().iter();
        pieces.any(|piece| piece.is_at(&decodes))
    });
    let vaes: Vec<_> = vaes.map(|family| family.entry).collect();
    assert_eq!(vaes, ["anima.poem", "krea2.poem"]);
}

/// A file made smaller says so before the rest of its model is looked for.
#[test]
fn a_denoiser_made_smaller_is_named_where_no_import_reads_it() {
    let dir = tempfile::tempdir().unwrap();
    let unread = |name: &str, dtype: &str, more: &[(&str, &[u64])]| {
        let wide = if dtype == "BF16" { 2 } else { 1 };
        let tensors = [&[(name, &[8, 4][..])], more].concat();
        let file = coded(dir.path().join("tune.safetensors"), &tensors, dtype, wide);
        Family::of(&file).unwrap().unread(&file)
    };
    let krea = "txtfusion.projector.weight";
    let second: (&str, &[u64]) = ("txtfusion.projector.weight_scale_2", &[1]);
    assert_eq!(unread(krea, "BF16", &[]), None);
    assert_eq!(unread(krea, "F8_E4M3", &[]), Some("fp8"));
    assert_eq!(unread(krea, "F8_E4M3", &[second]), Some("nvfp4"));
    assert_eq!(unread(krea, "I8", &[]), Some("int8"));
    assert_eq!(unread(ANIMA, "I8", &[]), Some("int8"));
    assert_eq!(unread(MOSS, "I8", &[]), None);
    assert_eq!(unread(MOSS, "F8_E4M3", &[]), Some("fp8"));
    for dtype in ["I8", "F8_E4M3"] {
        assert_eq!(unread(QWEN_IMAGE, dtype, &[]), None);
    }
    let second: (&str, &[u64]) = ("txt_in.text_norm.weight_scale_2", &[1]);
    assert_eq!(unread(QWEN_IMAGE, "F8_E4M3", &[second]), Some("nvfp4"));
}

#[test]
fn any_other_file_or_folder_is_no_piece() {
    let dir = tempfile::tempdir().unwrap();
    let at = |path: &str| dir.path().join(path);
    let unet: (&str, &[u64]) = (
        "model.diffusion_model.input_blocks.0.0.weight",
        &[320, 4, 3, 3],
    );
    let sdxl = file(at("sdxl.safetensors"), &[unet]);
    // An Anima's LoRA, and an Anima that holds its text encoder.
    let lora = "lora_unet_llm_adapter_blocks_0_cross_attn_q_proj.lora_down.weight";
    let lora = file(at("lora.safetensors"), &[(lora, &[4, 8])]);
    let whole = file(
        at("whole.safetensors"),
        &[(ANIMA, &[8, 8]), ("te.model.norm.weight", &[8])],
    );
    for path in [&*sdxl, &*lora, &*whole, dir.path()] {
        assert!(find(path).unwrap().is_none(), "{}", path.display());
    }
}

/// The sizes of FLUX.2 [klein] name their weights alike, and are read with text encoders of
/// their own and one VAE, in either's names.
#[test]
fn a_flux2_reads_with_the_text_encoder_of_its_size() {
    let dir = tempfile::tempdir().unwrap();
    let at = |path: &str| dir.path().join(path);
    let own = "double_stream_modulation_img.lin.weight";
    let comfy = format!("model.diffusion_model.{own}");
    let small = file(at("small.safetensors"), &[(own, &[18432, 3072])]);
    let large = file(at("large.safetensors"), &[(&comfy, &[24576, 4096])]);
    let size = |file: &Path| Family::of(file).and_then(Family::size);
    assert_eq!(
        (size(&small), size(&large)),
        (Some("klein_4b"), Some("klein_9b"))
    );
    // [dev] is read with neither.
    let dev = file(at("dev.safetensors"), &[(own, &[36864, 6144])]);
    assert!(Family::of(&dev).is_none());
    let lacking = find(&large).unwrap_err();
    assert!(lacking.contains("qwen_3_8b"), "{lacking}");

    let layer = "model.layers.35.self_attn.q_norm.weight";
    let encoder = |name: &str, width: u64| {
        let table: (&str, &[u64]) = (TABLE, &[151_936, width]);
        file(at(name), &[table, (layer, &[128])])
    };
    let (four, eight) = (
        encoder("a.safetensors", 2560),
        encoder("b.safetensors", 4096),
    );
    let decodes = |name: &str, width: u64| {
        let first: (&str, &[u64]) = ("decoder.conv_in.weight", &[width, 32, 3, 3]);
        file(at(name), &[("bn.running_mean", &[128]), first])
    };
    decodes("c.safetensors", 384);
    assert!(find(&small).unwrap_err().contains("flux2-vae"));
    let vae = decodes("d.safetensors", 512);
    assert_eq!(find(&small).unwrap().unwrap().rest(), [four, vae.clone()]);
    assert_eq!(find(&large).unwrap().unwrap().rest(), [eight, vae]);
}

/// Qwen-Image 2.1 and FLUX.2 [klein] 9B read text with encoders whose layers are named and shaped
/// alike: neither is taken for the other.
#[test]
fn a_qwen_image_reads_with_a_text_encoder_that_sees() {
    let dir = tempfile::tempdir().unwrap();
    let at = |path: &str| dir.path().join(path);
    let table: (&str, &[u64]) = (TABLE, &[151_936, 4096]);
    let layer: (&str, &[u64]) = ("model.layers.35.self_attn.q_norm.weight", &[128]);
    let sees: (&str, &[u64]) = ("model.visual.pos_embed.weight", &[2304, 1152]);
    let tune = file(at("tune.safetensors"), &[(QWEN_IMAGE, &[4096])]);
    let own = "double_stream_modulation_img.lin.weight";
    let klein = file(at("klein.safetensors"), &[(own, &[24576, 4096])]);
    let first: (&str, &[u64]) = ("decoder.conv_in.weight", &[512, 32, 3, 3]);
    let flux = file(at("a.safetensors"), &[("bn.running_mean", &[128]), first]);
    // (Qwen-Image's first VAE is another)
    vae(at("b.safetensors"));
    let last: (&str, &[u64]) = ("decoder.head.2.weight", &[4, 144, 1, 3, 3]);
    let first: (&str, &[u64]) = ("decoder.conv1.weight", &[1152, 64, 1, 3, 3]);
    let decodes = file(at("c.safetensors"), &[first, last]);

    let reads = file(at("d.safetensors"), &[table, layer, sees]);
    assert_eq!(find(&tune).unwrap().unwrap().rest(), [reads, decodes]);
    assert!(find(&klein).unwrap_err().contains("qwen_3_8b"));
    let blind = file(at("e.safetensors"), &[table, layer]);
    assert_eq!(find(&klein).unwrap().unwrap().rest(), [blind, flux]);
    std::fs::remove_file(at("d.safetensors")).unwrap();
    let lacking = find(&tune).unwrap_err();
    assert!(lacking.contains("qwen3vl_8b_bf16"), "{lacking}");
}
