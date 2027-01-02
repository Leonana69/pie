//! What a program states a slot of (`program(..., slots = ...)`) is in no
//! artifact of the model: its weights are told from the model's own, and its
//! importer reads them from a file of their own. Of a slot stated below
//! another a file may hold nothing.

use poem::star::{Knobs, Program, Source};
use poem::{Args, Platform};
use poem_ir::ParamPlacement;

const MODEL: &str = r#"
def forward(s, inputs):
    x = s.own(s.e(inputs.tokens()))
    output("y", s.aside.more(s.aside.w(x)))

def config(width = 4, aside = 0):
    return struct(width = width)

def model(width = 4, aside = 0):
    return program(
        struct(e = embed(8, width), own = linear(width, width, dtype.bf16), aside = struct(w = linear(width, width, dtype.bf16), more = linear(width, width, dtype.bf16))),
        forward,
        slots = ["aside", "aside.more"],
    )
"#;
const IMPORTER: &str = r#"
def checkpoints(b, s, c):
    b.read(s.e, "e")
    b.read(s.own, "own")

def aside(b, s, c):
    b.read(s.aside.w, "w{}".format(c.width))
    if has("more"):
        b.read(s.aside.more, "more")

slots = {"aside": aside}
"#;

/// `model` opened from the folder `root`, its importer beside it.
fn opened(root: &std::path::Path, model: &str) -> anyhow::Result<Program> {
    for (at, text) in [("models/m.poem", model), ("importers/m.poem", IMPORTER)] {
        let file = root.join(at);
        std::fs::create_dir_all(file.parent().unwrap())?;
        std::fs::write(file, text)?;
    }
    let source = Source::dir(root.join("models"));
    Program::open_with_args(&source, "m.poem", &Args::parse(["aside=1"])?)
}

fn checkpoint(dir: &std::path::Path, tensors: &[(&str, [u64; 2])]) -> ztensor::Source {
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).unwrap();
    let mut tensors = tensors.to_vec();
    tensors.sort_unstable_by_key(|(name, _)| *name);
    for (name, shape) in tensors {
        let bytes = vec![0u8; (shape[0] * shape[1]) as usize * 2];
        writer
            .add(name, shape.to_vec(), ztensor::Leaf::BF16, &bytes)
            .unwrap();
    }
    writer.finish().unwrap();
    ztensor::Source::open(&path).unwrap()
}

#[test]
fn a_slot_is_read_from_a_file_of_its_own() {
    let root = tempfile::tempdir().unwrap();
    let program = opened(root.path(), MODEL).unwrap();
    assert_eq!(program.slots(), ["aside", "aside.more"]);
    let trace = (program.trace("m", Platform::Metal, &Knobs::default())).unwrap();
    let placed = |name: &str| {
        let param = trace.params.iter().find(|param| param.name == name);
        param.unwrap_or_else(|| panic!("no `{name}`")).placement
    };
    assert_eq!(placed("aside.w"), ParamPlacement::Slot);
    assert_eq!(placed("aside.more"), ParamPlacement::SlotPart);
    assert!(!placed("e").in_slot());
    // An adapter corrects the model's own layers alone.
    let linears = program.linears(Platform::Metal, &Knobs::default());
    assert_eq!(Vec::from_iter(linears.unwrap()), ["own"]);
    let read = program.read_linears().unwrap();
    assert_eq!(
        Vec::from_iter(read.iter().map(|linear| &*linear.path)),
        ["own"]
    );

    let read = |planes: &[&str], kind: &str| {
        let dir = tempfile::tempdir().unwrap();
        let planes: Vec<_> = planes.iter().map(|name| (*name, [4, 4])).collect();
        let source = checkpoint(dir.path(), &planes);
        let read = program.import_slot(&source, kind, &Knobs::default());
        read.map(|read| {
            read.map(|read| {
                (read.tensors.iter())
                    .map(|held| held.name.clone())
                    .collect()
            })
        })
    };
    let names = |names: &[&str]| Some(names.iter().map(ToString::to_string).collect::<Vec<_>>());
    assert_eq!(read(&["w4"], "aside").unwrap(), names(&["aside.w"]));
    assert_eq!(
        read(&["w4", "more"], "aside").unwrap(),
        names(&["aside.w", "aside.more"])
    );
    assert_eq!(read(&["w4"], "other").unwrap(), None);
    let why = format!("{}", read(&["w5"], "aside").unwrap_err());
    assert!(why.contains("w4"), "{why}");
}

#[test]
fn a_slot_is_named_by_its_path() {
    let root = tempfile::tempdir().unwrap();
    let why = opened(
        root.path(),
        &MODEL.replace("[\"aside\", \"aside.more\"]", "[\"aside.\"]"),
    );
    let Err(why) = why else {
        panic!("no such path");
    };
    let why = format!("{why:#}");
    assert!(why.contains("is no path of the state's fields"), "{why}");
}
