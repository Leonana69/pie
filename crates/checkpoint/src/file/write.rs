use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use ztensor::format::cbor::{self, Value};
use ztensor::{Leaf, Plane, Term};

use crate::error::Error;
use crate::file::serve::Pointers;
use crate::layout::Records;
use crate::term::{blob_planes, gguf_name, term_of};
use crate::types::{Encoding, TensorDecl};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Described {
    pub term: Option<Term>,
    pub layout: Option<String>,
    pub attributes: Option<Value>,
}

pub(crate) fn object_of(decl: &TensorDecl) -> Result<Described, Error> {
    let name = &decl.name;
    if let Encoding::Quant(spec) = &decl.encoding
        && let Some(kind) = gguf_name(spec.scheme)
    {
        let row = ztensor::vocab::gguf::row_of(kind)
            .ok_or_else(|| Error::Internal(format!("gguf type {kind:?} has no registry row")))?;
        return Ok(Described {
            term: row.term(),
            layout: Some(row.layout_id()),
            attributes: Some(cbor::map([
                ("elems_per_block", row.elems_per_block),
                ("block_bytes", row.block_bytes),
            ])),
        });
    }
    let Some(term) = term_of(&decl.encoding) else {
        return Err(Error::Checkpoint(format!(
            "tensor {name}: {:?} has no type this container can state",
            decl.encoding
        )));
    };
    Ok(Described {
        term: Some(term),
        layout: None,
        attributes: None,
    })
}

pub struct Writer {
    writer: Option<ztensor::Writer>,
    open: Option<Open>,
    groups: BTreeMap<String, Group>,
    member_of: BTreeMap<String, String>,
    /// The objects read a few rows here and there.
    by_rows: BTreeSet<String>,
    pointers: Pointers,
    serving: Option<Records>,
    apart: Vec<Apart>,
}

/// A part of an artifact in a file of its own, which the artifact links to:
/// the objects named `NAME.…`.
struct Apart {
    name: String,
    path: PathBuf,
    /// None for one an earlier import wrote, which is linked to as it is.
    writer: Option<ztensor::Writer>,
}

struct Group {
    planes: Vec<String>,
    /// The object's term where its codes' own type does not state it: a
    /// format whose codes are plain elements, its scales a plane beside
    /// them (block FP8).
    term: Option<ztensor::Term>,
}

struct Open {
    name: String,
    /// Which part it goes to, where not to the artifact itself.
    apart: Option<usize>,
    sink: ztensor::Sink,
    planes: Vec<(String, Plane)>,
    cursor: u64,
    at: At,
}

enum At {
    Between { next: usize },
    Inside { plane: usize, written: u64 },
}

/// Where the file `name` that the artifact at `root` links to is looked for:
/// beside it, `model-te.zt` of `model.zt` ([`ztensor::read::positional`]).
#[must_use]
pub fn part_path(root: &Path, name: &str) -> PathBuf {
    let stem = root
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".to_string());
    root.parent()
        .unwrap_or(Path::new("."))
        .join(format!("{stem}-{name}.zt"))
}

/// Whether the object `object` is of the part `name`: `te.layers.0…` of `te`.
#[must_use]
pub fn of_part(object: &str, name: &str) -> bool {
    (object.strip_prefix(name)).is_some_and(|rest| rest.starts_with('.'))
}

/// Links `root` to every object of the file at `path`, as its `name`.
fn link(root: &mut ztensor::Writer, name: &str, path: &Path) -> Result<(), Error> {
    let identity =
        ztensor::read::shard_identity(path, ztensor::DigestAlgorithm::Xxh3).map_err(Error::from)?;
    root.add_shard(name, &identity).map_err(Error::from)?;
    let manifest = ztensor::read::manifest_of(path)
        .map_err(Error::from)?
        .ok_or_else(|| {
            Error::Checkpoint(format!("shard {} carries no manifest", path.display()))
        })?;
    for (object_name, object) in &manifest.objects {
        root.link(object_name.clone(), object, name)
            .map_err(Error::from)?;
    }
    Ok(())
}

/// A file of a serving artifact's planes, which sit at the page floor: a
/// backend maps one where it serves the plane as stored.
fn serving_file(path: &Path) -> Result<ztensor::Writer, Error> {
    ztensor::Writer::options()
        .canonical(false)
        .align(ztensor::format::ALIGN_FLOOR)
        .blocks(crate::BLOCK_BYTES)
        .publish(path)
        .map_err(Error::from)
}

/// Writes the artifact at `path` again as `out`, the objects of each of
/// `parts` in a file of its own beside it ([`part_path`]) that it links to.
/// The same weights make the same file, whichever model they are taken from.
/// Answers the parts' files. `at` is told how many bytes were written.
pub fn split(
    path: &Path,
    parts: &[String],
    out: &Path,
    mut at: impl FnMut(u64),
) -> Result<Vec<PathBuf>, Error> {
    let artifact = super::serve::Artifact::open(path)?;
    let source = artifact.source();
    let mut root = serving_file(out)?;
    if let Some(attributes) = source.attributes() {
        root.set_attributes(attributes.clone());
    }
    let mut apart = Vec::with_capacity(parts.len());
    for name in parts {
        if !source.names().any(|object| of_part(object, name)) {
            return Err(Error::Checkpoint(format!(
                "{} holds no weight of `{name}`",
                path.display()
            )));
        }
        let at = part_path(out, name);
        apart.push((name, serving_file(&at)?, at));
    }
    let mut written = 0u64;
    for tensor in source.tensors() {
        let to = apart
            .iter_mut()
            .find(|(name, ..)| of_part(tensor.name(), name));
        let to = to.map_or(&mut root, |(_, writer, _)| writer);
        // Its bytes as they are stored must still be what its file states.
        tensor.verify().map_err(Error::from)?;
        let bytes = tensor.bytes().map_err(Error::from)?;
        let object = artifact.manifest().object(tensor.name());
        let blocks = object.map_err(Error::from)?.blob.blocks.as_ref();
        let block = blocks.map(|blocks| blocks.size);
        to.object(tensor.name(), |mut o| {
            o = o.shape(tensor.shape().to_vec());
            if let Some(term) = tensor.term() {
                o = o.term(term.clone());
            }
            if let Some(layout) = tensor.layout() {
                o = o.layout(layout);
            }
            if let Some(attributes) = tensor.attributes() {
                o = o.attributes(attributes.clone());
            }
            // (a table read by rows keeps its small blocks)
            if let Some(block) = block {
                o = o.blocks(block);
            }
            o.bytes(&bytes)
        })
        .map_err(Error::from)?;
        written += bytes.len() as u64;
        at(written);
    }
    let mut files = Vec::with_capacity(apart.len());
    for (name, writer, path) in apart {
        writer.finish().map_err(Error::from)?;
        link(&mut root, name, &path)?;
        files.push(path);
    }
    root.finish().map_err(Error::from)?;
    Ok(files)
}

/// Reads the artifact at `copy`, its parts too, and refuses it unless it holds
/// every object of the one at `path`, each as that states it. `at` is told how
/// many bytes were read.
pub fn check_copy(path: &Path, copy: &Path, mut at: impl FnMut(u64)) -> Result<(), Error> {
    let differs = |what: &str| {
        Error::Checkpoint(format!(
            "{} does not hold what {} does: {what}",
            copy.display(),
            path.display()
        ))
    };
    let artifact = super::serve::Artifact::open(path)?;
    let source = artifact.source();
    let copied = ztensor::Source::open(copy).map_err(Error::from)?;
    if copied.names().count() != source.names().count()
        || copied.attributes() != source.attributes()
    {
        return Err(differs("its objects are others"));
    }
    let mut read = 0u64;
    for tensor in source.tensors() {
        let name = tensor.name();
        let own = copied.tensor(name).map_err(Error::from)?;
        let same = own.shape() == tensor.shape()
            && own.term() == tensor.term()
            && own.layout() == tensor.layout()
            && own.attributes() == tensor.attributes()
            && own.digest().is_some()
            && own.digest() == tensor.digest();
        if !same {
            return Err(differs(name));
        }
        own.verify().map_err(Error::from)?;
        read += own.bytes().map_err(Error::from)?.len() as u64;
        at(read);
    }
    Ok(())
}

fn text_map(entries: &BTreeMap<String, String>) -> Value {
    Value::Map(
        entries
            .iter()
            .map(|(k, v)| (Value::Text(k.clone()), Value::Text(v.clone())))
            .collect(),
    )
}

impl Writer {
    pub fn create(path: &Path, metadata: &BTreeMap<String, String>) -> Result<Self, Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                Error::Checkpoint(format!("cannot create {}: {err}", parent.display()))
            })?;
        }
        Self::opened(path, metadata, None)
    }

    /// An artifact at `path`, naming what `pointers` names.
    pub fn create_serving(
        path: &Path,
        pointers: &Pointers,
        records: Records,
    ) -> Result<Self, Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                Error::Checkpoint(format!("cannot create {}: {err}", parent.display()))
            })?;
        }
        let mut writer = Self::opened(path, &BTreeMap::new(), Some(records))?;
        writer.pointers = pointers.clone();
        Ok(writer)
    }

    fn opened(
        path: &Path,
        metadata: &BTreeMap<String, String>,
        records: Option<Records>,
    ) -> Result<Self, Error> {
        let mut writer = match &records {
            Some(_) => serving_file(path)?,
            None => ztensor::Writer::publish(path).map_err(Error::from)?,
        };
        if !metadata.is_empty() {
            writer.set_attributes(text_map(metadata));
        }
        Ok(Self {
            writer: Some(writer),
            open: None,
            groups: BTreeMap::new(),
            member_of: BTreeMap::new(),
            by_rows: BTreeSet::new(),
            pointers: Pointers::default(),
            serving: records,
            apart: Vec::new(),
        })
    }

    /// Writes the objects of the part `name` to the file at `path`, which this
    /// one links to; where it is `there`, links to it as an earlier import
    /// wrote it, and none of them is to be written here.
    pub fn apart(&mut self, name: &str, path: PathBuf, there: bool) -> Result<(), Error> {
        self.nothing_open("a part")?;
        let writer = match there {
            true => None,
            false => Some(serving_file(&path)?),
        };
        self.apart.push(Apart {
            name: name.to_string(),
            path,
            writer,
        });
        Ok(())
    }

    pub fn group(
        &mut self,
        object: impl Into<String>,
        planes: impl IntoIterator<Item = String>,
    ) -> Result<(), Error> {
        self.group_as(object, planes, None)
    }

    /// [`Writer::group`], the object typed `term` where its codes' type
    /// does not state its format.
    pub fn group_as(
        &mut self,
        object: impl Into<String>,
        planes: impl IntoIterator<Item = String>,
        term: Option<ztensor::Term>,
    ) -> Result<(), Error> {
        let object = object.into();
        let planes: Vec<String> = planes.into_iter().collect();
        if self.groups.contains_key(&object) {
            return Err(Error::Checkpoint(format!(
                "object {object} was grouped twice"
            )));
        }
        if planes.first() != Some(&object) {
            return Err(Error::Checkpoint(format!(
                "object {object}: the first plane is the object's own codes and must carry \
                 its name, got {:?}",
                planes.first()
            )));
        }
        for plane in &planes {
            if let Some(other) = self.member_of.get(plane) {
                return Err(Error::Checkpoint(format!(
                    "plane {plane} is already a plane of {other}"
                )));
            }
            self.member_of.insert(plane.clone(), object.clone());
        }
        self.groups.insert(object, Group { planes, term });
        Ok(())
    }

    /// Says that the object `object` is read a few rows here and there, so its
    /// blocks are of a page: a row read is checked without the ones far
    /// from it.
    pub fn read_by_rows(&mut self, object: impl Into<String>) {
        self.by_rows.insert(object.into());
    }

    #[must_use]
    pub fn order_key(&self, name: &str) -> (String, usize) {
        match self.member_of.get(name) {
            Some(object) => {
                let at = self.groups[object]
                    .planes
                    .iter()
                    .position(|plane| plane == name)
                    .expect("a member's object lists it");
                (object.clone(), at)
            }
            None => (name.to_string(), 0),
        }
    }

    pub fn begin_tensor(&mut self, decl: &TensorDecl, nbytes: u64) -> Result<(), Error> {
        if let Some(open) = &mut self.open {
            let next = match open.at {
                At::Inside { plane, .. } => {
                    return Err(Error::Checkpoint(format!(
                        "tensor {} was begun while {} is still open",
                        decl.name, open.planes[plane].0
                    )));
                }
                At::Between { next } => next,
            };
            let (expected, plane) = &open.planes[next];
            if decl.name != *expected {
                return Err(Error::Checkpoint(format!(
                    "object {}: plane {expected} is expected next and {} was begun; an \
                     object's planes are added consecutively in canonical order",
                    open.name, decl.name
                )));
            }
            if nbytes != plane.len {
                return Err(Error::Checkpoint(format!(
                    "object {}: plane {expected} is {} bytes under its type and {nbytes} \
                     were declared",
                    open.name, plane.len
                )));
            }
            if term_of(&decl.encoding).as_ref().and_then(Term::leaf) != Some(plane.leaf) {
                return Err(Error::Checkpoint(format!(
                    "object {}: plane {expected} holds `{}` under its type and was declared \
                     {:?}",
                    open.name, plane.leaf, decl.encoding
                )));
            }
            let writer = written_to(&mut self.writer, &mut self.apart, open.apart);
            pad_to(&mut open.sink, writer, &mut open.cursor, plane.offset)?;
            open.at = At::Inside {
                plane: next,
                written: 0,
            };
            return Ok(());
        }

        if let Some(object) = self.member_of.get(&decl.name).cloned()
            && object != decl.name
        {
            return Err(Error::Checkpoint(format!(
                "plane {} belongs to {object} and was begun before it; an object's \
                 planes follow its codes",
                decl.name
            )));
        }
        let planes = match self.groups.get(&decl.name) {
            Some(group) => group.planes.clone(),
            None => vec![decl.name.clone()],
        };
        let mut described = object_of(decl)?;
        if let Some(term) = self.groups.get(&decl.name).and_then(|g| g.term.clone()) {
            described.term = Some(term);
        }
        let shape: Vec<u64> = decl
            .shape
            .iter()
            .map(|&d| {
                u64::try_from(d).map_err(|_| {
                    Error::Checkpoint(format!("tensor {} has negative extent {d}", decl.name))
                })
            })
            .collect::<Result<_, _>>()?;
        let expected = blob_planes(
            &decl.name,
            described.layout.as_deref(),
            described.term.as_ref(),
            &shape,
            nbytes,
        )?;
        if expected.len() != planes.len() {
            return Err(Error::Checkpoint(format!(
                "object {}: its type has {} planes and {} were grouped ({planes:?}); a \
                 quantized weight's scales and biases are written with its codes",
                decl.name,
                expected.len(),
                planes.len()
            )));
        }
        if expected[0].len != nbytes {
            return Err(Error::Checkpoint(format!(
                "object {}: its codes are {} bytes under its type and {nbytes} were declared",
                decl.name, expected[0].len
            )));
        }
        let total = expected.last().map_or(0, |plane| plane.offset + plane.len);
        let laid: Vec<(String, Plane)> = planes.into_iter().zip(expected).collect();
        let name = decl.name.clone();
        let by_rows = self.by_rows.contains(&name);
        let apart = (self.apart.iter()).position(|part| of_part(&name, &part.name));
        if let Some(part) = apart.map(|at| &self.apart[at])
            && part.writer.is_none()
        {
            return Err(Error::Internal(format!(
                "{name} is in {} already",
                part.path.display()
            )));
        }
        let sink = written_to(&mut self.writer, &mut self.apart, apart)
            .stream(&decl.name, move |mut o| {
                o = o.shape(shape);
                if let Some(term) = described.term {
                    o = o.term(term);
                }
                if let Some(layout) = described.layout {
                    o = o.layout(layout);
                }
                if let Some(attributes) = described.attributes {
                    o = o.attributes(attributes);
                }
                if by_rows {
                    o = o.blocks(crate::ROW_BLOCK_BYTES);
                }
                o.length(total)
            })
            .map_err(Error::from)?;
        self.open = Some(Open {
            name,
            apart,
            sink,
            planes: laid,
            cursor: 0,
            at: At::Inside {
                plane: 0,
                written: 0,
            },
        });
        Ok(())
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), Error> {
        let Some(Open {
            name,
            apart,
            sink,
            planes,
            cursor,
            at: At::Inside { plane, written },
        }) = &mut self.open
        else {
            return Err(Error::Checkpoint("no tensor is open".into()));
        };
        let (plane_name, plane) = &planes[*plane];
        if *written + chunk.len() as u64 > plane.len {
            return Err(Error::Checkpoint(format!(
                "object {name}: plane {plane_name} was declared {} bytes and has been handed {}",
                plane.len,
                *written + chunk.len() as u64
            )));
        }
        let writer = written_to(&mut self.writer, &mut self.apart, *apart);
        sink.write(writer, chunk).map_err(Error::from)?;
        *written += chunk.len() as u64;
        *cursor += chunk.len() as u64;
        Ok(())
    }

    pub fn end_tensor(&mut self) -> Result<(), Error> {
        let Some(open) = &mut self.open else {
            return Err(Error::Checkpoint("no tensor is open".into()));
        };
        let At::Inside { plane, written } = open.at else {
            return Err(Error::Checkpoint("no tensor is open".into()));
        };
        let (name, laid) = &open.planes[plane];
        if written != laid.len {
            return Err(Error::Checkpoint(format!(
                "object {}: plane {name} was declared {} bytes and {written} arrived",
                open.name, laid.len
            )));
        }
        if plane + 1 < open.planes.len() {
            open.at = At::Between { next: plane + 1 };
            return Ok(());
        }
        let open = self.open.take().expect("open");
        let writer = written_to(&mut self.writer, &mut self.apart, open.apart);
        open.sink.close(writer).map_err(Error::from)
    }

    pub fn add_tensor(&mut self, decl: &TensorDecl, bytes: &[u8]) -> Result<(), Error> {
        self.begin_tensor(decl, bytes.len() as u64)?;
        self.write(bytes)?;
        self.end_tensor()
    }

    /// Adds the object `name` of `bytes`, which the profile `profile`
    /// (`ztensor::vocab::TOKENIZER`, `CONFIG`) names: no tensor of the
    /// model's.
    pub fn add_profiled(&mut self, profile: &str, name: &str, bytes: &[u8]) -> Result<(), Error> {
        self.nothing_open("a profiled object")?;
        let attributes = Value::Map(vec![(
            Value::Text(ztensor::vocab::PROFILE.to_string()),
            Value::Text(profile.to_string()),
        )]);
        self.writer()
            .object(name, |o| {
                o.shape(vec![bytes.len() as u64])
                    .term(Leaf::U8)
                    .attributes(attributes)
                    .bytes(bytes)
            })
            .map_err(Error::from)
    }

    fn nothing_open(&self, what: &str) -> Result<(), Error> {
        if let Some(open) = &self.open {
            let plane = match open.at {
                At::Between { next } | At::Inside { plane: next, .. } => next,
            };
            return Err(Error::Checkpoint(format!(
                "{what} was added while object {} still waits for its plane {}",
                open.name, open.planes[plane].0
            )));
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), Error> {
        self.nothing_open("finish")?;
        let serving = self.serving.take();
        let mut writer = self.writer.take().expect("writer present");
        if serving.is_some() {
            writer.set_attributes(self.pointers.attributes());
        }
        for part in std::mem::take(&mut self.apart) {
            if let Some(own) = part.writer {
                own.finish().map_err(Error::from)?;
            }
            link(&mut writer, &part.name, &part.path)?;
        }
        writer.finish().map_err(Error::from)?;
        Ok(())
    }

    fn writer(&mut self) -> &mut ztensor::Writer {
        self.writer.as_mut().expect("writer present")
    }
}

/// What an object of the part `apart` is written to, or of the artifact itself.
fn written_to<'w>(
    root: &'w mut Option<ztensor::Writer>,
    parts: &'w mut [Apart],
    apart: Option<usize>,
) -> &'w mut ztensor::Writer {
    let own = match apart {
        Some(at) => &mut parts[at].writer,
        None => root,
    };
    own.as_mut().expect("writer present")
}

pub(crate) fn pad_to(
    sink: &mut ztensor::Sink,
    writer: &mut ztensor::Writer,
    cursor: &mut u64,
    offset: u64,
) -> Result<(), Error> {
    const ZEROS: [u8; 64] = [0u8; 64];
    while *cursor < offset {
        let n = (offset - *cursor).min(ZEROS.len() as u64) as usize;
        sink.write(writer, &ZEROS[..n]).map_err(Error::from)?;
        *cursor += n as u64;
    }
    Ok(())
}
