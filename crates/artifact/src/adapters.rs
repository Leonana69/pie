//! LoRA adapters as Hugging Face PEFT writes them, a folder's
//! `adapter_config.json` and its tensors, or as a diffusion model's trainer
//! does, one file ([`trained`]), read onto the `linear`s of the program that
//! serves their base model; and those of a method of one's own ([`own`]).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::{Arc, RwLock};

use poem::import::lay::{Leg, Shapes};
use poem::star::Method;
use poem_compiler::catalog::Deployment;
use serde_json::Value;

pub use crate::catalog::Refused;
pub use folder::{Folder, Pick, RANK, Shelf};
pub use own::method;

mod folder;
mod own;
mod trained;

/// An adapter: what it adds to each module it was trained on.
#[derive(Debug, Clone)]
pub struct Adapter {
    /// The model it says it was trained on.
    pub base: Option<String>,
    /// What it is, by content: its tensors and what scales them.
    pub identity: [u8; 32],
    /// Whether its modules hold their weights input by output.
    turned: bool,
    /// Whether its modules go by their trainer's names, each to be found among
    /// the tensors a release holds ([`trained::released`]).
    trained: bool,
    modules: BTreeMap<String, Module>,
}

/// `b · a`, what a module's output is corrected by of its input.
#[derive(Debug, Clone)]
struct Module {
    rank: usize,
    inputs: usize,
    outputs: usize,
    /// `[rank, inputs]`.
    a: Vec<f32>,
    /// `[outputs, rank]`, the adapter's scale in it.
    b: Vec<f32>,
}

/// An adapter laid onto a program: by the path of each `linear` it corrects,
/// its correction, and of each `expert_bank`, one an expert.
#[derive(Debug, Clone)]
pub struct Fitted {
    /// [`Adapter::identity`].
    pub identity: [u8; 32],
    sites: BTreeMap<String, Vec<Module>>,
    /// Where its method is not LoRA, what it holds, by the same paths.
    own: BTreeMap<String, own::Own>,
}

/// An adapter served, under the name a request asks for it by. Its place in
/// [`served`] is the id its lanes carry.
#[derive(Debug, Clone)]
pub struct Served {
    pub name: String,
    pub fitted: Fitted,
}

/// What a load serves: its adapters, and whether it keeps places for a
/// program's own.
#[derive(Debug, Clone)]
struct Held {
    adapters: Arc<[Served]>,
    brought: bool,
    folder: Option<Arc<Folder>>,
}

static SERVED: RwLock<Option<Held>> = RwLock::new(None);

fn held() -> Option<Held> {
    let served = SERVED.read().expect("the adapters' lock is poisoned");
    served.clone()
}

/// The adapters served beside the model.
#[must_use]
pub fn served() -> Arc<[Served]> {
    held().map_or_else(|| Arc::from([]), |held| held.adapters)
}

/// Whether places are kept for adapters programs bring.
#[must_use]
pub fn brought() -> bool {
    held().is_some_and(|held| held.brought)
}

/// The folder of adapters requests pick from, where one is served.
#[must_use]
pub fn folder() -> Option<Arc<Folder>> {
    held()?.folder
}

/// Serves none.
pub fn clear() {
    *SERVED.write().expect("the adapters' lock is poisoned") = None;
}

/// An adapter asked for: the name requests ask for it by, its folder or file, and,
/// where that is not LoRA as PEFT writes it, the method it is of
/// ([`method`]) and the rank its banks are shaped at.
#[derive(Debug, Clone, Copy)]
pub struct Asked<'a> {
    pub name: &'a str,
    pub path: &'a Path,
    pub method: Option<&'a Method>,
    pub rank: Option<u32>,
}

/// Serves `adapters` beside `deployment`: that deployment with a place for
/// them at each `linear` and `expert_bank` any of them corrects, at the
/// largest rank any has there, with `places` for those programs bring
/// ([`Deployment::with_places_by`]), and with those `shelf` keeps for a
/// folder's ([`folder`]).
///
/// # Errors
///
/// An adapter that does not read or does not fit the deployment's program; a
/// place at no `linear` of it; two methods at one, or one that some adapter
/// of another method than LoRA leaves alone.
pub fn serve(
    deployment: &Deployment,
    adapters: &[Asked<'_>],
    places: &[(&str, u32, Option<&Method>)],
    shelf: Option<Shelf<'_>>,
    platform: poem::Platform,
) -> Result<Deployment, Refused> {
    let program = &deployment.program().program;
    let mut ranks: BTreeMap<String, u32> = BTreeMap::new();
    let mut methods: BTreeMap<String, Method> = BTreeMap::new();
    let mut served: Vec<Served> = Vec::new();
    for asked in adapters {
        let fitted = match asked.method {
            None => {
                let adapter = Adapter::read(asked.path)?;
                (adapter.onto(program)).map_err(|why| refused(asked.path, why.0))?
            }
            Some(method) => own::read(asked.path, program, method, asked.rank)?,
        };
        for (path, rank) in fitted.ranks() {
            let of = methods.get(path);
            if ranks.contains_key(path) && of != asked.method {
                return Err(refused(
                    asked.path,
                    format!("another adapter corrects `{path}` by another method"),
                ));
            }
            if let Some(method) = asked.method {
                methods.insert(path.to_string(), method.clone());
            }
            let most = ranks.entry(path.to_string()).or_insert(rank);
            if asked.method.is_some() && *most != rank {
                return Err(refused(
                    asked.path,
                    format!("another adapter holds `{path}` at rank {most}, and it at {rank}"),
                ));
            }
            *most = rank.max(*most);
        }
        served.push(Served {
            name: asked.name.to_string(),
            fitted,
        });
    }
    let mut adapting = deployment.adapting(ranks).by_methods(methods);
    if !places.is_empty() {
        adapting = adapting.with_places_by(places.iter().copied(), platform)?;
    }
    let folder = match shelf {
        Some(shelf) => {
            let (kept, places) = shelved(&adapting, shelf)?;
            adapting = kept;
            Some(Arc::new(Folder {
                dir: shelf.dir.to_path_buf(),
                program: Arc::clone(program),
                places,
            }))
        }
        None => None,
    };
    // An adapter that says nothing of a place reads zeros there: nothing
    // added under LoRA, and under a method that scales by them, silence.
    for (path, method) in &adapting.program().knobs.methods {
        if let Some(short) = served.iter().find(|at| !at.fitted.own.contains_key(path)) {
            return Err(Refused(format!(
                "the adapter `{}` holds nothing for `{path}`, which `{}` corrects: \
                 each adapter served beside it holds its own there",
                short.name,
                method.name()
            )));
        }
    }
    *SERVED.write().expect("the adapters' lock is poisoned") = Some(Held {
        adapters: served.into(),
        brought: !places.is_empty(),
        folder,
    });
    Ok(adapting)
}

/// `deployment` with the places `shelf` keeps, and those: at each `linear` a
/// release's tensors are read by, a method's own left to it.
fn shelved(
    deployment: &Deployment,
    shelf: Shelf<'_>,
) -> Result<(Deployment, BTreeMap<String, u32>), Refused> {
    let own = |why: String| refused(shelf.dir, why);
    if !shelf.dir.is_dir() {
        return Err(own("no such folder".to_string()));
    }
    let served = deployment.program();
    let linears = served.program.read_linears();
    let linears = linears.map_err(|why| own(format!("{why:#}")))?;
    let mut ranks = served.knobs.adapters.clone();
    let mut places = BTreeMap::new();
    let ends = |path: &str, end: &str| {
        (path.strip_suffix(end)).is_some_and(|head| head.is_empty() || head.ends_with('.'))
    };
    if let Some(none) =
        (shelf.linears.iter()).find(|end| !linears.iter().any(|linear| ends(&linear.path, end)))
    {
        return Err(own(format!(
            "the model has no `linear` at a path ending `{none}`"
        )));
    }
    for linear in &linears {
        let asked =
            shelf.linears.is_empty() || shelf.linears.iter().any(|end| ends(&linear.path, end));
        if !asked || served.knobs.methods.contains_key(&linear.path) {
            continue;
        }
        let most = ranks.entry(linear.path.clone()).or_insert(shelf.rank);
        *most = shelf.rank.max(*most);
        places.insert(linear.path.clone(), *most);
    }
    Ok((deployment.adapting(ranks), places))
}

fn refused(dir: &Path, why: impl std::fmt::Display) -> Refused {
    Refused(format!("the adapter {}: {why}", dir.display()))
}

impl Adapter {
    /// Whether `path` is a PEFT folder, or a file that holds an adapter alone.
    #[must_use]
    pub fn is_one(path: &Path) -> bool {
        if path.is_dir() {
            return path.join("adapter_config.json").is_file();
        }
        path.extension().is_some_and(|ext| ext == "safetensors")
            && safetensors(path).is_ok_and(|source| trained::is_one(source.names()))
    }

    /// The adapter in the folder, or the file, `path`.
    ///
    /// # Errors
    ///
    /// One that does not read, or whose adapter is more than low-rank
    /// corrections of matrix products: each such thing is named.
    pub fn read(path: &Path) -> Result<Adapter, Refused> {
        if path.is_dir() {
            return Adapter::read_folder(path);
        }
        let source = safetensors(path).map_err(|why| refused(path, why))?;
        trained::read(path, &source)
    }

    fn read_folder(dir: &Path) -> Result<Adapter, Refused> {
        let config = std::fs::read(dir.join("adapter_config.json"))
            .map_err(|e| refused(dir, format!("its adapter_config.json: {e}")))?;
        let config: Value = serde_json::from_slice(&config)
            .map_err(|e| refused(dir, format!("its adapter_config.json: {e}")))?;
        let scales = Scales::of(&config).map_err(|why| refused(dir, why))?;
        let source = open(dir)?;
        let mut halves: BTreeMap<String, [Option<Matrix>; 2]> = BTreeMap::new();
        for name in source.names() {
            // PEFT saves a head it corrects beside the correction, as the base
            // model holds it: LoRA trains none of it.
            let frozen = [".base_layer.weight", ".base_layer.bias"];
            if let Some(module) = frozen.iter().find_map(|tail| name.strip_suffix(tail)) {
                let half = format!("{module}.lora_A.");
                if source.names().any(|other| other.starts_with(&half)) {
                    continue;
                }
            }
            let (module, half) = half_of(name).map_err(|why| refused(dir, why))?;
            let tensor = source
                .tensor(name)
                .map_err(|e| refused(dir, format!("`{name}`: {e}")))?;
            let matrix = Matrix::read(&tensor).map_err(|why| refused(dir, why))?;
            halves.entry(module.to_string()).or_default()[half] = Some(matrix);
        }
        let mut modules = BTreeMap::new();
        for (name, halves) in halves {
            let [Some(a), Some(b)] = halves else {
                return Err(refused(dir, format!("`{name}` holds one half of a pair")));
            };
            let scale = scales.of_module(&name, a.rows);
            let module = Module::of(&name, a, b, scale).map_err(|why| refused(dir, why))?;
            modules.insert(name, module);
        }
        if modules.is_empty() {
            return Err(refused(dir, "it holds no tensor"));
        }
        Ok(Adapter {
            base: config["base_model_name_or_path"]
                .as_str()
                .filter(|base| !base.is_empty())
                .map(str::to_string),
            identity: hashed(&modules),
            turned: config["fan_in_fan_out"].as_bool().unwrap_or(false),
            trained: false,
            modules,
        })
    }

    /// The modules it corrects.
    pub fn modules(&self) -> impl Iterator<Item = &str> {
        self.modules.keys().map(String::as_str)
    }

    /// The largest rank of its corrections.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.modules.values().map(|m| m.rank).max().unwrap_or(0)
    }

    /// The models installed that take it whole, as a configuration spells each
    /// (`flux2(size=klein_9b)`): a family's, at each of its sizes.
    #[must_use]
    pub fn models(&self) -> Vec<String> {
        let entries = crate::catalog::entries();
        let next = std::sync::atomic::AtomicUsize::new(0);
        let found = std::sync::Mutex::new(Vec::new());
        let workers = std::thread::available_parallelism().map_or(1, usize::from);
        std::thread::scope(|scope| {
            for _ in 0..workers.min(entries.len()) {
                scope.spawn(|| {
                    while let Some(entry) =
                        entries.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
                    {
                        let taken = self.sizes_of(entry);
                        found.lock().expect("no worker panics").extend(taken);
                    }
                });
            }
        });
        let mut found = found.into_inner().expect("no worker panics");
        found.sort();
        found
    }

    /// The sizes of the entry `entry` that take it whole.
    fn sizes_of(&self, entry: &str) -> Vec<String> {
        let Ok(program) = crate::catalog::open_entry(entry, &poem::Args::new(), None) else {
            return Vec::new();
        };
        // (a family that reads none of its modules is asked at no other size)
        let Ok(read) = program.released() else {
            return Vec::new();
        };
        let names = self.modules.keys().map(String::as_str);
        let known = match self.trained {
            true => trained::released(&read, names),
            false => names
                .map(|name| (name.to_string(), name.to_string()))
                .collect(),
        };
        if !(known.values()).any(|module| read.contains_key(&format!("{module}.weight"))) {
            return Vec::new();
        }
        let default = program.argument("size").cloned();
        let others = (program.sizes().into_iter())
            .map(poem::Arg::Str)
            .filter(|size| default.as_ref().is_some_and(|own| own != size))
            .filter_map(|size| {
                program
                    .with_args(&program.args().clone().with("size", size))
                    .ok()
            })
            .collect::<Vec<_>>();
        (std::iter::once(&program).chain(&others))
            .filter(|program| self.onto(program).is_ok())
            .map(|program| poem_compiler::catalog::program_spelling(entry, program.args()))
            .collect()
    }

    /// This adapter laid onto `program`. A module the program holds as rows
    /// or columns of its own weights is cut as they are.
    ///
    /// # Errors
    ///
    /// The first module the program has no `linear` for, or holds in another
    /// shape or in no rows and columns of it.
    pub fn onto(&self, program: &poem::star::Program) -> Result<Fitted, Refused> {
        let said = |why: String| Refused(format!("`{}`: {why}", program.entry()));
        if self.trained {
            let named = self.modules.keys().map(String::as_str);
            let read = program.released().map_err(|e| said(format!("{e:#}")))?;
            let released = trained::released(&read, named);
            let mut modules = BTreeMap::new();
            for (name, module) in &self.modules {
                let released = &released[name];
                if modules.insert(released.clone(), module.clone()).is_some() {
                    return Err(said(format!("two modules of it are both `{released}`")));
                }
            }
            return Adapter {
                trained: false,
                modules,
                ..self.clone()
            }
            .onto(program);
        }
        let tensor = |module: &str| format!("{module}.weight");
        let shapes: Shapes = (self.modules.iter())
            .map(|(name, m)| {
                let shape = if self.turned {
                    [m.inputs, m.outputs]
                } else {
                    [m.outputs, m.inputs]
                };
                (tensor(name), shape)
            })
            .collect();
        let found = program.sites(&shapes).map_err(|e| said(format!("{e:#}")))?;
        let mut taken: BTreeMap<&str, BTreeSet<usize>> = BTreeMap::new();
        let mut sites = BTreeMap::new();
        for site in &found.sites {
            let legs = (site.legs.as_ref())
                .map_err(|why| said(format!("no adapter corrects `{}`: {why}", site.path)))?;
            for leg in legs {
                if let Some(name) = leg.tensor.strip_suffix(".weight")
                    && let Some((name, _)) = self.modules.get_key_value(name)
                {
                    if leg.turned != self.turned {
                        return Err(said(format!(
                            "`{}` is held transposed of the module `{name}`",
                            site.path
                        )));
                    }
                    taken.entry(name).or_default().extend(&leg.rows);
                }
            }
            let [rows, inputs] = site.shape;
            let outputs = rows / site.experts;
            let pages = split(legs, outputs);
            let pages = pages
                .iter()
                .map(|legs| self.joined(legs, [outputs, inputs]));
            sites.insert(site.path.clone(), pages.collect());
        }
        // Each kind of module left uncorrected (its layers and experts told as
        // `*`), why, and how many: an adapter is served whole or not at all.
        let mut left: BTreeMap<String, (String, usize)> = BTreeMap::new();
        for (name, module) in &self.modules {
            let rows = taken.get(name.as_str()).map_or(0, BTreeSet::len);
            if rows == module.outputs {
                continue;
            }
            let tensor = tensor(name);
            let why = match (rows, found.elsewhere.get(&tensor), &found.failed) {
                (0, Some(weight), _) => {
                    format!("`{weight}` reads it, which is no `linear` or `expert_bank`")
                }
                (0, None, Some(why)) => why.clone(),
                (0, None, None) => "the model reads no such tensor".to_string(),
                _ => format!("the model reads {rows} of its {} outputs", module.outputs),
            };
            let numbered = |part: &str| part.bytes().all(|b| b.is_ascii_digit());
            let kind: Vec<&str> = (name.split('.'))
                .map(|part| if numbered(part) { "*" } else { part })
                .collect();
            left.entry(kind.join("."))
                .or_insert_with(|| (format!("no adapter corrects the module `{name}`: {why}"), 0))
                .1 += 1;
        }
        if let Some((first, _)) = left.values().next() {
            let modules: usize = left.values().map(|(_, count)| count).sum();
            if modules == 1 {
                return Err(said(first.clone()));
            }
            let kinds: Vec<String> = (left.iter())
                .map(|(kind, (_, count))| format!("{count} of `{kind}`"))
                .collect();
            return Err(said(format!(
                "{first}; of the {} modules it was trained on, {modules} would go uncorrected: {}",
                self.modules.len(),
                kinds.join(", ")
            )));
        }
        Ok(Fitted {
            identity: self.identity,
            sites,
            own: BTreeMap::new(),
        })
    }

    /// The one correction the modules `legs` read make of the weight they
    /// are joined in: each module's own part of the rank.
    fn joined(&self, legs: &[Leg], [outputs, inputs]: [usize; 2]) -> Module {
        let mut parts: Vec<(&Module, &Leg, usize)> = Vec::new();
        let mut rank = 0;
        let mut from = Vec::new();
        for leg in legs {
            let module = (leg.tensor.strip_suffix(".weight")).and_then(|n| self.modules.get(n));
            let at = module.map(|module| {
                let same = |(_, l, _): &&(&Module, &Leg, usize)| {
                    (&l.tensor, &l.cols) == (&leg.tensor, &leg.cols)
                };
                if let Some(&(_, _, at)) = parts.iter().find(same) {
                    return at;
                }
                let at = rank;
                parts.push((module, leg, at));
                rank += module.rank;
                at
            });
            from.push((module, at.unwrap_or(0)));
        }
        let mut a = Vec::with_capacity(rank * inputs);
        for (module, leg, _) in &parts {
            for r in 0..module.rank {
                a.extend((leg.cols.iter()).map(|&col| module.a[r * module.inputs + col]));
            }
        }
        let mut b = vec![0.0; outputs * rank];
        let mut row = 0;
        for (leg, (module, at)) in legs.iter().zip(from) {
            for &own in &leg.rows {
                if let Some(m) = module {
                    b[row * rank + at..][..m.rank].copy_from_slice(&m.b[own * m.rank..][..m.rank]);
                }
                row += 1;
            }
        }
        Module {
            rank,
            inputs,
            outputs,
            a,
            b,
        }
    }
}

impl Module {
    /// What `b` by `a`, scaled by `scale`, correct the module `name` by.
    fn of(name: &str, a: Matrix, b: Matrix, scale: f32) -> Result<Module, String> {
        if a.rows != b.cols || a.rows == 0 {
            return Err(format!(
                "`{name}` is of rank {} and of rank {}",
                a.rows, b.cols
            ));
        }
        Ok(Module {
            rank: a.rows,
            inputs: a.cols,
            outputs: b.rows,
            a: a.values,
            b: b.values.into_iter().map(|x| x * scale).collect(),
        })
    }
}

/// What tells `modules` from another adapter's: their names and values.
fn hashed(modules: &BTreeMap<String, Module>) -> [u8; 32] {
    let mut hasher = blake3::Hasher::new();
    for (name, module) in modules {
        hasher.update(&(name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        for extent in [module.rank, module.inputs, module.outputs] {
            hasher.update(&(extent as u64).to_le_bytes());
        }
        for value in module.a.iter().chain(&module.b) {
            hasher.update(&value.to_le_bytes());
        }
    }
    hasher.finalize().into()
}

impl Fitted {
    /// The rank it takes of each `linear` and `expert_bank` it corrects: a whole
    /// number of fours of an expert bank, whose selects read rows by the four.
    pub fn ranks(&self) -> impl Iterator<Item = (&str, u32)> {
        let lora = (self.sites.iter()).map(|(path, pages)| {
            let rank = pages.iter().map(|page| page.rank).max().unwrap_or(0) as u32;
            let rank = match pages.len() {
                1 => rank,
                _ => rank.next_multiple_of(4),
            };
            (path.as_str(), rank)
        });
        lora.chain((self.own.iter()).map(|(path, own)| (path.as_str(), own.rank)))
    }

    /// The rows and columns it holds of the bank `bank`, no more than its own
    /// rank takes; none of an expert bank's, or of a method's.
    #[must_use]
    pub fn extents(&self, bank: &str) -> Option<[usize; 2]> {
        let (path, half) = bank.rsplit_once('.')?;
        match (&self.sites.get(path)?[..], half) {
            ([page], "lora_a") => Some([page.rank, page.inputs]),
            ([page], "lora_b") => Some([page.outputs, page.rank]),
            _ => None,
        }
    }

    /// What it holds in the bank `bank` of `shape` (`[rows, cols]`, or as many
    /// an expert), a rank or an expert it leaves unused zero. None: a bank of
    /// what it leaves alone.
    ///
    /// # Panics
    ///
    /// A bank seated at less than its rank.
    #[must_use]
    pub fn plane(&self, bank: &str, shape: &[usize]) -> Option<Vec<f32>> {
        let (path, half) = bank.rsplit_once('.')?;
        if let Some(own) = self.own.get(path) {
            let (held, values) = own.banks.get(half)?;
            assert_eq!(held, shape, "`{bank}`");
            return Some(values.clone());
        }
        let pages = self.sites.get(path)?;
        let &[ref experts @ .., rows, cols] = shape else {
            return None;
        };
        assert_eq!(experts.iter().product::<usize>(), pages.len(), "`{bank}`");
        let mut out = vec![0.0; pages.len() * rows * cols];
        for (page, out) in pages.iter().zip(out.chunks_mut(rows * cols)) {
            match half {
                "lora_a" => {
                    assert!(page.rank <= rows && page.inputs == cols, "`{bank}`");
                    out[..page.a.len()].copy_from_slice(&page.a);
                }
                "lora_b" => {
                    assert!(page.rank <= cols && page.outputs == rows, "`{bank}`");
                    for (row, own) in out.chunks_mut(cols).zip(page.b.chunks(page.rank.max(1))) {
                        row[..page.rank].copy_from_slice(own);
                    }
                }
                _ => return None,
            }
        }
        Some(out)
    }
}

/// `legs` a page of `outputs` rows at a time.
fn split(legs: &[Leg], outputs: usize) -> Vec<Vec<Leg>> {
    let mut pages: Vec<Vec<Leg>> = Vec::new();
    let mut room = 0;
    for leg in legs {
        let mut rows = &leg.rows[..];
        while !rows.is_empty() {
            if room == 0 {
                pages.push(Vec::new());
                room = outputs;
            }
            let (own, rest) = rows.split_at(rows.len().min(room));
            pages.last_mut().expect("pushed above").push(Leg {
                rows: own.to_vec(),
                ..leg.clone()
            });
            (room, rows) = (room - own.len(), rest);
        }
    }
    pages
}

/// What the tensors of `dir` lie in.
fn open(dir: &Path) -> Result<ztensor::Source, Refused> {
    let file = dir.join("adapter_model.safetensors");
    if !file.is_file() {
        let pickled = dir.join("adapter_model.bin").is_file();
        let why = if pickled {
            "its adapter_model.bin is a pickle, which is not read: save it as \
             adapter_model.safetensors"
        } else {
            "it holds no adapter_model.safetensors"
        };
        return Err(refused(dir, why));
    }
    safetensors(&file).map_err(|why| refused(dir, format!("adapter_model.safetensors: {why}")))
}

fn safetensors(file: &Path) -> Result<ztensor::Source, String> {
    match ztensor_compat::detect(file).map_err(|e| e.to_string())? {
        "safetensors" => ztensor_compat::index(file).map_err(|e| e.to_string()),
        other => Err(format!("it is a {other} file")),
    }
}

/// The module a tensor of the folder is of, and which half: 0 `a`, 1 `b`.
fn half_of(name: &str) -> Result<(&str, usize), String> {
    let own = name.strip_prefix("base_model.model.").unwrap_or(name);
    let halves = [("lora_A", 0), ("lora_B", 1)];
    for (word, half) in halves {
        for tail in ["weight", "default.weight"] {
            if let Some(module) = own.strip_suffix(&format!(".{word}.{tail}")) {
                return Ok((module, half));
            }
        }
    }
    let what = if name.contains("lora_magnitude_vector") {
        "a DoRA magnitude"
    } else if name.contains("lora_embedding_") {
        "a correction of an embedding"
    } else {
        "no low-rank correction of a matrix product"
    };
    Err(format!("`{name}` is {what}, which no program here takes"))
}

struct Matrix {
    rows: usize,
    cols: usize,
    values: Vec<f32>,
}

impl Matrix {
    fn read(tensor: &ztensor::Tensor<'_>) -> Result<Matrix, String> {
        let name = tensor.name();
        let &[rows, cols] = tensor.shape() else {
            return Err(format!(
                "`{name}` is {:?}: an adapter corrects matrix products alone",
                tensor.shape()
            ));
        };
        Ok(Matrix {
            rows: rows as usize,
            cols: cols as usize,
            values: values_of(tensor)?,
        })
    }

    /// The matrix `tensor` holds where it is the kernel of a convolution of
    /// one pixel, or a matrix as it is.
    fn of_pixel(tensor: &ztensor::Tensor<'_>) -> Result<Matrix, String> {
        let &[rows, cols, 1, 1] = tensor.shape() else {
            if let [_, _, high, wide] = tensor.shape() {
                return Err(format!(
                    "`{}` is of a convolution's kernel of {high} x {wide}: an adapter corrects \
                     matrix products alone, and a kernel of one pixel, which is one",
                    tensor.name()
                ));
            }
            return Matrix::read(tensor);
        };
        Ok(Matrix {
            rows: rows as usize,
            cols: cols as usize,
            values: values_of(tensor)?,
        })
    }
}

/// The numbers `tensor` holds, plain ones.
fn values_of(tensor: &ztensor::Tensor<'_>) -> Result<Vec<f32>, String> {
    let name = tensor.name();
    let said = |e: &dyn std::fmt::Display| format!("`{name}`: {e}");
    let checkpoint::types::Encoding::Raw(dtype) =
        checkpoint::file::encoding_of(tensor).map_err(|e| said(&e))?
    else {
        return Err(format!("`{name}` is stored quantized"));
    };
    let bytes = tensor.bytes().map_err(|e| said(&e))?;
    let values: Vec<f32> = checkpoint::codec::cast::decode_values(&bytes, dtype)
        .map_err(|e| said(&e))?
        .into_iter()
        .map(|x| x as f32)
        .collect();
    match values.iter().all(|x| x.is_finite()) {
        true => Ok(values),
        false => Err(format!("`{name}` holds a value that is no number")),
    }
}

/// What an adapter's products are scaled by, as its configuration states.
struct Scales {
    alpha: f32,
    alphas: Vec<(String, f32)>,
    rooted: bool,
}

impl Scales {
    fn of(config: &Value) -> Result<Scales, String> {
        let kind = config["peft_type"].as_str().unwrap_or("LORA");
        if !kind.eq_ignore_ascii_case("lora") {
            return Err(format!("it is a {kind}, and LoRA alone is read"));
        }
        let stated = |key: &str| match &config[key] {
            Value::Null | Value::Bool(false) => false,
            Value::Array(items) => !items.is_empty(),
            Value::Object(items) => !items.is_empty(),
            _ => true,
        };
        if stated("use_dora") {
            return Err(
                "it is a DoRA (`use_dora`), whose magnitudes are divided by the norms of the \
                 weights it corrects, which are not read here: divide them beforehand, and serve \
                 each module's `lora_a`, `lora_b` and `scale` by `method = \"dora.poem\"`"
                    .to_string(),
            );
        }
        for (key, what) in [
            (
                "modules_to_save",
                "it holds whole modules, and an adapter corrects one by a low rank alone",
            ),
            ("trainable_token_indices", "it trains tokens' embeddings"),
            ("layer_replication", "it repeats the model's layers"),
            ("lora_bias", "it trains biases"),
            (
                "target_parameters",
                "it corrects parameters that are no modules",
            ),
            ("alora_invocation_tokens", "it begins at a token (aLoRA)"),
        ] {
            if stated(key) {
                return Err(format!(
                    "{what}, which no program here takes (`{key}` = {})",
                    config[key]
                ));
            }
        }
        if let Some(bias @ ("all" | "lora_only")) = config["bias"].as_str() {
            return Err(format!(
                "it trains biases, which no program here takes (`bias` = \"{bias}\")"
            ));
        }
        // These start of a base model they change, so what they were trained
        // on is not the release.
        if let Some(start) = config["init_lora_weights"].as_str()
            && !["gaussian", "eva", "orthogonal"].contains(&start)
        {
            return Err(format!(
                "it was trained on weights its start changed (`init_lora_weights` = \
                 \"{start}\"): convert it to a plain LoRA"
            ));
        }
        let number = |v: &Value| v.as_f64().map(|x| x as f32);
        let mut alphas = Vec::new();
        for (key, alpha) in config["alpha_pattern"].as_object().into_iter().flatten() {
            let plain = |c: char| c.is_ascii_alphanumeric() || "._^-".contains(c);
            let alpha = number(alpha).filter(|_| key.chars().all(plain));
            alphas.push((
                key.clone(),
                alpha.ok_or_else(|| format!("its `alpha_pattern` names modules by `{key}`"))?,
            ));
        }
        Ok(Scales {
            alpha: number(&config["lora_alpha"]).ok_or("it states no `lora_alpha`")?,
            alphas,
            rooted: config["use_rslora"].as_bool().unwrap_or(false),
        })
    }

    fn of_module(&self, module: &str, rank: usize) -> f32 {
        let named = |key: &str| match key.strip_prefix('^') {
            Some(start) => module == start,
            None => (module.strip_suffix(key))
                .is_some_and(|head| head.is_empty() || head.ends_with('.')),
        };
        let alpha = (self.alphas.iter())
            .find(|(key, _)| named(key))
            .map_or(self.alpha, |(_, alpha)| *alpha);
        if self.rooted {
            alpha / (rank as f32).sqrt()
        } else {
            alpha / rank as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RANK: usize = 2;

    /// A PEFT folder correcting `modules`, each of `[outputs, inputs]`, its
    /// values told apart by where they lie.
    fn folder(modules: &[(&str, [usize; 2])], config: &str) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("adapter_config.json"), config).unwrap();
        let mut header = serde_json::Map::new();
        let mut bytes: Vec<u8> = Vec::new();
        for (m, (module, [outputs, inputs])) in modules.iter().enumerate() {
            for (half, shape) in [("lora_A", [RANK, *inputs]), ("lora_B", [*outputs, RANK])] {
                let from = bytes.len();
                for i in 0..shape[0] * shape[1] {
                    let value = ((i * 7 + m * 3) % 11) as f32 - 5.0;
                    bytes.extend(value.to_le_bytes());
                }
                header.insert(
                    format!("base_model.model.{module}.{half}.weight"),
                    serde_json::json!({
                        "dtype": "F32", "shape": shape, "data_offsets": [from, bytes.len()],
                    }),
                );
            }
            // PEFT saves the head itself beside its correction.
            if *module == "lm_head" {
                let from = bytes.len();
                bytes.extend(1f32.to_le_bytes());
                header.insert(
                    "base_model.model.lm_head.base_layer.weight".to_string(),
                    serde_json::json!({
                        "dtype": "F32", "shape": [1, 1], "data_offsets": [from, bytes.len()],
                    }),
                );
            }
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(bytes);
        std::fs::write(dir.path().join("adapter_model.safetensors"), file).unwrap();
        dir
    }

    /// What a request picks of a folder corrects as each picked does alone, at
    /// its strength, added: whatever order they are named in, and no wider than
    /// the places kept.
    #[test]
    fn several_of_a_folder_correct_by_the_sum_of_each() {
        let (q, down) = ("layers.0.attn.q", "layers.0.mlp.down");
        let program = crate::catalog::open_spec("llama3(size=1b,layers=1)").unwrap();
        let linears = program.read_linears().unwrap();
        let of = |path: &str| {
            let at = linears.iter().find(|at| at.path == path).unwrap();
            (
                at.tensors[0].strip_suffix(".weight").unwrap().to_string(),
                at.shape,
            )
        };
        let ((q_name, q_shape), (down_name, down_shape)) = (of(q), of(down));
        let shelf = tempfile::tempdir().unwrap();
        for (name, modules, alpha) in [
            ("ink", vec![(&q_name[..], q_shape)], 2),
            (
                "wash",
                vec![(&down_name[..], down_shape), (&q_name[..], q_shape)],
                4,
            ),
        ] {
            let config = format!(r#"{{"peft_type": "LORA", "r": 2, "lora_alpha": {alpha}}}"#);
            std::fs::rename(folder(&modules, &config).keep(), shelf.path().join(name)).unwrap();
        }
        let served = |rank: u32, paths: &[&str]| Folder {
            dir: shelf.path().to_path_buf(),
            program: Arc::new(crate::catalog::open_spec("llama3(size=1b,layers=1)").unwrap()),
            places: paths
                .iter()
                .map(|path| ((*path).to_string(), rank))
                .collect(),
        };
        let asked = |of: &[(&str, f32)]| -> Vec<(String, f32)> {
            of.iter()
                .map(|(name, at)| ((*name).to_string(), *at))
                .collect()
        };
        let all = served(4, &[q, down]);
        let read = |names: &[(&str, f32)]| all.read(&all.pick(&asked(names)).unwrap()).unwrap();

        // Row 3 of what `fitted` adds to `q` of its first inputs.
        let adds = |fitted: &Fitted| -> Vec<f32> {
            let [a, b] = ["lora_a", "lora_b"].map(|half| {
                let bank = format!("{q}.{half}");
                let extents = fitted.extents(&bank).unwrap();
                (fitted.plane(&bank, &extents).unwrap(), extents[1])
            });
            (0..8)
                .map(|x| (0..b.1).map(|r| b.0[3 * b.1 + r] * a.0[r * a.1 + x]).sum())
                .collect()
        };
        let both = read(&[("wash", 0.5), ("ink", -1.0)]);
        assert_eq!(both.ranks().collect::<Vec<_>>(), [(q, 4), (down, 2)]);
        let (ink, wash) = (adds(&read(&[("ink", 1.0)])), adds(&read(&[("wash", 1.0)])));
        let sum: Vec<f32> = ink.iter().zip(&wash).map(|(i, w)| 0.5 * w - i).collect();
        assert_eq!(adds(&both), sum);
        assert!(sum.iter().any(|x| *x != 0.0));

        let same = read(&[("ink", -1.0), ("wash", 0.5)]);
        assert_eq!(both.identity, same.identity);
        assert_ne!(both.identity, read(&[("ink", 1.0), ("wash", 0.5)]).identity);
        assert!(all.pick(&asked(&[("ink", 0.0)])).unwrap().is_empty());

        for (folder, names, why) in [
            (&all, asked(&[("../ink", 1.0)]), "holds `ink`, `wash`"),
            (&all, asked(&[("ink", 1.0), ("ink", 0.5)]), "named twice"),
            (&all, asked(&[("ink", f32::NAN)]), "no finite strength"),
            (
                &served(3, &[q, down]),
                asked(&[("ink", 1.0), ("wash", 1.0)]),
                "room for 3",
            ),
            (&served(4, &[q]), asked(&[("wash", 1.0)]), "keeps no place"),
        ] {
            let read = folder.pick(&names).and_then(|picks| folder.read(&picks));
            let said = read.expect_err(why).0;
            assert!(said.contains(why), "{said}");
            assert!(
                !said.contains(&shelf.path().display().to_string()),
                "{said}"
            );
        }
    }

    /// The head is a place as any other, at a model that has one of its own and
    /// at one that reads its embedding as it: there the head alone is
    /// corrected.
    #[test]
    fn an_adapter_corrects_the_head_a_model_has_or_ties() {
        let config = r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 2}"#;
        for (model, path) in [
            ("llama3(size=1b,layers=1)", "embed.lm_head"),
            ("llama3(size=8b,layers=1)", "head"),
        ] {
            let program = crate::catalog::open_spec(model).unwrap();
            let linears = program.read_linears().unwrap();
            let hidden = linears
                .iter()
                .find(|at| at.path == "layers.0.attn.q")
                .unwrap();
            let dir = folder(&[("lm_head", [128_256, hidden.shape[1]])], config);
            let fitted = Adapter::read(dir.path()).unwrap().onto(&program).unwrap();
            assert_eq!(fitted.ranks().collect::<Vec<_>>(), [(path, 2)], "{model}");
            let knobs = poem::star::Knobs {
                adapters: BTreeMap::from([(path.to_string(), 2)]),
                ..Default::default()
            };
            let trace = program.trace("", poem::Platform::Cuda, &knobs).unwrap();
            let banks: Vec<&str> = trace.banks.iter().map(|bank| &bank.name[..]).collect();
            let half = |role: &str| format!("{path}.{role}");
            assert_eq!(banks, [half("lora_a"), half("lora_b")], "{model}");
        }
    }

    /// A folder of `tensors`, each of ones.
    fn ones(tensors: &[(&str, &[usize])]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let mut header = serde_json::Map::new();
        let mut bytes: Vec<u8> = Vec::new();
        for (name, shape) in tensors {
            let from = bytes.len();
            bytes.extend((0..shape.iter().product()).flat_map(|_: usize| 1f32.to_le_bytes()));
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": "F32", "shape": shape, "data_offsets": [from, bytes.len()],
                }),
            );
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.extend(bytes);
        std::fs::write(dir.path().join("adapter_model.safetensors"), file).unwrap();
        dir
    }

    /// A folder of a method of one's own holds the banks the method states,
    /// a module at a time; one it does not state, one of another shape, one
    /// missing and a module the model splits are each refused by name.
    #[test]
    fn a_folder_of_a_method_holds_the_banks_it_states() {
        let program = crate::catalog::open_spec("qwen3(size=0p6b,layers=1)").unwrap();
        let ia3 = method("ia3.poem").unwrap().expect("it is not LoRA");
        assert_eq!(method("lora.poem").unwrap(), None);
        let missing = method("no_such.poem").expect_err("none ships by that name");
        assert!(missing.0.contains("no_such.poem"), "{}", missing.0);
        let q = "model.layers.0.self_attn.q_proj";
        let read = |tensors: &[(&str, &[usize])]| {
            own::read(ones(tensors).path(), &program, &ia3, None).map_err(|why| why.0)
        };
        let fitted = read(&[(&format!("{q}.scale"), &[2048])]).unwrap();
        assert_eq!(fitted.ranks().collect::<Vec<_>>(), [("layers.0.attn.q", 1)]);
        let plane = fitted.plane("layers.0.attn.q.scale", &[2048]).unwrap();
        assert_eq!(plane, vec![1.0; 2048]);
        for (name, shape, why) in [
            (
                "scale",
                &[1024][..],
                "is [1024], and `ia3.poem` keeps [2048]",
            ),
            (
                "gain",
                &[2048],
                "is no bank of `ia3.poem`: it keeps `scale`",
            ),
        ] {
            let said = read(&[(&format!("{q}.{name}"), shape)]).unwrap_err();
            assert!(said.contains(why), "{said}");
        }
        let said = read(&[("model.layers.0.self_attn.nobody.scale", &[8])]).unwrap_err();
        assert!(said.contains("corrects no module"), "{said}");
        let dora = method("dora.poem").unwrap().expect("it is not LoRA");
        let dir = ones(&[(&format!("{q}.scale"), &[2048])]);
        let said = own::read(dir.path(), &program, &dora, Some(2))
            .unwrap_err()
            .0;
        assert!(said.contains("holds no `lora_a`"), "{said}");
    }

    fn product(m: &Module, row: usize, col: usize) -> f32 {
        (0..m.rank)
            .map(|r| m.b[row * m.rank + r] * m.a[r * m.inputs + col])
            .sum()
    }

    /// A module of an expert corrects its page of the bank the program stacks
    /// the experts in, and leaves the others'.
    #[test]
    fn an_adapter_corrects_the_experts_it_was_trained_on() {
        let program = crate::catalog::open_spec("qwen3_moe(layers=2,experts=8)").unwrap();
        let linears = program.read_linears().unwrap();
        let bank = (linears.iter().find(|at| at.path == "layers.1.down")).unwrap();
        let shape = [bank.shape[0] / bank.experts, bank.shape[1]];
        let module = |expert: usize| format!("model.layers.1.mlp.experts.{expert}.down_proj");
        let (first, last) = (module(3), module(bank.experts - 1));
        let config = r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 2}"#;
        let dir = folder(&[(&first, shape), (&last, shape)], config);
        let adapter = Adapter::read(dir.path()).unwrap();
        let fitted = adapter.onto(&program).unwrap();
        let page = shape[0] * RANK;
        let plane = fitted.plane("layers.1.down.lora_b", &[bank.experts, shape[0], RANK]);
        for (expert, held) in plane.unwrap().chunks(page).enumerate() {
            match adapter.modules.get(&module(expert)) {
                Some(own) => assert_eq!(held, own.b, "{expert}"),
                None => assert!(held.iter().all(|&x| x == 0.0), "{expert}"),
            }
        }
    }

    /// A module the program holds apart (a fused qkv) corrects each part by
    /// its own rows, at the scale the folder states; what it corrects that
    /// no `linear` holds is refused by name.
    #[test]
    fn an_adapter_corrects_each_part_of_the_module_it_was_trained_on() {
        let program = crate::catalog::open_spec("phi4").unwrap();
        let linears = program.read_linears().unwrap();
        let fused = "model.layers.1.self_attn.qkv_proj";
        let parts: Vec<_> = (linears.iter())
            .filter(|at| at.tensors.contains(&format!("{fused}.weight")))
            .collect();
        assert_eq!(parts.len(), 3);
        let outputs = parts.iter().map(|at| at.shape[0]).sum();
        let shape = [outputs, parts[0].shape[1]];
        let config = r#"{"peft_type": "LORA", "r": 2, "lora_alpha": 8}"#;
        let dir = folder(&[(fused, shape)], config);
        let adapter = Adapter::read(dir.path()).unwrap();
        let whole = &adapter.modules[fused];
        assert_eq!(whole.b[0], -5.0 * 4.0);
        let fitted = adapter.onto(&program).unwrap();
        assert_eq!(fitted.sites.len(), 3);
        // The three lie in the order the release joins them.
        let mut at = 0;
        for leaf in ["q", "k", "v"] {
            let [part] = &fitted.sites[&format!("layers.1.attn.{leaf}")][..] else {
                panic!("one matrix");
            };
            for row in [0, part.outputs - 1] {
                assert_eq!(product(part, row, 3), product(whole, at + row, 3), "{leaf}");
            }
            at += part.outputs;
        }
        let bank = fitted.plane("layers.1.attn.q.lora_a", &[3, shape[1]]);
        assert_eq!(bank.unwrap()[2 * shape[1]..], vec![0.0; shape[1]]);

        for (module, why) in [
            ("model.embed_tokens", "which is no `linear`"),
            ("model.layers.99.mlp.down_proj", "reads no such tensor"),
        ] {
            let dir = folder(&[(module, shape)], config);
            let adapter = Adapter::read(dir.path()).unwrap();
            let said = adapter.onto(&program).unwrap_err().0;
            assert!(said.contains(module) && said.contains(why), "{said}");
        }
        // A header past the file, and data the header does not account for.
        let file = dir.path().join("adapter_model.safetensors");
        let sound = std::fs::read(&file).unwrap();
        let mut long = sound.clone();
        long[4] = 1;
        for damaged in [long, [&sound[..], &[0; 4]].concat(), sound[..40].to_vec()] {
            std::fs::write(&file, damaged).unwrap();
            assert!(Adapter::read(dir.path()).is_err());
        }
        for stated in [
            r#""use_dora": true"#,
            r#""modules_to_save": ["lm_head"]"#,
            r#""bias": "all""#,
            r#""target_parameters": ["mlp.experts.down_proj"]"#,
            r#""init_lora_weights": "pissa""#,
        ] {
            let config = format!(r#"{{"lora_alpha": 8, {stated}}}"#);
            let dir = folder(&[(fused, shape)], &config);
            let said = Adapter::read(dir.path()).unwrap_err().0;
            assert!(said.contains(stated.split('"').nth(1).unwrap()), "{said}");
        }
    }
}
