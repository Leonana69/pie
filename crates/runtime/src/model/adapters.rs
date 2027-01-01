//! The adapters a program's passes are computed with: one the configuration
//! names, which the load serves for its life, or what a request picks of the
//! folder served ([`artifact::adapters::folder`]), which the engines hold while
//! something computes with it. The last one picked stays for the next request,
//! which is likely to ask for the same.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, Weak};

use ::engine::{ADAPTER_IDS, AdapterPlane, AdapterRegistration};
use artifact::adapters::{Fitted, Pick, folder, served};
use poem_ir::{BankDecl, Platform};

use crate::scheduler::worker::HostKvOp;
use crate::slot::Slot;
use crate::store::kv::hash::Hash256;

/// The bytes of planes one registration carries, but for a wider plane.
const MESSAGE: usize = 64 << 20;

/// The banks a load keeps for adapters, as the engines hold them.
static BANKS: Slot<Arc<(Platform, Vec<BankDecl>)>> = Slot::new();

static HOSTED: Mutex<Hosted> = Mutex::new(Hosted {
    live: Vec::new(),
    ids: BTreeSet::new(),
    last: None,
});

/// One request's adapters are landed at a time.
static LANDING: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct Hosted {
    live: Vec<(Vec<Pick>, Weak<Held>)>,
    ids: BTreeSet<u32>,
    last: Option<Adapter>,
}

/// An adapter passes compute with. One picked of the folder is the engines' to
/// let go of once no clone of it is left.
#[derive(Debug, Clone)]
pub struct Adapter(Arc<Held>);

#[derive(Debug)]
struct Held {
    id: u32,
    identity: Hash256,
    hosted: bool,
}

impl PartialEq for Adapter {
    fn eq(&self, other: &Adapter) -> bool {
        self.0.id == other.0.id && self.0.identity == other.0.identity
    }
}

impl Eq for Adapter {}

impl Adapter {
    /// The adapter the configuration names `name`.
    pub(crate) fn named(name: &str) -> Option<Adapter> {
        Adapter::configured(|at| at.name == name)
    }

    /// The adapter of identity `identity`, where the load serves it or the
    /// engines hold it.
    pub(crate) fn of(identity: &Hash256) -> Option<Adapter> {
        Adapter::configured(|at| at.fitted.identity == *identity).or_else(|| {
            // (one that goes as it is looked at takes the lock: it is given up
            // first)
            let live: Vec<_> = (HOSTED.lock().unwrap().live.iter())
                .filter_map(|(_, held)| held.upgrade())
                .collect();
            let held = live.into_iter().find(|held| held.identity == *identity);
            held.map(Adapter)
        })
    }

    fn configured(is: impl Fn(&artifact::adapters::Served) -> bool) -> Option<Adapter> {
        let served = served();
        let id = served.iter().position(is)?;
        Some(Adapter(Arc::new(Held {
            id: id as u32,
            identity: served[id].fitted.identity,
            hosted: false,
        })))
    }

    /// The adapters of the folder `asked` names, `(name, strength)` each, as
    /// one; none where they add nothing.
    ///
    /// # Errors
    ///
    /// What the request is to change, in words for its client, or what an
    /// engine refused.
    pub(crate) async fn picked(asked: &[(String, f32)]) -> Result<Option<Adapter>, String> {
        if asked.is_empty() {
            return Ok(None);
        }
        let folder = folder().ok_or(
            "this server picks no adapters: its configuration names no folder of them \
             (`[[adapters]] folder`)",
        )?;
        let picks = folder.pick(asked).map_err(|why| why.0)?;
        if picks.is_empty() {
            return Ok(None);
        }
        let _one = LANDING.lock().await;
        let held = {
            let hosted = HOSTED.lock().unwrap();
            let mut live = hosted.live.iter().filter(|(of, _)| *of == picks);
            live.find_map(|(_, held)| held.upgrade()).map(Adapter)
        };
        if let Some(adapter) = held {
            keep(Some(adapter.clone()));
            return Ok(Some(adapter));
        }
        // (two are not held at once for one that nothing computes with)
        keep(None);
        let asked = picks.clone();
        let read = crate::rt::spawn_blocking(move || {
            let fitted = folder.read(&asked).map_err(|why| why.0)?;
            Ok::<_, String>((fitted.identity, planes_of(&fitted)?))
        });
        let (identity, planes) = read
            .await
            .map_err(|why| format!("reading the adapters asked for: {why}"))??;
        let adapter = {
            let mut hosted = HOSTED.lock().unwrap();
            // (from the last down: a program's own take the first free)
            let least = served().len() as u32;
            let id = (least..ADAPTER_IDS)
                .rev()
                .find(|id| !hosted.ids.contains(id));
            let id = id.ok_or("every id an adapter is told by is taken: ask again later")?;
            hosted.ids.insert(id);
            let held = Arc::new(Held {
                id,
                identity,
                hosted: true,
            });
            hosted.live.retain(|(_, held)| held.strong_count() > 0);
            hosted.live.push((picks, Arc::downgrade(&held)));
            Adapter(held)
        };
        adapter.land(planes).await?;
        keep(Some(adapter.clone()));
        Ok(Some(adapter))
    }

    /// Has every engine hold `planes` as this adapter's.
    async fn land(&self, planes: Vec<AdapterPlane>) -> Result<(), String> {
        let mut part = Vec::new();
        let mut bytes = 0;
        let mut parts = Vec::new();
        for plane in planes {
            if bytes + plane.bytes.len() > MESSAGE && !part.is_empty() {
                parts.push(std::mem::take(&mut part));
                bytes = 0;
            }
            bytes += plane.bytes.len();
            part.push(plane);
        }
        parts.push(part);
        let engines = crate::scheduler::schedulers();
        for planes in parts {
            let registration = AdapterRegistration {
                id: self.0.id,
                planes,
            };
            for engine in &engines {
                let op = HostKvOp::Adapter(registration.clone());
                let landed = engine.host_kv(op).await;
                landed.map_err(|why| format!("the adapters asked for: {why:#}"))?;
            }
        }
        Ok(())
    }

    pub(crate) fn id(&self) -> u32 {
        self.0.id
    }

    /// What it is, by content: rows two adapters compute are not each other's.
    pub(crate) fn identity(&self) -> Hash256 {
        self.0.identity
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        if !self.hosted {
            return;
        }
        // Behind every fire queued, so behind each that computes with it; and
        // ahead of whatever its id is given to next.
        for engine in crate::scheduler::schedulers() {
            engine.forget_adapter(self.id);
        }
        HOSTED.lock().unwrap().ids.remove(&self.id);
    }
}

/// Keeps `adapter` as the last picked, in place of the one before it.
fn keep(adapter: Option<Adapter>) {
    let before = std::mem::replace(&mut HOSTED.lock().unwrap().last, adapter);
    // (let go of with no lock held, which its drop takes)
    drop(before);
}

/// What an engine holds of `fitted`.
fn planes_of(fitted: &Fitted) -> Result<Vec<AdapterPlane>, String> {
    let banks = BANKS.get().ok_or("no engine keeps places for adapters")?;
    let (platform, banks) = &*banks;
    Ok((banks.iter())
        .filter_map(|bank| plane(fitted, bank, *platform))
        .collect())
}

/// The load keeps `banks` for adapters on `platform`.
pub(crate) fn kept(platform: Platform, banks: &[BankDecl]) {
    BANKS.replace(Arc::new((platform, banks.to_vec())));
}

/// What `fitted` holds of `bank`, in its dtype: none of one it leaves alone.
pub(crate) fn plane(fitted: &Fitted, bank: &BankDecl, platform: Platform) -> Option<AdapterPlane> {
    let shape: Vec<usize> = bank.shape.iter().map(|&n| n as usize).collect();
    // (Metal reads each adapter at its own rank)
    let extents = (fitted.extents(&bank.name)).filter(|_| platform == Platform::Metal);
    let shape = extents.map_or(shape, Vec::from);
    let values = fitted.plane(&bank.name, &shape)?;
    let bytes = match bank.dtype {
        poem_ir::Dtype::F32 => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        poem_ir::Dtype::F16 => (values.iter())
            .flat_map(|x| half::f16::from_f32(*x).to_le_bytes())
            .collect(),
        _ => (values.iter())
            .flat_map(|x| half::bf16::from_f32(*x).to_le_bytes())
            .collect(),
    };
    Some(AdapterPlane {
        bank: bank.name.clone(),
        bytes,
        extents: extents.map(|held| held.map(|n| n as u32)),
    })
}

/// The next boot holds none of this one's.
pub(crate) fn reset() {
    keep(None);
    BANKS.clear();
    let mut hosted = HOSTED.lock().unwrap();
    hosted.live.clear();
    hosted.ids.clear();
}
