use poem_ir::{BankDecl, BankKind, Split, Trace};
use serde::{Deserialize, Serialize};

/// The adapters a load tells apart at once, by the ids its lanes carry.
pub const ADAPTER_IDS: u32 = 256;

#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterPlane {
    pub bank: String,
    pub bytes: Vec<u8>,
    /// The rows and columns `bytes` is of, where the adapter's rank is lower
    /// than the bank has places for; the bank's own where none. An engine that
    /// seats only whole planes is given none ([`AdapterPlane::whole`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extents: Option<[u32; 2]>,
}

impl AdapterPlane {
    /// This plane at all the rows and columns of its bank, `bank`, zero past
    /// its own.
    ///
    /// # Errors
    ///
    /// Extents larger than the bank's, or that `bytes` are not of.
    pub fn whole(&self, bank: &BankDecl) -> Result<AdapterPlane, String> {
        let Some([rows, cols]) = self.extents.map(|held| held.map(|n| n as usize)) else {
            return Ok(self.clone());
        };
        let element = (bank.dtype.row_bytes(1)).ok_or("its dtype has no element size")? as usize;
        let (pitch, own) = (bank.shape[1] as usize * element, cols * element);
        if bank.shape.len() != 2
            || rows > bank.shape[0] as usize
            || own > pitch
            || self.bytes.len() != rows * own
        {
            return Err(format!(
                "adapter bank `{}` is {:?}, and its plane {} bytes of {rows} x {cols}",
                bank.name,
                bank.shape,
                self.bytes.len()
            ));
        }
        let mut bytes = vec![0; bank.shape[0] as usize * pitch];
        if own > 0 {
            for (into, from) in bytes.chunks_mut(pitch).zip(self.bytes.chunks(own)) {
                into[..own].copy_from_slice(from);
            }
        }
        Ok(AdapterPlane {
            bank: self.bank.clone(),
            bytes,
            extents: None,
        })
    }
}

impl std::fmt::Debug for AdapterPlane {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} ({} bytes)", self.bank, self.bytes.len())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterRegistration {
    pub id: u32,
    pub planes: Vec<AdapterPlane>,
}

/// The adapters a load seats at its trace's banks.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Adapters {
    /// Those it serves for its life, by the ids their lanes carry (`0..`),
    /// each plane whole: a rank lands its share ([`Adapters::shares`]).
    pub served: Vec<AdapterRegistration>,
    /// Whether programs bring adapters of their own beside them.
    pub brought: bool,
}

impl Adapters {
    /// The planes rank `rank` of `world` holds of each served adapter at the
    /// banks of `trace`, which is lowered for that many ranks.
    ///
    /// # Errors
    ///
    /// A plane of another size than its bank.
    pub fn shares(
        &self,
        trace: &Trace,
        rank: u32,
        world: u32,
    ) -> crate::Result<Vec<AdapterRegistration>> {
        let share = |plane: &AdapterPlane| {
            let bank = (trace.banks.iter())
                .find(|bank| bank.kind == BankKind::Adapter && bank.name == plane.bank)?;
            if world == 1 && plane.extents.is_some() {
                return Some(Ok(plane.clone()));
            }
            let share = |plane: AdapterPlane| {
                Ok(AdapterPlane {
                    bytes: share(bank, &plane.bytes, rank, world)?,
                    ..plane
                })
            };
            Some(plane.whole(bank).and_then(share))
        };
        (self.served.iter())
            .map(|adapter| {
                let planes = adapter.planes.iter().filter_map(share);
                Ok(AdapterRegistration {
                    id: adapter.id,
                    planes: planes
                        .collect::<Result<_, _>>()
                        .map_err(crate::Error::Load)?,
                })
            })
            .collect()
    }

    /// Refuses a load that serves any, on an engine that seats none.
    ///
    /// # Errors
    ///
    /// Any served.
    pub fn refuse(&self, kind: &'static str) -> crate::Result<()> {
        if self.served.is_empty() {
            return Ok(());
        }
        Err(crate::Error::unsupported(kind, "[[adapters]]"))
    }
}

/// Rank `rank`'s share of the whole plane `whole` of `bank`, the ranks' cut of
/// it already in its shape.
fn share(bank: &BankDecl, whole: &[u8], rank: u32, world: u32) -> Result<Vec<u8>, String> {
    let said = |why: String| format!("adapter bank `{}`: {why}", bank.name);
    let row = |shape: &[u64]| shape.iter().product::<u64>();
    let element = bank
        .dtype
        .row_bytes(1)
        .ok_or_else(|| said("its dtype has no element size".to_string()))?;
    let (axis, segments, parts) = match &bank.shard {
        Split::Cut {
            axis,
            segments,
            heads,
        } if world > 1 => {
            let parts = (0..segments.len())
                .map(|i| Split::parts(heads.get(i).copied(), u64::from(world)))
                .collect::<Result<Vec<_>, _>>()
                .map_err(said)?;
            (*axis as usize, segments.clone(), parts)
        }
        _ => (0, vec![bank.shape[0]], vec![1]),
    };
    let inner = row(&bank.shape[axis + 1..]) * element;
    let outer = row(&bank.shape[..axis]);
    let extent: u64 = segments.iter().zip(&parts).map(|(s, p)| s * p).sum();
    if outer * extent * inner != whole.len() as u64 {
        return Err(said(format!(
            "its whole plane is {} bytes, and it was given {}",
            outer * extent * inner,
            whole.len()
        )));
    }
    let mut out = Vec::with_capacity(whole.len());
    for o in 0..outer {
        let mut at = o * extent;
        for (s, p) in segments.iter().zip(&parts) {
            let from = (at + u64::from(rank) * p / u64::from(world) * s) * inner;
            out.extend_from_slice(&whole[from as usize..(from + s * inner) as usize]);
            at += s * p;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{AdapterPlane, share};
    use poem_ir::{BankDecl, BankKind, Dtype, Split};

    /// A plane of a lower rank than its bank's is the same at the bank's, zero
    /// past its own.
    #[test]
    fn a_plane_of_a_lower_rank_is_whole_at_its_bank_s() {
        let bank = BankDecl {
            name: "o.lora_b".to_string(),
            shape: vec![3, 2],
            dtype: Dtype::Bf16,
            shard: Split::Replicated,
            kind: BankKind::Adapter,
        };
        let plane = |bytes: &[u8], extents| AdapterPlane {
            bank: "o.lora_b".to_string(),
            bytes: bytes.to_vec(),
            extents,
        };
        let low = plane(&[1, 2, 3, 4, 5, 6], Some([3, 1]));
        let whole = plane(&[1, 2, 0, 0, 3, 4, 0, 0, 5, 6, 0, 0], None);
        assert_eq!(low.whole(&bank), Ok(whole.clone()));
        assert_eq!(whole.whole(&bank), Ok(whole));
        assert!(plane(&[1, 2], Some([3, 1])).whole(&bank).is_err());
        assert!(plane(&[1; 18], Some([3, 3])).whole(&bank).is_err());
    }

    /// The ranks hold a plane between them, each its part along the axis its
    /// bank is cut by; a plane of another size is refused.
    #[test]
    fn a_rank_lands_its_share_of_a_whole_plane() {
        let whole: Vec<u8> = (0u8..4 * 6).flat_map(|i| [i, 0]).collect();
        let bank = |shape: [u64; 2], axis| BankDecl {
            name: "o.lora_a".to_string(),
            shape: shape.to_vec(),
            dtype: Dtype::Bf16,
            shard: Split::Cut {
                axis,
                segments: vec![shape[axis as usize]],
                heads: Vec::new(),
            },
            kind: BankKind::Adapter,
        };
        let first = |bytes: Vec<u8>| bytes.chunks(2).map(|x| x[0]).collect::<Vec<_>>();
        let rows = bank([2, 6], 0);
        let second = share(&rows, &whole, 1, 2).unwrap();
        assert_eq!(first(second), (12..24).collect::<Vec<_>>());
        let cols = bank([4, 3], 1);
        let second = share(&cols, &whole, 1, 2).unwrap();
        assert_eq!(first(second), [3, 4, 5, 9, 10, 11, 15, 16, 17, 21, 22, 23]);
        assert!(share(&cols, &whole[2..], 0, 2).is_err());
    }
}
