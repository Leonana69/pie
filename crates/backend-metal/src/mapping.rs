#![allow(unsafe_code)]
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{Fault, Result};

#[must_use]
pub fn page() -> usize {
    // SAFETY: `sysconf` of a defined name, reading no memory.
    let said = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if said > 0 { said as usize } else { 4096 }
}

/// The files a model is served from, mapped in one run of addresses: its
/// artifact, and those it links to after it.
pub struct Mapping {
    at: std::ptr::NonNull<u8>,
    span: usize,
    len: u64,
    files: Vec<Mapped>,
}

/// A file of a [`Mapping`], and its place in the run.
struct Mapped {
    base: u64,
    len: u64,
    file: std::fs::File,
    path: PathBuf,
}

// SAFETY: `MAP_SHARED` and `PROT_READ`, with no interior mutability — every
// reference reads bytes nothing in the process can change, which is `Sync`
// as well as `Send`.
unsafe impl Send for Mapping {}
// SAFETY: as `Send` — read-only pages, no interior mutability.
unsafe impl Sync for Mapping {}

impl Mapping {
    pub fn of(path: impl AsRef<Path>) -> Result<Arc<Mapping>> {
        Mapping::of_files([(path.as_ref(), 0)])
    }

    pub fn of_file(file: std::fs::File, named: PathBuf) -> Result<Arc<Mapping>> {
        Mapping::mapped(vec![Mapped::of(file, named, 0)?])
    }

    /// Of `files`, each with where it starts in the run: on a page, past the
    /// end of the one before it, the first at 0.
    pub fn of_files<'a>(files: impl IntoIterator<Item = (&'a Path, u64)>) -> Result<Arc<Mapping>> {
        let files = files.into_iter().map(|(path, base)| {
            let file = std::fs::File::open(path).map_err(|why| Fault::Mapped {
                step: "open",
                what: path.display().to_string(),
                why: why.to_string(),
            })?;
            Mapped::of(file, path.to_path_buf(), base)
        });
        Mapping::mapped(files.collect::<Result<_>>()?)
    }

    fn mapped(files: Vec<Mapped>) -> Result<Arc<Mapping>> {
        let first = files.first().expect("a mapping of at least one file");
        if let [_] = files[..] {
            let (at, span) = map(&first.file, first.len, None, &first.path)?;
            let len = first.len;
            return Ok(Arc::new(Mapping {
                at,
                span,
                len,
                files,
            }));
        }
        let last = files.last().expect("a mapping of at least one file");
        let len = last.base + last.len;
        // The run is taken first, of pages that read as zeros, so that no
        // other mapping comes to lie between two files.
        let span = rounded(len, &first.path)?;
        // SAFETY: a fresh anonymous mapping, at no address asked for.
        let at = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                span,
                libc::PROT_READ,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        let at = landed(at, &first.path)?;
        // (unmaps the run where a file does not land in it)
        let mapping = Mapping {
            at,
            span,
            len,
            files,
        };
        let mut end = 0;
        for file in &mapping.files {
            if !file.base.is_multiple_of(page() as u64) || file.base < end {
                return Err(Fault::Mapped {
                    step: "map",
                    what: file.path.display().to_string(),
                    why: format!("it is laid at {}, over the file before it", file.base),
                });
            }
            // SAFETY: inside the run, whose length covers every file.
            let into = unsafe { mapping.at.add(file.base as usize) };
            map(&file.file, file.len, Some(into), &file.path)?;
            end = file.base + file.len;
        }
        Ok(Arc::new(mapping))
    }

    /// Which file holds byte `at` of the run.
    fn nth(&self, at: u64) -> usize {
        self.files
            .partition_point(|file| file.base <= at)
            .saturating_sub(1)
    }

    /// The file that holds byte `at` of the run, and which of its own bytes
    /// that is: a plane lies in one file whole.
    #[must_use]
    pub fn file_at(&self, at: u64) -> (&std::fs::File, u64) {
        let file = &self.files[self.nth(at)];
        (&file.file, at - file.base)
    }

    /// When each file was last written.
    #[must_use]
    pub fn modified(&self) -> Vec<Option<std::time::SystemTime>> {
        let modified = |file: &Mapped| file.file.metadata().ok()?.modified().ok();
        self.files.iter().map(modified).collect()
    }

    #[must_use]
    pub fn len(&self) -> u64 {
        self.len
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub fn span(&self) -> usize {
        self.span
    }

    pub(crate) fn base(&self) -> std::ptr::NonNull<u8> {
        self.at
    }

    /// The artifact's own path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.files[0].path
    }

    /// Whether every file is as long as it was when it was mapped.
    #[must_use]
    pub fn backed(&self) -> bool {
        let backed = |file: &Mapped| file.file.metadata().is_ok_and(|it| it.len() == file.len);
        self.files.iter().all(backed)
    }
}

impl Mapped {
    fn of(file: std::fs::File, path: PathBuf, base: u64) -> Result<Mapped> {
        let what = || path.display().to_string();
        unread_ahead(&file);
        let len = file
            .metadata()
            .map_err(|why| Fault::Mapped {
                step: "stat",
                what: what(),
                why: why.to_string(),
            })?
            .len();
        if len == 0 {
            return Err(Fault::Mapped {
                step: "size",
                what: what(),
                why: "the artifact holds no bytes".into(),
            });
        }
        Ok(Mapped {
            base,
            len,
            file,
            path,
        })
    }
}

/// `len` in whole pages.
fn rounded(len: u64, named: &Path) -> Result<usize> {
    usize::try_from(len)
        .ok()
        .and_then(|len| len.checked_next_multiple_of(page()))
        .ok_or_else(|| Fault::Mapped {
            step: "size",
            what: named.display().to_string(),
            why: format!("{len} bytes does not fit this process's address space"),
        })
}

fn landed(at: *mut libc::c_void, named: &Path) -> Result<std::ptr::NonNull<u8>> {
    let refused = |why: String| Fault::Mapped {
        step: "map",
        what: named.display().to_string(),
        why,
    };
    if at == libc::MAP_FAILED {
        return Err(refused(std::io::Error::last_os_error().to_string()));
    }
    std::ptr::NonNull::new(at.cast::<u8>())
        .ok_or_else(|| refused("the kernel answered a null mapping".into()))
}

/// Maps the `len` bytes of `file`, `into` a run this process holds, else where
/// the kernel puts them: where they lie, and the whole pages they take.
fn map(
    file: &std::fs::File,
    len: u64,
    into: Option<std::ptr::NonNull<u8>>,
    named: &Path,
) -> Result<(std::ptr::NonNull<u8>, usize)> {
    let span = rounded(len, named)?;
    let (at, fixed) = match into {
        Some(into) => (into.as_ptr().cast(), libc::MAP_FIXED),
        None => (std::ptr::null_mut(), 0),
    };
    // Shared, not private: a no-copy buffer over a private mapping that
    // a residency set holds is copied into anonymous memory, so every
    // window the GPU reads costs its bytes twice (file-backed and
    // anonymous) and the copy can only be compressed, never dropped.
    // Read-only, the two are otherwise alike: nothing writes through it.
    // SAFETY: a mapping of a file held open, at a page-rounded span POSIX
    // zero-fills past `len`; `into` is pages the caller mapped and that
    // nothing reads yet.
    let at = unsafe {
        libc::mmap(
            at,
            span,
            libc::PROT_READ,
            libc::MAP_SHARED | fixed,
            std::os::fd::AsRawFd::as_raw_fd(file),
            0,
        )
    };
    Ok((landed(at, named)?, span))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    base: usize,
    span: usize,
    bytes: u64,
}

impl Cut {
    #[must_use]
    pub fn whole(map: &Mapping) -> Cut {
        Cut {
            base: 0,
            span: map.span(),
            bytes: map.len(),
        }
    }

    /// The whole pages of `map` around its `length` bytes at `offset`.
    #[must_use]
    pub fn around(map: &Mapping, offset: u64, length: u64) -> Cut {
        let page = page();
        let lo = usize::try_from(offset).unwrap_or(usize::MAX) / page * page;
        let end = usize::try_from(offset.saturating_add(length)).unwrap_or(usize::MAX);
        let hi = end.next_multiple_of(page).min(map.span()).max(lo);
        Cut {
            base: lo,
            span: hi - lo,
            bytes: (map.len().saturating_sub(lo as u64)).min((hi - lo) as u64),
        }
    }

    #[must_use]
    pub fn base(&self) -> usize {
        self.base
    }

    #[must_use]
    pub fn span(&self) -> usize {
        self.span
    }

    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub fn holds(&self, offset: u64, length: u64) -> bool {
        let base = self.base as u64;
        offset >= base && offset.saturating_add(length) <= base.saturating_add(self.bytes)
    }

    #[must_use]
    pub fn view(&self, offset: u64) -> Option<u64> {
        offset.checked_sub(self.base as u64)
    }
}

const SLACK: u64 = 8 << 20;

/// What a load may leave unread of an artifact and still read it through
/// one whole window (its header, padding, a plane no trace binds).
const WHOLE_SLACK: u64 = 1 << 30;

#[must_use]
pub fn ceiling(device: u64) -> u64 {
    crate::diag::on()
        .window_ceiling
        .map_or(device, |stated| stated.min(device))
}

/// The windows `bound`'s planes are read through: the whole mapping where
/// it fits one buffer and no plane is kept `apart`, else windows around the
/// planes. A window spans no byte of an `apart` span (`(offset, length)`):
/// those are read only through windows of their own.
pub fn cut(
    map: &Mapping,
    ceiling: u64,
    bound: &[(&str, u64, u64)],
    apart: &[(u64, u64)],
) -> Result<Vec<Cut>> {
    let page = page();
    let what = || map.path().display().to_string();
    let refuse = |why: String| Fault::Mapped {
        step: "cut",
        what: what(),
        why,
    };
    let ceiling = usize::try_from(ceiling).unwrap_or(usize::MAX) / page * page;
    if ceiling == 0 {
        return Err(refuse(format!(
            "the device reserves fewer than one {page}-byte page in a buffer"
        )));
    }
    let span = map.span();
    let len = map.len();
    // The whole mapping is one window only where this load reads (nearly)
    // all of it. A pipeline stage binds its own layers' planes, a fraction
    // of the artifact: a whole-file window would make the device hold every
    // stage's weights resident (the IOGPU mapping thread wiring tens of GiB
    // of file pages mid-serve), so it is cut around its planes instead.
    let bound_bytes: u64 = bound.iter().map(|&(_, _, length)| length).sum();
    let reads_whole = bound_bytes.saturating_add(WHOLE_SLACK) >= len;
    if span <= ceiling && apart.is_empty() && reads_whole && map.files.len() == 1 {
        // A mapping that fits whole is read ahead as a cut one is.
        if crate::diag::on().prefault {
            let mut planes: Vec<(&str, u64, u64)> = bound.to_vec();
            planes.sort_by_key(|(_, offset, length)| (*offset, *length));
            prefault(map, &planes);
        }
        return Ok(vec![Cut::whole(map)]);
    }
    if bound.is_empty() {
        return Err(refuse(format!(
            "it holds {len} bytes against a {ceiling}-byte reservation and this load \
             binds no plane of it, so there is nothing to cut a window around"
        )));
    }

    let mut sorted: Vec<(&str, u64, u64)> = bound.to_vec();
    sorted.sort_by_key(|(_, offset, length)| (*offset, *length));
    if crate::diag::on().prefault {
        prefault(map, &sorted);
    }

    let chunk = |base: usize, end: usize| Cut {
        base,
        span: end - base,
        bytes: (len - base as u64).min((end - base) as u64),
    };
    let mut cuts: Vec<Cut> = Vec::new();
    let mut open: Option<(usize, usize)> = None;
    for (name, offset, length) in sorted {
        let end = offset
            .checked_add(length)
            .filter(|end| *end <= len)
            .ok_or_else(|| {
                refuse(format!(
                    "`{name}` claims [{offset}, {}) of an artifact that holds {len} bytes",
                    offset.saturating_add(length),
                ))
            })?;
        let lo = (offset as usize) / page * page;
        let hi = (end as usize).next_multiple_of(page).min(span);
        if hi - lo > ceiling {
            return Err(refuse(format!(
                "`{name}` spans [{offset}, {end}) — {length} bytes — and a reservation on \
                 this device holds {ceiling}, so it can be a view of no buffer this \
                 device mints"
            )));
        }
        // Whether `[from, to)` holds a byte of an apart span.
        let parts = |from: usize, to: usize| {
            apart.iter().any(|&(offset, length)| {
                let (a, b) = (offset as usize, (offset + length) as usize);
                a < to && b > from
            })
        };
        match open {
            Some((base, cover))
                if lo.saturating_sub(cover) as u64 <= SLACK
                    && hi - base <= ceiling
                    // (a buffer is over one mapping of the kernel's)
                    && map.nth(base as u64) == map.nth(lo as u64)
                    && !parts(cover.min(lo), lo.max(cover)) =>
            {
                open = Some((base, cover.max(hi)));
            }
            Some((base, cover)) => {
                cuts.push(chunk(base, cover));
                open = Some((lo, hi));
            }
            None => open = Some((lo, hi)),
        }
    }
    if let Some((base, cover)) = open {
        cuts.push(chunk(base, cover));
    }
    Ok(cuts)
}

impl std::ops::Deref for Mapping {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: `len` readable bytes inside a mapping of `span >= len`
        // bytes this type owns for its whole life, and which nothing may
        // write through.
        unsafe {
            std::slice::from_raw_parts(
                self.at.as_ptr(),
                usize::try_from(self.len).expect("a length inside a live mapping"),
            )
        }
    }
}

impl std::fmt::Debug for Mapping {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mapping")
            .field("path", &self.path())
            .field("bytes", &self.len)
            .field("span", &self.span)
            .finish()
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: unmapping this type's own mapping; every `MTLBuffer`
        // minted over it holds an `Arc` to this, so the last was released first.
        unsafe {
            libc::munmap(self.at.as_ptr().cast(), self.span);
        }
    }
}

/// Reads `planes`' pages of the mapping in, as wide as the cores read.
pub(crate) fn prefault(map: &Mapping, planes: &[(&str, u64, u64)]) {
    let page = page() as u64;
    let base = map.base().as_ptr() as usize as u64;
    let len = map.len();
    let started = std::time::Instant::now();
    let mut ranges: Vec<(u64, u64)> = planes
        .iter()
        .map(|&(_, offset, length)| {
            let lo = offset / page * page;
            let hi = (offset + length).min(len).div_ceil(page) * page;
            (lo, hi.min(map.span() as u64))
        })
        .filter(|(lo, hi)| hi > lo)
        .collect();
    ranges.sort_unstable();
    let total: u64 = ranges.iter().map(|(lo, hi)| hi - lo).sum();
    // A thread a performance core: one reads ~1.8 GB/s of a mapping into
    // the page cache on the M1 Max (14.2 GiB in 7.7-8.5 s), two 3.5 s, four
    // 2.4 s, eight 1.8-2.5 s, so the read-ahead runs as wide as the cores
    // that fault fastest, never on the efficiency cores past them.
    let threads = usize::try_from(crate::chip::perf_cores())
        .unwrap_or(1)
        .max(1);
    let shares: Vec<Vec<(u64, u64)>> = (0..threads)
        .map(|t| ranges.iter().copied().skip(t).step_by(threads).collect())
        .collect();
    std::thread::scope(|scope| {
        for share in &shares {
            scope.spawn(move || {
                let mut sink = 0u64;
                for &(lo, hi) in share {
                    // SAFETY: `[lo, hi)` lies inside the live PROT_READ mapping.
                    unsafe {
                        libc::madvise(
                            (base + lo) as *mut libc::c_void,
                            (hi - lo) as usize,
                            libc::MADV_WILLNEED,
                        );
                        let mut at = lo;
                        while at < hi {
                            sink = sink.wrapping_add(u64::from(std::ptr::read_volatile(
                                (base + at) as *const u8,
                            )));
                            at += page;
                        }
                    }
                }
                std::hint::black_box(sink);
            });
        }
    });
    if crate::diag::on().tier_trace {
        eprintln!(
            "load: prefaulted {:.2} GiB of resident planes in {:.2} s",
            total as f64 / (1u64 << 30) as f64,
            started.elapsed().as_secs_f64()
        );
    }
}

/// The file is read apart from its pages only by the fills a cache seats
/// (`FileFills::read`), each for exactly the bytes it seats, scattered
/// across the file: the kernel is told to read nothing ahead of them and to
/// keep none of them, so no speculative read queues ahead of the next fill
/// on the device and the pages the fill copied out do not crowd memory.
/// Advice only: where the kernel refuses it, reads stay correct.
fn unread_ahead(file: &std::fs::File) {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        let fd = file.as_raw_fd();
        // SAFETY: `fcntl` on a descriptor the file owns, with integer
        // arguments; it reads and writes no memory of ours.
        #[allow(unsafe_code)]
        unsafe {
            libc::fcntl(fd, libc::F_RDAHEAD, 0);
            libc::fcntl(fd, libc::F_NOCACHE, 1);
        }
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn scratch(name: &str, bytes: usize) -> PathBuf {
        let path = std::env::temp_dir().join(format!("pie-map-{}-{name}", std::process::id()));
        let mut file = std::fs::File::create(&path).expect("a scratch artifact");
        let pattern: Vec<u8> = (0..bytes).map(|at| (at % 251) as u8).collect();
        file.write_all(&pattern).expect("the pattern lands");
        path
    }

    #[test]
    fn mapping_every_case() {
        an_empty_artifact_is_refused_by_name();
        a_blob_larger_than_one_buffer_is_refused_by_its_own_name();
        an_oversized_artifact_with_no_bound_plane_is_refused();
        a_ceiling_under_one_page_is_refused_before_the_manifest();
        a_blob_that_leaves_the_artifact_is_refused_by_name();
        files_beside_each_other_are_read_as_one_and_cut_apart();
    }

    fn an_empty_artifact_is_refused_by_name() {
        let path = scratch("empty", 0);
        let fault = Mapping::of(&path).expect_err("a zero-byte artifact does not map");
        let _ = std::fs::remove_file(&path);
        let said = fault.to_string();
        assert!(
            said.contains("holds no bytes"),
            "the refusal says why: {said}"
        );
    }

    fn sparse(name: &str, bytes: u64) -> PathBuf {
        let path = std::env::temp_dir().join(format!("pie-cut-{}-{name}", std::process::id()));
        let file = std::fs::File::create(&path).expect("a scratch artifact");
        file.set_len(bytes).expect("the artifact sizes");
        path
    }

    fn borrow(of: &[(String, u64, u64)]) -> Vec<(&str, u64, u64)> {
        of.iter()
            .map(|(name, offset, length)| (name.as_str(), *offset, *length))
            .collect()
    }

    fn a_blob_larger_than_one_buffer_is_refused_by_its_own_name() {
        let page = page();
        let path = sparse("huge-plane", 64 * page as u64);
        let map = Mapping::of(&path).expect("the sparse artifact maps");
        let _ = std::fs::remove_file(&path);

        let held = vec![
            ("small".to_string(), 0u64, 4 * page as u64),
            ("the-whale".to_string(), 8 * page as u64, 10 * page as u64),
        ];
        let fault = cut(&map, 8 * page as u64, &borrow(&held), &[])
            .expect_err("a plane past the ceiling is not a view of anything");
        let said = fault.to_string();
        assert!(
            said.contains("the-whale"),
            "the refusal names the plane that cannot be served: {said}"
        );
        assert!(
            said.contains("view of no buffer"),
            "and says what it is that cannot be done: {said}"
        );
    }

    fn an_oversized_artifact_with_no_bound_plane_is_refused() {
        let page = page();
        let path = sparse("nothing-bound", 64 * page as u64);
        let map = Mapping::of(&path).expect("the sparse artifact maps");
        let _ = std::fs::remove_file(&path);
        let fault = cut(&map, 8 * page as u64, &[], &[]).expect_err("no plane, no window");
        assert!(
            fault.to_string().contains("binds no plane"),
            "the refusal says what is missing: {fault}"
        );
    }

    fn a_ceiling_under_one_page_is_refused_before_the_manifest() {
        let path = scratch("tiny-ceiling", 5000);
        let map = Mapping::of(&path).expect("the artifact maps");
        let _ = std::fs::remove_file(&path);
        let fault = cut(&map, 8, &[], &[]).expect_err("a sub-page ceiling binds nothing");
        assert!(
            fault.to_string().contains("fewer than one"),
            "the refusal names the device's own number: {fault}"
        );
    }

    fn a_blob_that_leaves_the_artifact_is_refused_by_name() {
        let page = page();
        let path = sparse("overrun", 64 * page as u64);
        let map = Mapping::of(&path).expect("the sparse artifact maps");
        let _ = std::fs::remove_file(&path);
        let held = vec![(
            "past-the-end".to_string(),
            60 * page as u64,
            16 * page as u64,
        )];
        let fault = cut(&map, 8 * page as u64, &borrow(&held), &[])
            .expect_err("a blob past the end does not cut");
        let said = fault.to_string();
        assert!(
            said.contains("past-the-end"),
            "the refusal names it: {said}"
        );
    }

    fn files_beside_each_other_are_read_as_one_and_cut_apart() {
        use std::os::unix::fs::FileExt;
        let page = page();
        let first = scratch("first", 2 * page + 10);
        let second = scratch("second", 3 * page + 7);
        let base = 4 * page as u64;
        let map = Mapping::of_files([(&*first, 0), (&*second, base)]).expect("both map");
        let held = std::fs::read(&second).expect("the second reads");
        assert_eq!(map.len(), base + held.len() as u64);
        assert_eq!(&map[base as usize..], &held[..]);
        assert!(map[2 * page + 10..base as usize].iter().all(|&b| b == 0));
        let (file, at) = map.file_at(base + 5);
        let mut read = [0u8; 9];
        file.read_exact_at(&mut read, at).expect("the bytes read");
        assert_eq!(read, held[5..14]);
        assert_eq!(map.file_at(base - 1).1, base - 1);
        assert!(map.backed());

        // No window lies over both, however near their planes are.
        let planes = [("a", 0, 2 * page as u64), ("b", base, 3 * page as u64)];
        let cuts = cut(&map, 1 << 30, &planes, &[]).expect("both cut");
        let laid: Vec<(usize, usize)> = cuts.iter().map(|c| (c.base(), c.span())).collect();
        assert_eq!(laid, [(0, 2 * page), (base as usize, 3 * page)]);

        // One laid over the end of the other is refused.
        assert!(Mapping::of_files([(&*first, 0), (&*second, 2 * page as u64)]).is_err());
        std::fs::write(&second, b"shorter").expect("it is written over");
        assert!(!map.backed());
        let _ = (std::fs::remove_file(&first), std::fs::remove_file(&second));
    }
}
