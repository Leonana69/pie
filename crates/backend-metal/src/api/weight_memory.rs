use std::path::{Path, PathBuf};

/// A local supervisor can request a per-load reading without contacting Pie.
pub(super) struct WeightMemory {
    path: PathBuf,
    load: String,
    model: (u64, u64, u128),
    published: Option<u64>,
}

impl WeightMemory {
    pub(super) fn for_load(path: &Path, checkpoint: &Path) -> Option<Self> {
        let load = path.parent()?.file_name()?.to_str()?.to_owned();
        Some(Self {
            path: path.to_owned(),
            load,
            model: file_identity(checkpoint)?,
            published: None,
        })
    }

    pub(super) fn matches(&self, checkpoint: &Path) -> bool {
        file_identity(checkpoint) == Some(self.model)
    }

    pub(super) fn publish(&mut self, bytes: u64) {
        if self.published == Some(bytes) {
            return;
        }
        let pid = std::process::id();
        let (device, inode, modified) = self.model;
        let record = format!("{pid} {} {device} {inode} {modified} {bytes}\n", self.load);
        let written = write_atomic(&self.path, "partial", record);
        self.published = written.ok().map(|()| bytes);
        if self.published.is_none() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub(super) fn write_atomic(path: &Path, extension: &str, text: String) -> std::io::Result<()> {
    let partial = path.with_added_extension(extension);
    let result = std::fs::write(&partial, text).and_then(|()| std::fs::rename(&partial, path));
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    result
}

impl Drop for WeightMemory {
    fn drop(&mut self) {
        if self.published.is_some() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(unix)]
fn file_identity(checkpoint: &Path) -> Option<(u64, u64, u128)> {
    use std::os::unix::fs::MetadataExt;
    let metadata = checkpoint.metadata().ok()?;
    let modified = metadata
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    metadata
        .is_file()
        .then_some((metadata.dev(), metadata.ino(), modified.as_nanos()))
}

#[cfg(not(unix))]
fn file_identity(_checkpoint: &Path) -> Option<(u64, u64, u128)> {
    None
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::MetadataExt;

    #[test]
    fn a_weight_reading_names_its_load_and_changes_with_private_backing() {
        let pid = std::process::id();
        let load = format!("pie-weight-memory-{pid}");
        let run = std::env::temp_dir().join(&load);
        fs::create_dir(&run).unwrap();
        let path = run.join("weight-memory.one");
        let checkpoint = run.join("weight-memory.partial");
        fs::write(&checkpoint, "checkpoint").unwrap();
        let mut report = WeightMemory::for_load(&path, &checkpoint).unwrap();
        let (dev, ino, modified) = file_identity(&checkpoint).unwrap();
        let reading = |bytes| format!("{pid} {load} {dev} {ino} {modified} {bytes}\n");
        report.publish(4096);
        assert_eq!(fs::read_to_string(&path).unwrap(), reading(4096));
        let first_inode = path.metadata().unwrap().ino();
        report.publish(4096);
        assert_eq!(path.metadata().unwrap().ino(), first_inode);
        report.publish(2048);
        assert_eq!(fs::read_to_string(&path).unwrap(), reading(2048));
        drop(report);
        assert!(!path.exists());
        assert_eq!(fs::read_to_string(&checkpoint).unwrap(), "checkpoint");
        fs::remove_file(checkpoint).unwrap();
        fs::remove_dir(run).unwrap();
    }
}
