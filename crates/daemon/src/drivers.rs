//! Which stock driver serves a model: the table of `drivers/README.md`
//! ("Routes by model"), read where the drivers lie.

use crate::paths::drivers_readme;

/// The driver (`latent.wasm`, as a route or `--driver` names it) that serves
/// the model entry `entry` (`sdxl.poem`), whose argument `key` is
/// `argument(key)`, written as `-a` takes it. Of the table's rows for the
/// entry it is that of the one stating the most arguments, all of them the
/// model's, or else the first: a fine-tune takes the line of the release it
/// was tuned from. `None` where the table holds no row for the entry, or
/// where there is no table.
#[must_use]
pub fn listed(entry: &str, argument: impl Fn(&str) -> Option<String>) -> Option<String> {
    let table = std::fs::read_to_string(drivers_readme()?).ok()?;
    of(&table, entry, argument).map(str::to_owned)
}

/// [`listed`], of the table in `readme`.
fn of<'a>(
    readme: &'a str,
    entry: &str,
    argument: impl Fn(&str) -> Option<String>,
) -> Option<&'a str> {
    let stem = entry.rsplit(['/', '\\']).next()?.strip_suffix(".poem")?;
    let rows = || rows(readme).filter(|row| row.stem == stem);
    let mut best: Option<Row<'a>> = None;
    for row in rows() {
        let stated = |(key, value): &(&str, &str)| argument(key).as_deref() == Some(*value);
        let closer = best
            .as_ref()
            .is_none_or(|best| row.args.len() > best.args.len());
        if closer && row.args.iter().all(stated) {
            best = Some(row);
        }
    }
    best.or_else(|| rows().next()).map(|row| row.driver)
}

/// One row of the table: `` | `stem(key=value,...)` | `driver = "..."` ... ``.
struct Row<'a> {
    stem: &'a str,
    args: Vec<(&'a str, &'a str)>,
    driver: &'a str,
}

fn rows(readme: &str) -> impl Iterator<Item = Row<'_>> {
    readme.lines().filter_map(row)
}

fn row(line: &str) -> Option<Row<'_>> {
    let (spelling, rest) = line.strip_prefix("| `")?.split_once("` | ")?;
    let (driver, _) = rest.strip_prefix("`driver = \"")?.split_once('"')?;
    let (stem, args) = match spelling.split_once('(') {
        None => (spelling, Vec::new()),
        Some((stem, args)) => {
            let args = args.strip_suffix(')')?.split(',');
            (
                stem,
                args.map(|arg| arg.split_once('=')).collect::<Option<_>>()?,
            )
        }
    };
    Some(Row { stem, args, driver })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    const README: &str = include_str!("../../../drivers/README.md");

    /// The driver of `entry` called with `args`.
    fn driver(entry: &str, args: &[(&str, &str)]) -> Option<&'static str> {
        of(README, entry, |key| {
            let found = args.iter().find(|(name, _)| *name == key);
            found.map(|(_, value)| (*value).to_owned())
        })
    }

    #[test]
    fn every_row_of_the_table_names_a_model_and_a_driver_there_are() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let lines = README.lines().filter(|line| line.starts_with("| `"));
        let mut read = 0;
        for line in lines {
            let row = row(line).unwrap_or_else(|| panic!("no route is read of: {line}"));
            let model = root.join(format!("models/{}.poem", row.stem));
            assert!(model.is_file(), "no such model: {line}");
            let driver = row.driver.strip_suffix(".wasm").expect("a driver's file");
            let driver = root.join("drivers").join(driver).join("Cargo.toml");
            assert!(driver.is_file(), "no such driver: {line}");
            read += 1;
        }
        assert!(read > 100, "{read} rows");
    }

    #[test]
    fn a_model_takes_the_row_that_states_the_most_of_it() {
        let size = |size| [("size", size)];
        for (entry, args, takes) in [
            ("sdxl.poem", size("base_1p0"), "latent.wasm"),
            ("models/anima.poem", size("2p9b"), "latent.wasm"),
            ("qwen3.poem", size("8b"), "chatml.wasm"),
            ("qwen3.poem", size("r1_0528_8b"), "deepseek.wasm"),
            // A size with no row of its own takes the family's, and where
            // that has none, the first.
            ("llama.poem", size("2_7b_instruct"), "inst.wasm"),
            ("llama.poem", size("mine"), "turns.wasm"),
            ("anima.poem", size("mine"), "latent.wasm"),
        ] {
            assert_eq!(driver(entry, &args), Some(takes), "{entry} {args:?}");
        }
        assert_eq!(driver("sdxl.poem", &[]), Some("latent.wasm"));
        assert_eq!(driver("no_such_model.poem", &[]), None);
        assert_eq!(driver("qwen3", &size("8b")), None);
    }
}
