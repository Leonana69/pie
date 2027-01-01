//! What a request has laid in the model's slots while it is drawn
//! (`[slots] folder`): the pictures' ControlNets and the VAE it names, all
//! of them together, since what one laying names is all the slots hold.

use compat::ApiError;

/// A slot, and the file of the server's folder laid in it.
#[derive(Debug, PartialEq)]
pub struct Fill<'a> {
    /// The key of the request that names the file.
    pub key: &'static str,
    pub slot: &'a str,
    pub name: &'a str,
    /// The kind of input it is given, where the file reads several.
    pub reads: Option<&'a str>,
}

/// Has `fills` laid, and nothing beside them; of none, the slots are left as
/// they are, read by no lane.
pub fn lay(fills: &[Fill<'_>]) -> Result<(), ApiError> {
    if fills.is_empty() {
        return Ok(());
    }
    let asked = fills.iter().map(|fill| (fill.slot, fill.name, fill.reads));
    inferlet::model::lay(asked).map_err(|why| ApiError::openai(why, key(fills)))
}

/// The key a refusal is about, where they are all of one: its words name the
/// file.
fn key(fills: &[Fill<'_>]) -> Option<&'static str> {
    let first = fills.first()?.key;
    fills.iter().all(|fill| fill.key == first).then_some(first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_refusal_is_about_the_one_key_that_names_files() {
        let fill = |key| Fill {
            key,
            slot: "vaes.0",
            name: "soft",
            reads: None,
        };
        assert_eq!(key(&[]), None);
        assert_eq!(key(&[fill("control"), fill("control")]), Some("control"));
        assert_eq!(key(&[fill("control"), fill("vae")]), None);
    }
}
