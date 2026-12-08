//! B: which `ffi` names this crate carries, and what each needs at run time. Generated data
//! (`carried.rs`); the run-time query that combines it with the loaded library is a later step.

/// What a carried name needs at run time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Backing {
    /// A function looked up in the loaded library by this C name (`dlsym`).
    Symbol(&'static str),
    /// Computed in Rust; needs no library (`MPI_Aint_add`, `RSMPI_SUCCESS`, ...).
    Rust,
    /// An `RSMPI_*` accessor that returns a value of the loaded family's table. A data symbol
    /// that table needs and the library lacks already fails the load (`LoadError`).
    Constant,
}

mod carried;
pub use carried::{CARRIED, STUBS};

#[cfg(test)]
mod tests {
    //! Drift test: `CARRIED` and `STUBS` match the sources they are generated from. It reads
    //! the sources and builds its expectation here, from the sources and not from `carried.rs`,
    //! and it says nothing about any MPI library. It is not independent of the generator in its
    //! parsing: it implements the same rules a second time (line-based stripping of
    //! `macro_rules!` and `#[cfg(test)]` blocks, `thunk!(`, literal `resolve(`, `pub fn`,
    //! `constant!(`), so a rule both get wrong (a `pub fn` inside a `macro_rules!` body, a
    //! `resolve` with a non-literal name) is not caught. It does not assert the
    //! `Rust`/`Constant` classification beyond membership: that is the generator's table
    //! (`RUST_ONLY`, `CONSTANT_FNS` in `gen/classify_stubs.py`), and repeating it here would
    //! only echo the literal.

    use std::collections::BTreeSet;

    use super::*;

    fn collapse(s: &str) -> String {
        s.split_whitespace().collect::<Vec<_>>().join(" ")
    }

    /// Drops `macro_rules!` bodies and `#[cfg(test)]` modules (closing `}` in column 0).
    fn strip_blocks(text: &str) -> String {
        let mut out = Vec::new();
        let mut skipping = false;
        for line in text.lines() {
            if !skipping && (line.starts_with("macro_rules!") || line.starts_with("#[cfg(test)]")) {
                skipping = true;
            }
            if !skipping {
                out.push(line);
            } else if line == "}" {
                skipping = false;
            }
        }
        out.join("\n")
    }

    fn ident(s: &str) -> &str {
        let end = s
            .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .unwrap_or(s.len());
        &s[..end]
    }

    /// The text after every occurrence of `prefix` in `text`, without leading spaces (so
    /// `thunk!(X` and `thunk!( X` read the same after whitespace collapsing).
    fn rests<'a>(text: &'a str, prefix: &'a str) -> impl Iterator<Item = &'a str> {
        text.match_indices(prefix)
            .map(move |(i, _)| text[i + prefix.len()..].trim_start())
    }

    /// The identifier after every occurrence of `prefix` in `text`.
    fn after<'a>(text: &'a str, prefix: &'a str) -> Vec<&'a str> {
        rests(text, prefix)
            .map(ident)
            .filter(|s| !s.is_empty())
            .collect()
    }

    fn set(names: Vec<&str>) -> BTreeSet<String> {
        names.into_iter().map(String::from).collect()
    }

    #[test]
    fn carried_list_matches_the_sources() {
        let functions = collapse(&strip_blocks(include_str!("../functions.rs")));
        let thunks = collapse(include_str!("../generated_thunks.rs"));
        let constants = collapse(&strip_blocks(include_str!("../constants.rs")));
        let stubs = collapse(include_str!("../stubs.rs"));

        // Names looked up in the library: `thunk!` and literal `resolve` calls.
        let mut symbols = set(after(&functions, "thunk!("));
        symbols.extend(set(after(&thunks, "thunk!(")));
        for rest in rests(&functions, "resolve(") {
            if let Some(q) = rest
                .strip_prefix(ident(rest))
                .and_then(|r| r.strip_prefix(", \""))
            {
                symbols.insert(ident(q).to_string());
            }
        }
        let mut expected = symbols.clone();
        for text in [&functions, &constants] {
            expected.extend(set(after(text, "pub fn ")));
            expected.extend(set(after(text, "pub unsafe fn ")));
        }
        for rest in rests(&constants, "constant!(") {
            let first = ident(rest);
            let second = ident(rest[first.len()..].strip_prefix(", ").unwrap_or(""));
            expected.insert(first.to_string());
            expected.insert(second.to_string());
        }
        let expected_stubs = set(after(&stubs, "crate::stub(\""));

        let carried_names: Vec<&str> = CARRIED.iter().map(|(n, _)| *n).collect();
        let carried_set = set(carried_names.clone());
        assert_eq!(
            carried_names.len(),
            carried_set.len(),
            "CARRIED has a duplicate"
        );
        assert_eq!(
            STUBS.len(),
            set(STUBS.to_vec()).len(),
            "STUBS has a duplicate"
        );
        let diff = |a: &BTreeSet<String>, b: &BTreeSet<String>| {
            a.difference(b).cloned().collect::<Vec<_>>()
        };
        let stubs_set = set(STUBS.to_vec());
        assert!(
            expected == carried_set,
            "the sources and CARRIED disagree (rerun gen/gen_stubs.py, see docs/codegen.md): \
             in the sources only: {:?}; in CARRIED only: {:?}",
            diff(&expected, &carried_set),
            diff(&carried_set, &expected)
        );
        assert!(
            expected_stubs == stubs_set,
            "the sources and STUBS disagree (rerun gen/gen_stubs.py, see docs/codegen.md): \
             in the sources only: {:?}; in STUBS only: {:?}",
            diff(&expected_stubs, &stubs_set),
            diff(&stubs_set, &expected_stubs)
        );
        assert!(
            carried_set.is_disjoint(&expected_stubs),
            "a name is both carried and stubbed"
        );
        for name in &symbols {
            let entry = CARRIED.iter().find(|(n, _)| n == name);
            assert!(
                matches!(entry, Some((_, Backing::Symbol(t))) if t == name),
                "{name} is a thunk!/resolve name and must be Symbol(itself)"
            );
        }
        for (name, backing) in CARRIED {
            if let Backing::Symbol(target) = backing {
                assert!(
                    symbols.contains(*target),
                    "{name} is backed by {target}, which is no thunk!/resolve name"
                );
            }
        }
    }
}
