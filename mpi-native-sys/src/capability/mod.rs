//! B: which `ffi` names this crate carries, and what each needs at run time. Generated data
//! (`carried.rs`); the run-time query that combines it with the loaded library is a later step.
//!
//! `CARRIED` covers the root `ffi` names of these kinds, taken from every file `lib.rs`
//! glob-re-exports (`pub use <module>::*;`) except `stubs.rs`: functions (`pub fn`, `thunk!`,
//! literal `resolve`), `RSMPI_*` accessors (`constant!` and the hand-written ones), and
//! top-level `pub const` / `pub static` items (`Backing::Rust`). `STUBS` is the `crate::stub`
//! names of `stubs.rs`. Not covered: `pub type`, `pub struct`, `pub enum`, and names that exist
//! only behind a `pub mod` path (`consts::`, `loader::`, `detect::`), which are not root `ffi`
//! names.
//!
//! Under the `mpi-native-sys-backend` feature of `rsmpi-rt`, `mpi::ffi` is
//! `pub use mpi_native_sys::*;`, so this module is reachable there as `mpi::ffi::capability`
//! (and not under the default `mpi-sys` backend, whose `ffi` has no such module).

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
    //! Drift test: `CARRIED` and `STUBS` match the sources they are generated from, entry by
    //! entry, backing included. It reads the sources and builds its expectation here, from the
    //! sources and not from `carried.rs`, and it says nothing about any MPI library. The file
    //! set is the `pub use <module>::*;` lines of `lib.rs` (so a new re-exported file is read,
    //! not skipped), and the expected backing of every name comes from the source, not from the
    //! generator's tables (`RUST_ONLY`, `VIA`, `CONSTANT_FNS` in `gen/classify_stubs.py`):
    //! a `thunk!`/literal `resolve` name is `Symbol(itself)`; `constant!` names and hand-written
    //! functions whose body reads `loaded()` are `Constant`; top-level `pub const` / `pub static`
    //! items and hand-written functions that call no carried name are `Rust`; a hand-written
    //! function that calls exactly one carried name takes that name's backing (`RSMPI_Wtime`
    //! is `Symbol("MPI_Wtime")`, `RSMPI_IN_PLACE_fn` is `Constant`). The parsing is still the
    //! generator's rules implemented a second time (line-based stripping of `macro_rules!` and
    //! `#[cfg(test)]` blocks, literal-only `resolve`), so a rule both get wrong (a `pub fn`
    //! inside a `macro_rules!` body, a `resolve` with a non-literal name outside a hand-written
    //! function body) is not caught.

    use std::collections::{BTreeMap, BTreeSet};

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

    /// Drops whole-line comments, so a doc sentence cannot look like code.
    fn strip_comments(text: &str) -> String {
        text.lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n")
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

    fn read(file: &str) -> String {
        let path = format!("{}/src/{file}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"))
    }

    /// The modules `lib.rs` glob-re-exports at the crate root.
    fn reexported_modules() -> Vec<String> {
        read("lib.rs")
            .lines()
            .filter_map(|l| l.strip_prefix("pub use ")?.strip_suffix("::*;"))
            .map(String::from)
            .collect()
    }

    /// Identifiers directly followed by `(` in `body`.
    fn callees(body: &str) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        let (mut start, mut in_ident) = (0, false);
        for (i, c) in body.char_indices().chain([(body.len(), ' ')]) {
            let id_char = c.is_ascii_alphanumeric() || c == '_';
            if id_char && !in_ident {
                start = i;
            }
            if !id_char && in_ident && c == '(' {
                out.insert(body[start..i].to_string());
            }
            in_ident = id_char;
        }
        out
    }

    /// What a hand-written `pub fn` needs, from its own body. `known` is every other carried name.
    fn body_backing(
        name: &str,
        bodies: &BTreeMap<String, String>,
        known: &BTreeMap<String, Backing>,
        hand: &BTreeSet<String>,
        depth: usize,
    ) -> Backing {
        let body = &bodies[name];
        assert!(
            !body.contains("resolve(") && !body.contains("thunk!"),
            "{name} is hand-written but looks a symbol up with a non-literal name: \
             the list cannot say which"
        );
        assert!(depth < 4, "{name}: delegation chain too deep");
        if body.contains("loaded()") {
            return Backing::Constant;
        }
        let calls: Vec<String> = callees(body)
            .into_iter()
            .filter(|c| c != name && (known.contains_key(c) || hand.contains(c)))
            .collect();
        match calls.as_slice() {
            [] => Backing::Rust,
            [one] if hand.contains(one) => body_backing(one, bodies, known, hand, depth + 1),
            [one] => known[one],
            many => panic!("{name} calls several carried names ({many:?}): classify it by hand"),
        }
    }

    fn put(expected: &mut BTreeMap<String, Backing>, name: &str, backing: Backing) {
        assert!(
            expected.insert(name.to_string(), backing).is_none(),
            "{name} is defined twice in the sources"
        );
    }

    #[test]
    fn carried_list_matches_the_sources() {
        let modules = reexported_modules();
        assert!(
            modules.iter().any(|m| m == "stubs"),
            "lib.rs no longer re-exports stubs"
        );
        // Every re-exported file but `stubs.rs`, plus the `include!`d `generated_thunks.rs`.
        let mut texts = BTreeMap::new();
        for m in modules.iter().filter(|m| *m != "stubs") {
            texts.insert(m.clone(), strip_blocks(&read(&format!("{m}.rs"))));
        }
        texts.insert("generated_thunks".into(), read("generated_thunks.rs"));
        let stubs = collapse(&read("stubs.rs"));

        let mut expected: BTreeMap<String, Backing> = BTreeMap::new();
        // Names looked up in the library: `thunk!` and literal `resolve` calls.
        let mut symbols = BTreeSet::new();
        for text in texts.values() {
            let text = collapse(text);
            symbols.extend(set(after(&text, "thunk!(")));
            for rest in rests(&text, "resolve(") {
                if let Some(q) = rest
                    .strip_prefix(ident(rest))
                    .and_then(|r| r.strip_prefix(", \""))
                {
                    symbols.insert(ident(q).to_string());
                }
            }
        }
        for s in &symbols {
            put(
                &mut expected,
                s,
                Backing::Symbol(Box::leak(s.clone().into_boxed_str())),
            );
        }
        // `constant!` accessors and top-level `pub const` / `pub static` items.
        let mut hand = BTreeSet::new();
        let mut bodies = BTreeMap::new();
        for text in texts.values() {
            for line in text.lines() {
                for kw in ["pub const ", "pub static mut ", "pub static "] {
                    if let Some(rest) = line.strip_prefix(kw) {
                        let n = ident(rest);
                        if n != "fn" && n != "unsafe" && rest[n.len()..].starts_with(':') {
                            put(&mut expected, n, Backing::Rust);
                        }
                    }
                }
            }
            let flat = collapse(text);
            for rest in rests(&flat, "constant!(") {
                let first = ident(rest);
                let second = ident(rest[first.len()..].strip_prefix(", ").unwrap_or(""));
                assert!(
                    !first.is_empty() && !second.is_empty(),
                    "cannot read the names of a `constant!(` call: {}",
                    &rest[..rest.len().min(60)]
                );
                put(&mut expected, first, Backing::Constant);
                put(&mut expected, second, Backing::Constant);
            }
            // Hand-written functions: the name and the text up to the next item.
            let code = collapse(&strip_comments(text));
            for kw in [
                "pub fn ",
                "pub unsafe fn ",
                "pub const fn ",
                "pub const unsafe fn ",
            ] {
                for (i, _) in code.match_indices(kw) {
                    let after_kw = &code[i + kw.len()..];
                    let n = ident(after_kw);
                    let end = after_kw.find(" pub ").unwrap_or(after_kw.len());
                    if !symbols.contains(n) {
                        hand.insert(n.to_string());
                        bodies.insert(n.to_string(), after_kw[n.len()..end].to_string());
                    }
                }
            }
        }
        let known = expected.clone();
        for n in &hand {
            let backing = body_backing(n, &bodies, &known, &hand, 0);
            put(&mut expected, n, backing);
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
        let expected_set: BTreeSet<String> = expected.keys().cloned().collect();
        let stubs_set = set(STUBS.to_vec());
        assert!(
            expected_set == carried_set,
            "the sources and CARRIED disagree (rerun gen/gen_stubs.py, see docs/codegen.md): \
             in the sources only: {:?}; in CARRIED only: {:?}",
            diff(&expected_set, &carried_set),
            diff(&carried_set, &expected_set)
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
        for (name, backing) in CARRIED {
            assert_eq!(
                Some(backing),
                expected.get(*name),
                "{name}: CARRIED says {backing:?}, the sources say {:?} \
                 (rerun gen/gen_stubs.py, see docs/codegen.md)",
                expected[*name]
            );
        }
    }
}
