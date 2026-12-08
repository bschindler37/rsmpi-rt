//! `capability::availability` only attaches to a library already in the process; it never loads
//! one. Its own test binary with one `#[test]`, because the loaded library is process-global: a
//! second test (or any call of `loader::standalone()`) could load one and change the answer.
//!
//! The test discriminates only on Linux with an MPI library installed: there `standalone()`
//! would find and load it, so an `availability` that went through it would turn `Err` into
//! `Ok`. Off Linux `standalone()` fails too, and the test passes without proving anything. The
//! four `native.yml` legs run it through `cargo test -p mpi-native-sys`.

use mpi_native_sys::{
    capability::{availability, Availability},
    loader,
};

#[test]
fn availability_never_loads_a_library() {
    assert!(
        loader::library().is_err(),
        "the test binary has no MPI library in its process"
    );
    // A function and a function that needs the library: both are carried names, so both reach
    // the attach step.
    for name in ["MPI_Abort", "MPI_Allreduce"] {
        assert!(
            availability(name).is_err(),
            "{name}: availability must fail with no library attached, not load one"
        );
    }
    // Names computed in Rust need no library: they answer without attaching one.
    for name in ["MPI_Aint_add", "STATUS_BYTES", "RSMPI_MAX_INFO_KEY"] {
        assert_eq!(
            availability(name).ok(),
            Some(Availability::Available),
            "{name}: a Rust-backed name is Available with no library"
        );
    }
    assert!(loader::library().is_err(), "availability loaded a library");
}
