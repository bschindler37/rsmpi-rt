#![deny(warnings)]

//! Error paths under `MPI_ERRORS_RETURN`, as a host such as mpi4py or MPI.jl sets it.
//!
//! A failing MPI call returns an error code and may write nothing. The safe layer must not read
//! such unwritten outputs. This example reaches two failing calls and checks their defined
//! results: `translate_rank` panics naming the MPI function and the error code (zero would read as
//! the valid rank 0), and a probe with an invalid tag reports no message. It cannot observe the
//! old uninitialized read itself; it shows the error path is reached and its result is defined.

use std::panic::{catch_unwind, AssertUnwindSafe};

use mpi::{ffi, raw::AsRaw, traits::*};

fn main() {
    let universe = mpi::initialize().unwrap();
    let world = universe.world();
    // Group calls report errors through the handler of MPI_COMM_WORLD, the probe through the
    // handler of its communicator, which inherits the world's handler on duplication.
    let comm = world.duplicate();
    for raw in [world.as_raw(), comm.as_raw()] {
        let rc = unsafe { ffi::MPI_Comm_set_errhandler(raw, ffi::RSMPI_ERRORS_RETURN_fn()) };
        assert_eq!(rc, ffi::RSMPI_SUCCESS_fn());
    }

    // A negative rank: MPICH rejects it with MPI_ERR_RANK before writing `translated`. Ask the
    // raw call whether this library fails it, and require the safe call to agree: a panic naming
    // the failed call, or a defined value.
    let group = world.group();
    let library = mpi::environment::library_version().unwrap_or_default();
    if library.contains("Open MPI") {
        // Open MPI's MPI_Group_translate_ranks never checks the rank values, with or without
        // MPI parameter checking (ompi/mpi/c/group_translate_ranks.c checks only the groups and
        // `n_ranks`), and ompi_group_translate_ranks indexes the group by the rank
        // (ompi/group/group.c, v5.0.x). An invalid rank is therefore an unchecked lookup inside
        // the library (a flaky segfault with Open MPI 5.0.8 on macOS), so it cannot be driven.
        println!("translate_rank: skipped, Open MPI does not check ranks");
    } else {
        let invalid_rank = -5;
        let mut translated = -1;
        let rc = unsafe {
            ffi::MPI_Group_translate_ranks(
                group.as_raw(),
                1,
                &invalid_rank,
                group.as_raw(),
                &mut translated,
            )
        };
        // MPICH is known to fail this call (MPI_ERR_RANK), so a passing run must show that branch
        // and not the accepting one. Other libraries may take either branch, and none is
        // required to until CI shows which one it takes.
        if library.contains("MPICH Version") {
            assert_ne!(
                rc,
                ffi::RSMPI_SUCCESS_fn(),
                "MPICH must fail the negative rank; the library reported: {library}"
            );
            println!("translate_rank: MPICH identified, the failing-call branch is required");
        }
        // Silence the default hook for the expected panic.
        std::panic::set_hook(Box::new(|_| {}));
        let result = catch_unwind(AssertUnwindSafe(|| {
            group.translate_rank(invalid_rank, &group)
        }));
        let _ = std::panic::take_hook();
        if rc != ffi::RSMPI_SUCCESS_fn() {
            println!(
                "translate_rank: this MPI library fails the call (code {rc}); expecting the panic"
            );
            let payload = result.expect_err("a failed MPI call must panic, not return a rank");
            let message = payload
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_default();
            // MPICH error codes carry a per-occurrence instance field, so the codes of two failing
            // calls differ; compare error classes instead.
            let prefix = "MPI_Group_translate_ranks failed with MPI error code ";
            let code: i32 = message
                .strip_prefix(prefix)
                .and_then(|code| code.parse().ok())
                .expect("the panic message names the function and the error code");
            assert_eq!(message, format!("{prefix}{code}"));
            let (mut raw_class, mut panic_class) = (-1, -1);
            unsafe {
                assert_eq!(
                    ffi::MPI_Error_class(rc, &mut raw_class),
                    ffi::RSMPI_SUCCESS_fn()
                );
                assert_eq!(
                    ffi::MPI_Error_class(code, &mut panic_class),
                    ffi::RSMPI_SUCCESS_fn()
                );
            }
            assert_eq!(raw_class, panic_class);
            assert_eq!(raw_class, ffi::MPI_ERR_RANK as i32);
        } else {
            println!(
                "translate_rank: this MPI library accepts the call; expecting a defined value"
            );
            assert_eq!(result.expect("a successful MPI call must not panic"), None);
        }
    }

    // A valid rank still translates after the failed call.
    assert_eq!(
        group.translate_rank(world.rank(), &group),
        Some(world.rank())
    );

    // An invalid tag: MPI_ERR_TAG, `flag` possibly unwritten; the safe call reports no message.
    let (mut flag, mut status) = (-1, std::mem::MaybeUninit::<ffi::MPI_Status>::zeroed());
    let rc = unsafe {
        ffi::MPI_Iprobe(
            ffi::RSMPI_ANY_SOURCE_fn(),
            -5,
            comm.as_raw(),
            &mut flag,
            status.as_mut_ptr(),
        )
    };
    assert_ne!(
        rc,
        ffi::RSMPI_SUCCESS_fn(),
        "the invalid tag must fail the raw call"
    );
    assert!(comm.any_process().immediate_probe_with_tag(-5).is_none());

    // Restore the default so the finalizing code path is unchanged.
    let rc =
        unsafe { ffi::MPI_Comm_set_errhandler(world.as_raw(), ffi::RSMPI_ERRORS_ARE_FATAL_fn()) };
    assert_eq!(rc, ffi::RSMPI_SUCCESS_fn());
}
