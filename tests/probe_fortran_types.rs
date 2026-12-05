//! Probe (throwaway, never merged): what an MPICH built WITHOUT Fortran does with the handles of
//! the Fortran datatypes that rsmpi-rt's MPICH table carries (tensor4all/rsmpi-rt#17).
//!
//! Modes (first argument), each run under `mpiexec -n 2`:
//!   fatal       default error handler: one `MPI_Type_size` on `MPI_INTEGER`
//!   survey      `MPI_ERRORS_RETURN` on `MPI_COMM_WORLD`; every datatype: size, name, extent,
//!               broadcast and a reduction (the result is compared byte for byte)
//!   standalone  initialize through `mpi::initialize_with_threading`, as a standalone program
//!               does, and report the outcome (a panic payload is reported by its type)
//!   check       (built with `--cfg pr20`) call `check_datatype_table()` and print what it says
use std::{
    ffi::CStr,
    os::raw::{c_char, c_int, c_void},
    panic::{catch_unwind, AssertUnwindSafe},
    ptr,
};

use mpi::{ffi, Threading};

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    /// Integer of this many bytes (little endian), reduced with SUM.
    Int,
    F32,
    F64,
    /// Complex of two f32 / f64, reduced with SUM.
    C32,
    C64,
    /// A pair (value, index) of 2 x f32/f64/i32, reduced with MAXLOC.
    Pair32i,
    Pair32f,
    Pair64f,
    /// No portable value to compute: only the calls are checked (broadcast of bytes).
    Opaque,
}

struct Entry {
    name: &'static str,
    handle: fn() -> ffi::MPI_Datatype,
    size: usize,
    kind: Kind,
    fortran: bool,
}

macro_rules! e {
    ($n:ident, $s:expr, $k:expr, $f:expr) => {
        Entry {
            name: stringify!($n),
            handle: ffi::$n,
            size: $s,
            kind: $k,
            fortran: $f,
        }
    };
}

fn table() -> Vec<Entry> {
    use Kind::*;
    vec![
        // C controls: they must work on any build.
        e!(RSMPI_INT, 4, Int, false),
        e!(RSMPI_DOUBLE, 8, F64, false),
        e!(RSMPI_C_COMPLEX, 8, C32, false),
        e!(RSMPI_DOUBLE_INT, 12, Opaque, false),
        // Fortran.
        e!(RSMPI_INTEGER, 4, Int, true),
        e!(RSMPI_INTEGER1, 1, Int, true),
        e!(RSMPI_INTEGER2, 2, Int, true),
        e!(RSMPI_INTEGER4, 4, Int, true),
        e!(RSMPI_INTEGER8, 8, Int, true),
        e!(RSMPI_REAL, 4, F32, true),
        e!(RSMPI_REAL4, 4, F32, true),
        e!(RSMPI_REAL8, 8, F64, true),
        e!(RSMPI_DOUBLE_PRECISION, 8, F64, true),
        e!(RSMPI_COMPLEX, 8, C32, true),
        e!(RSMPI_COMPLEX8, 8, C32, true),
        e!(RSMPI_REAL16, 16, Opaque, true),
        e!(RSMPI_COMPLEX16, 16, C64, true),
        e!(RSMPI_COMPLEX32, 32, Opaque, true),
        e!(RSMPI_DOUBLE_COMPLEX, 16, C64, true),
        e!(RSMPI_LOGICAL, 4, Opaque, true),
        e!(RSMPI_CHARACTER, 1, Opaque, true),
        e!(RSMPI_2INTEGER, 8, Pair32i, true),
        e!(RSMPI_2REAL, 8, Pair32f, true),
        e!(RSMPI_2DOUBLE_PRECISION, 16, Pair64f, true),
    ]
}

fn error_text(rc: c_int) -> String {
    let mut buf = [0 as c_char; 512];
    let mut len: c_int = 0;
    let r = unsafe { ffi::MPI_Error_string(rc, buf.as_mut_ptr(), &mut len) };
    if r != 0 {
        return format!("rc={rc}");
    }
    let s = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .replace('\n', " | ");
    format!("rc={rc} \"{s}\"")
}

fn res(rc: c_int) -> String {
    if rc == 0 {
        "ok".to_string()
    } else {
        format!("ERROR {}", error_text(rc))
    }
}

/// `n` inputs and the expected `MPI_SUM`/`MPI_MAXLOC` result for this rank count, as bytes.
fn input_and_expected(
    kind: Kind,
    size: usize,
    rank: i32,
    n: i32,
) -> Option<(Vec<u8>, Vec<u8>, bool)> {
    let r = (rank + 1) as i64;
    let total: i64 = (1..=n as i64).sum();
    let f = |x: i64| x as f64;
    Some(match kind {
        Kind::Int => {
            let le = |v: i64| v.to_le_bytes()[..size].to_vec();
            (le(r), le(total), false)
        }
        Kind::F32 => (
            (f(r) as f32).to_le_bytes().to_vec(),
            (f(total) as f32).to_le_bytes().to_vec(),
            false,
        ),
        Kind::F64 => (
            f(r).to_le_bytes().to_vec(),
            f(total).to_le_bytes().to_vec(),
            false,
        ),
        Kind::C32 => (
            [
                (f(r) as f32).to_le_bytes(),
                (-2.0 * f(r) as f32).to_le_bytes(),
            ]
            .concat(),
            [
                (f(total) as f32).to_le_bytes(),
                (-2.0 * f(total) as f32).to_le_bytes(),
            ]
            .concat(),
            false,
        ),
        Kind::C64 => (
            [f(r).to_le_bytes(), (-2.0 * f(r)).to_le_bytes()].concat(),
            [f(total).to_le_bytes(), (-2.0 * f(total)).to_le_bytes()].concat(),
            false,
        ),
        // MAXLOC: the value grows with the rank, so the last rank wins.
        Kind::Pair32i => (
            [(10 * r as i32).to_le_bytes(), (100 + rank).to_le_bytes()].concat(),
            [(10 * n).to_le_bytes(), (100 + n - 1).to_le_bytes()].concat(),
            true,
        ),
        Kind::Pair32f => (
            [
                (10.0 * f(r) as f32).to_le_bytes(),
                (100.0 + rank as f32).to_le_bytes(),
            ]
            .concat(),
            [
                (10.0 * n as f32).to_le_bytes(),
                (100.0 + (n - 1) as f32).to_le_bytes(),
            ]
            .concat(),
            true,
        ),
        Kind::Pair64f => (
            [
                (10.0 * f(r)).to_le_bytes(),
                (100.0 + rank as f64).to_le_bytes(),
            ]
            .concat(),
            [
                (10.0 * n as f64).to_le_bytes(),
                (100.0 + (n - 1) as f64).to_le_bytes(),
            ]
            .concat(),
            true,
        ),
        Kind::Opaque => return None,
    })
}

fn init_host() -> (ffi::MPI_Comm, i32, i32) {
    unsafe {
        let mut provided = 0;
        let rc = ffi::MPI_Init_thread(
            ptr::null_mut(),
            ptr::null_mut(),
            ffi::RSMPI_THREAD_FUNNELED(),
            &mut provided,
        );
        assert_eq!(rc, 0, "MPI_Init_thread");
        let world = ffi::RSMPI_COMM_WORLD();
        let (mut r, mut n) = (0, 0);
        ffi::MPI_Comm_rank(world, &mut r);
        ffi::MPI_Comm_size(world, &mut n);
        (world, r, n)
    }
}

fn survey() {
    let (world, rank, n) = init_host();
    unsafe {
        ffi::MPI_Comm_set_errhandler(world, ffi::RSMPI_ERRORS_RETURN());
    }
    let lines = |s: String| {
        if rank == 0 {
            println!("{s}");
        }
    };
    lines(format!(
        "survey on {n} ranks, MPI_ERRORS_RETURN on MPI_COMM_WORLD"
    ));
    for e in table() {
        let h = (e.handle)();
        let mut out = format!(
            "{:<24} {} handle={:#010x}",
            e.name,
            if e.fortran { "F" } else { "C" },
            h as u32
        );
        // size
        let mut size: c_int = -1;
        let rc = unsafe { ffi::MPI_Type_size(h, &mut size) };
        let size_note = if rc != 0 {
            res(rc)
        } else if size as usize == e.size {
            format!("{size} (as the table)")
        } else {
            format!("{size} (TABLE SAYS {})", e.size)
        };
        out += &format!(" | size: {size_note}");
        // name
        let mut buf = [0 as c_char; ffi::RSMPI_MAX_OBJECT_NAME];
        let mut len: c_int = -1;
        let rc = unsafe { ffi::MPI_Type_get_name(h, buf.as_mut_ptr(), &mut len) };
        out += &if rc == 0 {
            format!(
                " | name: {}",
                unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy()
            )
        } else {
            format!(" | name: {}", res(rc))
        };
        // extent
        let (mut lb, mut ext): (ffi::MPI_Aint, ffi::MPI_Aint) = (-1, -1);
        let rc = unsafe { ffi::MPI_Type_get_extent(h, &mut lb, &mut ext) };
        out += &if rc == 0 {
            format!(" | extent: {ext}")
        } else {
            format!(" | extent: {}", res(rc))
        };
        // Broadcast of `count` elements of `size` bytes from rank 0 (the library's own size
        // if it gave one, else the table's).
        let bytes = if size > 0 { size as usize } else { e.size };
        let mut data: Vec<u8> = (0..bytes)
            .map(|i| if rank == 0 { 0x40 + i as u8 } else { 0 })
            .collect();
        let rc = unsafe { ffi::MPI_Bcast(data.as_mut_ptr() as *mut c_void, 1, h, 0, world) };
        let sent: Vec<u8> = (0..bytes).map(|i| 0x40 + i as u8).collect();
        out += &if rc != 0 {
            format!(" | bcast: {}", res(rc))
        } else if data == sent {
            " | bcast: ok, bytes equal".to_string()
        } else {
            format!(" | bcast: ok but BYTES DIFFER {data:02x?}")
        };
        // reduction
        if let Some((send, expected, maxloc)) = input_and_expected(e.kind, e.size, rank, n) {
            let mut recv = vec![0u8; send.len()];
            let op = if maxloc {
                ffi::RSMPI_MAXLOC()
            } else {
                ffi::RSMPI_SUM()
            };
            let rc = unsafe {
                ffi::MPI_Allreduce(
                    send.as_ptr() as *const c_void,
                    recv.as_mut_ptr() as *mut c_void,
                    1,
                    h,
                    op,
                    world,
                )
            };
            out += &if rc != 0 {
                format!(" | {}: {}", if maxloc { "maxloc" } else { "sum" }, res(rc))
            } else if recv == expected {
                format!(
                    " | {}: ok, bytes equal",
                    if maxloc { "maxloc" } else { "sum" }
                )
            } else {
                format!(
                    " | {}: ok but WRONG VALUE got {recv:02x?} expected {expected:02x?}",
                    if maxloc { "maxloc" } else { "sum" }
                )
            };
        } else {
            out += " | reduction: not computed (opaque type)";
        }
        lines(out);
    }
    // The types without a computed value: only whether the library accepts the reduction.
    for (name, handle, op_name, op, bytes) in [
        (
            "RSMPI_REAL16",
            ffi::RSMPI_REAL16(),
            "SUM",
            ffi::RSMPI_SUM(),
            16,
        ),
        (
            "RSMPI_COMPLEX32",
            ffi::RSMPI_COMPLEX32(),
            "SUM",
            ffi::RSMPI_SUM(),
            32,
        ),
        (
            "RSMPI_LOGICAL",
            ffi::RSMPI_LOGICAL(),
            "LOR",
            ffi::RSMPI_LOR(),
            4,
        ),
    ] {
        let send = vec![0u8; bytes];
        let mut recv = vec![0u8; bytes];
        let rc = unsafe {
            ffi::MPI_Allreduce(
                send.as_ptr() as *const c_void,
                recv.as_mut_ptr() as *mut c_void,
                1,
                handle,
                op,
                world,
            )
        };
        lines(format!("{name:<24} reduction {op_name}: {}", res(rc)));
    }
    unsafe {
        ffi::MPI_Finalize();
    }
}

/// The default error handler, as a host usually keeps it: the first reduction on a Fortran type.
fn fatal_reduce() {
    let (world, rank, _n) = init_host();
    if rank == 0 {
        println!(
            "default error handler: MPI_Allreduce(SUM) on MPI_INTEGER = {:#010x}",
            ffi::RSMPI_INTEGER() as u32
        );
    }
    let send = 1i32.to_le_bytes();
    let mut recv = [0u8; 4];
    let rc = unsafe {
        ffi::MPI_Allreduce(
            send.as_ptr() as *const c_void,
            recv.as_mut_ptr() as *mut c_void,
            1,
            ffi::RSMPI_INTEGER(),
            ffi::RSMPI_SUM(),
            world,
        )
    };
    println!(
        "rank {rank}: MPI_Allreduce returned rc={rc}, result={}; the call came back",
        i32::from_le_bytes(recv)
    );
    unsafe {
        ffi::MPI_Finalize();
    }
}

fn fatal() {
    let (_world, rank, _n) = init_host();
    let h = ffi::RSMPI_INTEGER();
    if rank == 0 {
        println!(
            "default error handler: calling MPI_Type_size(MPI_INTEGER = {:#010x})",
            h as u32
        );
    }
    let mut size: c_int = -1;
    let rc = unsafe { ffi::MPI_Type_size(h, &mut size) };
    println!("rank {rank}: MPI_Type_size returned rc={rc}, size={size}; the call came back");
    unsafe {
        ffi::MPI_Finalize();
    }
}

fn standalone() {
    let mut universe = None;
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        universe = mpi::initialize_with_threading(Threading::Funneled).map(|(u, _)| u);
    }));
    match outcome {
        Ok(()) => {
            println!(
                "standalone: initialize_with_threading returned normally (initialized={}); no table check stopped it",
                universe.is_some()
            );
            // What the first user of a Fortran type then gets, with the default handler.
            let world = ffi::RSMPI_COMM_WORLD();
            let send = 1i32.to_le_bytes();
            let mut recv = [0u8; 4];
            let rc = unsafe {
                ffi::MPI_Allreduce(
                    send.as_ptr() as *const c_void,
                    recv.as_mut_ptr() as *mut c_void,
                    1,
                    ffi::RSMPI_INTEGER(),
                    ffi::RSMPI_SUM(),
                    world,
                )
            };
            println!("standalone: MPI_Allreduce(SUM, MPI_INTEGER) afterwards: rc={rc}");
        }
        Err(payload) => {
            #[cfg(pr20)]
            if let Some(e) = payload.downcast_ref::<ffi::DatatypeTableError>() {
                println!("standalone: initialize_with_threading panicked with DatatypeTableError");
                println!("standalone: Debug:   {e:?}");
                println!("standalone: Display: {e}");
                return;
            }
            let text = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_else(|| "<non-string payload>".to_string());
            println!("standalone: initialize_with_threading panicked with another payload: {text}");
        }
    }
}

#[cfg(pr20)]
fn check() {
    let (_world, rank, _n) = init_host();
    let r = ffi::check_datatype_table();
    println!("rank {rank}: check_datatype_table() = {r:?}");
    if let Err(e) = &r {
        println!("rank {rank}: Display: {e}");
    }
    // The error handler must be back to what it was (MPI_ERRORS_ARE_FATAL by default).
    let mut h = 0;
    unsafe {
        ffi::MPI_Comm_get_errhandler(ffi::RSMPI_COMM_WORLD(), &mut h);
    }
    println!(
        "rank {rank}: handler on COMM_WORLD afterwards is {} (ERRORS_ARE_FATAL={}, ERRORS_RETURN={})",
        h as u32,
        ffi::RSMPI_ERRORS_ARE_FATAL() as u32,
        ffi::RSMPI_ERRORS_RETURN() as u32
    );
    unsafe {
        ffi::MPI_Finalize();
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    if let Err(e) = ffi::loader::standalone() {
        panic!("{e}");
    }
    match mode.as_str() {
        "fatal" => fatal(),
        "fatal-reduce" => fatal_reduce(),
        "survey" => survey(),
        "standalone" => standalone(),
        #[cfg(pr20)]
        "check" => check(),
        other => panic!("unknown mode {other}"),
    }
}
