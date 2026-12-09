//! The carried MPI function set, with per-family thunks (D5).
//!
//! Above this layer every handle is a `usize`. Here each function exists twice, as separate
//! function-pointer types: `c_int` handles for the MPICH ABI, `*mut c_void` handles for the
//! Open MPI ABI and the standard ABI. The two pointer families share one thunk because they
//! differ only in their constant tables and status layout.
//!
//! The carried set is `docs/design/mpi-native-abi.md` §3's "may" list plus what rsmpi-rt's
//! communicator construction calls. Among the collectives that is `MPI_Allreduce` (with the
//! `MPI_MIN`, `MPI_MAX` and `MPI_SUM` op handles only), `MPI_Bcast`, `MPI_Allgather`,
//! `MPI_Alltoallv` and `MPI_Iprobe`. Every other `ffi` name is a panic stub in
//! [`crate::stubs`].

use std::{
    ffi::{c_void, CString},
    os::raw::{c_char, c_double, c_int},
    sync::OnceLock,
};

use crate::{
    detect::Family,
    loader::{loaded, Loaded},
    types::*,
};

#[inline]
fn to_int(h: usize) -> c_int {
    // An MPICH-ABI handle is 32 bits. A non-zero upper half is an internal error, never
    // a silent truncation.
    if h > u32::MAX as usize {
        panic!("internal error: handle {h:#x} does not fit a 32-bit MPICH-ABI handle");
    }
    h as u32 as c_int
}
#[inline]
fn to_ptr(h: usize) -> *mut c_void {
    h as *mut c_void
}
#[inline]
fn from_int(c: c_int) -> usize {
    c as u32 as usize
}
#[inline]
fn from_ptr(p: *mut c_void) -> usize {
    p as usize
}

/// The address of `name` in `lib`. A miss raises `UnsupportedMpiCall` with reason
/// `NotExported` (counted by `stub_hits`). Called inside `OnceLock::get_or_init`, so a miss
/// leaves the cell empty and the next call looks up again (one `dlsym` per call on that path).
fn resolve(lib: &Loaded, name: &'static str) -> usize {
    exported(lib, name).unwrap_or_else(|| crate::not_exported(name))
}

/// The one lookup of a carried function: its address, or `None` when the loaded library does
/// not export it (a name that cannot be a C string is not exported either).
pub(crate) fn exported(lib: &Loaded, name: &str) -> Option<usize> {
    let c = CString::new(name).ok()?;
    lib.sym(&c).map(|p| p as usize)
}

/// `MPI_Status *` as the family's C library expects it: a null neutral pointer is
/// `MPI_STATUS_IGNORE`, whose value differs per family.
#[inline]
fn status_arg(lib: &Loaded, status: *mut MPI_Status) -> *mut c_void {
    if status.is_null() {
        lib.consts.status_ignore as *mut c_void
    } else {
        // SAFETY: the caller passed a valid status.
        unsafe { (*status).raw_ptr() }
    }
}

/// After a call that wrote `raw`, copy source/tag/error out at the family's offsets.
///
/// The fields are copied only when `rc == 0`: a failed call may not have written the status.
/// After a single-completion call the `MPI_ERROR` field is undefined (MPI-4.1 section 3.7.3:
/// "the value of the MPI_ERROR field in the MPI_Status argument is undefined (see 3.2.5)"), so
/// the value copied into it means nothing there and nothing may rely on it.
#[inline]
unsafe fn read_status(lib: &Loaded, status: *mut MPI_Status, rc: c_int) {
    // A failed call may not have written the status: never read it then.
    if status.is_null() || rc != 0 {
        return;
    }
    let (s, t, e) = lib.consts.status_offsets;
    let st = &mut *status;
    st.MPI_SOURCE = st.read_i32(s);
    st.MPI_TAG = st.read_i32(t);
    st.MPI_ERROR = st.read_i32(e);
}

macro_rules! neutral_ty {
    (h) => { usize };
    (f) => { usize };
    (fp) => { *mut usize };
    (ho) => { *mut usize };
    (hio) => { *mut usize };
    (cs) => { *const MPI_Status };
    (s) => { *mut MPI_Status };
    (v $t:ty) => { $t };
}
macro_rules! int_ty {
    (h) => { c_int };
    // `MPI_File` is a pointer in every family, MPICH included (ROMIO's `ADIOI_FileD *`), so
    // the MPICH arm does not narrow it to a `c_int` like the other handles.
    (f) => { *mut c_void };
    (fp) => { *mut *mut c_void };
    (ho) => { *mut c_int };
    (hio) => { *mut c_int };
    (cs) => { *const c_void };
    (s) => { *mut c_void };
    (v $t:ty) => { $t };
}
macro_rules! ptr_ty {
    (h) => { *mut c_void };
    (f) => { *mut c_void };
    (fp) => { *mut *mut c_void };
    // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at the
    // same 8 bytes, so the caller's pointer goes to the library as it is.
    (ho) => { *mut *mut c_void };
    (hio) => { *mut *mut c_void };
    (cs) => { *const c_void };
    (s) => { *mut c_void };
    (v $t:ty) => { $t };
}
/// The MPICH-ABI prologue of one argument. A handle out-pointer (`ho`, `hio`) becomes a pair
/// (the caller's pointer, a `c_int` slot for the library); `ho` starts at zero and never reads
/// the caller's memory, `hio` starts from the handle the caller passed in. Other kinds are
/// unchanged.
macro_rules! int_pre {
    ($a:ident, ho) => {
        ($a, 0 as c_int)
    };
    ($a:ident, hio) => {
        ($a, to_int(*$a))
    };
    ($a:ident, $k:ident) => {
        $a
    };
}
/// The MPICH-ABI epilogue of one argument: the slot is copied to the caller only when the
/// call succeeded (`rc == 0`), because a failed call may not have written it (#14). A status
/// (`s`) is read back out of `raw` by [`read_status`], which needs the loaded library.
macro_rules! int_post {
    ($lib:ident, $a:ident, s, $rc:ident) => {
        read_status($lib, $a, $rc)
    };
    ($lib:ident, $a:ident, ho, $rc:ident) => {
        if $rc == 0 {
            *$a.0 = from_int($a.1);
        }
    };
    ($lib:ident, $a:ident, hio, $rc:ident) => {
        if $rc == 0 {
            *$a.0 = from_int($a.1);
        }
    };
    ($lib:ident, $a:ident, $k:ident, $rc:ident) => {};
}
/// The epilogue of one argument in the pointer families, which pass every argument through:
/// only a status (`s`) is read back, every other kind needs nothing.
macro_rules! ptr_post {
    ($lib:ident, $a:ident, s, $rc:ident) => {
        read_status($lib, $a, $rc)
    };
    ($lib:ident, $a:ident, $k:ident, $rc:ident) => {};
}
macro_rules! int_conv {
    ($lib:ident, $a:ident, h) => {
        to_int($a)
    };
    ($lib:ident, $a:ident, f) => {
        to_ptr($a)
    };
    // The caller's `*mut usize` and the library's `*mut *mut c_void` point at the same 8 bytes,
    // and the library writes (`MPI_File_open`) or updates (`MPI_File_close`) the handle itself.
    ($lib:ident, $a:ident, fp) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, ho) => {
        &mut $a.1
    };
    ($lib:ident, $a:ident, hio) => {
        &mut $a.1
    };
    ($lib:ident, $a:ident, cs) => {
        (*$a).raw_const_ptr()
    };
    ($lib:ident, $a:ident, s) => {
        status_arg($lib, $a)
    };
    ($lib:ident, $a:ident, v) => {
        $a
    };
}
macro_rules! ptr_conv {
    ($lib:ident, $a:ident, h) => {
        to_ptr($a)
    };
    ($lib:ident, $a:ident, f) => {
        to_ptr($a)
    };
    ($lib:ident, $a:ident, fp) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, ho) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, hio) => {
        $a as *mut *mut c_void
    };
    ($lib:ident, $a:ident, cs) => {
        (*$a).raw_const_ptr()
    };
    ($lib:ident, $a:ident, s) => {
        status_arg($lib, $a)
    };
    ($lib:ident, $a:ident, v) => {
        $a
    };
}

/// A thunk whose arguments are handles (`h`), statuses (`s`, `cs`), plain values
/// (`v name: ty`) or single-handle out-pointers: `ho` (only written, e.g. `MPI_Comm_group`'s
/// `MPI_Group *`) and `hio` (passed in and written back, e.g. `MPI_Group_free`).
///
/// `MPI_File` is a pointer in all three families, so it has its own kinds: `f` (by value) and
/// `fp` (`MPI_File *`, written by `MPI_File_open` and updated by `MPI_File_close`). Both pass
/// the value or the caller's pointer through in every family. Unlike `ho`/`hio` they need no
/// `c_int` slot in the MPICH arm, which is why the MPICH arm must not use `h` for a file.
///
/// In the MPICH arm an out-pointer goes through a `c_int` slot that is copied to the caller
/// only when the call returns 0, so a failed call never changes the caller's handle and a pure
/// out is never read. The pointer families pass the caller's pointer through.
macro_rules! thunk {
    ($name:ident ( $( $k:ident $arg:ident $(: $ty:ty)? ),* ) -> $ret:ty) => {
        pub unsafe fn $name($( $arg: neutral_ty!($k $($ty)?) ),*) -> $ret {
            let lib = loaded();
            let csym = &stringify!($name)[..];
            match lib.family {
                Family::Mpich => {
                    type F = unsafe extern "C" fn($( int_ty!($k $($ty)?) ),*) -> $ret;
                    static FN: OnceLock<usize> = OnceLock::new();
                    let p = *FN.get_or_init(|| resolve(lib, csym));
                    let f: F = std::mem::transmute::<usize, F>(p);
                    $( #[allow(unused_mut)] let mut $arg = int_pre!($arg, $k); )*
                    let rc = f($( int_conv!(lib, $arg, $k) ),*);
                    $( int_post!(lib, $arg, $k, rc); )*
                    rc
                }
                Family::OpenMpi | Family::StandardAbi => {
                    type F = unsafe extern "C" fn($( ptr_ty!($k $($ty)?) ),*) -> $ret;
                    static FN: OnceLock<usize> = OnceLock::new();
                    let p = *FN.get_or_init(|| resolve(lib, csym));
                    let f: F = std::mem::transmute::<usize, F>(p);
                    let rc = f($( ptr_conv!(lib, $arg, $k) ),*);
                    $( ptr_post!(lib, $arg, $k, rc); )*
                    rc
                }
            }
        }
    };
}

/// The real `MPI_Abort`, reachable only through [`MPI_Abort`] below.
mod real_abort {
    use super::*;
    thunk!(MPI_Abort(h comm, v errorcode: c_int) -> c_int);
}

/// `MPI_Abort`, refused **on purpose** while a host owns MPI.
///
/// `MPI_Abort` terminates every process of the job, so a Rust library inside a host (MPI.jl,
/// mpi4py) must not call it on the host's behalf. When the MPI library was already loaded in
/// the process at its first lookup, this panics with [`crate::UnsupportedMpiCall`]
/// (reason [`crate::UnsupportedReason::Refused`]) and is counted by [`crate::stub_hits`]. When
/// [`crate::loader::standalone`] loaded the library itself there is no host to protect and this
/// is the real call.
pub unsafe fn MPI_Abort(comm: MPI_Comm, errorcode: c_int) -> c_int {
    if crate::refused(crate::loader::loaded(), "MPI_Abort") {
        crate::refuse("MPI_Abort")
    }
    real_abort::MPI_Abort(comm, errorcode)
}

thunk!(MPI_Init_thread(v argc: *mut c_int, v argv: *mut *mut *mut c_char, v required: c_int, v provided: *mut c_int) -> c_int);
thunk!(MPI_Initialized(v flag: *mut c_int) -> c_int);
thunk!(MPI_Finalize() -> c_int);
thunk!(MPI_Finalized(v flag: *mut c_int) -> c_int);
thunk!(MPI_Query_thread(v provided: *mut c_int) -> c_int);
thunk!(MPI_Is_thread_main(v flag: *mut c_int) -> c_int);
thunk!(MPI_Get_version(v version: *mut c_int, v subversion: *mut c_int) -> c_int);
thunk!(MPI_Get_library_version(v version: *mut c_char, v resultlen: *mut c_int) -> c_int);
thunk!(MPI_Comm_rank(h comm, v rank: *mut c_int) -> c_int);
thunk!(MPI_Comm_size(h comm, v size: *mut c_int) -> c_int);
thunk!(MPI_Comm_test_inter(h comm, v flag: *mut c_int) -> c_int);
thunk!(MPI_Comm_compare(h comm1, h comm2, v result: *mut c_int) -> c_int);
thunk!(MPI_Comm_get_attr(h comm, v comm_keyval: c_int, v attribute_val: *mut c_void, v flag: *mut c_int) -> c_int);
thunk!(MPI_Send(v buf: *const c_void, v count: c_int, h datatype, v dest: c_int, v tag: c_int, h comm) -> c_int);
thunk!(MPI_Get_count(cs status, h datatype, v count: *mut c_int) -> c_int);
thunk!(MPI_Error_string(v errorcode: c_int, v string: *mut c_char, v resultlen: *mut c_int) -> c_int);
thunk!(MPI_Barrier(h comm) -> c_int);
thunk!(MPI_Allreduce(v sendbuf: *const c_void, v recvbuf: *mut c_void, v count: c_int, h datatype, h op, h comm) -> c_int);
thunk!(MPI_Bcast(v buffer: *mut c_void, v count: c_int, h datatype, v root: c_int, h comm) -> c_int);
thunk!(MPI_Allgather(v sendbuf: *const c_void, v sendcount: c_int, h sendtype, v recvbuf: *mut c_void, v recvcount: c_int, h recvtype, h comm) -> c_int);
thunk!(MPI_Alltoallv(v sendbuf: *const c_void, v sendcounts: *const c_int, v sdispls: *const c_int, h sendtype, v recvbuf: *mut c_void, v recvcounts: *const c_int, v rdispls: *const c_int, h recvtype, h comm) -> c_int);
thunk!(MPI_Wtime() -> c_double);
thunk!(MPI_Wtick() -> c_double);

// The out-handle functions: `ho` is only written (`MPI_Comm_get_parent`, `MPI_Comm_dup`,
// `MPI_Comm_get_errhandler`), `hio` is passed in and written back (`MPI_Comm_free` leaves
// `MPI_COMM_NULL`, `MPI_Errhandler_free` leaves `MPI_ERRHANDLER_NULL`). In the MPICH arm the
// caller's handle is written only when the call returned 0 (#14).
thunk!(MPI_Comm_get_parent(ho parent) -> c_int);
thunk!(MPI_Comm_dup(h comm, ho newcomm) -> c_int);
thunk!(MPI_Comm_free(hio comm) -> c_int);
thunk!(MPI_Comm_get_errhandler(h comm, ho errhandler) -> c_int);
thunk!(MPI_Errhandler_free(hio errhandler) -> c_int);

/// `MPI_Recv(buf, count, datatype, source, tag, comm, status)`: copies source, tag and error out
/// of the family's status layout so rsmpi-rt's field reads are defined.
pub unsafe fn MPI_Recv(
    buf: *mut c_void,
    count: c_int,
    datatype: MPI_Datatype,
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                c_int,
                c_int,
                c_int,
                c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Recv")));
            f(
                buf,
                count,
                to_int(datatype),
                source,
                tag,
                to_int(comm),
                status_arg(lib, status),
            )
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                *mut c_void,
                c_int,
                c_int,
                *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Recv")));
            f(
                buf,
                count,
                to_ptr(datatype),
                source,
                tag,
                to_ptr(comm),
                status_arg(lib, status),
            )
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Mprobe(source, tag, comm, MPI_Message *message, MPI_Status *status)`.
pub unsafe fn MPI_Mprobe(
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    message: *mut MPI_Message,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, c_int, c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mprobe")));
            let mut slot: c_int = 0;
            let rc = f(
                source,
                tag,
                to_int(comm),
                &mut slot,
                status_arg(lib, status),
            );
            *message = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                c_int,
                *mut c_void,
                *mut *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mprobe")));
            let mut slot: *mut c_void = std::ptr::null_mut();
            let rc = f(
                source,
                tag,
                to_ptr(comm),
                &mut slot,
                status_arg(lib, status),
            );
            *message = from_ptr(slot);
            rc
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Iprobe(source, tag, comm, int *flag, MPI_Status *status)`.
///
/// The status is copied out of the family's layout **only when the call succeeded and found a
/// message** (`rc == 0 && *flag != 0`). When `*flag == 0` MPI leaves the status undefined, so
/// its source, tag and error fields are never read and the caller's `MPI_Status` keeps its
/// previous neutral fields.
pub unsafe fn MPI_Iprobe(
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    flag: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, c_int, c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Iprobe")));
            f(source, tag, to_int(comm), flag, status_arg(lib, status))
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F =
                unsafe extern "C" fn(c_int, c_int, *mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Iprobe")));
            f(source, tag, to_ptr(comm), flag, status_arg(lib, status))
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Improbe(source, tag, comm, int *flag, MPI_Message *message, MPI_Status *status)`.
///
/// Like [`MPI_Iprobe`], the status is copied out only when the call succeeded and matched a
/// message (`rc == 0 && *flag != 0`). The message handle is written to the caller under the same
/// condition: MPI sets `message` only when a message was matched, so with `*flag == 0` the
/// caller's `MPI_Message` stays as it was. The MPICH arm hands the library a `c_int` slot that
/// starts at 0 and is never read.
pub unsafe fn MPI_Improbe(
    source: c_int,
    tag: c_int,
    comm: MPI_Comm,
    flag: *mut c_int,
    message: *mut MPI_Message,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(
                c_int,
                c_int,
                c_int,
                *mut c_int,
                *mut c_int,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Improbe")));
            let mut slot: c_int = 0;
            let rc = f(
                source,
                tag,
                to_int(comm),
                flag,
                &mut slot,
                status_arg(lib, status),
            );
            if rc == 0 && *flag != 0 {
                *message = from_int(slot);
            }
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                c_int,
                c_int,
                *mut c_void,
                *mut c_int,
                *mut *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Improbe")));
            let mut slot: *mut c_void = std::ptr::null_mut();
            let rc = f(
                source,
                tag,
                to_ptr(comm),
                flag,
                &mut slot,
                status_arg(lib, status),
            );
            if rc == 0 && *flag != 0 {
                *message = from_ptr(slot);
            }
            rc
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Mrecv(buf, count, datatype, MPI_Message *message, MPI_Status *status)`: the message
/// handle is in/out (the library sets it to `MPI_MESSAGE_NULL`).
pub unsafe fn MPI_Mrecv(
    buf: *mut c_void,
    count: c_int,
    datatype: MPI_Datatype,
    message: *mut MPI_Message,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F =
                unsafe extern "C" fn(*mut c_void, c_int, c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mrecv")));
            let mut slot: c_int = to_int(*message);
            let rc = f(
                buf,
                count,
                to_int(datatype),
                &mut slot,
                status_arg(lib, status),
            );
            *message = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(
                *mut c_void,
                c_int,
                *mut c_void,
                *mut *mut c_void,
                *mut c_void,
            ) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Mrecv")));
            let mut slot: *mut c_void = to_ptr(*message);
            let rc = f(
                buf,
                count,
                to_ptr(datatype),
                &mut slot,
                status_arg(lib, status),
            );
            *message = from_ptr(slot);
            rc
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Wait(MPI_Request *request, MPI_Status *status)`: the request is in/out (the library sets
/// it to `MPI_REQUEST_NULL` when a non-persistent request completes, MPI-4.1 section 3.7.3).
///
/// The status is read back when the call succeeded (`rc == 0`), like [`MPI_Recv`].
///
/// **The request is written back whatever `rc` is.** The pointer families pass the caller's
/// pointer through, so the caller sees whatever the library wrote, whatever `rc` is. The MPICH
/// arm hands the library a `c_int` slot that starts from the caller's handle and copies it back
/// unconditionally, which gives MPICH the same behaviour and changes nothing if the library left
/// the slot alone. This differs from `ho` and `hio` (copied only when `rc == 0`, #14): `ho`
/// starts at 0, so a failed call could publish a handle that was never written, while this slot
/// starts from the caller's own handle. What a library does to the request after a failed
/// completion is not defined by the standard, so no test asserts it: the `rc != 0` branch is
/// reasoned, not shown.
pub unsafe fn MPI_Wait(request: *mut MPI_Request, status: *mut MPI_Status) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Wait")));
            let mut slot: c_int = to_int(*request);
            let rc = f(&mut slot, status_arg(lib, status));
            *request = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Wait")));
            // The crate is 64-bit only (`types.rs`): `*mut usize` and `*mut *mut c_void` point at
            // the same 8 bytes.
            f(request as *mut *mut c_void, status_arg(lib, status))
        }
    };
    read_status(lib, status, rc);
    rc
}

/// `MPI_Test(MPI_Request *request, int *flag, MPI_Status *status)`.
///
/// The request is written back whatever `rc` is, as in [`MPI_Wait`] (parity with the pointer
/// families; the `rc != 0` branch is reasoned, not shown). The status is read back only when the
/// call succeeded and the request completed (`rc == 0 && *flag != 0`): with `*flag == 0` MPI
/// leaves the status undefined, so the caller's `MPI_Status` keeps its previous neutral fields.
pub unsafe fn MPI_Test(
    request: *mut MPI_Request,
    flag: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(*mut c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Test")));
            let mut slot: c_int = to_int(*request);
            let rc = f(&mut slot, flag, status_arg(lib, status));
            *request = from_int(slot);
            rc
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut *mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F = std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Test")));
            f(request as *mut *mut c_void, flag, status_arg(lib, status))
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Request_get_status(MPI_Request request, int *flag, MPI_Status *status)`: like
/// [`MPI_Test`], but the request is taken by value and is neither freed nor changed, so it stays
/// active and a later `MPI_Wait` or `MPI_Test` completes it. The status is read back only when
/// `rc == 0 && *flag != 0`.
pub unsafe fn MPI_Request_get_status(
    request: MPI_Request,
    flag: *mut c_int,
    status: *mut MPI_Status,
) -> c_int {
    let lib = loaded();
    let rc = match lib.family {
        Family::Mpich => {
            type F = unsafe extern "C" fn(c_int, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Request_get_status")));
            f(to_int(request), flag, status_arg(lib, status))
        }
        Family::OpenMpi | Family::StandardAbi => {
            type F = unsafe extern "C" fn(*mut c_void, *mut c_int, *mut c_void) -> c_int;
            static FN: OnceLock<usize> = OnceLock::new();
            let f: F =
                std::mem::transmute(*FN.get_or_init(|| resolve(lib, "MPI_Request_get_status")));
            f(to_ptr(request), flag, status_arg(lib, status))
        }
    };
    if rc == 0 && *flag != 0 {
        read_status(lib, status, rc);
    }
    rc
}

/// `MPI_Aint_add(base, disp)`: address arithmetic with wrapping semantics.
///
/// Hand-written rather than a thunk: Open MPI defines this as a C macro in `mpi.h`, so its
/// `libmpi` exports no such symbol. The result is the same in every family, so no library
/// call is made.
pub unsafe fn MPI_Aint_add(base: MPI_Aint, disp: MPI_Aint) -> MPI_Aint {
    base.wrapping_add(disp)
}

/// `MPI_Aint_diff(addr1, addr2)`: `addr1 - addr2` with wrapping semantics.
///
/// Hand-written for the same reason as [`MPI_Aint_add`]: a macro in Open MPI's `mpi.h`.
pub unsafe fn MPI_Aint_diff(addr1: MPI_Aint, addr2: MPI_Aint) -> MPI_Aint {
    addr1.wrapping_sub(addr2)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure Rust address arithmetic: no MPI library is loaded.
    #[test]
    fn aint_add_and_diff_follow_the_standard() {
        unsafe {
            assert_eq!(MPI_Aint_add(100, 28), 128);
            assert_eq!(MPI_Aint_add(100, -4), 96);
            assert_eq!(MPI_Aint_diff(128, 100), 28);
            assert_eq!(MPI_Aint_diff(100, 128), -28);
            // Wraps like unsigned address arithmetic instead of panicking.
            assert_eq!(MPI_Aint_add(MPI_Aint::MAX, 1), MPI_Aint::MIN);
            assert_eq!(MPI_Aint_diff(MPI_Aint::MIN, 1), MPI_Aint::MAX);
            assert_eq!(MPI_Aint_diff(MPI_Aint_add(40, 8), 40), 8);
        }
    }

    /// Each carried collective keeps the exact neutral signature its panic stub had, so
    /// rsmpi-rt's `ffi` calls compile unchanged. A compile-time check; nothing is called.
    #[test]
    fn carried_functions_keep_their_neutral_signatures() {
        let _: unsafe fn(MPI_Comm, c_int) -> c_int = MPI_Abort;
        let _: unsafe fn(c_int, c_int, *mut MPI_Datatype) -> c_int = MPI_Type_match_size;
        let _: unsafe fn(
            *const c_void,
            *mut c_void,
            c_int,
            MPI_Datatype,
            MPI_Op,
            MPI_Comm,
        ) -> c_int = MPI_Allreduce;
        let _: unsafe fn(*mut c_void, c_int, MPI_Datatype, c_int, MPI_Comm) -> c_int = MPI_Bcast;
        let _: unsafe fn(
            *const c_void,
            c_int,
            MPI_Datatype,
            *mut c_void,
            c_int,
            MPI_Datatype,
            MPI_Comm,
        ) -> c_int = MPI_Allgather;
        let _: unsafe fn(c_int, c_int, MPI_Comm, *mut c_int, *mut MPI_Status) -> c_int = MPI_Iprobe;
        let _: unsafe fn(
            c_int,
            c_int,
            MPI_Comm,
            *mut c_int,
            *mut MPI_Message,
            *mut MPI_Status,
        ) -> c_int = MPI_Improbe;
        let _: unsafe fn(*mut MPI_Request, *mut MPI_Status) -> c_int = MPI_Wait;
        let _: unsafe fn(*mut MPI_Request, *mut c_int, *mut MPI_Status) -> c_int = MPI_Test;
        let _: unsafe fn(MPI_Request, *mut c_int, *mut MPI_Status) -> c_int =
            MPI_Request_get_status;
        let _: unsafe fn(
            *const c_void,
            c_int,
            MPI_Datatype,
            c_int,
            c_int,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Isend;
        let _: unsafe fn(
            *const c_void,
            c_int,
            MPI_Datatype,
            c_int,
            c_int,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Issend;
        let _: unsafe fn(
            *mut c_void,
            c_int,
            MPI_Datatype,
            c_int,
            c_int,
            MPI_Comm,
            *mut MPI_Request,
        ) -> c_int = MPI_Irecv;
        let _: unsafe fn(
            *const c_void,
            *const c_int,
            *const c_int,
            MPI_Datatype,
            *mut c_void,
            *const c_int,
            *const c_int,
            MPI_Datatype,
            MPI_Comm,
        ) -> c_int = MPI_Alltoallv;
    }

    /// The out-handle thunks keep the neutral signature of their panic stubs, and the `ho` and
    /// `hio` kinds have the neutral type the `ffi` surface expects (`*mut MPI_Xxx`, which is
    /// `*mut usize`) and the family-specific types the library is called with.
    #[test]
    fn out_handle_kinds_have_the_expected_types() {
        let _: unsafe fn(MPI_Comm, *mut MPI_Group) -> c_int = MPI_Comm_group;
        let _: unsafe fn(MPI_Group, c_int, *const c_int, *mut MPI_Group) -> c_int = MPI_Group_incl;
        let _: unsafe fn(*mut MPI_Group) -> c_int = MPI_Group_free;
        let _: unsafe fn(*mut MPI_Info) -> c_int = MPI_Info_create;
        let _: unsafe fn(MPI_Info, *mut MPI_Info) -> c_int = MPI_Info_dup;
        let _: unsafe fn(*mut MPI_Info) -> c_int = MPI_Info_free;

        let _: neutral_ty!(ho) = std::ptr::null_mut::<MPI_Group>();
        let _: neutral_ty!(hio) = std::ptr::null_mut::<MPI_Info>();
        let _: int_ty!(ho) = std::ptr::null_mut::<c_int>();
        let _: int_ty!(hio) = std::ptr::null_mut::<c_int>();
        let _: ptr_ty!(ho) = std::ptr::null_mut::<*mut c_void>();
        let _: ptr_ty!(hio) = std::ptr::null_mut::<*mut c_void>();
        // The pointer families pass the caller's pointer through, so both must be 8 bytes wide.
        assert_eq!(
            std::mem::size_of::<usize>(),
            std::mem::size_of::<*mut c_void>()
        );
    }

    /// Every carried MPI-IO name keeps the neutral signature its panic stub had (so rsmpi-rt's
    /// `ffi` calls compile unchanged), and the file kinds `f` and `fp` have a pointer-width type
    /// in every family: `MPI_File` is never narrowed to a `c_int`, MPICH included. A
    /// compile-time check; nothing is called.
    #[test]
    fn mpi_io_thunks_keep_their_neutral_signatures() {
        let _: unsafe fn(MPI_Comm, *const c_char, c_int, MPI_Info, *mut MPI_File) -> c_int =
            MPI_File_open;
        let _: unsafe fn(*mut MPI_File) -> c_int = MPI_File_close;
        let _: unsafe fn(*const c_char, MPI_Info) -> c_int = MPI_File_delete;
        let _: unsafe fn(MPI_File, MPI_Offset) -> c_int = MPI_File_set_size;
        let _: unsafe fn(MPI_File, *mut MPI_Offset) -> c_int = MPI_File_get_size;
        let _: unsafe fn(MPI_File, MPI_Offset) -> c_int = MPI_File_preallocate;
        let _: unsafe fn(MPI_File, *mut c_int) -> c_int = MPI_File_get_amode;
        let _: unsafe fn(MPI_File, MPI_Offset, c_int) -> c_int = MPI_File_seek;
        let _: unsafe fn(MPI_File, *mut MPI_Offset) -> c_int = MPI_File_get_position;
        let _: unsafe fn(MPI_File, MPI_Offset, *mut MPI_Offset) -> c_int = MPI_File_get_byte_offset;
        let _: unsafe fn(
            MPI_File,
            MPI_Offset,
            MPI_Datatype,
            MPI_Datatype,
            *const c_char,
            MPI_Info,
        ) -> c_int = MPI_File_set_view;
        let _: unsafe fn(
            MPI_File,
            *mut MPI_Offset,
            *mut MPI_Datatype,
            *mut MPI_Datatype,
            *mut c_char,
        ) -> c_int = MPI_File_get_view;
        let _: unsafe fn(MPI_File, MPI_Datatype, *mut MPI_Aint) -> c_int = MPI_File_get_type_extent;
        let _: unsafe fn(MPI_File, c_int) -> c_int = MPI_File_set_atomicity;
        let _: unsafe fn(MPI_File, *mut c_int) -> c_int = MPI_File_get_atomicity;
        let _: unsafe fn(MPI_File) -> c_int = MPI_File_sync;
        let _: unsafe fn(MPI_File, *mut MPI_Group) -> c_int = MPI_File_get_group;
        let _: unsafe fn(MPI_File, *mut MPI_Info) -> c_int = MPI_File_get_info;
        let _: unsafe fn(MPI_File, MPI_Info) -> c_int = MPI_File_set_info;
        let _: unsafe fn(MPI_File, *mut MPI_Errhandler) -> c_int = MPI_File_get_errhandler;
        let _: unsafe fn(MPI_File, MPI_Errhandler) -> c_int = MPI_File_set_errhandler;

        let _: neutral_ty!(f) = 0usize;
        let _: neutral_ty!(fp) = std::ptr::null_mut::<MPI_File>();
        let _: int_ty!(f) = std::ptr::null_mut::<c_void>();
        let _: int_ty!(fp) = std::ptr::null_mut::<*mut c_void>();
        let _: ptr_ty!(f) = std::ptr::null_mut::<c_void>();
        let _: ptr_ty!(fp) = std::ptr::null_mut::<*mut c_void>();
        assert_eq!(
            std::mem::size_of::<int_ty!(f)>(),
            std::mem::size_of::<MPI_File>(),
            "an MPICH `MPI_File` is a pointer, not a 32-bit handle"
        );
        // A ROMIO heap address above 4 GiB (the #11 review finding) survives the conversion.
        let big: usize = 0x7f12_3456_7890;
        assert_eq!(from_ptr(to_ptr(big)), big);
    }

    /// The MPICH-arm prologue and epilogue of `ho` and `hio`, with a fake library result: a
    /// handle is copied to the caller only when `rc == 0`, a pure out is never read, an in/out
    /// starts from the caller's handle.
    #[test]
    fn out_handles_are_written_back_only_on_success() {
        let mut caller: usize = 0x1234;
        let p: *mut usize = &mut caller;

        // hio: the slot is seeded from the caller's handle.
        let mut hio = unsafe { int_pre!(p, hio) };
        assert_eq!(hio.1, 0x1234);
        hio.1 = 7; // the library "wrote" a new handle
        let failed: c_int = 5;
        unsafe {
            int_post!(lib, hio, hio, failed);
        };
        assert_eq!(
            caller, 0x1234,
            "a failed hio call leaves the caller's handle"
        );
        let ok: c_int = 0;
        unsafe {
            int_post!(lib, hio, hio, ok);
        };
        assert_eq!(caller, 7, "a successful hio call writes the slot back");

        // ho: the slot starts at zero and the caller's memory is not read (a null pointer is fine
        // until the epilogue writes).
        let null: *mut usize = std::ptr::null_mut();
        let ho = int_pre!(null, ho);
        assert_eq!(ho.1, 0);
        let mut caller: usize = 0x5678;
        let p: *mut usize = &mut caller;
        let mut ho = int_pre!(p, ho);
        ho.1 = 9;
        unsafe {
            int_post!(lib, ho, ho, failed);
        };
        assert_eq!(
            caller, 0x5678,
            "a failed ho call leaves the caller's handle"
        );
        unsafe {
            int_post!(lib, ho, ho, ok);
        };
        assert_eq!(caller, 9, "a successful ho call writes the slot");

        // The other kinds are unchanged by the prologue and the epilogue.
        let h = int_pre!(caller, h);
        assert_eq!(h, 9);
        int_post!(lib, h, h, failed);
    }
}

// The mechanical remainder of the `ffi` surface (handles, scalars and plain pointers only),
// generated by `gen/gen_stubs.py`.
include!("generated_thunks.rs");
