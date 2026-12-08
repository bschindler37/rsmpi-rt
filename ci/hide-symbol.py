#!/usr/bin/env python3
"""Hide exported function names of an ELF64 little-endian shared library, in a copy.

Usage: ci/hide-symbol.py <in> <out> NAME...

For each NAME the single `.dynsym` entry with that name gets `st_name += 1`, so it now names
`NAME[1:]` (e.g. `MPI_Comm_get_name` -> `PI_Comm_get_name`). `.dynstr` is never edited, so a
`PMPI_NAME` that shares its string with `MPI_NAME` (tail merging) keeps its name. A `dlsym(NAME)`
on the copy still hashes into the right bucket, but the name comparison fails.

Exits non-zero with a message on anything unexpected, including a failed self-check:
  - NAME is not exactly one `.dynsym` entry, or that entry is not a defined symbol;
  - the new name is already a `.dynsym` name;
  - the new offset is outside `.dynstr`, or does not read back as NAME[1:];
  - `nm -D --defined-only <out>` still lists NAME, or does not list exactly the names of <in>
    minus the hidden ones plus their new names;
  - `PMPI_NAME` is defined in <in> but not in <out>.
"""
import shutil
import struct
import subprocess
import sys

SHT_DYNSYM = 11
SYM = struct.Struct("<IBBHQQ")  # st_name st_info st_other st_shndx st_value st_size
SHDR = struct.Struct("<IIQQQQIIQQ")


def die(msg):
    print(f"hide-symbol: {msg}", file=sys.stderr)
    sys.exit(1)


def nm_defined(path):
    """Set of defined dynamic symbol names, without any @version suffix."""
    try:
        out = subprocess.run(
            ["nm", "-D", "--defined-only", path],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        die(f"nm -D --defined-only {path} failed: {e}")
    names = set()
    for line in out.splitlines():
        fields = line.split()
        if len(fields) >= 3:
            names.add(fields[-1].split("@")[0])
    if not names:
        die(f"nm lists no defined dynamic symbol in {path}")
    return names


def cstr(data, off):
    end = data.index(b"\0", off)
    return data[off:end].decode("latin-1")


def main(argv):
    if len(argv) < 4:
        die("usage: hide-symbol.py <in> <out> NAME...")
    src, dst, hide = argv[1], argv[2], argv[3:]
    if len(set(hide)) != len(hide):
        die("a NAME is given twice")
    for name in hide:
        if len(name) < 2:
            die(f"NAME {name!r} is too short")

    with open(src, "rb") as f:
        data = bytearray(f.read())
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        die(f"{src} is not an ELF64 little-endian file")
    (e_shoff,) = struct.unpack_from("<Q", data, 0x28)
    e_shentsize, e_shnum = struct.unpack_from("<HH", data, 0x3A)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize != SHDR.size:
        die("no usable section header table")
    sections = [
        SHDR.unpack_from(data, e_shoff + i * e_shentsize) for i in range(e_shnum)
    ]
    dynsyms = [s for s in sections if s[1] == SHT_DYNSYM]
    if len(dynsyms) != 1:
        die(f"expected exactly one .dynsym section, found {len(dynsyms)}")
    _, _, _, _, symoff, symsize, link, _, _, entsize = dynsyms[0]
    if entsize != SYM.size or symsize % entsize != 0 or link >= e_shnum:
        die("malformed .dynsym section header")
    stroff, strsize = sections[link][4], sections[link][5]
    strtab = bytes(data[stroff : stroff + strsize])

    entries = []  # (file offset, st_name, shndx, name)
    for i in range(symsize // entsize):
        off = symoff + i * entsize
        st_name, _, _, shndx, _, _ = SYM.unpack_from(data, off)
        if st_name >= strsize:
            die(f"symbol {i}: st_name {st_name} outside .dynstr")
        entries.append((off, st_name, shndx, cstr(strtab, st_name)))
    all_names = {e[3] for e in entries}

    before = nm_defined(src)
    pmpi_defined = {n for n in hide if "P" + n in before}

    for name in hide:
        hits = [e for e in entries if e[3] == name]
        if len(hits) != 1:
            die(f"{name}: {len(hits)} .dynsym entries with that name, expected exactly one")
        off, st_name, shndx, _ = hits[0]
        if shndx == 0:
            die(f"{name}: the entry is undefined (an import), not an export")
        new_name = name[1:]
        if new_name in all_names:
            die(f"{name}: the new name {new_name} is already a .dynsym name")
        new_off = st_name + 1
        if new_off >= strsize:
            die(f"{name}: the new offset {new_off} is outside .dynstr ({strsize} bytes)")
        if cstr(strtab, new_off) != new_name:
            die(f"{name}: offset {new_off} reads back as {cstr(strtab, new_off)!r}, not {new_name!r}")
        struct.pack_into("<I", data, off, new_off)

    with open(dst, "wb") as f:
        f.write(data)
    shutil.copymode(src, dst)

    after = nm_defined(dst)
    for name in hide:
        if name in after:
            die(f"nm still lists {name} in {dst}")
    expected = (before - set(hide)) | {n[1:] for n in hide}
    if after != expected:
        die(
            "nm of the copy is not the original minus the hidden names plus their new names: "
            f"missing {sorted(expected - after)}, extra {sorted(after - expected)}"
        )
    for name in pmpi_defined:
        if "P" + name not in after:
            die(f"P{name} was defined in {src} and is not in {dst}")
    print(
        f"hide-symbol: {dst}: hid {' '.join(hide)} "
        f"(PMPI kept: {' '.join('P' + n for n in sorted(pmpi_defined)) or 'none present'})"
    )


if __name__ == "__main__":
    main(sys.argv)
