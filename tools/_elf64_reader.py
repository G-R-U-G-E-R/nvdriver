"""Minimal stdlib ELF64 relocatable-object reader and portable 580.178.04 discovery.

Provides section data, `.symtab` symbols, and `.rela.*` relocations without
requiring optional third-party `pyelftools`.
"""
import hashlib
import os
from pathlib import Path
import platform
import struct

EXPECTED_RM_OBJECT_SHA256 = (
    '5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b'
)
DEFAULT_ANALYSIS_ROOT = Path('/home/geodd/nvidia-driver/analysis-580.178.04')

PN_XNUM = 0xFFFF
PT_LOAD = 1
SHN_LORESERVE = 0xFF00
SHN_XINDEX = 0xFFFF
SHT_NULL = 0
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_NOBITS = 8
SHT_DYNSYM = 11
SHT_SYMTAB_SHNDX = 18
STT_OBJECT = 1
STT_FUNC = 2


def _seed_candidates(
    explicit: Path | None,
    *,
    explicit_flag: str,
    strict_explicit: bool,
    env_var: str,
    strict_env: bool,
) -> tuple[Path | None, list[Path]]:
    """Apply shared explicit/env path resolution policy before appending fallback candidates."""
    candidates: list[Path] = []
    if explicit is not None:
        if strict_explicit:
            if explicit.is_file():
                return explicit, candidates
            raise SystemExit(f'Explicit {explicit_flag} not found: {explicit}')
        if strict_env and explicit.is_file():
            return explicit, candidates
        candidates.append(explicit)
    env_val = os.environ.get(env_var)
    if env_val:
        env_path = Path(env_val)
        if strict_env:
            if env_path.is_file():
                return env_path, candidates
            raise SystemExit(f'{env_var} not found: {env_path}')
        candidates.append(env_path)
    return None, candidates


def find_rm_object(
    explicit: Path | None = None,
    *,
    strict_explicit: bool = False,
    strict_env: bool = False,
    analysis_root: Path | None = None,
) -> Path:
    resolved, candidates = _seed_candidates(
        explicit,
        explicit_flag='--rm-object',
        strict_explicit=strict_explicit,
        env_var='NV_RS_RM_OBJECT',
        strict_env=strict_env,
    )
    if resolved is not None:
        return resolved
    env_ksrc = os.environ.get('NV_RS_KERNEL_SRC')
    if env_ksrc:
        base = Path(env_ksrc)
        candidates.extend([base / 'nvidia/nv-kernel.o_binary', base])
    default_root = DEFAULT_ANALYSIS_ROOT if analysis_root is None else analysis_root
    analysis = Path(os.environ.get('NV_RS_ANALYSIS_ROOT', str(default_root)))
    candidates.append(analysis / 'extracted/kernel/nvidia/nv-kernel.o_binary')
    candidates.extend([
        Path('/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary'),
        Path('/usr/src/nvidia-srv-580.178.04/nvidia/nv-kernel.o_binary'),
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        'Cannot find 580.178.04 nv-kernel.o_binary. '
        'Set NV_RS_RM_OBJECT, NV_RS_KERNEL_SRC, or NV_RS_ANALYSIS_ROOT.'
    )


def find_nvidia_ko(
    explicit: Path | None = None,
    *,
    strict_explicit: bool = True,
    strict_env: bool = False,
) -> Path:
    resolved, candidates = _seed_candidates(
        explicit,
        explicit_flag='--nvidia-ko',
        strict_explicit=strict_explicit,
        env_var='NV_RS_NVIDIA_KO',
        strict_env=strict_env,
    )
    if resolved is not None:
        return resolved
    release = platform.release()
    candidates.extend([
        Path(f'/lib/modules/{release}/updates/dkms/nvidia.ko'),
        Path('/lib/modules/5.15.0-202-generic/updates/dkms/nvidia.ko'),
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise SystemExit('Cannot find installed nvidia.ko; set NV_RS_NVIDIA_KO or pass --nvidia-ko')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify_rm_object_sha256(path: Path, expected: str = EXPECTED_RM_OBJECT_SHA256) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise SystemExit(f'{path}: sha256 mismatch ({actual} != {expected})')
    return actual


def parse_elf64_sections(
    raw: bytes,
) -> tuple[list[tuple[str, tuple[int, ...]]], dict[str, int]]:
    """Parse ELF64 little-endian section headers into ``([(name, shdr)], by_name)``."""
    if len(raw) < 64 or raw[:4] != b'\x7fELF' or raw[4] != 2 or raw[5] != 1:
        raise SystemExit('input is not a valid 64-bit little-endian ELF file')
    e_shoff, = struct.unpack_from('<Q', raw, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', raw, 58)
    if e_shoff == 0 or e_shentsize < 64:
        raise SystemExit('ELF section header table is missing or malformed')
    if e_shoff + e_shentsize > len(raw):
        raise SystemExit('ELF section header 0 exceeds file size')

    sh0 = struct.unpack_from('<IIQQQQIIQQ', raw, e_shoff)
    if e_shnum == 0:
        e_shnum = sh0[5]  # sh_size
    if e_shstrndx == SHN_XINDEX:
        e_shstrndx = sh0[6]  # sh_link
    if e_shnum == 0 or e_shstrndx >= e_shnum:
        raise SystemExit('ELF section header count/shstrndx is invalid')
    if e_shoff + e_shentsize * e_shnum > len(raw):
        raise SystemExit('ELF section header table exceeds file size')

    headers = [
        struct.unpack_from('<IIQQQQIIQQ', raw, e_shoff + idx * e_shentsize)
        for idx in range(e_shnum)
    ]
    str_off, str_size = headers[e_shstrndx][4], headers[e_shstrndx][5]
    if str_off + str_size > len(raw):
        raise SystemExit('ELF section string table exceeds file size')
    shstrtab = raw[str_off:str_off + str_size]

    sections: list[tuple[str, tuple[int, ...]]] = []
    by_name: dict[str, int] = {}
    for idx, hdr in enumerate(headers):
        sh_name, sh_type, _, _, sh_offset, sh_size, _, _, _, _ = hdr
        nul = shstrtab.find(b'\x00', sh_name)
        name = shstrtab[sh_name:nul if nul != -1 else len(shstrtab)].decode('utf-8', errors='replace')
        if sh_type != SHT_NOBITS and sh_offset + sh_size > len(raw):
            raise SystemExit(f'ELF section {name!r} exceeds file size')
        sections.append((name, hdr))
        by_name[name] = idx
    return sections, by_name


def load_elf64_symbols(
    raw: bytes,
    sections: list[tuple[str, tuple[int, ...]]],
    sym_idx: int,
) -> list[tuple[str, int, int, int, int]]:
    """Load ELF64 symbols as ``(name, st_shndx, st_value, st_size, st_type)`` with bounds checks.

    Intentionally fails closed with ``SystemExit`` if ``sym_idx`` is not
    ``SHT_SYMTAB``/``SHT_DYNSYM``, if its ``sh_entsize`` is not 24, if the linked
    string table is not ``SHT_STRTAB``, if ``SHT_SYMTAB_SHNDX`` is duplicated, has
    ``sh_entsize != 4``, or does not match the symbol count, if an ordinary
    ``st_shndx`` (< ``SHN_LORESERVE``) is out of range, if a symbol uses
    ``SHN_XINDEX`` without a valid non-zero in-range section entry, or if a
    non-zero ``st_name`` is outside the linked string table or lacks a NUL
    terminator (per ELF gABI, ``st_name == 0`` always yields ``""``, even when
    the string table is empty).
    """
    if not (0 <= sym_idx < len(sections)):
        raise SystemExit(f'ELF symbol section index out of range: {sym_idx}')
    _, sym_h = sections[sym_idx]
    if sym_h[1] not in (SHT_SYMTAB, SHT_DYNSYM):
        raise SystemExit(f'ELF symbol table section {sym_idx} is not SHT_SYMTAB/SHT_DYNSYM (type {sym_h[1]})')
    sym_off, sym_size, str_idx, entsize = sym_h[4], sym_h[5], sym_h[6], sym_h[9]
    if entsize != 24 or sym_size < 0 or sym_size % 24 != 0:
        raise SystemExit('ELF .symtab has unexpected entry size')
    if sym_off < 0 or sym_off + sym_size > len(raw):
        raise SystemExit('ELF .symtab exceeds file size')
    if not (0 <= str_idx < len(sections)):
        raise SystemExit(f'ELF string table section index out of range: {str_idx}')
    str_h = sections[str_idx][1]
    if str_h[1] != SHT_STRTAB:
        raise SystemExit(f'ELF linked string table section {str_idx} is not SHT_STRTAB (type {str_h[1]})')
    str_off, str_size = str_h[4], str_h[5]
    if str_off < 0 or str_size < 0 or str_off + str_size > len(raw):
        raise SystemExit('ELF string table exceeds file size')
    strtab = raw[str_off:str_off + str_size]

    sym_count = sym_size // 24
    ext: tuple[int, ...] | None = None
    for _, sh in sections:
        if sh[1] == SHT_SYMTAB_SHNDX and sh[6] == sym_idx:
            if ext is not None:
                raise SystemExit(f'ELF has duplicate SHT_SYMTAB_SHNDX sections for symbol table {sym_idx}')
            ext_off, ext_size, ext_entsize = sh[4], sh[5], sh[9]
            if ext_entsize != 4 or ext_size < 0 or ext_size % 4 != 0:
                raise SystemExit('ELF SHT_SYMTAB_SHNDX has unexpected entry size')
            if ext_off < 0 or ext_off + ext_size > len(raw):
                raise SystemExit('ELF SHT_SYMTAB_SHNDX exceeds file size')
            if ext_size // 4 != sym_count:
                raise SystemExit(
                    f'ELF SHT_SYMTAB_SHNDX entry count ({ext_size // 4}) does not match symbol table ({sym_count})'
                )
            ext = struct.unpack_from(f'<{sym_count}I', raw, ext_off)

    syms: list[tuple[str, int, int, int, int]] = []
    for i in range(sym_count):
        st_name, st_info, _st_other, st_shndx, st_value, st_size = struct.unpack_from(
            '<IBBHQQ', raw, sym_off + i * 24
        )
        if st_shndx == SHN_XINDEX:
            if ext is None:
                raise SystemExit(f'ELF symbol {i} uses SHN_XINDEX without a matching SHT_SYMTAB_SHNDX entry')
            st_shndx = ext[i]
            if st_shndx == 0 or st_shndx >= len(sections):
                raise SystemExit(f'ELF symbol {i} resolved SHN_XINDEX section index out of range: {st_shndx}')
        elif st_shndx < SHN_LORESERVE and st_shndx >= len(sections):
            raise SystemExit(f'ELF symbol {i} section index out of range: {st_shndx}')
        if st_name == 0:
            name = ''
        else:
            if st_name >= len(strtab):
                raise SystemExit(f'ELF symbol {i} name offset out of range: {st_name}')
            nul = strtab.find(b'\x00', st_name)
            if nul == -1:
                raise SystemExit(f'ELF symbol {i} name is not NUL-terminated')
            name = strtab[st_name:nul].decode('utf-8', errors='replace')
        syms.append((name, st_shndx, st_value, st_size, st_info & 0xF))
    return syms


def load_elf64_pt_load_segments(stream) -> list[tuple[int, int, int]]:
    """Read PT_LOAD ``(p_vaddr, p_offset, p_filesz)`` tuples from an ELF64 stream.

    Intentionally fails closed with ``SystemExit`` on invalid program/section header
    offsets, ``PN_XNUM`` without a valid section header 0, truncated program-header
    entries, ``p_filesz > p_memsz``, or 64-bit segment range overflow rather than
    silently returning partial or malformed segments.
    """
    ehdr = stream.read(64)
    if len(ehdr) < 64 or ehdr[:4] != b'\x7fELF' or ehdr[4] != 2 or ehdr[5] != 1:
        raise SystemExit('kcore is not a valid 64-bit little-endian ELF file')
    e_phoff, e_shoff = struct.unpack_from('<QQ', ehdr, 32)
    e_phentsize, e_phnum, e_shentsize = struct.unpack_from('<HHH', ehdr, 54)
    if e_phoff == 0 or e_phnum == 0:
        raise SystemExit('kcore has no program headers')
    if e_phoff < 64 or e_phentsize < 56:
        raise SystemExit('kcore program header table is malformed')
    if e_phnum == PN_XNUM:
        if e_shoff < 64 or e_shentsize < 64:
            raise SystemExit('kcore uses PN_XNUM without a valid section header 0')
        try:
            stream.seek(e_shoff)
            sh0_raw = stream.read(64)
        except (OverflowError, OSError) as exc:
            raise SystemExit(f'kcore section header offset is invalid: {e_shoff}') from exc
        if len(sh0_raw) < 64:
            raise SystemExit('kcore section header 0 is truncated')
        sh0 = struct.unpack_from('<IIQQQQIIQQ', sh0_raw, 0)
        if sh0[1] != SHT_NULL:
            raise SystemExit(f'kcore section header 0 is not SHT_NULL (type {sh0[1]})')
        e_phnum = sh0[7]
        if e_phnum == 0:
            raise SystemExit('kcore has no program headers')
    segments: list[tuple[int, int, int]] = []
    try:
        stream.seek(e_phoff)
    except (OverflowError, OSError) as exc:
        raise SystemExit(f'kcore program header offset is invalid: {e_phoff}') from exc
    for _ in range(e_phnum):
        try:
            ph = stream.read(e_phentsize)
        except (OverflowError, OSError) as exc:
            raise SystemExit(f'kcore program header offset is invalid: {e_phoff}') from exc
        if len(ph) < e_phentsize:
            raise SystemExit('kcore program header table is truncated')
        p_type, _p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_align = struct.unpack_from(
            '<IIQQQQQQ', ph, 0
        )
        if p_type == PT_LOAD:
            if p_filesz > p_memsz:
                raise SystemExit(f'kcore PT_LOAD segment has p_filesz ({p_filesz}) > p_memsz ({p_memsz})')
            if p_vaddr + p_memsz > (1 << 64) or p_offset + p_filesz > (1 << 64):
                raise SystemExit('kcore PT_LOAD segment range overflows 64-bit address space')
            segments.append((p_vaddr, p_offset, p_filesz))
    return segments


class Elf64Relocatable:
    """Pure-stdlib ELF64 little-endian section/symtab/rela reader."""

    def __init__(self, raw: bytes):
        parsed_sections, by_name = parse_elf64_sections(raw)
        self._raw = raw
        self.sections: list[dict] = []
        self._by_name: dict[str, int] = by_name
        for idx, (name, hdr) in enumerate(parsed_sections):
            (
                _sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size,
                sh_link, sh_info, sh_addralign, sh_entsize,
            ) = hdr
            self.sections.append({
                'index': idx,
                'name': name,
                'sh_type': sh_type,
                'sh_flags': sh_flags,
                'sh_addr': sh_addr,
                'sh_offset': sh_offset,
                'sh_size': sh_size,
                'sh_link': sh_link,
                'sh_info': sh_info,
                'sh_addralign': sh_addralign,
                'sh_entsize': sh_entsize,
            })

    @classmethod
    def from_path(cls, path: Path) -> 'Elf64Relocatable':
        return cls(path.read_bytes())

    def section_index(self, name: str) -> int:
        if name not in self._by_name:
            raise SystemExit(f'ELF missing required section {name!r}')
        return self._by_name[name]

    def has_section(self, name: str) -> bool:
        return name in self._by_name

    def section_name(self, index: int) -> str:
        if not (0 <= index < len(self.sections)):
            raise SystemExit(f'ELF section index out of range: {index}')
        return self.sections[index]['name']

    def section_data(self, index_or_name: int | str) -> bytes:
        idx = self.section_index(index_or_name) if isinstance(index_or_name, str) else index_or_name
        sec = self.sections[idx]
        if sec['sh_type'] == SHT_NOBITS:
            return b''
        off, size = sec['sh_offset'], sec['sh_size']
        return self._raw[off:off + size]

    def symbols(self) -> list[dict]:
        sym_idx = self.section_index('.symtab')
        sym_sec = self.sections[sym_idx]
        entsize = sym_sec['sh_entsize'] or 24
        if entsize < 24 or sym_sec['sh_size'] % entsize != 0:
            raise SystemExit('ELF .symtab has unexpected entry size')
        str_idx = sym_sec['sh_link']
        strtab = self.section_data(str_idx)

        shndx_ext: list[int] | None = None
        for sec in self.sections:
            if sec['sh_type'] == SHT_SYMTAB_SHNDX and sec['sh_link'] == sym_idx:
                ext_data = self.section_data(sec['index'])
                count = len(ext_data) // 4
                shndx_ext = list(struct.unpack_from(f'<{count}I', ext_data, 0))
                break

        raw_sym = self.section_data(sym_idx)
        count = sym_sec['sh_size'] // entsize
        out: list[dict] = []
        for i in range(count):
            st_name, st_info, st_other, st_shndx, st_value, st_size = struct.unpack_from(
                '<IBBHQQ', raw_sym, i * entsize
            )
            if st_shndx == SHN_XINDEX and shndx_ext is not None and i < len(shndx_ext):
                st_shndx = shndx_ext[i]
            nul = strtab.find(b'\x00', st_name)
            name = strtab[st_name:nul if nul != -1 else len(strtab)].decode('utf-8', errors='replace')
            out.append({
                'name': name,
                'st_type': st_info & 0xF,
                'st_bind': st_info >> 4,
                'st_other': st_other,
                'st_shndx': st_shndx,
                'st_value': st_value,
                'st_size': st_size,
            })
        return out

    def relocations(self, section_name: str) -> list[tuple[int, int, int, int]]:
        """Return list of (r_offset, r_sym, r_type, r_addend) for a .rela.* section."""
        sec = self.sections[self.section_index(section_name)]
        entsize = sec['sh_entsize'] or 24
        if entsize < 24 or sec['sh_size'] % entsize != 0:
            raise SystemExit(f'ELF {section_name} has unexpected entry size')
        raw_rel = self.section_data(sec['index'])
        count = sec['sh_size'] // entsize
        out: list[tuple[int, int, int, int]] = []
        for i in range(count):
            r_offset, r_info, r_addend = struct.unpack_from('<QQq', raw_rel, i * entsize)
            out.append((r_offset, r_info >> 32, r_info & 0xFFFFFFFF, r_addend))
        return out
