#!/usr/bin/env python3
"""Read original ELF symbols/source only; never call or change the driver."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from _elf64_reader import (
    DEFAULT_ANALYSIS_ROOT,
    find_nvidia_ko as _find_nvidia_ko,
    find_rm_object as _find_rm_object,
    load_elf64_symbols as _load_symbols,
    parse_elf64_sections as _parse_elf64,
)


def find_rm_object(explicit: Path | None = None) -> Path:
    return _find_rm_object(
        explicit,
        strict_explicit=True,
        strict_env=True,
        analysis_root=DEFAULT_ANALYSIS_ROOT,
    )


def find_nvidia_ko(explicit: Path | None = None) -> Path:
    return _find_nvidia_ko(explicit, strict_explicit=True, strict_env=True)


def symbol(path: Path, name: str) -> dict:
    raw = path.read_bytes()
    sections, by_name = _parse_elf64(raw)
    syms = _load_symbols(raw, sections, by_name['.symtab'])
    item = next((s for s in syms if s[0] == name), None)
    if item is None:
        raise SystemExit(f'symbol {name!r} not found in {path}')
    sec_name, sec_h = sections[item[1]]
    start, size = item[2], item[3]
    code = raw[sec_h[4] + start:sec_h[4] + start + size]
    relocations = []
    for _rname, rh in sections:
        sh_type = rh[1]
        if sh_type not in (4, 9):  # SHT_RELA (4), SHT_REL (9)
            continue
        if sections[rh[7]][0] != sec_name:
            continue
        rsyms = _load_symbols(raw, sections, rh[6])
        entsize = rh[9] or (24 if sh_type == 4 else 16)
        for i in range(rh[5] // entsize):
            if sh_type == 4:
                r_offset, r_info, r_addend = struct.unpack_from('<QQq', raw, rh[4] + i * entsize)
            else:
                r_offset, r_info = struct.unpack_from('<QQ', raw, rh[4] + i * entsize)
                r_addend = None
            if start <= r_offset < start + size:
                relocations.append({
                    'offset': r_offset - start,
                    'target': rsyms[r_info >> 32][0],
                    'addend': r_addend,
                })
    return {
        'path': str(path),
        'file_sha256': hashlib.sha256(raw).hexdigest(),
        'symbol': name,
        'section': sec_name,
        'offset': hex(start),
        'size': size,
        'bytes': code.hex(),
        'relocations': relocations,
    }


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rm-object', type=Path, default=None)
    parser.add_argument('--nvidia-ko', type=Path, default=None)
    args = parser.parse_args(argv)

    wrapper = symbol(find_rm_object(args.rm_object), '_nv036619rm')
    installed = symbol(find_nvidia_ko(args.nvidia_ko), 'os_is_vgx_hyper')
    if wrapper['size'] != 9 or not wrapper['bytes'].startswith('f30f1efae9'):
        raise SystemExit(f'unexpected _nv036619rm bytes: {wrapper["bytes"]}')
    if not any(row['target'] == 'os_is_vgx_hyper' for row in wrapper['relocations']):
        raise SystemExit('_nv036619rm does not relocate to os_is_vgx_hyper')
    if installed['bytes'] != 'e8000000005531c04889e55de900000000':
        raise SystemExit(f'unexpected os_is_vgx_hyper bytes: {installed["bytes"]}')
    if [r['target'] for r in installed['relocations']] != ['__fentry__', '__x86_return_thunk']:
        raise SystemExit(f'unexpected os_is_vgx_hyper relocations: {installed["relocations"]}')

    output = {
        'scope': 'Static ELF bytes and exact relocations; no loaded-driver execution',
        'fresh_REA': 'reports/timer-timeout-vgx-rea/_nv036619rm.rea.json',
        'original_RM_tail_forwarder': wrapper,
        'installed_Linux_false_implementation': installed,
    }
    out = ROOT / 'reports/timer-timeout-vgx-binary-evidence.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print('Original nine-byte RM tail-forwarder and installed constant-false Linux implementation verified.')


if __name__ == '__main__':
    main()
