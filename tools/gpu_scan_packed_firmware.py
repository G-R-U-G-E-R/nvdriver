#!/usr/bin/env python3
"""Bounded packed-descriptor scan; matches are candidates, not HAL selection."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import zlib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'tools') not in sys.path:
    sys.path.insert(0, str(ROOT / 'tools'))

from _elf64_reader import (
    find_rm_object as _find_rm_object,
    load_elf64_symbols as _load_elf64_symbols,
    parse_elf64_sections as parse_elf64,
)

EXPECTED_SHA256 = '5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b'
DEFAULT_ANALYSIS_ROOT = Path.home() / 'nvidia-driver/analysis-580.178.04'


def find_rm_object() -> Path:
    return _find_rm_object(analysis_root=DEFAULT_ANALYSIS_ROOT)


def load_symbols(raw: bytes, sections, sym_idx: int):
    return [(st_shndx, st_value) for _, st_shndx, st_value, _, _ in _load_elf64_symbols(raw, sections, sym_idx)]


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--firmware-dir', type=Path, default=Path('/lib/firmware/nvidia/gv100'))
    parser.add_argument('--dry-run', action='store_true', help='scan without writing output files')
    args = parser.parse_args(argv)

    rm_obj = find_rm_object()
    raw_elf = rm_obj.read_bytes()
    sha = hashlib.sha256(raw_elf).hexdigest()
    if sha != EXPECTED_SHA256:
        raise SystemExit(f'{rm_obj}: sha256 mismatch ({sha} != {EXPECTED_SHA256})')

    out = ROOT / 'analysis/firmware-candidates'
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
    files = (
        {str(p): p.read_bytes() for p in sorted(args.firmware_dir.rglob('*.bin'))}
        if args.firmware_dir.is_dir()
        else {}
    )

    sections, by_name = parse_elf64(raw_elf)
    syms = load_symbols(raw_elf, sections, by_name['.symtab'])
    ro = by_name['.rodata']
    ro_h = sections[ro][1]
    raw = raw_elf[ro_h[4]:ro_h[4] + ro_h[5]]

    rel_h = sections[by_name['.rela.rodata']][1]
    rel_entsize = rel_h[9] or 24
    records = []
    seen = set()
    candidates = 0
    for i in range(rel_h[5] // rel_entsize):
        offset, r_info, r_addend = struct.unpack_from('<QQq', raw_elf, rel_h[4] + i * rel_entsize)
        shndx, st_value = syms[r_info >> 32]
        if shndx != ro or offset < 8 or offset + 16 > len(raw):
            continue
        size, stored = struct.unpack_from('<II', raw, offset - 8)
        flags, reserved = struct.unpack_from('<II', raw, offset + 8)
        storage = st_value + r_addend
        if flags not in (1, 3, 11) or not (128 <= size <= 8 * 1024 * 1024) or not (8 < stored <= 8 * 1024 * 1024) or not (0 <= storage <= len(raw) - stored):
            continue
        key = (storage, size, stored)
        if key in seen:
            continue
        seen.add(key)
        candidates += 1
        compressed = raw[storage:storage + stored]
        try:
            decoder = zlib.decompressobj(-15)
            decoded = decoder.decompress(compressed, size + 1)
            if not decoder.eof or len(decoded) != size:
                continue
        except zlib.error:
            continue
        matches = []
        for name, value in files.items():
            where = value.find(decoded)
            if where >= 0:
                matches.append({'file': name, 'decoded_in_file': where, 'whole_decoded_bytes': size})
        name = f'{offset - 8 + 0x0111D660:x}'
        row = {
            'descriptor': hex(offset - 8 + 0x0111D660),
            'decoded_size': size,
            'stored_bytes': stored,
            'storage': hex(storage + 0x0111D660),
            'flags': flags,
            'word20': reserved,
            'decoded_sha256': hashlib.sha256(decoded).hexdigest(),
            'installed_whole_payload_matches': matches,
        }
        if matches and not args.dry_run:
            (out / (name + '.packed')).write_bytes(compressed)
            (out / (name + '.decoded')).write_bytes(decoded)
            row['packed_file'] = str(out / (name + '.packed'))
            row['decoded_file'] = str(out / (name + '.decoded'))
        records.append(row)

    if not args.dry_run:
        report_path = ROOT / 'reports/gpu-packed-firmware-candidates.json'
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(
                {
                    'artifact_sha256': sha,
                    'examined_candidates': candidates,
                    'valid_deflate_descriptors': len(records),
                    'records': records,
                    'runtime_hal_selection_proven': False,
                    'physical_gpu_access': False,
                },
                indent=2,
            )
            + '\n',
            encoding='utf-8',
        )
    print(json.dumps({'examined': candidates, 'valid': len(records), 'whole_match_descriptors': sum(bool(r['installed_whole_payload_matches']) for r in records)}))
    for row in records:
        if row['installed_whole_payload_matches']:
            print(row['descriptor'], row['decoded_size'], row['installed_whole_payload_matches'])


if __name__ == '__main__':
    main()
