#!/usr/bin/env python3
"""Read-only installed580 OS timer/queue relocation evidence, no execution."""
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
    find_nvidia_ko as _find_nvidia_ko,
    load_elf64_symbols as _load_symbols,
    parse_elf64_sections as _parse_elf64,
)

WANTED = [
    'nv_create_nano_timer',
    'nv_start_nano_timer',
    'nv_cancel_nano_timer',
    'nv_jiffy_timer_callback_typed_data',
    'nv_nano_timer_callback_typed_data',
    'nvidia_nano_timer_callback',
    'os_queue_work_item',
    'os_execute_work_item',
]


def find_nvidia_ko(explicit: Path | None = None) -> Path:
    return _find_nvidia_ko(explicit, strict_explicit=True, strict_env=True)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nvidia-ko', type=Path, default=None)
    args = parser.parse_args(argv)

    module_path = find_nvidia_ko(args.nvidia_ko)
    raw = module_path.read_bytes()
    sections, by_name = _parse_elf64(raw)
    ss = _load_symbols(raw, sections, by_name['.symtab'])
    defs = {s[0]: s for s in ss if s[1] != 0}
    ti = by_name['.text']
    text_h = sections[ti][1]
    text = raw[text_h[4]:text_h[4] + text_h[5]]
    wanted_set = set(WANTED)
    byoff: dict[int, list[str]] = {}
    for s in ss:
        if s[1] == ti and s[4] == 2:  # STT_FUNC = 2
            byoff.setdefault(s[2], []).append(s[0])

    records = {name: {'present': name in defs, 'references': []} for name in WANTED}
    for name in WANTED:
        if name in defs:
            s = defs[name]
            if s[1] != ti:
                sec_name = sections[s[1]][0] if 0 <= s[1] < len(sections) else str(s[1])
                raise SystemExit(
                    f'symbol {name!r} is in section {sec_name!r}, expected .text'
                )
            records[name].update(
                module_text_offset=hex(s[2]),
                bytes=s[3],
                prefix16=text[s[2]:s[2] + 16].hex(),
            )

    if '.rela.text' in by_name:
        rel_h = sections[by_name['.rela.text']][1]
        rel_entsize = rel_h[9] or 24
        for i in range(rel_h[5] // rel_entsize):
            off, r_info, r_addend = struct.unpack_from('<QQq', raw, rel_h[4] + i * rel_entsize)
            r_sym = r_info >> 32
            r_type = r_info & 0xFFFFFFFF
            owners = [
                name for name in WANTED
                if name in defs and defs[name][1] == ti and defs[name][2] <= off < defs[name][2] + defs[name][3]
            ]
            if not owners:
                continue
            s = ss[r_sym]
            target = s[0]
            if s[1] == ti and s[4] != 2:
                at = s[2] + r_addend + (4 if r_type in (2, 4) else 0)
                names = byoff.get(at)
                if names:
                    target = next((n for n in names if n in wanted_set), names[0])
                else:
                    target = 'text+' + hex(at)
            for name in owners:
                records[name]['references'].append({
                    'offset': hex(off - defs[name][2]),
                    'type': r_type,
                    'target': target,
                    'addend': r_addend,
                })

    module_version = None
    if '.modinfo' in by_name:
        mi_h = sections[by_name['.modinfo']][1]
        for entry in raw[mi_h[4]:mi_h[4] + mi_h[5]].split(b'\x00'):
            if entry.startswith(b'version='):
                module_version = entry[8:].decode('utf-8', errors='replace')
                break
    version_tag = (
        'Installed580'
        if module_version and module_version.startswith('580.')
        else f'Installed({module_version or "unknown"})'
    )

    jiffy_branch_confirmed = (
        records['nv_jiffy_timer_callback_typed_data']['present']
        and any(
            r['target'] == 'nv_jiffy_timer_callback_typed_data'
            for r in records['nv_create_nano_timer']['references']
        )
    )
    rm_work_queue_confirmed = (
        records['os_queue_work_item']['present']
        and records['os_execute_work_item']['present']
        and any(
            r['target'] == 'os_execute_work_item'
            for r in records['os_queue_work_item']['references']
        )
    )
    present_names = [name for name in WANTED if records[name]['present']]
    if jiffy_branch_confirmed and rm_work_queue_confirmed:
        claim = (
            f'{version_tag} relocation evidence confirms jiffy timer branch and RM work-queue '
            'path; static relocation facts only, not live callback execution.'
        )
    else:
        claim = (
            f'{version_tag} relocation evidence incomplete '
            f'(jiffy_branch_confirmed={jiffy_branch_confirmed}, '
            f'rm_work_queue_confirmed={rm_work_queue_confirmed}, '
            f'present={len(present_names)}/{len(WANTED)}); '
            'static relocation facts only, not live callback execution.'
        )

    report = {
        'read_only': True,
        'installed_module': str(module_path),
        'installed_module_version': module_version,
        'installed_module_sha256': hashlib.sha256(raw).hexdigest(),
        'functions': records,
        'jiffy_branch_confirmed': jiffy_branch_confirmed,
        'rm_work_queue_confirmed': rm_work_queue_confirmed,
        'claim': claim,
        'tracing_changed': False,
    }
    out = ROOT / 'reports/timer-alarm-context-os-evidence.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for name, v in records.items():
        print(name, v['present'], [x['target'] for x in v['references']])


if __name__ == '__main__':
    main()
