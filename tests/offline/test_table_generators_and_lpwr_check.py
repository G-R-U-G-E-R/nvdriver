#!/usr/bin/env python3
"""Offline tests for generate_rmapi_tables, generate_pf_board_ids,
generate_engine_discovery_tables, gpu_generate_legacy_hal_data,
gpu_check_lpwr108, and gpu_error_policy_table.
"""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


class TableGeneratorsAndLpwrCheckTest(unittest.TestCase):
    def test_all_six_scripts_are_import_safe(self):
        for rel in (
            "tools/generate_rmapi_tables.py",
            "tools/generate_pf_board_ids.py",
            "tools/generate_engine_discovery_tables.py",
            "tools/gpu_generate_legacy_hal_data.py",
            "tools/gpu_check_lpwr108.py",
            "tools/gpu_error_policy_table.py",
        ):
            mod = _load(Path(rel).stem, rel)
            self.assertTrue(callable(mod.main))

    def test_generate_rmapi_tables_check_fails_under_O_and_rejects_bad_cli(self):
        mod = _load("generate_rmapi_tables", "tools/generate_rmapi_tables.py")
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                mod.main(["--bogus"])
            self.assertEqual(ctx.exception.code, 2)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            dossier = t / "dossier.json"
            dossier.write_text(
                json.dumps({
                    "class_defs": [{"name": "Obj", "classId": 0x1, "ancestors": []}],
                    "methods": [[0x101, "_nv000001rm", 0, 0, 4, "Obj", "m"]],
                }),
                encoding="utf-8",
            )
            target = t / "control_table.rs"
            target.write_text("// stale\n", encoding="utf-8")
            with mock.patch.object(mod, "DOSSIER", dossier), mock.patch.object(mod, "TARGET", target):
                with self.assertRaisesRegex(SystemExit, "stale"):
                    mod.main(["--check"])
                with contextlib.redirect_stdout(io.StringIO()):
                    mod.main([])
                with contextlib.redirect_stdout(io.StringIO()):
                    mod.main(["--check"])

    def test_rmapi_supplement_preserves_existing_memory_controls(self):
        mod = _load("generate_rmapi_tables", "tools/generate_rmapi_tables.py")
        data = json.loads(mod.DOSSIER.read_text(encoding="utf-8"))
        text, count, _ = mod.render_table(data, mod.SUPPLEMENTAL_METHODS)
        self.assertEqual(text, mod.TARGET.read_text(encoding="utf-8"))
        self.assertGreaterEqual(count, len(data["methods"]))
        self.assertIn("m(0x4789f2, 0x410110, 0x10208, 0, 16, 43653)", text)
        self.assertIn("m(0x4789f2, 0x410118, 0x8, 0, 8, 43651)", text)

    def test_rmapi_supplement_deduplicates_identical_and_rejects_conflicting_rows(self):
        mod = _load("generate_rmapi_tables", "tools/generate_rmapi_tables.py")
        row = (1, 0x101, 8, 0, 4, 1)
        data = {
            "class_defs": [{"name": "Obj", "classId": 1, "ancestors": []}],
            "methods": [[0x101, "_nv000001rm", 8, 0, 4, "Obj", "m"]],
        }
        self.assertEqual(mod.render_table(data, (row,)), mod.render_table(data))
        with self.assertRaisesRegex(ValueError, "conflicting supplemental"):
            mod.render_table(data, ((1, 0x101, 8, 0, 8, 1),))

    def test_find_rm_object_and_sha256_mismatch_under_O(self):
        for rel in (
            "tools/generate_pf_board_ids.py",
            "tools/generate_engine_discovery_tables.py",
            "tools/gpu_generate_legacy_hal_data.py",
            "tools/gpu_check_lpwr108.py",
            "tools/gpu_error_policy_table.py",
        ):
            mod = _load(Path(rel).stem, rel)
            with tempfile.TemporaryDirectory() as tmp:
                fake = Path(tmp) / "nv-kernel.o_binary"
                fake.write_bytes(b"corrupt")
                with mock.patch.dict(os.environ, {"NV_RS_RM_OBJECT": str(fake)}, clear=True):
                    self.assertEqual(mod.find_rm_object(), fake)
                    with self.assertRaisesRegex(SystemExit, "sha256 mismatch"):
                        mod.main(["--check"])

    def test_generate_pf_board_ids_portable_rustfmt_resolution(self):
        mod = _load("generate_pf_board_ids", "tools/generate_pf_board_ids.py")
        with mock.patch.dict(os.environ, {"RUSTFMT": "/custom/rustfmt"}, clear=True):
            self.assertEqual(mod.find_rustfmt(), "/custom/rustfmt")
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "bin/rustfmt"
            fake.parent.mkdir(parents=True)
            fake.write_text("", encoding="utf-8")
            with (
                mock.patch.dict(os.environ, {"CARGO_HOME": tmp}, clear=True),
                mock.patch.object(shutil, "which", return_value=None),
            ):
                self.assertEqual(mod.find_rustfmt(), str(fake))

    def test_eight_scripts_share_elf64_reader_helpers(self):
        import struct
        import sys

        with mock.patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            import _elf64_reader as reader

        for rel in (
            "tools/generate_engine_discovery_tables.py",
            "tools/generate_pf_board_ids.py",
            "tools/gpu_check_lpwr108.py",
            "tools/gpu_error_policy_table.py",
            "tools/gpu_generate_legacy_hal_data.py",
            "tools/gpu_generate_gv100.py",
            "tools/gpu_generate_clock_object_metadata.py",
            "tools/gpu_generate_register_policy_oracle.py",
        ):
            mod = _load(Path(rel).stem, rel)
            with self.subTest(script=rel):
                self.assertIs(mod.parse_elf64, reader.parse_elf64_sections)
                if rel in (
                    "tools/gpu_generate_clock_object_metadata.py",
                    "tools/gpu_generate_register_policy_oracle.py",
                ):
                    with tempfile.TemporaryDirectory() as tmp:
                        t = Path(tmp)
                        fallback = t / "nvidia/nv-kernel.o_binary"
                        fallback.parent.mkdir(parents=True)
                        fallback.write_bytes(b"ok")
                        with mock.patch.dict(
                            os.environ,
                            {"NV_RS_RM_OBJECT": str(t / "missing.o"), "NV_RS_KERNEL_SRC": str(t)},
                            clear=True,
                        ):
                            with self.assertRaisesRegex(SystemExit, "NV_RS_RM_OBJECT not found"):
                                mod.find_rm_object()
                elif rel == "tools/gpu_generate_gv100.py":
                    with tempfile.TemporaryDirectory() as tmp:
                        t = Path(tmp)
                        fallback = t / "nvidia/nv-kernel.o_binary"
                        fallback.parent.mkdir(parents=True)
                        fallback.write_bytes(b"ok")
                        with mock.patch.dict(
                            os.environ,
                            {"NV_RS_RM_OBJECT": str(t / "missing.o"), "NV_RS_KERNEL_SRC": str(t)},
                            clear=True,
                        ):
                            self.assertEqual(mod.find_rm_object(), fallback)
                        home_obj = t / "extracted/kernel/nvidia/nv-kernel.o_binary"
                        home_obj.parent.mkdir(parents=True)
                        home_obj.write_bytes(b"home")
                        with (
                            mock.patch.dict(os.environ, {}, clear=True),
                            mock.patch.object(mod, "DEFAULT_ANALYSIS_ROOT", t),
                        ):
                            self.assertEqual(mod.find_rm_object(), home_obj)
                else:
                    self.assertIs(mod.find_rm_object, reader.find_rm_object)

        # strict_env=False falls through a missing NV_RS_RM_OBJECT to NV_RS_KERNEL_SRC,
        # and explicit beats strict_env=True when the explicit file exists.
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            fallback = t / "nvidia/nv-kernel.o_binary"
            fallback.parent.mkdir(parents=True)
            fallback.write_bytes(b"ok")
            with mock.patch.dict(
                os.environ,
                {"NV_RS_RM_OBJECT": str(t / "missing.o"), "NV_RS_KERNEL_SRC": str(t)},
                clear=True,
            ):
                self.assertEqual(reader.find_rm_object(), fallback)
                self.assertEqual(reader.find_rm_object(explicit=fallback, strict_env=True), fallback)
                with self.assertRaisesRegex(SystemExit, "NV_RS_RM_OBJECT not found"):
                    reader.find_rm_object(strict_env=True)

        # Extended section header count (e_shnum=0) and shstrndx (SHN_XINDEX=0xFFFF).
        shstr = b"\x00.shstrtab\x00"
        sh_off = 64 + len(shstr)
        ehdr = bytearray(64)
        ehdr[0:16] = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
        struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 1, 62, 1, 0, 0, sh_off, 0, 64, 0, 0, 64, 0, 0xFFFF)
        sh0 = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 2, 1, 0, 0, 0)
        sh1 = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, 64, len(shstr), 0, 0, 1, 0)
        elf_bytes = bytes(ehdr) + shstr + sh0 + sh1
        sections, by_name = reader.parse_elf64_sections(elf_bytes)
        self.assertEqual(len(sections), 2)
        self.assertEqual(by_name, {"": 0, ".shstrtab": 1})
        parsed = reader.Elf64Relocatable(elf_bytes)
        self.assertEqual(parsed.section_index(".shstrtab"), 1)
        self.assertEqual(parsed.section_data(".shstrtab"), shstr)

        # Truncated section header table is rejected cleanly.
        with self.assertRaisesRegex(SystemExit, "exceeds file size"):
            reader.parse_elf64_sections(bytes(ehdr) + shstr + sh0)

    def test_elf64_reader_find_nvidia_ko_strict_explicit_symbols_and_pt_load(self):
        import io
        import struct
        import sys

        with mock.patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
            import _elf64_reader as reader

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            missing = t / "missing.ko"
            present = t / "nvidia.ko"
            present.write_bytes(b"ok")
            with mock.patch.dict(os.environ, {"NV_RS_NVIDIA_KO": str(missing)}, clear=True):
                with self.assertRaisesRegex(SystemExit, "Explicit --nvidia-ko not found"):
                    reader.find_nvidia_ko(missing, strict_explicit=True, strict_env=False)
                with self.assertRaisesRegex(SystemExit, "NV_RS_NVIDIA_KO not found"):
                    reader.find_nvidia_ko(None, strict_explicit=True, strict_env=True)
                self.assertEqual(
                    reader.find_nvidia_ko(present, strict_explicit=False, strict_env=True),
                    present,
                )
            with mock.patch.dict(os.environ, {"NV_RS_NVIDIA_KO": str(present)}, clear=True):
                self.assertEqual(
                    reader.find_nvidia_ko(missing, strict_explicit=False, strict_env=False),
                    present,
                )
            with mock.patch.dict(os.environ, {"NV_RS_RM_OBJECT": str(present)}, clear=True):
                with self.assertRaisesRegex(SystemExit, "Explicit --rm-object not found"):
                    reader.find_rm_object(missing, strict_explicit=True, strict_env=True)

        # load_elf64_symbols bounds checks and normal symbol + SHN_XINDEX parsing.
        strtab = b"\x00foo\x00"
        sym0 = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
        sym1 = struct.pack("<IBBHQQ", 1, 2, 0, 0xFFFF, 0x20, 8)
        raw = sym0 + sym1 + strtab + struct.pack("<II", 0, 2)
        sections = [
            ("", (0, 0, 0, 0, 0, 0, 0, 0, 0, 0)),
            (".symtab", (0, 2, 0, 0, 0, 48, 2, 1, 8, 24)),
            (".strtab", (0, 3, 0, 0, 48, len(strtab), 0, 0, 1, 0)),
            (".symtab_shndx", (0, 18, 0, 0, 48 + len(strtab), 8, 1, 0, 4, 4)),
        ]
        syms = reader.load_elf64_symbols(raw, sections, 1)
        self.assertEqual(syms[0][0], "")
        self.assertEqual(syms[1], ("foo", 2, 0x20, 8, 2))
        with self.assertRaisesRegex(SystemExit, "symbol section index out of range"):
            reader.load_elf64_symbols(raw, sections, 99)
        with self.assertRaisesRegex(SystemExit, "unexpected entry size"):
            reader.load_elf64_symbols(raw, [("", (0, 2, 0, 0, 0, 10, 2, 0, 8, 24))], 0)
        with self.assertRaisesRegex(SystemExit, "string table section index out of range"):
            reader.load_elf64_symbols(raw, [("", (0, 2, 0, 0, 0, 24, 9, 0, 8, 24))], 0)
        with self.assertRaisesRegex(SystemExit, "exceeds file size"):
            reader.load_elf64_symbols(raw[:-1], sections, 1)
        with self.assertRaisesRegex(SystemExit, "SHN_XINDEX"):
            reader.load_elf64_symbols(raw, sections[:3], 1)
        misaligned_shndx = list(sections)
        misaligned_shndx[3] = (".symtab_shndx", (0, 18, 0, 0, 48 + len(strtab), 6, 1, 0, 4, 4))
        with self.assertRaisesRegex(SystemExit, "SHT_SYMTAB_SHNDX has unexpected entry size"):
            reader.load_elf64_symbols(raw, misaligned_shndx, 1)
        bad_ent_shndx = list(sections)
        bad_ent_shndx[3] = (".symtab_shndx", (0, 18, 0, 0, 48 + len(strtab), 8, 1, 0, 4, 8))
        with self.assertRaisesRegex(SystemExit, "SHT_SYMTAB_SHNDX has unexpected entry size"):
            reader.load_elf64_symbols(raw, bad_ent_shndx, 1)
        oob_shndx_raw = sym0 + sym1 + strtab + struct.pack("<II", 0, 7)
        with self.assertRaisesRegex(SystemExit, "resolved SHN_XINDEX section index out of range"):
            reader.load_elf64_symbols(oob_shndx_raw, sections, 1)
        bad_off_sym = struct.pack("<IBBHQQ", len(strtab), 2, 0, 1, 0, 0)
        bad_off_raw = sym0 + bad_off_sym + strtab + struct.pack("<II", 0, 2)
        with self.assertRaisesRegex(SystemExit, "name offset out of range"):
            reader.load_elf64_symbols(bad_off_raw, sections, 1)
        unterm_sections = list(sections)
        unterm_sections[2] = (".strtab", (0, 3, 0, 0, 48, len(strtab) - 1, 0, 0, 1, 0))
        with self.assertRaisesRegex(SystemExit, "not NUL-terminated"):
            reader.load_elf64_symbols(raw, unterm_sections, 1)
        bad_strtab_type = list(sections)
        bad_strtab_type[2] = (".strtab", (0, 1, 0, 0, 48, len(strtab), 0, 0, 1, 0))
        with self.assertRaisesRegex(SystemExit, "is not SHT_STRTAB"):
            reader.load_elf64_symbols(raw, bad_strtab_type, 1)
        oob_ord_sym = struct.pack("<IBBHQQ", 1, 2, 0, 7, 0, 0)
        oob_ord_raw = sym0 + oob_ord_sym + strtab + struct.pack("<II", 0, 2)
        with self.assertRaisesRegex(SystemExit, "section index out of range"):
            reader.load_elf64_symbols(oob_ord_raw, sections, 1)
        abs_sym = struct.pack("<IBBHQQ", 1, 2, 0, 0xFFF1, 0x123, 0)
        abs_raw = sym0 + abs_sym + strtab + struct.pack("<II", 0, 0)
        self.assertEqual(reader.load_elf64_symbols(abs_raw, sections, 1)[1], ("foo", 0xFFF1, 0x123, 0, 2))
        bad_symtab_type = list(sections)
        bad_symtab_type[1] = (".symtab", (0, 1, 0, 0, 0, 48, 2, 1, 8, 24))
        with self.assertRaisesRegex(SystemExit, "not SHT_SYMTAB/SHT_DYNSYM"):
            reader.load_elf64_symbols(raw, bad_symtab_type, 1)
        dynsym_sections = list(sections)
        dynsym_sections[1] = (".dynsym", (0, 11, 0, 0, 0, 48, 2, 1, 8, 24))
        self.assertEqual(reader.load_elf64_symbols(raw, dynsym_sections, 1)[1], ("foo", 2, 0x20, 8, 2))
        for bad_sym_ent in (0, 32):
            bad_sym_ent_sections = list(sections)
            bad_sym_ent_sections[1] = (".symtab", (0, 2, 0, 0, 0, 48, 2, 1, 8, bad_sym_ent))
            with self.assertRaisesRegex(SystemExit, "unexpected entry size"):
                reader.load_elf64_symbols(raw, bad_sym_ent_sections, 1)
        zero_ent_shndx = list(sections)
        zero_ent_shndx[3] = (".symtab_shndx", (0, 18, 0, 0, 48 + len(strtab), 8, 1, 0, 4, 0))
        with self.assertRaisesRegex(SystemExit, "SHT_SYMTAB_SHNDX has unexpected entry size"):
            reader.load_elf64_symbols(raw, zero_ent_shndx, 1)
        short_shndx = list(sections)
        short_shndx[3] = (".symtab_shndx", (0, 18, 0, 0, 48 + len(strtab), 4, 1, 0, 4, 4))
        with self.assertRaisesRegex(SystemExit, "does not match symbol table"):
            reader.load_elf64_symbols(raw, short_shndx, 1)
        long_shndx_raw = raw + struct.pack("<I", 0)
        long_shndx = list(sections)
        long_shndx[3] = (".symtab_shndx", (0, 18, 0, 0, 48 + len(strtab), 12, 1, 0, 4, 4))
        with self.assertRaisesRegex(SystemExit, "does not match symbol table"):
            reader.load_elf64_symbols(long_shndx_raw, long_shndx, 1)
        dup_shndx = list(sections) + [sections[3]]
        with self.assertRaisesRegex(SystemExit, "duplicate SHT_SYMTAB_SHNDX"):
            reader.load_elf64_symbols(raw, dup_shndx, 1)
        zero_shndx_raw = sym0 + sym1 + strtab + struct.pack("<II", 0, 0)
        with self.assertRaisesRegex(SystemExit, "resolved SHN_XINDEX section index out of range"):
            reader.load_elf64_symbols(zero_shndx_raw, sections, 1)
        empty_strtab_sections = list(sections)
        empty_strtab_sections[2] = (".strtab", (0, 3, 0, 0, 48, 0, 0, 0, 1, 0))
        empty_name_sym = struct.pack("<IBBHQQ", 0, 2, 0, 1, 0x10, 4)
        empty_name_raw = sym0 + empty_name_sym + strtab + struct.pack("<II", 0, 0)
        self.assertEqual(
            reader.load_elf64_symbols(empty_name_raw, empty_strtab_sections, 1)[1],
            ("", 1, 0x10, 4, 2),
        )
        with self.assertRaisesRegex(SystemExit, "name offset out of range"):
            reader.load_elf64_symbols(raw, empty_strtab_sections, 1)

        # load_elf64_pt_load_segments extracts only PT_LOAD entries.
        ehdr = bytearray(64)
        ehdr[0:16] = b"\x7fELF\x02\x01\x01" + b"\x00" * 9
        struct.pack_into("<Q", ehdr, 32, 64)
        struct.pack_into("<HH", ehdr, 54, 56, 2)
        ph_note = struct.pack("<IIQQQQQQ", 4, 0, 0, 0, 0, 0, 0, 0)
        ph_load = struct.pack("<IIQQQQQQ", reader.PT_LOAD, 5, 0x1000, 0xFFFF8000, 0, 0x2000, 0x2000, 0x1000)
        segs = reader.load_elf64_pt_load_segments(io.BytesIO(bytes(ehdr) + ph_note + ph_load))
        self.assertEqual(segs, [(0xFFFF8000, 0x1000, 0x2000)])
        with self.assertRaisesRegex(SystemExit, "not a valid 64-bit"):
            reader.load_elf64_pt_load_segments(io.BytesIO(b"nope"))
        with self.assertRaisesRegex(SystemExit, "truncated"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(ehdr) + ph_note + ph_load[:20]))
        bad_phoff_ehdr = bytearray(ehdr)
        struct.pack_into("<Q", bad_phoff_ehdr, 32, 32)
        with self.assertRaisesRegex(SystemExit, "malformed"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(bad_phoff_ehdr) + ph_note + ph_load))
        ovf_phoff_ehdr = bytearray(ehdr)
        struct.pack_into("<Q", ovf_phoff_ehdr, 32, 0xFFFFFFFFFFFFFFFF)
        with self.assertRaisesRegex(SystemExit, "program header offset is invalid"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(ovf_phoff_ehdr)))
        eof_phoff_ehdr = bytearray(ehdr)
        struct.pack_into("<Q", eof_phoff_ehdr, 32, (1 << 63) - 1)
        with tempfile.TemporaryFile() as reg_file:
            reg_file.write(bytes(eof_phoff_ehdr))
            reg_file.seek(0)
            with self.assertRaisesRegex(
                SystemExit, "program header offset is invalid|program header table is truncated"
            ):
                reader.load_elf64_pt_load_segments(reg_file)
        pn_xnum_ehdr = bytearray(ehdr)
        sh_off = 64 + 112
        struct.pack_into("<Q", pn_xnum_ehdr, 40, sh_off)
        struct.pack_into("<HHH", pn_xnum_ehdr, 54, 56, reader.PN_XNUM, 64)
        sh0 = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 2, 0, 0)
        self.assertEqual(
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(pn_xnum_ehdr) + ph_note + ph_load + sh0)),
            [(0xFFFF8000, 0x1000, 0x2000)],
        )
        bad_pn_xnum_ehdr = bytearray(pn_xnum_ehdr)
        struct.pack_into("<Q", bad_pn_xnum_ehdr, 40, 0)
        with self.assertRaisesRegex(SystemExit, "PN_XNUM"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(bad_pn_xnum_ehdr)))
        bad_sh0_type = struct.pack("<IIQQQQIIQQ", 0, 1, 0, 0, 0, 0, 0, 2, 0, 0)
        with self.assertRaisesRegex(SystemExit, "not SHT_NULL"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(pn_xnum_ehdr) + ph_note + ph_load + bad_sh0_type))
        eof_shoff_ehdr = bytearray(pn_xnum_ehdr)
        struct.pack_into("<Q", eof_shoff_ehdr, 40, (1 << 63) - 1)
        with tempfile.TemporaryFile() as reg_file:
            reg_file.write(bytes(eof_shoff_ehdr))
            reg_file.seek(0)
            with self.assertRaisesRegex(SystemExit, "section header offset is invalid|section header 0 is truncated"):
                reader.load_elf64_pt_load_segments(reg_file)
        bad_sz_load = struct.pack("<IIQQQQQQ", reader.PT_LOAD, 5, 0x1000, 0xFFFF8000, 0, 0x3000, 0x2000, 0x1000)
        with self.assertRaisesRegex(SystemExit, "p_filesz.*> p_memsz"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(ehdr) + ph_note + bad_sz_load))
        ovf_seg_load = struct.pack(
            "<IIQQQQQQ", reader.PT_LOAD, 5, 0x1000, 0xFFFFFFFFFFFFF000, 0, 0x2000, 0x2000, 0x1000
        )
        with self.assertRaisesRegex(SystemExit, "overflows 64-bit"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(ehdr) + ph_note + ovf_seg_load))
        ovf_memsz_load = struct.pack(
            "<IIQQQQQQ", reader.PT_LOAD, 5, 0x1000, 0xFFFFFFFFFFFFF000, 0, 0x1000, 0x2000, 0x1000
        )
        with self.assertRaisesRegex(SystemExit, "overflows 64-bit"):
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(ehdr) + ph_note + ovf_memsz_load))
        exact_end_load = struct.pack(
            "<IIQQQQQQ", reader.PT_LOAD, 5, 0x1000, 0xFFFFFFFFFFFFF000, 0, 0x1000, 0x1000, 0x1000
        )
        self.assertEqual(
            reader.load_elf64_pt_load_segments(io.BytesIO(bytes(ehdr) + ph_note + exact_end_load)),
            [(0xFFFFFFFFFFFFF000, 0x1000, 0x1000)],
        )


if __name__ == "__main__":
    unittest.main()
