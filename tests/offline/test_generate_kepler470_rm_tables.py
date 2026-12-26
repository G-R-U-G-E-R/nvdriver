import unittest

from tools import generate_kepler470_rm_tables as generator


class Kepler470TableTests(unittest.TestCase):
    def test_committed_tables_match_catalogue(self):
        data, digest, _ = generator.load_catalogue(generator.DEFAULT_INPUT)
        rendered = generator.render(data, digest).encode("utf-8")
        self.assertEqual(rendered, generator.DEFAULT_OUTPUT.read_bytes())

    def test_method_field_ranges(self):
        data, _, _ = generator.load_catalogue(generator.DEFAULT_INPUT)
        method = next(m for c in data["classes"] for m in c["exported_methods"])
        for field, limit in (("access", 0xFFFF), ("parameter_size", 0x100000)):
            original = method[field]
            for value in (False, True, -1, 0.5, 1.0, limit + 1):
                with self.subTest(field=field, value=value):
                    method[field] = value
                    with self.assertRaises(generator.GenerationError):
                        generator.build_tables(data)
            for value in (0, limit):
                with self.subTest(field=field, value=value):
                    method[field] = value
                    generator.build_tables(data)
            method[field] = original
