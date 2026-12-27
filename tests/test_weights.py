"""The released weight files: sizes and checksums of MANIFEST.json, and loading with ``weights_only=True``."""
import hashlib
import json
import unittest

import torch

from gold.paths import weights_root

ROOT = weights_root()


@unittest.skipUnless((ROOT / "MANIFEST.json").exists(), "no weights/MANIFEST.json")
class WeightFileTest(unittest.TestCase):
    def test_manifest_and_files(self):
        manifest = json.loads((ROOT / "MANIFEST.json").read_text())
        self.assertEqual(sorted(manifest), sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.pt")))
        for name, entry in manifest.items():
            data = (ROOT / name).read_bytes()
            self.assertEqual(len(data), entry["bytes"], name)
            self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"], name)
            payload = torch.load(ROOT / name, map_location="cpu", weights_only=True)
            self.assertEqual(set(payload), {"state_dict", "config"}, name)
            self.assertEqual(payload["config"]["kind"], entry["kind"], name)


if __name__ == "__main__":
    unittest.main()
