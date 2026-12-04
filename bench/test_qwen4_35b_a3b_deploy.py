import copy
import importlib.util
import shutil
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "deploy" / "qwen4_35b_a3b" / "validate-compose.py"


def load_validator():
    spec = importlib.util.spec_from_file_location("qwen4_35b_validator", VALIDATOR)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(shutil.which("docker"), "Docker Compose is required")
class Qwen435bDeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.document = cls.validator.render()

    def test_production_shape_validates(self):
        self.validator.validate(copy.deepcopy(self.document))

    def test_rejects_missing_blackwell_dflash_bf16_kv_flag(self):
        changed = copy.deepcopy(self.document)
        cmd = changed["services"]["qwen4-sg-e0"]["command"]
        cmd.remove("--speculative-draft-kv-cache-dtype=bf16")
        with self.assertRaises(ValueError):
            self.validator.validate(changed)

    def test_rejects_fp4_kv_cache_with_dflash(self):
        for extra in (
            ["--kv-cache-dtype=fp4_e4m3_block16"],
            ["--kv-cache-dtype", "nvfp4"],
        ):
            changed = copy.deepcopy(self.document)
            changed["services"]["qwen4-sg-e1"]["command"].extend(extra)
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.validator.validate(changed)

    def test_rejects_duplicate_gpu_reservation(self):
        changed = copy.deepcopy(self.document)
        changed["services"]["qwen4-sg-e1"]["deploy"]["resources"]["reservations"][
            "devices"
        ][0]["device_ids"] = ["0"]
        with self.assertRaises(ValueError):
            self.validator.validate(changed)

    def test_rejects_non_loopback_bind(self):
        changed = copy.deepcopy(self.document)
        changed["services"]["qwen4-sg-e1"]["ports"][0]["host_ip"] = "0.0.0.0"
        with self.assertRaises(ValueError):
            self.validator.validate(changed)


if __name__ == "__main__":
    unittest.main()
