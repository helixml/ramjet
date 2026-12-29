import copy
import importlib.util
import shutil
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FLASH_VALIDATOR = ROOT / "deploy" / "nemochonk_flash_422b" / "validate-compose.py"
NANO_VALIDATOR = ROOT / "deploy" / "nemochonk_nano_95b" / "validate-compose.py"


def load_validator(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(shutil.which("docker"), "Docker Compose is required")
class NemochonkDeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.flash = load_validator("nemochonk_flash_validator", FLASH_VALIDATOR)
        cls.nano = load_validator("nemochonk_nano_validator", NANO_VALIDATOR)
        cls.flash_doc = cls.flash.render()
        cls.nano_doc = cls.nano.render()

    def test_production_shapes_validate(self):
        self.flash.validate(copy.deepcopy(self.flash_doc))
        self.nano.validate(copy.deepcopy(self.nano_doc))

    def test_both_stacks_report_prompt_cache_details(self):
        for validator, document in (
            (self.flash, self.flash_doc),
            (self.nano, self.nano_doc),
        ):
            for service in document["services"].values():
                self.assertIn("--enable-prompt-tokens-details", service["command"])
            changed = copy.deepcopy(document)
            for service in changed["services"].values():
                service["command"] = [
                    arg for arg in service["command"]
                    if arg != "--enable-prompt-tokens-details"
                ]
            with self.subTest(validator=validator.__name__), self.assertRaises(ValueError):
                validator.validate(changed)

    def test_gpu_image_and_cache_boundaries_are_fail_closed(self):
        changed = copy.deepcopy(self.flash_doc)
        changed["services"]["nemochonk-flash-422b"]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] = ["0", "1", "2"]
        with self.assertRaises(ValueError):
            self.flash.validate(changed)
        changed = copy.deepcopy(self.nano_doc)
        changed["services"]["nemochonk-nano-95b-preview"]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"] = ["7"]
        with self.assertRaises(ValueError):
            self.nano.validate(changed)


if __name__ == "__main__":
    unittest.main()
