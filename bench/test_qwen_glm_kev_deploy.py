import copy
import importlib.util
import shutil
import subprocess
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy" / "qwen38_glm53_kev"
VALIDATOR = DEPLOY / "validate-compose.py"


def load_validator():
    spec = importlib.util.spec_from_file_location("qwen_glm_kev_validator", VALIDATOR)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@unittest.skipUnless(shutil.which("docker"), "Docker Compose is required")
class QwenGlmKevDeployTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.validator = load_validator()
        cls.document = cls.validator.render()

    def test_production_shape_validates(self):
        self.validator.validate(copy.deepcopy(self.document))

    def test_api_profile_and_model_maps_are_fail_closed(self):
        for key in ("RJ_UPSTREAM", "RJ_UPSTREAM_MODELS", "RJ_UPSTREAM_APIS"):
            changed = copy.deepcopy(self.document)
            changed["services"]["ds4-loadbalancer"]["environment"].pop(key)
            with self.assertRaises(ValueError):
                self.validator.validate(changed)

    def test_long_prompt_lane_is_off_but_names_the_flash_422b_tp4_replica(self):
        environment = self.document["services"]["ds4-loadbalancer"]["environment"]
        self.assertEqual(environment["RJ_ROUTE_LONG_PROMPT_BYTES"], "0")
        lanes = environment["RJ_ROUTE_LONG_PROMPT_UPSTREAMS"].split(",")
        upstreams = environment["RJ_UPSTREAM"].split(",")
        self.assertEqual(
            upstreams,
            [
                "http://glm53sm120-b:8000",
                "http://nemochonk-flash-422b:8000",
                "http://nemochonk-nano-95b-preview:8000",
                "http://nemochonk-nano-95b-uncensored:8000",
            ],
        )
        self.assertEqual(
            [upstream for upstream, lane in zip(upstreams, lanes) if lane == "lane"],
            ["http://nemochonk-flash-422b:8000"],
        )

    def test_long_prompt_lane_render_is_fail_closed(self):
        for key, value in (
            ("RJ_ROUTE_LONG_PROMPT_BYTES", None),
            ("RJ_ROUTE_LONG_PROMPT_BYTES", "600k"),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", None),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,lane"),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,-,-"),
            ("RJ_ROUTE_LONG_PROMPT_UPSTREAMS", "-,-,-,-,lane"),
        ):
            changed = copy.deepcopy(self.document)
            environment = changed["services"]["ds4-loadbalancer"]["environment"]
            if value is None:
                environment.pop(key)
            else:
                environment[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.validator.validate(changed)
        rolled_back = copy.deepcopy(self.document)
        rolled_back["services"]["ds4-loadbalancer"]["environment"][
            "RJ_ROUTE_LONG_PROMPT_BYTES"
        ] = "0"
        self.validator.validate(rolled_back)

    def test_long_session_placement_is_on_with_the_engine_kv_pool(self):
        environment = self.document["services"]["ds4-loadbalancer"]["environment"]
        self.assertEqual(environment["RJ_ROUTE_LONG_SESSION_TOKENS"], "48000")
        self.assertEqual(
            environment["RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS"],
            "500000,2869893,5230543,5230543",
        )
        for key, value in (
            ("RJ_ROUTE_LONG_SESSION_TOKENS", None),
            ("RJ_ROUTE_LONG_SESSION_TOKENS", "100k"),
            ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "20000"),
            ("RJ_ROUTE_LONG_SESSION_CAPACITY_TOKENS", "500000,2869893"),
        ):
            changed = copy.deepcopy(self.document)
            environment = changed["services"]["ds4-loadbalancer"]["environment"]
            if value is None:
                environment.pop(key)
            else:
                environment[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.validator.validate(changed)
        rolled_back = copy.deepcopy(self.document)
        environment = rolled_back["services"]["ds4-loadbalancer"]["environment"]
        environment["RJ_ROUTE_LONG_SESSION_TOKENS"] = "0"
        self.validator.validate(rolled_back)

    def test_ramjet_is_the_api_authority_with_persistent_state(self):
        for key, value in (
            ("RJ_API_TOKENS_MODE", "off"),
            ("RJ_API_TOKENS_MODE", None),
            ("RJ_API_STATE_DIR", "/tmp"),
        ):
            changed = copy.deepcopy(self.document)
            environment = changed["services"]["ds4-loadbalancer"]["environment"]
            if value is None:
                environment.pop(key)
            else:
                environment[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                self.validator.validate(changed)
        changed = copy.deepcopy(self.document)
        changed["services"]["ds4-loadbalancer"]["volumes"] = [
            volume
            for volume in changed["services"]["ds4-loadbalancer"]["volumes"]
            if volume.get("target") != "/var/lib/ramjet-api"
        ]
        with self.assertRaises(ValueError):
            self.validator.validate(changed)

    def test_host_telemetry_is_read_only_and_cannot_run_cuda(self):
        lb = self.document["services"]["ds4-loadbalancer"]
        host = [volume for volume in lb["volumes"] if volume.get("target") == "/host"]
        self.assertEqual(len(host), 1)
        self.assertTrue(host[0]["read_only"])
        writable = copy.deepcopy(self.document)
        for volume in writable["services"]["ds4-loadbalancer"]["volumes"]:
            if volume.get("target") == "/host":
                volume["read_only"] = False
        with self.assertRaises(ValueError):
            self.validator.validate(writable)
        compute = copy.deepcopy(self.document)
        devices = compute["services"]["ds4-loadbalancer"]["deploy"]["resources"]["reservations"]["devices"]
        devices[0]["capabilities"] = ["gpu", "utility", "compute"]
        with self.assertRaises(ValueError):
            self.validator.validate(compute)

    def test_rollout_preserves_exact_lb_and_warms_before_canary(self):
        script = DEPLOY / "node06-rollout.sh"
        subprocess.run(["bash", "-n", script], check=True)
        text = script.read_text(encoding="utf-8")
        self.assertIn('docker rename ds4-loadbalancer "$rollback_name"', text)
        self.assertIn('docker rename "$rollback_name" ds4-loadbalancer', text)
        self.assertLess(text.index("kev-warmup.json"), text.index("validate_endpoint 18006"))
        self.assertIn("docker network create --internal ramjet_kev_systemone", text)
        self.assertNotIn("docker.sock", text)


if __name__ == "__main__":
    unittest.main()
