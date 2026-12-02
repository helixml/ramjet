import contextlib
import io
import json
import os
import pathlib
import types
import unittest
from unittest import mock

from agentbench import (
    Assembly,
    CorpusError,
    DEFAULT_CORPUS,
    SSEDecoder,
    UPSTREAM_RESPONSE_FIXTURES,
    add_prefix,
    apply_request_policy,
    benchmark_exit_status,
    bounded_finish_reason_counts,
    bounded_route_counts,
    command_run,
    fetch_speculation_snapshot,
    load_cases,
    main,
    parser,
    run_exit_status,
    speculation_expected_enabled,
    tool_result_messages,
    turn_record,
    validate_case,
    validate_choice_results,
    validate_result,
)


def case(expected=None):
    return {
        "schema_version": 1,
        "id": "fixture",
        "request": {"stream": True, "messages": [{"role": "user", "content": "x"}]},
        "expected": {"mode": "tool_calls", **(expected or {})},
    }


def sse(event):
    return ("data: " + json.dumps(event, ensure_ascii=False) + "\n\n").encode()


class AgentBenchTest(unittest.TestCase):
    def test_disabled_speculation_is_explicit_and_parseable(self):
        args = parser().parse_args(
            [
                "run",
                "http://127.0.0.1:8013",
                "model",
                "--metadata-json",
                "/does/not/matter.json",
                "--speculation-mode",
                "disabled",
            ]
        )
        self.assertEqual(args.speculation_mode, "disabled")
        self.assertFalse(speculation_expected_enabled(args.speculation_mode))
        self.assertTrue(speculation_expected_enabled("enabled"))
        with self.assertRaisesRegex(ValueError, "unknown speculation mode"):
            speculation_expected_enabled("automatic")

    def test_reconciled_speculation_flag_requires_metrics_endpoint(self):
        with self.assertRaisesRegex(
            SystemExit, "requires --engine-metrics"
        ):
            main(
                [
                    "run",
                    "http://127.0.0.1:8013",
                    "model",
                    "--metadata-json",
                    "/does/not/matter.json",
                    "--require-reconciled-speculation",
                ]
            )

    def test_speculation_snapshot_is_optional_and_fail_closed(self):
        sample = {"draft_steps": 7}
        with mock.patch("agentbench.fetch_speculative", return_value=sample) as fetch:
            self.assertEqual(
                fetch_speculation_snapshot("http://127.0.0.1:8013/metrics"), sample
            )
            fetch.assert_called_once_with(
                "http://127.0.0.1:8013/metrics", timeout=10
            )
        with mock.patch(
            "agentbench.fetch_speculative", side_effect=TimeoutError("late")
        ):
            self.assertIsNone(
                fetch_speculation_snapshot("http://127.0.0.1:8013/metrics")
            )
        self.assertIsNone(fetch_speculation_snapshot(None))

    def test_required_speculation_must_reconcile_without_masking_request_errors(self):
        valid = [{"ok": True}]
        transport_failure = [{"ok": False, "error": "TimeoutError"}]

        self.assertEqual(
            benchmark_exit_status(valid, False, {"reconciled": True}, True), 0
        )
        self.assertEqual(
            benchmark_exit_status(valid, False, {"reconciled": False}, True), 1
        )
        self.assertEqual(benchmark_exit_status(valid, False, None, True), 1)
        self.assertEqual(
            benchmark_exit_status(transport_failure, False, {"reconciled": True}, True),
            1,
        )
        self.assertEqual(benchmark_exit_status(valid, False, None, False), 0)

    def test_request_policy_override_is_explicit_and_non_mutating(self):
        fixture = case()
        fixture["request"].update({"reasoning_effort": "low", "max_tokens": 96})
        original = json.loads(json.dumps(fixture))

        preserved = apply_request_policy(fixture)
        overridden = apply_request_policy(fixture, "high", 256)

        self.assertEqual(preserved["request"]["reasoning_effort"], "low")
        self.assertEqual(preserved["request"]["max_tokens"], 96)
        self.assertEqual(overridden["request"]["reasoning_effort"], "high")
        self.assertEqual(overridden["request"]["max_tokens"], 256)
        self.assertEqual(fixture, original)

    def test_thinking_policy_sets_template_switch_and_keeps_other_kwargs(self):
        fixture = case()
        fixture["request"]["chat_template_kwargs"] = {"add_vision_id": False}
        original = json.loads(json.dumps(fixture))

        off = apply_request_policy(fixture, thinking="off")
        on = apply_request_policy(fixture, thinking="on")

        self.assertEqual(
            off["request"]["chat_template_kwargs"],
            {"add_vision_id": False, "enable_thinking": False},
        )
        self.assertTrue(on["request"]["chat_template_kwargs"]["enable_thinking"])
        self.assertNotIn("enable_thinking", apply_request_policy(fixture)["request"]["chat_template_kwargs"])
        self.assertEqual(fixture, original)

    def test_finish_reason_summary_has_fixed_cardinality(self):
        self.assertEqual(
            bounded_finish_reason_counts(
                [
                    {"finish_reason": "stop"},
                    {"finish_reason": "tool_calls"},
                    {"finish_reason": "length"},
                    {"finish_reason": None},
                    {"finish_reason": "engine-specific"},
                ]
            ),
            {"stop": 1, "tool_calls": 1, "length": 1, "missing": 1, "other": 1},
        )

    def test_report_mode_allows_protocol_failures_but_not_transport_failures(self):
        protocol_failure = [{"ok": False, "protocol_errors": ["invalid tool call"]}]
        transport_failure = [{"ok": False, "error": "TimeoutError"}]

        self.assertEqual(run_exit_status(protocol_failure), 1)
        self.assertEqual(run_exit_status(protocol_failure, True), 0)
        self.assertEqual(run_exit_status(transport_failure, True), 1)

    def test_zero_prefix_uses_stable_per_run_cache_namespace(self):
        fixture = case()
        original = json.loads(json.dumps(fixture))

        first = add_prefix(fixture, 0, "run-one")
        repeated = add_prefix(fixture, 0, "run-one")
        different = add_prefix(fixture, 0, "run-two")

        self.assertEqual(first, repeated)
        self.assertNotEqual(
            first["request"]["messages"][0]["content"],
            different["request"]["messages"][0]["content"],
        )
        self.assertLess(
            len(first["request"]["messages"][0]["content"].encode("utf-8")), 1024
        )
        self.assertNotIn("run-one", first["request"]["messages"][0]["content"])
        self.assertEqual(first["request"]["messages"][1], fixture["request"]["messages"][0])
        self.assertEqual(fixture, original)

    def test_positive_prefix_keeps_requested_size_and_salt_identity(self):
        fixture = case()
        first = add_prefix(fixture, 2, "run-one")
        different = add_prefix(fixture, 2, "run-two")

        self.assertEqual(len(first["request"]["messages"][0]["content"].encode()), 2048)
        self.assertNotEqual(
            first["request"]["messages"][0]["content"],
            different["request"]["messages"][0]["content"],
        )

    def test_route_summary_has_fixed_privacy_safe_cardinality(self):
        self.assertEqual(
            bounded_route_counts(
                [
                    {"route": "0"},
                    {"route": "1"},
                    {"route": None},
                    {"route": "unexpected-upstream-value"},
                ]
            ),
            {"0": 1, "1": 1, "missing": 1, "other": 1},
        )

    def test_committed_corpus_is_valid_and_versioned(self):
        cases = load_cases(DEFAULT_CORPUS)
        self.assertGreaterEqual(len(cases), 5)
        self.assertEqual(len({item["id"] for item in cases}), len(cases))
        self.assertEqual({item["schema_version"] for item in cases}, {1})

        typed = next(item for item in cases if item["id"] == "typed-required-stream")
        self.assertGreaterEqual(typed["request"]["max_tokens"], 256)

    def test_stream_reassembles_split_tool_name_and_typed_arguments(self):
        assembly = Assembly()
        decoder = SSEDecoder(assembly)
        payload = b"".join(
            [
                sse(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "record_", "arguments": '{"host":"node'},
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                ),
                sse(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "name": "probe",
                                                "arguments": (
                                                    '06","healthy":true,"load":0.75,'
                                                    '"note":null,"labels":["gpu"],'
                                                    '"metadata":{"rack":6}}'
                                                ),
                                            },
                                        }
                                    ]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    }
                ),
                b"data: [DONE]\n\n",
            ]
        )
        for offset in range(0, len(payload), 7):
            decoder.feed(payload[offset : offset + 7], observed_at=1.0 + offset)
        decoder.finish()
        result = assembly.result()
        errors = validate_result(
            case(
                {
                    "tool_names": ["record_probe"],
                    "argument_types": {
                        "host": "string",
                        "healthy": "boolean",
                        "load": "number",
                        "note": "null",
                        "labels": "array",
                        "metadata": "object",
                        "metadata.rack": "number",
                    },
                }
            ),
            result,
        )
        self.assertEqual(errors, [])
        self.assertEqual(result["tool_calls"][0]["name"], "record_probe")
        self.assertEqual(result["usage"]["completion_tokens"], 20)

    def test_split_dsml_marker_is_detected_after_content_reassembly(self):
        assembly = Assembly()
        assembly.feed({"choices": [{"delta": {"content": "prefix <｜DS"}}]})
        assembly.feed({"choices": [{"delta": {"content": "ML｜tool_calls>"}}]})
        errors = validate_result(case({"mode": "either"}), assembly.result())
        self.assertIn("DSML marker leaked into content", errors)

    def test_wrong_typed_argument_is_rejected(self):
        assembly = Assembly()
        assembly.feed(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "record_probe",
                                        "arguments": '{"healthy":"true"}',
                                    },
                                }
                            ]
                        }
                    }
                ]
            }
        )
        errors = validate_result(
            case({"tool_names": ["record_probe"], "argument_types": {"healthy": "boolean"}}),
            assembly.result(),
        )
        self.assertIn("argument healthy is not boolean", errors)

    def test_parallel_calls_require_unique_engine_arguments(self):
        assembly = Assembly()
        assembly.feed(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "read_metric",
                                        "arguments": '{"engine":"A"}',
                                    },
                                },
                                {
                                    "type": "function",
                                    "function": {
                                        "name": "read_metric",
                                        "arguments": '{"engine":"A"}',
                                    },
                                },
                            ]
                        }
                    }
                ]
            }
        )
        errors = validate_result(
            case(
                {
                    "min_tool_calls": 2,
                    "tool_names": ["read_metric"],
                    "unique_arguments": ["engine"],
                }
            ),
            assembly.result(),
        )
        self.assertIn("argument engine is not unique across calls", errors)

    def test_input_alias_and_request_state_reset_are_supported(self):
        first = Assembly()
        first.feed(
            {
                "choices": [
                    {
                        "message": {
                            "reasoning_content": "private reasoning",
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {"name": "status", "input": {"node": "node06"}},
                                }
                            ],
                        }
                    }
                ]
            }
        )
        errors = validate_result(
            case({"tool_names": ["status"], "argument_types": {"node": "string"}}),
            first.result(),
        )
        self.assertEqual(errors, [])
        second = Assembly().result()
        self.assertEqual(second["reasoning_content"], "")
        self.assertEqual(second["tool_calls"], [])

    def test_choices_keep_independent_streaming_tool_call_state(self):
        assembly = Assembly()
        assembly.feed(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_shared",
                                    "type": "function",
                                    "function": {
                                        "name": "probe",
                                        "arguments": '{"host":"A"}',
                                    },
                                }
                            ]
                        },
                    },
                    {
                        "index": 1,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_shared",
                                    "type": "function",
                                    "function": {
                                        "name": "probe",
                                        "arguments": '{"host":"B"}',
                                    },
                                }
                            ]
                        },
                    },
                ]
            }
        )

        results = assembly.results()

        self.assertEqual(results[0]["tool_calls"][0]["id"], "call_shared")
        self.assertEqual(results[1]["tool_calls"][0]["id"], "call_shared")
        self.assertEqual(
            json.loads(results[0]["tool_calls"][0]["arguments"]), {"host": "A"}
        )
        self.assertEqual(
            json.loads(results[1]["tool_calls"][0]["arguments"]), {"host": "B"}
        )

    def test_source_locked_vllm_frontend_response_fixtures(self):
        fixtures = [
            json.loads(line)
            for line in UPSTREAM_RESPONSE_FIXTURES.read_text(
                encoding="utf-8"
            ).splitlines()
            if line.strip()
        ]
        self.assertEqual(
            {fixture["id"] for fixture in fixtures},
            {
                "named-json-fallback-nonstream",
                "named-json-fallback-stream",
                "named-json-fallback-stream-two-choices",
            },
        )
        for fixture in fixtures:
            validate_case(fixture)
            assembly = Assembly()
            if fixture["request"]["stream"]:
                decoder = SSEDecoder(assembly)
                payload = b"".join(sse(event) for event in fixture["response_events"])
                payload += b"data: [DONE]\n\n"
                for offset in range(0, len(payload), 11):
                    decoder.feed(payload[offset : offset + 11])
                decoder.finish()
            else:
                for event in fixture["response_events"]:
                    assembly.feed(event)
            self.assertEqual(
                validate_choice_results(fixture, assembly.results()),
                [],
                fixture["id"],
            )

        forced = fixtures[:2]
        self.assertEqual(
            {fixture["request"]["stream"] for fixture in forced}, {False, True}
        )
        for fixture in forced:
            self.assertEqual(
                fixture["request"]["tool_choice"],
                {"type": "function", "function": {"name": "record_probe"}},
            )

    def test_source_locked_n_choice_fixture_accepts_choice_scoped_id_reuse(self):
        fixture = next(
            json.loads(line)
            for line in UPSTREAM_RESPONSE_FIXTURES.read_text(
                encoding="utf-8"
            ).splitlines()
            if "named-json-fallback-stream-two-choices" in line
        )
        assembly = Assembly()
        for event in fixture["response_events"]:
            assembly.feed(event)

        results = assembly.results()
        self.assertEqual(validate_choice_results(fixture, results), [])
        self.assertEqual(
            results[0]["tool_calls"][0]["id"], results[1]["tool_calls"][0]["id"]
        )
        self.assertEqual(results[0]["tool_calls"][0]["name"], "record_probe")
        self.assertEqual(results[1]["tool_calls"][0]["name"], "record_probe")
        self.assertEqual(
            json.loads(results[0]["tool_calls"][0]["arguments"]), {"host": "A"}
        )
        self.assertEqual(
            json.loads(results[1]["tool_calls"][0]["arguments"]), {"host": "B"}
        )

    def test_vllm_fixture_sources_are_immutable_merge_commits(self):
        expected = {
            "3683fe6c0651fe54a0201552ae7dfb7acb1e0cea",
            "8eb401134e750781a202c0b6dc4059616cdb4954",
        }
        observed = set()
        for line in UPSTREAM_RESPONSE_FIXTURES.read_text(
            encoding="utf-8"
        ).splitlines():
            fixture = json.loads(line)
            source = fixture["upstream_source"]
            self.assertEqual(source["repository"], "https://github.com/vllm-project/vllm")
            observed.update(source["merge_commits"])
        self.assertEqual(observed, expected)

    def test_reasoning_tool_history_requires_reasoning_and_matching_result(self):
        broken = case({"mode": "text", "reasoning_history": True})
        broken["request"]["messages"] = [
            {"role": "user", "content": "status"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "status", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "healthy"},
        ]
        with self.assertRaisesRegex(CorpusError, "reasoning_content"):
            validate_case(broken)

        broken["request"]["messages"][1]["reasoning_content"] = "Use the tool."
        broken["request"]["messages"][2]["tool_call_id"] = "wrong_call"
        with self.assertRaisesRegex(CorpusError, "matching results"):
            validate_case(broken)

    def test_metadata_file_contract_is_documented_next_to_corpus(self):
        readme = pathlib.Path(DEFAULT_CORPUS).with_name("README.md").read_text(encoding="utf-8")
        for field in (
            "engine_image",
            "model_revision",
            "tokenizer_sha256",
            "config_sha256",
            "router_version",
            "gpu_count",
        ):
            self.assertIn(field, readme)

    def test_delta_with_both_reasoning_fields_is_not_double_counted(self):
        assembly = Assembly()
        assembly.feed(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "reasoning_content": "step 1",
                            "reasoning": "step 1",
                        },
                    }
                ]
            },
            observed_at=1.0,
        )
        assembly.feed(
            {"choices": [{"index": 0, "delta": {"reasoning": " step 2"}}]},
            observed_at=1.1,
        )
        self.assertEqual(assembly.result()["reasoning_content"], "step 1 step 2")

    def test_mean_itl_handles_multiple_choices_without_dividing_by_n(self):
        assembly = Assembly()
        # Two concurrent choices, each producing 6 tokens over 0.5s (0.1s ITL).
        for step in range(6):
            t = 10.0 + step * 0.1
            assembly.feed({"choices": [{"index": 0, "delta": {"content": "a"}}]}, t)
            assembly.feed({"choices": [{"index": 1, "delta": {"content": "b"}}]}, t)
        assembly.feed({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 12}})
        _, record = turn_record(
            case({"mode": "text"}),
            0,
            0,
            {"mode": "text"},
            {"stream": True, "max_tokens": 32},
            assembly,
            "0",
            (9.9, 10.0, 10.5),
        )
        self.assertEqual(record["mean_itl_ms"], 100.0)
        self.assertEqual(record["stream_event_gap_ms_median"], 100.0)

    def test_stream_reports_first_reasoning_text_and_tool_call_separately(self):
        assembly = Assembly()
        events = (
            (10.0, {"role": "assistant"}),
            (10.1, {"reasoning_content": "step"}),
            (10.3, {"tool_calls": [{"index": 0, "function": {"name": "lookup"}}]}),
            (10.5, {"content": "answer"}),
            (10.6, {"content": " tail"}),
        )
        for timestamp, delta in events:
            assembly.feed({"choices": [{"index": 0, "delta": delta}]}, timestamp)
        for streaming in (True, False):
            _, record = turn_record(
                case({"mode": "either"}),
                0,
                0,
                {"mode": "either"},
                {"stream": streaming},
                assembly,
                None,
                (10.0, 10.0, 10.7),
            )
            for name, latency in (
                ("ttft_ms", 100.0),
                ("first_reasoning_delta_ms", 100.0),
                ("first_tool_call_delta_ms", 300.0),
                ("first_text_delta_ms", 500.0),
            ):
                self.assertEqual(record[name], latency if streaming else None)

    def test_argument_values_distinguish_bool_from_int(self):
        result = {
            "content": "",
            "reasoning_content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "name": "cfg",
                    "arguments": json.dumps({"flag": 1, "count": False}),
                }
            ],
            "finish_reason": "tool_calls",
            "usage": {},
        }
        errors = validate_result(
            case({"argument_values": {"flag": True, "count": 0}}),
            result,
        )
        self.assertIn("argument flag has unexpected value", errors)
        self.assertIn("argument count has unexpected value", errors)

    def test_bounded_route_counts_supports_multi_replica_ordinals(self):
        counts = bounded_route_counts(
            [
                {"route": "0"},
                {"route": "2"},
                {"route": "7"},
                {"route": None},
                {"route": "02"},
                {"route": "128"},
                {"route": "unexpected"},
            ]
        )
        self.assertEqual(
            counts,
            {"0": 1, "1": 0, "2": 1, "7": 1, "missing": 1, "other": 3},
        )

    def test_tool_result_messages_preserves_reasoning_content(self):
        messages = tool_result_messages(
            {
                "content": "",
                "reasoning_content": "Let me inspect the cluster.",
                "tool_calls": [
                    {"id": "call_1", "name": "status", "arguments": "{}"}
                ],
            },
            {"status": '{"ok": true}'},
        )
        self.assertEqual(
            messages[0]["reasoning_content"], "Let me inspect the cluster."
        )

    @mock.patch("agentbench.fetch_speculation_snapshot", return_value=None)
    @mock.patch("agentbench.load_metadata", return_value={"gpu_count": 8})
    @mock.patch("agentbench.execute_case")
    @mock.patch("agentbench.load_cases")
    def test_warmup_uses_distinct_salt_from_measured_run(
        self, mock_load, mock_execute, _meta, _snap
    ):
        mock_load.return_value = [case({"mode": "text"})]
        seen_systems = []

        def _fake_execute(_base, _model, _token, prepared_case, *_rest):
            seen_systems.append(prepared_case["request"]["messages"][0]["content"])
            return [
                {
                    "ok": True,
                    "case": "fixture",
                    "turn": 0,
                    "repetition": 0,
                    "route": "0",
                    "finish_reason": "stop",
                    "prompt_tokens": 10,
                    "cached_tokens": 0,
                    "completion_tokens": 5,
                    "ttft_ms": 10.0,
                    "mean_itl_ms": 2.0,
                    "wall_ms": 20.0,
                }
            ]

        mock_execute.side_effect = _fake_execute
        args = types.SimpleNamespace(
            base="http://invalid",
            model="model",
            corpus=pathlib.Path("corpus.jsonl"),
            metadata_json=pathlib.Path("metadata.json"),
            case=None,
            salt="measured-salt",
            prefix_kib=0,
            reasoning_effort=None,
            max_output_tokens=None,
            thinking=None,
            profile="deterministic",
            seed=7,
            warmup=True,
            concurrency=1,
            timeout=10,
            repetitions=1,
            engine_metrics=[],
            speculation="optional",
            require_reconciled_speculation=False,
            label="test",
            report_protocol_failures=False,
        )
        out = io.StringIO()
        with mock.patch.dict(os.environ, {"BENCH_TOKEN": "tok"}), contextlib.redirect_stdout(out):
            status = command_run(args)
        self.assertEqual(status, 0)
        self.assertEqual(len(seen_systems), 2)
        self.assertNotEqual(seen_systems[0], seen_systems[1])


if __name__ == "__main__":
    unittest.main()
