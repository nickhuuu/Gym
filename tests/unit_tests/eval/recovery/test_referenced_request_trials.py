# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A trial whose rows only reference their model-call requests (``model_call_payloads: reference`` or ``none``)."""

import json
import subprocess
import sys

import pytest

from nemo_gym.eval.recovery.evidence import COLLECT_SCRIPT, CollectedEvidence, select_managed_evidence
from nemo_gym.eval.recovery.gate import trial_verdict
from nemo_gym.eval.recovery.planner import decide_from_collected
from nemo_gym.models.model_call_capture import CaptureStore
from tests.helpers.recovery_health import fixture
from tests.unit_tests.eval.recovery.test_eval_recovery_gate import ident, inventory


REF = {"capture_file": "0-0.capture.jsonl", "call_index": 0, "model_call_id": "c0"}


def _collect(tmp_path, calls, capture_dir=None) -> CollectedEvidence:
    row = ident(0, reward=1.0, ng_trajectory={"task_id": "0", "rollout_id": "r", "model_calls": calls})
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    if capture_dir is not None:
        (artifacts / "rollouts_resolved_config.yaml").write_text(
            json.dumps({"model_call_capture_dir": str(capture_dir)})
        )
    (artifacts / "rollouts_materialized_inputs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in inventory(1)))
    (artifacts / "rollouts.jsonl").write_text(json.dumps(row) + "\n")
    raw = subprocess.run(
        [sys.executable, "-I", "-S", "-c", COLLECT_SCRIPT, str(tmp_path)], capture_output=True, text=True, check=True
    )

    return CollectedEvidence.model_validate_json(raw.stdout)


def test_the_collector_says_which_requests_stay_in_the_capture(tmp_path) -> None:
    """Without a saved capture directory the request is known only by reference."""
    calls = [
        {"model_call_id": "c0", "request": None, "payload_ref": REF},
        {"model_call_id": "c1", "request": {"input": [{"type": "message"}]}},
        {"model_call_id": "c2", "request": None},
    ]
    collected = select_managed_evidence(_collect(tmp_path, calls), tmp_path)
    observed = collected.results[0]["ng_trial_observations"]["model_calls"]

    assert [call["request_referenced"] for call in observed] == [True, False, False]
    assert [call["input_items"] for call in observed] == [None, [{"type": "message"}], None]
    assert all("payload_ref" not in call and "request" not in call for call in observed)


@pytest.mark.parametrize("capture_format", ["full", "delta"])
def test_referenced_inputs_match_inline_without_copying_the_conversation(tmp_path, capture_format) -> None:
    store = CaptureStore(tmp_path / "captures", capture_format=capture_format)
    request = {
        "input": [
            {"type": "message", "content": "private prompt"},
            {"type": "function_call_output", "call_id": "op1", "output": "private answer"},
        ]
    }
    store.record("0-0", {"model_call_id": "c0", "request": request})
    calls = [
        {"model_call_id": "inline", "request": request},
        {"model_call_id": "c0", "payload_ref": REF | {"extra": "private data"}},
        {"model_call_id": "c1", "payload_ref": REF | {"call_index": 1, "model_call_id": "c1"}},
    ]
    collected = _collect(tmp_path, calls, store.root)
    assert "private" not in collected.model_dump_json()
    resolved = select_managed_evidence(collected, tmp_path)
    inline, referenced, missing = resolved.results[0]["ng_trial_observations"]["model_calls"]

    assert (
        referenced["input_items"]
        == inline["input_items"]
        == [
            {"type": "message"},
            {"type": "function_call_output", "call_id": "op1"},
        ]
    )
    assert not referenced["request_referenced"]
    assert missing["input_items"] is None and missing["request_referenced"]
    assert "payload_ref" not in referenced and "payload_ref" not in missing
    assert "private" not in resolved.model_dump_json()
    assert collected.results[0]["ng_trial_observations"]["model_calls"][1]["input_items"] is None


def test_legacy_locators_only_read_the_rows_own_capture(tmp_path) -> None:
    store = CaptureStore(tmp_path / "captures")
    for rollout in ("0-0", "0-0-a1"):
        store.record(rollout, {"request": {"input": [{"type": "message", "content": "private"}]}})
    locator = {"capture_file": "0-0.capture.jsonl", "call_index": 0}
    calls = [
        {"payload_ref": locator},
        {"payload_ref": locator | {"capture_file": "0-0-a1.capture.jsonl"}},
        {"payload_ref": locator | {"call_index": False}},
        {"payload_ref": locator | {"model_call_id": ""}},
        {"model_call_id": "c0", "payload_ref": REF | {"model_call_id": "other"}},
    ]
    selected = select_managed_evidence(_collect(tmp_path, calls, store.root), tmp_path)
    legacy, *invalid = selected.results[0]["ng_trial_observations"]["model_calls"]
    assert legacy["input_items"] == [{"type": "message"}] and not legacy["request_referenced"]
    assert all(call["request_referenced"] and call["input_items"] is None for call in invalid)
    assert "private" not in selected.model_dump_json()
    assert all("payload_ref" not in call for call in [legacy, *invalid])


def test_conflicting_call_ids_cannot_borrow_another_calls_input(tmp_path) -> None:
    store = CaptureStore(tmp_path / "captures")
    store.record("0-0", {"model_call_id": "c0", "request": {"input": [{"type": "message"}]}})
    calls = [
        {"model_call_id": "other", "payload_ref": REF | {"model_call_id": "other"}},
        {"model_call_id": "c0", "payload_ref": REF},
    ]
    selected = select_managed_evidence(_collect(tmp_path, calls, store.root), tmp_path)
    observed = selected.results[0]["ng_trial_observations"]["model_calls"]
    assert len(observed) == 2
    assert all(call["request_referenced"] and call["input_items"] is None for call in observed)


def test_a_trial_with_referenced_requests_reports_that_kind_not_a_join_gap() -> None:
    """Its tool results cannot be joined on the run host's evidence: reported as referenced requests, and the trial is
    still observed through its bound grading."""
    collected = fixture()
    for call in collected.results[0]["ng_trial_observations"]["model_calls"]:
        call["input_items"] = None
        call["request_referenced"] = True
    decision = decide_from_collected(collected, max_infra_retries=1, max_walltime_s=None, live_job=False)

    passed, reason, report = trial_verdict(decision, collected)

    assert passed is True and report["exact"] is True, reason
    assert report["trajectory_evidence"] == {
        "incomplete": 1,
        "trials": 1,
        "kinds": {"model_call_requests_referenced": 1},
    }
