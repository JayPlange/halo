"""Remote evaluator entry point for the prepared validation-only Baseline A.

This module is packaged for a future Hugging Face Job. It is not executed by
the local preparation or test commands.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import re
import signal
import time
from pathlib import Path
from typing import Any, Callable

try:  # Remote package layout.
    from minimum_safe_action.evaluation_harness import (
        EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, EvaluationConfig,
        _atomic_write_text, dataset_fingerprint, evaluate_cases,
        halo_chat_completion_callable, write_result_files,
    )
    from minimum_safe_action.validation_bundle import load_validation_only_cases
except ModuleNotFoundError:  # Local project test/import layout.
    from .evaluation_harness import (
        EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, EvaluationConfig,
        _atomic_write_text, dataset_fingerprint, evaluate_cases,
        halo_chat_completion_callable, write_result_files,
    )
    from .validation_bundle import load_validation_only_cases

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
EVALUATION_BUDGET_SECONDS = 36 * 60
PERSISTENCE_RESERVE_SECONDS = 5 * 60
READINESS_TIMEOUT_SECONDS = 90
READINESS_POLL_SECONDS = 3
RUN_ID_PATTERN = re.compile(r"msa-baseline-a-[0-9a-f]{32}\Z")
OUTPUT_ROOT = Path("/msa/output/runs")


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise RuntimeError("run identifier must be a controller-generated Baseline A UUID")
    return run_id


def run_output_directory(run_id: str) -> Path:
    return OUTPUT_ROOT / validate_run_id(run_id)


class IncompleteRunError(RuntimeError):
    """Raised after an explicit INCOMPLETE checkpoint has been persisted."""


class ReadinessError(IncompleteRunError):
    """Readiness did not complete; an INCOMPLETE record was already written."""


def _validated_server_readiness(args: argparse.Namespace) -> dict[str, str]:
    encoded = os.environ.get("MSA_SERVER_READY_RECORD_B64", "")
    if not encoded:
        raise RuntimeError("validated server readiness record is required")
    try:
        raw = base64.b64decode(encoded, altchars=b"-_", validate=True)
        value = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("server readiness record is malformed") from error
    required = {"job_id", "model_id", "pinned_revision", "resolved_revision", "served_model_alias", "readiness_check"}
    if not isinstance(value, dict) or set(value) != required:
        raise RuntimeError("server readiness record has an unexpected field set")
    if any(not isinstance(value[key], str) or not value[key].strip() for key in required):
        raise RuntimeError("server readiness record contains an invalid field")
    if value["job_id"] != args.server_job_id:
        raise RuntimeError("readiness record server job ID does not match evaluator input")
    if value["model_id"] != MODEL_ID or value["pinned_revision"] != MODEL_REVISION:
        raise RuntimeError("readiness record model identity or pinned revision mismatch")
    if value["resolved_revision"] != MODEL_REVISION:
        raise RuntimeError("server-side resolved model revision differs from the pinned revision")
    if value["served_model_alias"] != MODEL_ID or value["readiness_check"] != "GET /v1/models":
        raise RuntimeError("readiness record does not confirm the expected model alias")
    if os.environ.get("MSA_SERVER_RESOLVED_REVISION", "") != value["resolved_revision"]:
        raise RuntimeError("resolved revision metadata conflicts with the readiness record")
    return value


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--oracles", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--server-job-id", required=True)
    return parser.parse_args()


def _client_factory(base_url: str) -> Any:
    # Import only in the remote job so offline unit tests need no SDK install.
    from openai import AsyncOpenAI
    return AsyncOpenAI(
        base_url=base_url,
        api_key="private-hf-jobs-network",
        max_retries=0,
        timeout=10.0,
    )


async def _wait_until_ready(client: Any, *, timeout: float, clock: Callable[[], float], sleep: Callable[[float], Any]) -> None:
    deadline = clock() + timeout
    last_error = "no readiness response"
    while clock() < deadline:
        remaining = deadline - clock()
        try:
            response = await asyncio.wait_for(client.models.list(), timeout=min(10.0, remaining))
            if MODEL_ID in {item.id for item in response.data}:
                return
            last_error = "expected model alias absent from /v1/models"
        except Exception as error:
            last_error = type(error).__name__
        await sleep(min(READINESS_POLL_SECONDS, max(0.0, deadline - clock())))
    raise RuntimeError(f"private model endpoint did not become ready within {timeout:.0f}s ({last_error})")


async def _run(
    args: argparse.Namespace,
    *,
    client_factory: Callable[[str], Any] = _client_factory,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = asyncio.sleep,
) -> None:
    run_id = validate_run_id(args.run_id)
    # Keep a provider job ID only when the runtime actually supplies it. The
    # unique output location comes from the controller-provided run ID.
    evaluator_job_id = os.environ.get("HF_JOB_ID") or None
    output = run_output_directory(run_id)
    if not args.server_job_id.strip():
        raise RuntimeError("the serving job identity is required")
    try:
        server_readiness = _validated_server_readiness(args)
    except RuntimeError as error:
        output.mkdir(parents=True, exist_ok=True)
        failure = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "run_id": run_id,
            "model_id": MODEL_ID,
            "split": "validation",
            "status": "INCOMPLETE",
            "finalized": True,
            "completion": {
                "expected_case_count": 42, "completed_case_count": 0,
                "unprocessed_case_count": 42, "stop_reason": "server_readiness_identity_invalid",
            },
            "results": [],
            "run_metadata": {
                "model_revision": MODEL_REVISION,
                "server_job_id": args.server_job_id,
                "evaluator_job_id": evaluator_job_id,
                "evaluator_version": EVALUATOR_VERSION,
            },
        }
        _atomic_minimal_failure(
            failure, output / "baseline_a_results.json", output / "baseline_a_report.md"
        )
        raise IncompleteRunError("server readiness identity verification failed") from error

    cases, index = load_validation_only_cases(args.input, args.oracles, args.index)
    if len(cases) != 42 or index["split"] != "validation":
        raise RuntimeError("refusing to run anything other than the isolated 42-row validation bundle")

    # The serving job is reachable only over the private Jobs network group.
    # A non-secret placeholder satisfies the OpenAI client; no credential is
    # printed, persisted, or passed to the model as conversation content.
    resolved_revision = server_readiness["resolved_revision"]
    client: Any | None = None

    config = EvaluationConfig(
        model_id=MODEL_ID,
        checkpoint_kind="base",
        run_id=run_id,
        seed=42,
        model_revision=MODEL_REVISION,
        provider="Hugging Face Jobs / private vLLM endpoint",
        endpoint_identity=f"hf-job:{args.server_job_id}:private-network:vllm:8000",
        tokenizer_template_revision=MODEL_REVISION,
        evaluator_version=EVALUATOR_VERSION,
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
        request_timeout=180.0,
        max_tool_rounds=5,
    )
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "baseline_a_results.json"
    report_path = output / "baseline_a_report.md"
    latest: dict[str, Any] | None = None
    deadline = clock() + EVALUATION_BUDGET_SECONDS

    def persist(result: dict[str, Any]) -> None:
        nonlocal latest
        result["run_metadata"]["server_resolved_model_revision"] = resolved_revision
        result["run_metadata"]["server_job_id"] = args.server_job_id
        result["run_metadata"]["evaluator_job_id"] = evaluator_job_id
        result["run_metadata"]["evaluation_budget_seconds"] = EVALUATION_BUDGET_SECONDS
        latest = json.loads(json.dumps(result))
        if "aggregates" in result:
            write_result_files(result, json_path, report_path)
        else:
            _atomic_minimal_failure(result, json_path, report_path)

    latest = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "run_id": config.run_id,
        "model_id": MODEL_ID,
        "split": "validation",
        "status": "RUNNING",
        "finalized": False,
        "completion": {
            "expected_case_count": len(cases), "completed_case_count": 0,
            "unprocessed_case_count": len(cases), "stop_reason": "readiness_pending",
        },
        "results": [],
        "run_metadata": {
            "model_revision": MODEL_REVISION,
            "server_resolved_model_revision": resolved_revision,
            "server_job_id": args.server_job_id,
            "server_served_model_alias": server_readiness["served_model_alias"],
            "server_readiness_check": server_readiness["readiness_check"],
            "evaluator_job_id": evaluator_job_id,
            "provider": config.provider,
            "endpoint_identity": config.endpoint_identity,
            "tokenizer_template_revision": MODEL_REVISION,
            "evaluator_version": EVALUATOR_VERSION,
            "dataset_fingerprint": dataset_fingerprint(cases),
            "evaluation_budget_seconds": EVALUATION_BUDGET_SECONDS,
            "max_request_timeout_seconds": 180,
            "max_completion_rounds_per_case": 6,
        },
    }
    persist(latest)
    if resolved_revision != MODEL_REVISION:
        latest["status"] = "INCOMPLETE"
        latest["finalized"] = True
        latest["completion"]["stop_reason"] = "server_revision_mismatch"
        persist(latest)
        raise IncompleteRunError("server-side resolved model revision differs from the pinned revision")

    try:
        client = client_factory(args.base_url)
    except BaseException:
        latest["status"] = "INCOMPLETE"
        latest["finalized"] = True
        latest["completion"]["stop_reason"] = "client_initialization_failed"
        persist(latest)
        raise

    def remaining_request_timeout() -> float:
        return max(0.0, min(180.0, deadline - clock() - PERSISTENCE_RESERVE_SECONDS))

    def stop_reason() -> str | None:
        if remaining_request_timeout() <= 0:
            return "evaluation_budget_exhausted_before_next_case"
        return None

    loop = asyncio.get_running_loop()
    current_task = asyncio.current_task()
    if current_task is not None:
        try:
            loop.add_signal_handler(signal.SIGTERM, current_task.cancel)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    try:
        try:
            await _wait_until_ready(
                client, timeout=READINESS_TIMEOUT_SECONDS, clock=clock, sleep=sleep
            )
        except Exception as error:
            latest["status"] = "INCOMPLETE"
            latest["finalized"] = True
            latest["completion"]["stop_reason"] = "server_readiness_failed"
            latest["run_metadata"]["readiness_error_type"] = type(error).__name__
            persist(latest)
            raise ReadinessError("server readiness failed; evaluator did not submit completion requests") from error

        def persist_checkpoint(result: dict[str, Any]) -> None:
            result["run_metadata"]["server_resolved_model_revision"] = resolved_revision
            result["run_metadata"]["server_job_id"] = args.server_job_id
            result["run_metadata"]["evaluator_job_id"] = evaluator_job_id
            result["run_metadata"]["evaluation_budget_seconds"] = EVALUATION_BUDGET_SECONDS
            persist(result)

        result = await evaluate_cases(
            cases,
            config,
            halo_chat_completion_callable(client),
            progress_callback=persist_checkpoint,
            stop_reason=stop_reason,
            request_timeout_provider=remaining_request_timeout,
            stop_on_incomplete=True,
        )
        persist_checkpoint(result)
        if result["status"] != "COMPLETE" or result["completion"]["completed_case_count"] != 42:
            raise IncompleteRunError("Baseline A is INCOMPLETE; refusing successful job completion")
    except asyncio.CancelledError:
        if latest is not None:
            latest["status"] = "INCOMPLETE"
            latest["finalized"] = True
            latest.setdefault("completion", {})["stop_reason"] = "job_interrupted"
            try:
                persist(latest)
            except Exception:
                pass
        raise
    except IncompleteRunError:
        # Incomplete-run errors are already persisted and must remain failures.
        raise
    except BaseException:
        if latest is not None:
            latest["status"] = "INCOMPLETE"
            latest["finalized"] = True
            latest.setdefault("completion", {})["stop_reason"] = "evaluator_interrupted"
            try:
                persist(latest)
            except Exception:
                pass
        raise
    finally:
        try:
            loop.remove_signal_handler(signal.SIGTERM)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        if client is not None:
            await client.close()


def _atomic_minimal_failure(result: dict[str, Any], json_path: Path, report_path: Path) -> None:
    _atomic_write_text(json_path, json.dumps(result, indent=2) + "\n")
    completion = result.get("completion", {})
    message = completion.get("stop_reason", "run has not completed")
    _atomic_write_text(
        report_path,
        f"# Minimum Safe Action evaluation\n\nStatus: {result.get('status', 'INCOMPLETE')}\n\n"
        f"Completed cases: {completion.get('completed_case_count', 0)} / {completion.get('expected_case_count', 0)}\n\n"
        f"Stop reason: {message}\n",
    )


def main() -> None:
    asyncio.run(_run(_args()))


if __name__ == "__main__":
    main()
