"""Failure-safe local controller for the prepared two-job HF Baseline A plan.

This module is only executed after a separate launch approval. It never retries,
changes flavor, or submits the evaluator until the exact server-ready marker is
observed in the server job logs.
"""

from __future__ import annotations

import json
import base64
from copy import deepcopy
import os
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .baseline_a_server import MODEL_ID, MODEL_REVISION, READY_PREFIX
from .validation_bundle import (
    EVALUATOR_IMAGE_REPOSITORY, RUN_RESULTS_BUCKET, SERVER_IMAGE_REPOSITORY,
)

READINESS_TIMEOUT_SECONDS = 9 * 60
POLL_SECONDS = 5
EVALUATOR_MONITOR_TIMEOUT_SECONDS = 70 * 60  # 10m scheduling + 60m job timeout.
CANCEL_CONFIRM_TIMEOUT_SECONDS = 30
MAX_CANCEL_REQUESTS_PER_JOB = 2
TERMINAL_FAILURES = {"FAILED", "ERROR", "CANCELLED", "CANCELED", "TIMED_OUT", "TIMEOUT", "STOPPED"}
TERMINAL_SUCCESS = {"COMPLETED", "SUCCEEDED", "SUCCESS"}
CANCELLED_STATUSES = {"CANCELLED", "CANCELED"}
RUN_ID_PATTERN = re.compile(r"msa-baseline-a-[0-9a-f]{32}\Z")
IMAGE_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise JobControlError("run identifier must be a controller-generated Baseline A UUID")
    return run_id


def validate_output_bucket_uri(source: str) -> str:
    if source != RUN_RESULTS_BUCKET:
        raise JobControlError("only the exact approved private Baseline A results bucket is accepted")
    return source


def validate_image_reference(image: str, *, serving: bool) -> str:
    repository = SERVER_IMAGE_REPOSITORY if serving else EVALUATOR_IMAGE_REPOSITORY
    prefix = repository + "@"
    if (
        not isinstance(image, str)
        or not image.startswith(prefix)
        or not IMAGE_DIGEST_PATTERN.fullmatch(image[len(prefix):])
    ):
        role = "serving" if serving else "evaluator"
        raise JobControlError(
            f"{role} image must use the approved private repository and an immutable SHA-256 digest"
        )
    return image


def validate_job_mount_arguments(
    server_command: Sequence[str], evaluator_command: Sequence[str]
) -> None:
    server_mounts = _extract_mount_arguments(server_command)
    evaluator_mounts = _extract_mount_arguments(evaluator_command)

    expected_server = ["./generated/baseline_a_preparation/server_package:/msa/server:ro"]
    expected_evaluator = [
        "./generated/baseline_a_preparation/model_input_bundle:/msa/input:ro",
        "./generated/baseline_a_preparation/evaluator_private:/msa/oracle:ro",
        "./generated/baseline_a_preparation/code_package:/msa/code:ro",
        f"{RUN_RESULTS_BUCKET}:/msa/output:rw",
    ]
    if server_mounts != expected_server:
        raise JobControlError("server must receive only its read-only server package mount")
    if evaluator_mounts != expected_evaluator:
        raise JobControlError("evaluator mounts must match the exact input/oracle/code/output allow-list")


def _extract_mount_arguments(command: Sequence[str]) -> list[str]:
    result: list[str] = []
    values = list(command)
    index = 0
    while index < len(values):
        value = values[index]
        if value in {"-v", "--volume"}:
            if index + 1 >= len(values):
                raise JobControlError("volume flag is missing its separate mount-string argument")
            mount = values[index + 1]
            if not mount or mount.startswith("-"):
                raise JobControlError("volume flag has an invalid mount-string argument")
            result.append(mount)
            index += 2
            continue
        if value.startswith("--volume="):
            mount = value[len("--volume="):]
            if not mount:
                raise JobControlError("volume flag has an empty mount-string argument")
            result.append(mount)
        elif value.startswith("--volume") or value.startswith("--mount") or (value.startswith("-v") and value != "-v"):
            raise JobControlError("unsupported or malformed volume option syntax")
        index += 1
    return result


def validate_submission_command(command: Sequence[str], *, allow_evaluator_template: bool = False) -> None:
    """Validate the entire HF Jobs argv immediately before a submit call."""
    values = list(command)
    if values and values[0].lower() in {"hf", "hf.exe"}:
        values = values[1:]
    if len(values) < 4 or values[:2] != ["jobs", "run"]:
        raise JobControlError("only the approved complete HF Jobs run command may be submitted")

    serving_image = next((value for value in values if value.startswith(SERVER_IMAGE_REPOSITORY + "@")), None)
    evaluator_image = next((value for value in values if value.startswith(EVALUATOR_IMAGE_REPOSITORY + "@")), None)
    if (serving_image is None) == (evaluator_image is None):
        raise JobControlError("submission must contain exactly one approved serving or evaluator image")
    serving = serving_image is not None
    image = serving_image if serving else evaluator_image
    assert image is not None
    validate_image_reference(image, serving=serving)
    marker = values.index(image)
    if marker + 1 >= len(values) or values[marker + 1] != "--":
        raise JobControlError("approved image must be followed by the exact IMAGE -- COMMAND separator")

    role = "server" if serving else "evaluator"
    flavor = "l4x1" if serving else "cpu-basic"
    expected_prefix = [
        "jobs", "run", "--detach", "--quiet", "--name", f"msa-baseline-a-{role}",
        "--flavor", flavor, "--timeout", "60m", "--scheduling-timeout", "10m",
        "--attempts", "1", "--network-group", "msa-baseline-a",
    ]
    if serving:
        expected_prefix += ["--network-alias", "vllm"]
    expected_mounts = (
        ["-v", "./generated/baseline_a_preparation/server_package:/msa/server:ro"]
        if serving else [
            "-v", "./generated/baseline_a_preparation/model_input_bundle:/msa/input:ro",
            "-v", "./generated/baseline_a_preparation/evaluator_private:/msa/oracle:ro",
            "-v", "./generated/baseline_a_preparation/code_package:/msa/code:ro",
            "-v", f"{RUN_RESULTS_BUCKET}:/msa/output:rw",
        ]
    )
    expected_prefix += expected_mounts
    if not serving:
        env_values = [v for v in values if v.startswith((
            "MSA_SERVER_JOB_ID=", "MSA_RUN_ID=", "MSA_SERVER_RESOLVED_REVISION=",
            "MSA_SERVER_READY_RECORD_B64=",
        ))]
        template_values = ["MSA_SERVER_JOB_ID=<server-job-id>", "MSA_RUN_ID=<controller-generated-run-id>"]
        if allow_evaluator_template and env_values == template_values:
            selected_env_values = template_values
        else:
            selected_env_values = env_values
        if allow_evaluator_template and env_values == template_values:
            expected_env_names = ["MSA_SERVER_JOB_ID", "MSA_RUN_ID"]
        else:
            expected_env_names = ["MSA_SERVER_JOB_ID", "MSA_RUN_ID", "MSA_SERVER_RESOLVED_REVISION", "MSA_SERVER_READY_RECORD_B64"]
        actual_env_values = selected_env_values
        for env_value in selected_env_values:
            expected_prefix += ["--env", env_value]
        if [v.split("=", 1)[0] if "=" in v else "" for v in actual_env_values] != expected_env_names:
            raise JobControlError("evaluator environment must contain only the four approved metadata values")
        if allow_evaluator_template and env_values == template_values:
            pass
        elif not re.fullmatch(r"MSA_SERVER_JOB_ID=[A-Za-z0-9_.-]+", actual_env_values[0]):
            raise JobControlError("evaluator server job identity is malformed")
        else:
            validate_run_id(actual_env_values[1].split("=", 1)[1])
            if actual_env_values[2] != f"MSA_SERVER_RESOLVED_REVISION={MODEL_REVISION}":
                raise JobControlError("evaluator resolved revision differs from the approved model revision")
            encoded = actual_env_values[3].split("=", 1)[1]
            try:
                readiness_raw = base64.b64decode(encoded.encode("ascii"), altchars=b"-_", validate=True)
                readiness = json.loads(readiness_raw.decode("utf-8"))
            except (ValueError, UnicodeEncodeError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise JobControlError("evaluator readiness record is malformed") from error
            if (not isinstance(readiness, dict) or set(readiness) != {
                "job_id", "model_id", "pinned_revision", "resolved_revision", "served_model_alias", "readiness_check"
            } or readiness["job_id"] != actual_env_values[0].split("=", 1)[1]
                or readiness["model_id"] != MODEL_ID or readiness["pinned_revision"] != MODEL_REVISION
                or readiness["resolved_revision"] != MODEL_REVISION or readiness["served_model_alias"] != MODEL_ID
                or readiness["readiness_check"] != "GET /v1/models"):
                raise JobControlError("evaluator readiness record does not match the approved server identity")

    expected_tail = (
        [image, "--", "python3", "/msa/server/baseline_a_server.py"]
        if serving else [
            image, "--", "bash", "-lc",
            'exec python /msa/code/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
            '--input /msa/input/requests.jsonl --oracles /msa/oracle/records.jsonl '
            '--index /msa/oracle/index.json --run-id "$MSA_RUN_ID" '
            '--server-job-id "$MSA_SERVER_JOB_ID"',
        ]
    )
    if values != expected_prefix + expected_tail:
        # Parse mounts before the general mismatch to produce clear failures and
        # guarantee aliases cannot conceal an unexpected volume.
        _extract_mount_arguments(values)
        raise JobControlError("HF Jobs command contains arguments outside the approved image/mount contract")
    if "--detach" not in values or "--attempts" not in values:
        raise JobControlError("job command must be detached and have exactly one attempt")


class JobControlError(RuntimeError):
    pass


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JobControlError("launch specification contains duplicate JSON keys")
        result[key] = value
    return result


@dataclass(frozen=True)
class ReadyEvidence:
    job_id: str
    model_id: str
    pinned_revision: str
    resolved_revision: str
    served_model_alias: str
    readiness_check: str


@dataclass(frozen=True)
class CancellationOutcome:
    """Provider-observed terminal state, distinguishing cancellation from inactivity."""

    status: str

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_FAILURES or self.status in TERMINAL_SUCCESS

    @property
    def cancellation_confirmed(self) -> bool:
        return self.status in CANCELLED_STATUSES


def parse_ready_marker(log_text: str, expected_job_id: str) -> ReadyEvidence | None:
    for line in log_text.splitlines():
        position = line.find(READY_PREFIX)
        if position < 0:
            continue
        try:
            value = json.loads(line[position + len(READY_PREFIX):])
            evidence = ReadyEvidence(**value)
        except (TypeError, ValueError, json.JSONDecodeError):
            raise JobControlError("server emitted a malformed readiness record")
        if not evidence.job_id or evidence.job_id != expected_job_id:
            raise JobControlError("server readiness record identifies a different job")
        if evidence.model_id != MODEL_ID or evidence.pinned_revision != MODEL_REVISION:
            raise JobControlError("server readiness record does not match the approved model identity")
        if evidence.resolved_revision != MODEL_REVISION:
            raise JobControlError("server resolved revision differs from the pinned model revision")
        if evidence.served_model_alias != MODEL_ID or evidence.readiness_check != "GET /v1/models":
            raise JobControlError("server readiness record does not confirm the expected served model alias")
        return evidence
    return None


def _job_status(job: Any) -> str:
    if isinstance(job, str):
        return job.upper()
    if isinstance(job, dict):
        for key in ("status", "state", "job_status"):
            value = job.get(key)
            if isinstance(value, str):
                return value.upper()
        for value in job.values():
            status = _job_status(value)
            if status:
                return status
    if isinstance(job, list):
        for value in job:
            status = _job_status(value)
            if status:
                return status
    return ""


def wait_for_server_ready(
    job_id: str,
    *,
    inspect_job: Callable[[str], Any],
    read_logs: Callable[[str], str],
    cancel_job: Callable[[str], bool],
    timeout: float = READINESS_TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> ReadyEvidence:
    deadline = clock() + timeout
    try:
        while clock() < deadline:
            status = _job_status(inspect_job(job_id))
            if status in TERMINAL_FAILURES or status in TERMINAL_SUCCESS:
                raise JobControlError(f"server job ended before readiness ({status})")
            ready = parse_ready_marker(read_logs(job_id), job_id)
            if ready is not None:
                return ready
            sleep(min(POLL_SECONDS, max(0.0, deadline - clock())))
        raise JobControlError("server readiness timed out; evaluation was not submitted")
    except BaseException as error:
        # Preserve the readiness failure while keeping a cleanup failure visible.
        try:
            cancel_job(job_id)
        except Exception as cleanup_error:
            error.add_note(f"server cancellation was not confirmed: {cleanup_error}")
        raise


def add_evaluator_identity(
    command: Sequence[str], image: str, evidence: ReadyEvidence, run_id: str
) -> list[str]:
    validate_run_id(run_id)
    items = list(command)
    placeholder_index = next((index for index, value in enumerate(items) if "<server-job-id>" in value), None)
    if placeholder_index is None:
        raise JobControlError("evaluator command is missing the server-job identity placeholder")
    items[placeholder_index] = items[placeholder_index].replace("<server-job-id>", evidence.job_id)
    run_placeholder = "MSA_RUN_ID=<controller-generated-run-id>"
    if items.count(run_placeholder) != 1:
        raise JobControlError("evaluator command must contain exactly one run-ID environment placeholder")
    items[items.index(run_placeholder)] = f"MSA_RUN_ID={run_id}"
    shell_command = items[-1] if items else ""
    if "--output-root" in shell_command or '--run-id "$MSA_RUN_ID"' not in shell_command:
        raise JobControlError("evaluator must use its fixed /msa/output/runs root and validated run ID")
    try:
        image_index = items.index(image)
    except ValueError as error:
        raise JobControlError("evaluator image was not found in the prepared command") from error
    if image_index + 1 >= len(items) or items[image_index + 1] != "--":
        raise JobControlError("evaluator command must use the supported IMAGE -- COMMAND form")
    ready_record = json.dumps(evidence.__dict__, sort_keys=True, separators=(",", ":")).encode("utf-8")
    encoded_record = base64.urlsafe_b64encode(ready_record).decode("ascii")
    items[image_index:image_index] = [
        "--env", f"MSA_SERVER_RESOLVED_REVISION={evidence.resolved_revision}",
        "--env", f"MSA_SERVER_READY_RECORD_B64={encoded_record}",
    ]
    return items


def validate_prepared_launch_spec(spec: dict[str, Any]) -> None:
    """Fail closed until image identity/runtime and results storage are verified."""
    if not isinstance(spec, dict):
        raise JobControlError("prepared launch specification is malformed")
    if spec.get("status") != "PREPARED_NOT_LAUNCHED":
        raise JobControlError("prepared status is not launchable")

    serving = spec.get("serving")
    evaluator = spec.get("evaluator")
    private_io = spec.get("private_io")
    identity = spec.get("identity")
    commands = spec.get("hf_cli_commands")
    if not all(isinstance(value, dict) for value in (serving, evaluator, private_io, identity, commands)):
        raise JobControlError("prepared launch specification is missing required sections")

    expected_entrypoint = ["/bin/sh", "-c", 'exec "$@"', "--"]
    if (
        serving.get("entrypoint_verified") is not True
        or serving.get("derived_image_entrypoint") != expected_entrypoint
    ):
        raise JobControlError("serving entrypoint has not been verified against the derived image digest")
    if evaluator.get("runtime_verified") is not True:
        raise JobControlError("evaluator runtime verification is incomplete")

    for name, record, command_key, is_serving in (
        ("serving", serving, "server", True),
        ("evaluator", evaluator, "evaluator", False),
    ):
        if record.get("image_digest_status") != "VERIFIED":
            raise JobControlError(f"{name} image digest/runtime verification is incomplete")
        image = validate_image_reference(record.get("image"), serving=is_serving)
        digest = record.get("image_digest")
        expected_digest = image.split("@", 1)[1]
        if not isinstance(digest, str) or digest != expected_digest:
            raise JobControlError(f"{name} image digest does not match its immutable image reference")
        command = commands.get(command_key)
        if (
            not isinstance(command, list)
            or any(not isinstance(argument, str) for argument in command)
            or command.count(image) != 1
        ):
            raise JobControlError(f"{name} image identity does not match its submitted command")

    if private_io.get("storage_status") != "VERIFIED":
        raise JobControlError("private run-results bucket ACL is not verified")
    mounts = private_io.get("evaluator_job_mounts")
    expected_evaluator_mounts = [
        {"source": "./generated/baseline_a_preparation/model_input_bundle", "target": "/msa/input", "mode": "ro"},
        {"source": "./generated/baseline_a_preparation/evaluator_private", "target": "/msa/oracle", "mode": "ro"},
        {"source": "./generated/baseline_a_preparation/code_package", "target": "/msa/code", "mode": "ro"},
        {"source": RUN_RESULTS_BUCKET, "target": "/msa/output", "mode": "rw"},
    ]
    if mounts != expected_evaluator_mounts:
        raise JobControlError("evaluator mounts differ from the explicit input/oracle/code/output allow-list")
    output_mounts = [mount for mount in mounts if mount.get("target") == "/msa/output"]
    if len(output_mounts) != 1:
        raise JobControlError("exactly one evaluator output bucket mount is required")
    output_mount = output_mounts[0]
    source = validate_output_bucket_uri(output_mount.get("source", ""))
    if output_mount.get("mode") != "rw":
        raise JobControlError("the evaluator results bucket must be mounted read-write")
    if identity.get("output_bucket_id") != "halo-msa-baseline-results":
        raise JobControlError("recorded output bucket identity does not match the approved bucket")

    server_mounts = private_io.get("server_job_mounts")
    expected_server_mounts = [
        {"source": "./generated/baseline_a_preparation/server_package", "target": "/msa/server", "mode": "ro"}
    ]
    if server_mounts != expected_server_mounts:
        raise JobControlError("server mounts differ from the server-package-only read-only allow-list")

    evaluator_command = commands["evaluator"]
    if f"{source}:/msa/output:rw" not in evaluator_command:
        raise JobControlError("evaluator command does not mount the verified run bucket read-write")
    if evaluator_command.count("MSA_RUN_ID=<controller-generated-run-id>") != 1:
        raise JobControlError("evaluator command must receive one explicit controller-generated run ID")
    if not any('--run-id "$MSA_RUN_ID"' in value for value in evaluator_command):
        raise JobControlError("evaluator must derive its unique output directory from MSA_RUN_ID")
    if any("--output-root" in value for value in evaluator_command):
        raise JobControlError("evaluator output root is fixed and cannot be supplied as a command argument")
    server_command = commands["server"]
    if any(mount_path in value for mount_path in ("/msa/output", "/msa/oracle", "/msa/input") for value in server_command):
        raise JobControlError("server command must not receive output, oracle, or model-input mounts")


class HfJobsCli:
    """Thin synchronous CLI adapter. All job creation is explicit in execute()."""

    def __init__(
        self,
        executable: str = "hf",
        run: Callable[..., Any] = subprocess.run,
        *,
        launch_spec: dict[str, Any],
    ):
        if not isinstance(launch_spec, dict):
            raise JobControlError("a validated launch specification is required")
        self.executable = executable
        self._run = run
        self._launch_spec = deepcopy(launch_spec)

    def _call(self, args: Sequence[str]) -> str:
        command = list(args)
        if not command or command[0] != "jobs":
            raise JobControlError("only explicit HF Jobs operations are permitted")
        if len(command) < 2 or command[1] not in {"run", "inspect", "logs", "cancel"}:
            raise JobControlError("unsupported or ambiguous HF Jobs operation")
        if command[1] == "run":
            # Direct _call() use must honor the same spec gate as main().
            validate_prepared_launch_spec(self._launch_spec)
            validate_submission_command(command)
        completed = self._run(
            [self.executable, *command], capture_output=True, text=True, check=False
        )
        if completed.returncode != 0:
            raise JobControlError(f"HF Jobs command failed ({completed.returncode}): {command[1]}")
        return completed.stdout.strip()

    def submit(self, command: Sequence[str]) -> str:
        validate_prepared_launch_spec(self._launch_spec)
        command_values = list(command)
        if command_values and command_values[0].lower() in {"hf", "hf.exe", self.executable.lower()}:
            command_values = command_values[1:]
        # This is the final boundary immediately before the subprocess call.
        validate_submission_command(command_values)
        output = self._call(command_values)
        job_id = output.splitlines()[-1].strip() if output else ""
        if not job_id or " " in job_id:
            raise JobControlError("HF CLI did not return one unambiguous job ID")
        return job_id

    def inspect(self, job_id: str) -> Any:
        return json.loads(self._call(["jobs", "inspect", "--json", job_id]))

    def logs(self, job_id: str) -> str:
        return self._call(["jobs", "logs", "--tail", "2000", job_id])

    def cancel(self, job_id: str) -> CancellationOutcome:
        status = _job_status(self.inspect(job_id))
        if status in TERMINAL_FAILURES or status in TERMINAL_SUCCESS:
            return CancellationOutcome(status)
        self._call(["jobs", "cancel", job_id])
        deadline = time.monotonic() + CANCEL_CONFIRM_TIMEOUT_SECONDS
        while True:
            status = _job_status(self.inspect(job_id))
            if status in TERMINAL_FAILURES or status in TERMINAL_SUCCESS:
                return CancellationOutcome(status)
            if time.monotonic() >= deadline:
                raise JobControlError(
                    f"provider accepted cancellation for {job_id} but did not confirm a terminal status"
                )
            time.sleep(1)


def execute_two_job_plan(
    server_command: Sequence[str],
    evaluator_command: Sequence[str],
    evaluator_image: str,
    *,
    jobs: Any,
    readiness_timeout: float = READINESS_TIMEOUT_SECONDS,
    monitor_timeout: float = EVALUATOR_MONITOR_TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    def validate_fixed_budget(
        command: Sequence[str], expected_flavor: str, *, serving: bool = False
    ) -> None:
        values = list(command)
        if "--attempts" not in values or values.index("--attempts") + 1 >= len(values) or values[values.index("--attempts") + 1] != "1":
            raise JobControlError("prepared jobs must use one attempt and no automatic retry")
        if "--flavor" not in values or values.index("--flavor") + 1 >= len(values) or values[values.index("--flavor") + 1] != expected_flavor:
            raise JobControlError("prepared job hardware differs from the approved flavor; fallback is prohibited")
        if "--timeout" not in values or values.index("--timeout") + 1 >= len(values) or values[values.index("--timeout") + 1] != "60m":
            raise JobControlError("prepared 60-minute timeout/cost ceiling must remain unchanged")
        if "--expose" in values or "--expose-public" in values:
            raise JobControlError("publicly exposed ports are prohibited")
        approved_repository = SERVER_IMAGE_REPOSITORY if serving else EVALUATOR_IMAGE_REPOSITORY
        image_index = next((index for index, value in enumerate(values)
                            if value.startswith(approved_repository + "@")), None)
        if image_index is None or image_index + 1 >= len(values) or values[image_index + 1] != "--" or image_index + 2 >= len(values):
            raise JobControlError("job image must use its approved private repository and IMAGE -- COMMAND")
        validate_image_reference(values[image_index], serving=serving)

    validate_fixed_budget(server_command, "l4x1", serving=True)
    validate_fixed_budget(evaluator_command, "cpu-basic")
    validate_job_mount_arguments(server_command, evaluator_command)
    validate_submission_command(server_command)
    validate_submission_command(evaluator_command, allow_evaluator_template=True)
    server_id: str | None = None
    evaluator_id: str | None = None
    terminal_outcomes: dict[str, CancellationOutcome] = {}
    cancellation_requests: dict[str, int] = {}

    def cancel_once(job_id: str) -> None:
        if job_id in terminal_outcomes:
            return
        count = cancellation_requests.get(job_id, 0)
        if count >= MAX_CANCEL_REQUESTS_PER_JOB:
            raise JobControlError(f"cancellation for {job_id} remains unconfirmed after {count} bounded requests")
        cancellation_requests[job_id] = count + 1
        outcome = jobs.cancel(job_id)
        if not isinstance(outcome, CancellationOutcome) or not outcome.terminal:
            raise JobControlError(f"provider did not confirm a terminal status for {job_id}")
        terminal_outcomes[job_id] = outcome

    try:
        server_id = jobs.submit(server_command)
        evidence = wait_for_server_ready(
            server_id, inspect_job=jobs.inspect, read_logs=jobs.logs,
            cancel_job=cancel_once, timeout=readiness_timeout, clock=clock, sleep=sleep,
        )
        run_id = f"msa-baseline-a-{uuid.uuid4().hex}"
        validate_run_id(run_id)
        print(json.dumps({"baseline_run_id": run_id, "server_job_id": server_id}, sort_keys=True))
        prepared_evaluator = add_evaluator_identity(
            evaluator_command, evaluator_image, evidence, run_id
        )
        validate_submission_command(prepared_evaluator)
        evaluator_id = jobs.submit(prepared_evaluator)
        deadline = clock() + monitor_timeout
        while clock() < deadline:
            server_status = _job_status(jobs.inspect(server_id))
            evaluator_status = _job_status(jobs.inspect(evaluator_id))
            if server_status in TERMINAL_FAILURES or server_status in TERMINAL_SUCCESS:
                raise JobControlError(f"serving job stopped while evaluation was active ({server_status})")
            if evaluator_status in TERMINAL_SUCCESS:
                cancel_once(server_id)
                return server_id, evaluator_id
            if evaluator_status in TERMINAL_FAILURES:
                raise JobControlError(f"evaluator job ended unsuccessfully ({evaluator_status})")
            sleep(POLL_SECONDS)
        raise JobControlError("evaluator monitoring deadline expired")
    except BaseException as error:
        if evaluator_id:
            try:
                cancel_once(evaluator_id)
            except Exception as cleanup_error:
                error.add_note(f"evaluator cancellation remains unconfirmed and may require manual cleanup: {cleanup_error}")
        if server_id:
            try:
                cancel_once(server_id)
            except Exception as cleanup_error:
                error.add_note(f"server cancellation remains unconfirmed and may require manual cleanup: {cleanup_error}")
        raise


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run the prepared Baseline A two-job plan after launch approval.")
    parser.add_argument(
        "--spec", default="projects/minimum_safe_action/generated/baseline_a_preparation/job_spec.json"
    )
    default_hf = os.environ.get("HF_CLI") or shutil.which("hf")
    if not default_hf:
        default_hf = str(Path.home() / ".local" / "bin" / ("hf.exe" if os.name == "nt" else "hf"))
    parser.add_argument("--hf-executable", default=default_hf)
    args = parser.parse_args(argv)
    repository_root = Path(__file__).resolve().parents[2]
    if Path.cwd().resolve() != repository_root:
        raise SystemExit("Baseline A controller must be run from the repository root")
    try:
        spec = json.loads(
            Path(args.spec).read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        validate_prepared_launch_spec(spec)
    except (OSError, UnicodeError, json.JSONDecodeError, JobControlError):
        raise SystemExit("Baseline A launch BLOCKED: launch specification is unreadable or invalid") from None
    server_command = spec["hf_cli_commands"]["server"]
    evaluator_command = spec["hf_cli_commands"]["evaluator"]
    jobs = HfJobsCli(args.hf_executable, launch_spec=spec)
    server_id, evaluator_id = execute_two_job_plan(
        server_command,
        evaluator_command,
        spec["evaluator"]["image"],
        jobs=jobs,
    )
    print(json.dumps({"server_job_id": server_id, "evaluator_job_id": evaluator_id}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
