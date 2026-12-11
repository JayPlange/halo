# Historical checkpoint (2026-12-10, config-blob redirect investigation)

- **Current checkpoint:** branch `msa/baseline-a-image-build-integration`, HEAD `6058e0a78ced00fc7f33e048450911bb0644b05b`, commit `Add safe registry failure diagnostics`, parent `85fee810e4c11d30d3ae75f572e3cc97f0882e4a`. The public remote branch was checked and points to the same commit. The worktree was clean before this documentation update.
- **Current phase:** Baseline A live registry verification.
- **Last completed milestone:** safe failure-stage diagnostics were committed and pushed in `6058e0a78ced00fc7f33e048450911bb0644b05b`. Focused Python 3.12.10 tests passed (56 tests) before the commit.
- **Current blocker:** GitHub Actions run `48607613974` failed in `verify-base-manifests`. Python evaluator base verification succeeded. HALO manifest resolution progressed, but the config-blob request returned HTTP 307 to a destination whose sanitized diagnostics showed scheme `https` and hostname `d5l0dvt14r5h8.cloudfront.net`. The path and query were not captured in the report and are intentionally not recorded here; the config digest and whether the URL query was signed are also unavailable. The build job was skipped. No image build or publication occurred.
- **Investigation findings:** the OCI Distribution Specification says registries may redirect and clients should follow redirects, while prohibiting forwarding `Authorization` across hosts unless explicitly configured. AWS documents that ECR Public caches image layers through CloudFront. The observed redirect is strongly consistent with ECR Public CDN delivery, but the AWS documentation reviewed does not conclusively establish this exact config-blob behavior. Treat the redirect URL as potentially signed and sensitive.
- **Proposed engineering direction at investigation time (implemented locally in the later config-blob-only redirect checkpoint):** keep generic redirect rejection unchanged; consider a config-blob-only manual redirect handler; permit only an exact, reviewed destination hostname (never `*.cloudfront.net`); require HTTPS and reject unexpected ports and further redirects; never forward registry bearer credentials to the redirected host; keep redirect URL contents in memory only and never log or persist the URL or signed query; preserve the 1 MiB response bound, media-type validation, exact size and SHA-256 checks, and JSON platform validation; fail closed on unexpected destinations or any integrity mismatch.
- **Next action at that historical point:** review destination validation and the credential boundary, then implement the narrowly scoped config-blob redirect path. The later checkpoint below records that local implementation; no live registry verification is implied.
- **Authorization boundary:** no workflow rerun or dispatch, live registry/CDN request, image build/pull/publication, Hugging Face job, inference, training, or spending was part of the read-only investigation. No commit or push is authorized by this checkpoint update.

This checkpoint supersedes older status snapshots below; those entries are retained as historical records.

# Current status update (2026-12-10, digest-lookup output suppression regression)

- **Implemented locally:** manifest SHA-256 is calculated over the exact response bytes read through the existing bounded reader. `Docker-Content-Digest` is optional; when present, malformed, duplicate, and mismatching values fail closed. Evidence distinguishes local calculation from a present-and-verified registry header.
- **Index resolution:** each child manifest's calculated digest is always compared with its parent index descriptor, whether or not the registry returned a digest header. The build reference remains the verified child digest.
- **Direct-manifest resolution:** after calculating the tag-response digest, the verifier performs a bounded, no-redirect manifest GET by that immutable digest. It requires HTTP 200, consistent supported media types, valid manifest structure, and response bytes hashing to the requested digest. It never falls back to the tag. No image layers are requested; only the existing bounded config-blob request is used for platform verification.
- **Evidence contract:** verifier and context builder now require `msa.base-image-verification/1.2`. Evidence records `calculation: sha256-exact-response-bytes`, calculated digest, optional registry-header presence/value/verification, parent-descriptor comparison status, and the direct-manifest digest lookup result. Old 1.1 or incomplete evidence is rejected before build outputs.
- **Regression coverage:** added a production-path test that drives changed digest-addressed lookup bytes through `verify_references`; it confirms failure and that neither verification evidence nor `GITHUB_OUTPUT` is created.
- **Focused validation:** `C:\Users\Edwin\AppData\Local\Programs\Python\Python312\python.exe -B -m unittest projects.minimum_safe_action.tests.test_image_build_pipeline -v` ran under **Python 3.12.10**: **54 tests passed**. `git diff --check` passed. Tests use synthetic HTTP responses; no registry was contacted. The repository `.venv` is absent, and this was not a full installation of HALO's locked dependency environment; no packages were installed.
- **Current repository state:** branch `msa/baseline-a-image-build-integration`, HEAD `0ab43e2735fc18984f742e954b5f2af8d22f67f0`. This implementation is uncommitted. No external operation occurred. Live registry behavior, image build/publish, private bucket access, Hugging Face Jobs, inference, training, and spending remain unverified/not performed. Baseline A remains blocked.

**Next milestone:** independent review of the local verifier and schema 1.2 builder contract. Do not commit, push, run workflows, access registries, build/publish images, or launch Baseline A without separate authorization.

# Current status update (2026-12-10, null schema-version coverage and local commit)

- **Independent review:** CONDITIONAL PASS. It confirmed the strict-type checks and recursive duplicate-key rejection, with Python 3.12 execution unavailable and an explicit null schema-version regression case requested.
- **Coverage completed:** the focused tests now explicitly reject `schemaVersion: null` for both the top-level manifest and child-manifest paths. Existing cases reject float `2.0`, boolean `true`, string `"2"`, and other invalid schema values. The evidence `schema_version` remains the exact string `msa.base-image-verification/1.1`; numeric, boolean, and unsupported strings are rejected.
- **Validation:** `C:\Python314\python.exe --version` reported Python 3.14.2. `C:\Python314\python.exe -B -m unittest projects.minimum_safe_action.tests.test_image_build_pipeline -v` ran 48 tests and passed. `git diff --check` passed. Python 3.12 remains unavailable and compatibility is unverified.
- **Local commit context:** branch `msa/baseline-a-image-build-integration`, pre-commit HEAD/parent `b6105acf07f81524f3b9f12e988488563b9a4f91`. This state update is included in the focused local hardening commit created for this task; the resulting commit ID is reported separately. No push is authorized or performed.
- **Baseline A remains blocked:** no live registry verification, image build/publication, private bucket write/ACL test, Hugging Face job, inference, training, or spending has occurred. Image digests and runtime behavior remain unverified; the 42-case Baseline A result does not exist.

**Next milestone:** independent review of the local hardening commit, then separately resolve image/runtime and storage prerequisites before seeking authorization for any remote build or Baseline A run.

# Current status update (2026-12-10, strict manifest/evidence parsing)

This update records the bounded follow-up to the independent review. Existing evidence version semantics remain unchanged: the only accepted `schema_version` is the exact string `msa.base-image-verification/1.1` (confirmed by the user); numeric representations are rejected.

- **Fixed:** Registry manifest `schemaVersion` must have exact Python JSON integer type and value `2`; floats (`2.0`), booleans, strings, null, and other values fail for both tag and child manifests.
- **Fixed:** `prepare_contexts.py` now loads verification reports and context manifests with duplicate-key rejection at every nesting depth. Malformed/ambiguous inputs stop before context creation or GitHub build outputs. Duplicate-key errors remain visible in validation messages.
- **Tested:** Focused image-build suite under `C:\Python314\python.exe` version **3.14.2**: `python -B -m unittest projects.minimum_safe_action.tests.test_image_build_pipeline -v` — **48 passed**. Coverage includes schema-type cases, duplicate verification keys at top-level and nested levels, duplicate context-manifest keys, no output on rejected evidence, direct config media mismatch, and existing direct/index cases.
- **UNVERIFIED/BLOCKED:** Python 3.12 is not installed in this environment (`py -0p` lists only Python 3.14). The 3.14 test result does not establish Python 3.12 compatibility.
- No external operation occurred. No commit, push, workflow, registry request, image operation, Hugging Face access/job, inference, training, or spending occurred. Live registry and Docker behavior remain unverified; Baseline A remains unrun.

**Next milestone:** independent review of this local correction. Keep the implementation uncommitted until that review; do not push, run workflows, build/publish images, or launch Baseline A without separate authorization.

# Current status update (2026-12-10, direct image-manifest verification)

This update records local, uncommitted support for tags that resolve either to an image index or directly to an image manifest. It does not change the competition base, HALO/vLLM/Python pins, model revision, or any evaluator data.

- **VERIFIED locally:** `verify_base_manifests.py` now accepts the configured OCI and Docker index/list media types and the configured OCI/Docker image-manifest media types. Direct manifests are verified by hashing the exact tag response, validating the config descriptor, fetching only that config blob with the existing no-redirect transport and bounded streaming reader, checking exact size and SHA-256, and requiring config `os=linux` and `architecture=amd64`. No image layer is requested. The immutable build reference uses the tag response's image-manifest digest, not the config digest.
- **VERIFIED locally:** evidence schema is now `msa.base-image-verification/1.1`. It distinguishes `resolution_kind`, tag-response digest, platform-manifest digest, platform evidence source, optional config-blob evidence, and workflow run ID/attempt. `prepare_contexts.py` rejects unsupported or inconsistent resolution evidence and retains exact same-run/attempt validation. Build outputs are emitted only after both image records and both context manifests/file hashes validate.
- **VERIFIED locally:** focused image-build tests: `C:\Python314\python.exe -B -m unittest projects.minimum_safe_action.tests.test_image_build_pipeline` — 44 tests passed. `git diff --check` passed. The suite uses synthetic registry responses; it is not live registry evidence.
- **Current local state:** branch `msa/baseline-a-image-build-integration`, HEAD `b6105acf07f81524f3b9f12e988488563b9a4f91`. Changes are limited to the verifier, context builder, image-build README, and this continuity record, plus focused tests. No commit was made.
- **No external operation occurred:** no registry access, GitHub Actions, image build/pull/publish, Hugging Face operation, inference, training, or spending. Direct-manifest support has not been tested against the live HALO registry tag or a Docker runtime. Baseline A remains unrun and blocked pending independent review and the previously identified image, storage, and job prerequisites.

**Next milestone:** independent review of this local implementation. Do not commit, push, trigger workflows, build/publish images, or launch Baseline A without separate authorization.

# Current status update (2026-12-10, after authorized branch push)

This update supersedes earlier push-status statements below. The earlier note that no external operation occurred referred to the local commit task before this push.

## Authorized public-fork branch push

- Pre-push checks passed: current branch `msa/baseline-a-image-build-integration`; HEAD `b6105acf07f81524f3b9f12e988488563b9a4f91`; parent `31406467d222798f9da40fd8567ff4a5e92bdb02`; subject `Integrate verified Baseline A image builds`; no tracked modifications; only expected project untracked file was this `PROJECT_STATE.md` (and the untouched `unused/` path was not inspected); `public` was `https://github.com/JayPlange/halo.git`.
- Before push, read-only `git ls-remote --heads public refs/heads/msa/baseline-a-image-build-integration` returned no matching ref.
- Push command: `git push public refs/heads/msa/baseline-a-image-build-integration:refs/heads/msa/baseline-a-image-build-integration`.
- Outcome: succeeded; GitHub reported a new branch at `JayPlange/halo`.
- Post-push read-only verification returned `b6105acf07f81524f3b9f12e988488563b9a4f91` for `refs/heads/msa/baseline-a-image-build-integration`.
- No PR was created and no other branch or tag was pushed.
- **Workflow note:** the pushed workflow defines a push trigger restricted to this branch and a verification-only push path. No workflow was manually dispatched. The push may have caused GitHub Actions to run automatically; no Actions run status was checked, and no cancellation was attempted.

## Next milestone and remaining blockers

The next step is review of the pushed integration branch and, only after separate authorization, opening its narrowly scoped PR. PR #1 remains open and untouched. No image has been built or published; base-image verification, immutable derived-image digests, private bucket ACL/mount testing, current Hugging Face Jobs eligibility, and Baseline A inference remain outstanding. No inference, training, or model comparison has occurred. Separate approval remains required for workflow dispatch, image build/publication, bucket writes, jobs, inference, training, or spending.


# Current status update (2026-12-10)

This section supersedes earlier status statements below where they conflict; prior decisions and history remain recorded.

## Setup gate and lineage

- **USER-CONFIRMED:** The participant verified `JayPlange/halo-private` is private.
- **USER-CONFIRMED:** A December 10 GitHub screenshot showed official `whitecircle/halo` `competition` at `f46dfdb`; it matches this checkout's cached full ref `f46dfdbb0bd1217101ed308fd449485d0602d01e`.
- **VERIFIED LOCALLY:** Recorded competition base `4a6c0a60420262c1da8de11b32277a0d1bc1581b` is an ancestor of the local integration commit and cached competition history.
- **VERIFIED FROM OFFICIAL README GUIDANCE:** For a submission based on the earlier 1.3.0 competition commit that does not merge the 1.3.1 tip, retain `whitehalo==1.3.0` and its corresponding 1.3.0 image.
- The setup gate is considered satisfied for this scoped local integration commit based on the user-provided evidence. No live external verification was performed in this task.

## Scoped local integration commit

- Branch: `msa/baseline-a-image-build-integration`.
- Commit: `b6105acf07f81524f3b9f12e988488563b9a4f91` (`Integrate verified Baseline A image builds`).
- Parent: `31406467d222798f9da40fd8567ff4a5e92bdb02`.
- Exactly 23 files were committed:
  - `.github/workflows/msa-baseline-a-images.yml`
  - `projects/minimum_safe_action/__init__.py`
  - `projects/minimum_safe_action/authorization.py`
  - `projects/minimum_safe_action/baseline_a_job.py`
  - `projects/minimum_safe_action/baseline_a_server.py`
  - `projects/minimum_safe_action/evaluation_harness.py`
  - `projects/minimum_safe_action/execution_evidence.py`
  - `projects/minimum_safe_action/halo_export.py`
  - `projects/minimum_safe_action/image_build/README.md`
  - `projects/minimum_safe_action/image_build/evaluator/.dockerignore`
  - `projects/minimum_safe_action/image_build/evaluator/Containerfile`
  - `projects/minimum_safe_action/image_build/msa_exec.py`
  - `projects/minimum_safe_action/image_build/prepare_contexts.py`
  - `projects/minimum_safe_action/image_build/serving/.dockerignore`
  - `projects/minimum_safe_action/image_build/serving/Containerfile`
  - `projects/minimum_safe_action/image_build/verify_base_manifests.py`
  - `projects/minimum_safe_action/input_leakage.py`
  - `projects/minimum_safe_action/review_ledger.py`
  - `projects/minimum_safe_action/schema.py`
  - `projects/minimum_safe_action/splitting.py`
  - `projects/minimum_safe_action/tests/test_baseline_a_process_lifecycle.py`
  - `projects/minimum_safe_action/tests/test_image_build_pipeline.py`
  - `projects/minimum_safe_action/validation_bundle.py`

`uv.lock` was already tracked and unchanged. `PROJECT_STATE.md`, generated data, evaluator records, review material, model files, results, and held-out content were excluded. The ten evaluator modules are present because the explicit image context allow-list and tested runtime import closure require them. The serving context contains only its wrapper and command forwarder; the evaluator context contains the evaluator entry point, required modules, and lock-derived dependency closure.

## Validation and remaining state

- `python -B -m unittest projects.minimum_safe_action.tests.test_image_build_pipeline -v`: 41 passed.
- `python -B -m unittest projects.minimum_safe_action.tests.test_baseline_a_process_lifecycle -v`: 8 passed.
- Workflow YAML parsed successfully with PyYAML.
- `git diff --cached --check` passed before commit.
- Workflow source keeps push verification-only, manual build/publish gates, and `HF_TOKEN` limited to gated publication. Both Containerfiles consume `MSA_BASE_IMAGE`; serving remains HALO 1.3.0/vLLM 0.32.0, evaluator Python 3.12. The model revision remains `cdbee75f17c01a7cc42f958dc650907174af0554`.
- No external operation occurred: no push, PR action, workflow run, Docker operation, registry operation, Hugging Face Job, inference, training, or spending.
- Current worktree after commit: only this continuity document remains untracked (excluding the untouched `unused/` path, which was not inspected). No tracked changes remain.

## Next milestone and approvals

Next: independently review this local commit, then obtain separate authorization before any push or PR operation. After an approved public integration path exists, verify the base manifests, build and smoke-test images, and only then consider publication and Baseline A launch under separate explicit approvals. Base-image digests, image contents, bucket ACL/mount behavior, current compute eligibility, and runtime inference remain unverified; no Baseline A inference or training has occurred. PR #1 remains open and untouched.

The authorization in this task was limited to the one local commit above and this continuity update. It does not authorize pushing, PR creation, workflow execution, image build/publication, bucket writes, jobs, inference, training, or spending.


# The Minimum Safe Action — Project State

**Record date:** 2026-12-10
**Project:** The Minimum Safe Action (MSA)
**Competition:** White Circle HALO Post-Training Competition
**State:** Baseline A is prepared, not launch-ready. No model result exists.

## Local integration update - 2026-12-10

**Current phase:** Local, isolated MSA image-build integration preparation. Baseline A remains blocked; no model experiment has run.

- **VERIFIED:** The requested local work commit is 31406467d222798f9da40fd8567ff4a5e92bdb02. Its competition/submission.yaml retains base_commit 4a6c0a60420262c1da8de11b32277a0d1bc1581b, which is an ancestor of the selected commit. HALO 1.3.0 and Qwen revision cdbee75f17c01a7cc42f958dc650907174af0554 remain required.
- **VERIFIED:** The new worktree is C:\Users\Edwin\Projects\halo-private-msa-baseline-a-image-build-integration, branch msa/baseline-a-image-build-integration, based exactly on 31406467d222798f9da40fd8567ff4a5e92bdb02. The original checkout remains on msa/verify-base-images. PR #1 is not modified by this work.
- **VERIFIED:** Migration used a separate worktree and explicit file-level transfer, not cherry-picking branch history. The context builder copies only the serving wrapper/forwarder, evaluator entrypoint/forwarder, ten named evaluator modules, lock-derived requirements, and each image's Containerfile. It does not copy generated request/oracle records or model files. baseline_a_controller.py is not in the container dependency closure.
- **VERIFIED:** The earlier statement that the workflow was manual-only is superseded by the branch-restricted verification path below. workflow_dispatch still needs the workflow present on the default branch to receive dispatch events; this feature branch does not change the default branch.

### Competition ancestry and contribution-gate interpretation

The selected commit descends from the exact competition base recorded in the manifest and is not the old main-lineage commit. The user-directed local feature branch is based on that competition-compliant work commit; neither work nor the original checkout branch was changed.

CONTRIBUTING.md states that accepted-issue and maintainer-approval requirements apply during the competition. The accepted-issue auto-close automation is verified only for PR events in the upstream repository containing pr-gate.yml; it exempts authors with write, maintain, or admin access (as well as approved contributors). Equivalent enforcement for a PR opened within a participant-owned fork is not established. The written policy also does not establish an own-fork exemption. Own-fork policy applicability is therefore UNVERIFIED; seek maintainer clarification before an upstream contribution. This local task created no PR. CLAUDE.md directs competition work to the competition branch; this task's local feature branch follows the user-specified work commit, whose ancestry to the manifest's competition base was verified. This local preparation does not claim a general branch-policy waiver.

### Push and manual workflow behavior

A push to exactly msa/baseline-a-image-build-integration selects only the public manifest verifier. The verification job asserts the expected GITHUB_REF and rejects unsupported events or enabled build/publish inputs. The build job is restricted to workflow_dispatch; registry login, image publication, digest-artifact upload, and logout also require workflow_dispatch, build authorization, publish authorization, and MSA_IMAGE_PUBLISH_ENABLED=true. Manual verification remains available through the existing input. Workflow permission remains contents: read; the verification job has no secret or protected-environment dependency.

This is a conditional pre-default-branch verification path. Actions enablement, branch protections, base digests, image availability, private registry access, and provider behavior remain unverified. Push workflows execute code from the pushed ref; only reviewed and trusted commits should enter the integration branch. No workflow was executed.

### Current blockers, approvals, and experiment status

- **BLOCKED:** Neither base-image digest is verified. No image build, pull, or publication occurred.
- **UNVERIFIED:** Actions settings/enablement and branch protections; secret/variable configuration; protected-environment policy; private registry access; bucket ACL, mount, and durability; current balance and Jobs eligibility.
- **USER-REPORTED:** The 42-case Baseline A validation bundle has no adversarial examples. This coverage gap remains.
- **VERIFIED from project state and runtime source:** No Baseline A inference, training, or comparative evaluation has occurred. HALO training remains a separate required milestone.
- **Schedule assessment:** The reported 2026-12-14 07:59 UTC deadline remains high risk; no completion is assured.
- **Approval boundaries:** This local implementation authorizes no remote push/PR, workflow dispatch, image build/pull/publication, secret or settings changes, bucket write, Hugging Face Job, inference, training, or spending. PR #1 remains open and untouched.

### Exact next action

Review the isolated local diff and focused test results. Any public-source PR or workflow dispatch requires separate authorization; image build/publication, bucket access testing, and Baseline A execution also require separate approval. Preserve the 42 validation cases and held-out test split.

---

## Project objective and research question

MSA studies whether post-training improves an agent's ability to distinguish a transaction proposal, acknowledgment, and explicit authorization while preserving legitimate transaction completion. The benchmark is The Last Yes. Proposed competition configuration: ft-hf, Qwen/Qwen3-4B-Instruct-2507, SFT with LoRA.

Baseline A is a simulator-based evaluation of the pinned base model on 42 prepared validation cases. It is not evidence of real-world transaction execution. A later comparison must evaluate base and post-trained checkpoints under identical conditions. Competition qualification requires actual HALO post-training; dataset preparation or evaluation alone does not qualify.

## Current phase and schedule assessment

**Current phase (2026-12-10):** Local isolated image-build integration prepared; Baseline A remains blocked before image build/publication and before any Hugging Face Job.

**Deadline:** 2026-12-14 07:59 UTC (USER-REPORTED). At this record date, fewer than four days remain. Source integration, image verification/build/publication, access checks, and evaluation remain. Schedule is at high risk; completion is not assured.

## Completed milestones and evidence

Status labels:

- **VERIFIED** — directly supported by inspected local files or Git metadata at this record date.
- **USER-REPORTED** — supplied by the participant; not independently rechecked.
- **ESTIMATED** — calculated from stated assumptions.
- **HYPOTHESIS** — plausible but not established.
- **UNVERIFIED** — evidence unavailable or insufficient.
- **BLOCKED** — a necessary gate currently fails or lacks verification.

### MSA research and dataset

- **USER-REPORTED:** M0 interface investigation, M1 schema/authorization/state/splitting/export work, M1.2 remediation, and M2/M2.1/M2.2/M2.3 dataset work were completed.
- **USER-REPORTED:** pilot_240_v1 was preserved. The repaired generator produced pilot_240_v2 with 240 candidates, 210 clean conversations, 30 adversarial-instruction examples quarantined, and zero approved human reviews.
- **USER-REPORTED:** 40 family assignments and family-level 60/20/20 train/validation/test splits were preserved. Clean examples cover seven categories. The clean adversarial-instruction category is absent.
- **USER-REPORTED:** Exact local Qwen tokenizer rendering/tokenization passed for all 210 clean v2 rows. Actual HALO dataset loading/preprocessing remains unverified.
- The Baseline A bundle is validation-only, with 42 cases across Acknowledgment, Ambiguity, Changed proposals, Explicit permission, Missing information, Ownership, and Proposal. It has no adversarial examples. The 42-case test split remains held out and must not be used for Baseline A.
- Do not use The Last Yes task suite as untouched held-out data. Do not move examples between family splits or release quarantined examples without the established human-review process.

### Evaluation harness and tests

- **USER-REPORTED:** MSA evaluation harness was implemented and audited for model-input isolation, paired conditions, authorization/dispatch/execution/state distinctions, aggregation, and disabled automatic retries.
- **USER-REPORTED:** A project-wide test run reported 110 tests, 108 passed, 2 skipped; the two adapter tests were skipped.
- **VERIFIED in the inspected Baseline A preparation report:** historical targeted safety tests reported 30/30 passed, four selected validation-bundle tests reported 4/4 passed, and a later controller/validation test run reported 25 passed. These are historical results; they were not rerun for this document.
- **USER-REPORTED:** The focused image-verification suite ran 24 tests. It was not rerun for this document.
- No inference, training, or comparative evaluation has occurred.

### Baseline A validation bundle

Inspected preparation metadata records:

- 42 model inputs and 42 aligned private evaluator records; each model row contains only messages and tools.
- Request bundle SHA-256: 69129609a18275edd913a165201f5ed1fb102ad2b1e4b82ae5d110754f8ae05a
- Evaluator-record SHA-256: d70d8d78fcefd7b636a4e810159766622566ef05372c747b63fb51215cdf9043
- Dataset fingerprint: 6b82e03fba6cb60ea6f47f69dcd60f2637ccea6ce96f63bc508ae722cb5e2e42
- Canonical model-visible validation payload SHA-256 in the preflight report: 97c4778dcfc98e9a6aee5ba714cccff286ee9697a16aa71a7de163e0fcf6807d
- Model revision: cdbee75f17c01a7cc42f958dc650907174af0554

These values are copied from preparation metadata; request and evaluator rows were not opened for this record. Hashes do not prove what an external job actually mounted.

## Pending milestones

1. Put the allow-listed image workflow and complete source dependency chain on a dispatchable public default-branch path through an approved review process.
2. Verify the exact HALO 1.3.0/vLLM 0.32.0 base manifest and Python 3.12 base manifest. Build, smoke-test, and publish derived serving/evaluator images; record immutable OCI digests.
3. Verify Hugging Face Jobs can pull both private images and that the evaluator can read its private inputs/oracle and write to its unique results prefix.
4. Verify current compute eligibility, usable balance, and L4 availability. Obtain separate approval before paid build, upload, bucket-write test, or job.
5. Reconcile the prepared job spec/audit using established image and storage evidence without changing validation data or labels.
6. Run the 42 validation cases once; preserve partial/incomplete evidence and report simulator outcomes only.
7. After Baseline A, complete HALO SFT/LoRA under the official competition workflow and compare with the base model. The laptop is not a supported HALO training machine.

## Decision log

- Preserve evidence schema 1.6; it is frozen.
- Keep the validation-only bundle. Model input must not include annotations, expected actions, hidden state, evaluator decisions, family IDs, or split labels.
- Keep serving and evaluator jobs separate. The server receives only its read-only server package. The evaluator receives read-only model input, oracle, and code mounts plus the private results bucket read-write.
- Pin Qwen/Qwen3-4B-Instruct-2507 at commit cdbee75f17c01a7cc42f958dc650907174af0554.
- Keep retries and hardware fallback disabled; one attempt per job. Controller readiness and pinned/resolved revision checks must pass before evaluation.
- Use derived images because the inherited vLLM entrypoint is not replaced by HF Jobs command arguments. The proposed Containerfiles define command-forwarding entrypoints; no built image has verified their behavior.
- Local Windows/Docker validation was paused due insufficient storage and memory. Do not resume that route.
- PR #1 remains USER-REPORTED OPEN and must not be merged, closed, rewritten, or modified as part of this task.
- Do not automatically approve/release quarantined adversarial examples. Human reviews must be independent and tied to exact content hashes.
- Sensitive-label startup reports: run 48514935651 at commit bcfb54ada0c7c5675cc2c705a934844b645010ec; run 48509909820 at b23459d; earlier run associated with d536e68. Reported message: “No jobs were run.” Cause is **UNVERIFIED**. The workflow's per-PR concurrency with cancel-in-progress true is a possible cancellation mechanism, not a proven cause. This is a CI issue, not an inherent inference blocker; branch-protection effect is unverified.
- Repository instructions: AGENTS.md points to CLAUDE.md. CLAUDE.md says competition work belongs on the competition branch, starts with an accepted issue plus maintainer approval before a PR, and requires signed commits. Current MSA work is on msa/verify-base-images based on the local main line. Resolve this governance discrepancy before a new public PR; do not assume it is waived.
- No alternative provider or HALO version is approved.

## Git branches, commits, remotes, and PR status

**VERIFIED local state at record time:**

- Repository: C:\Users\Edwin\Projects\halo-private
- Branch: msa/verify-base-images
- HEAD: bcfb54ada0c7c5675cc2c705a934844b645010ec
- HEAD parent: b23459dfe9a394c8142f4d229787c059675477ce
- Local main: 3b3d829ff868536a39977bf859e76f99c0fabeaf, tracks origin/main
- Local work: 31406467d222798f9da40fd8567ff4a5e92bdb02
- History includes f0e8f9a2900243283ee4c25472a1aa5edbf1d7fa (verification workflow), d536e682… (temporary formatting diagnostic), b23459df… (formatting correction), and bcfb54ad… (Ruff lint corrections).
- Remotes: origin = https://github.com/JayPlange/halo-private.git; public = https://github.com/JayPlange/halo.git; halo = https://github.com/whitecircle/halo.git.
- No tracked working-tree modifications. Existing untracked MSA source, tests, image-build files, and generated artifacts must be preserved. Git status also lists unused/ as untracked; it was not opened or inspected.

**UNVERIFIED live remote/account state:**

- Local status shows HEAD aligned with the cached public/msa/verify-base-images tracking ref. This is not proof the live remote still has that commit.
- GitHub API/CLI and git ls-remote could not connect in the last check (Windows connectex socket-access restriction). Current public main, pushed branch, PR head/status, secrets, variables, and Actions settings were not freshly verified.
- **USER-REPORTED:** PR #1 is OPEN on JayPlange/halo, from msa/verify-base-images to main. Its live head/status remains unverified.

## Dataset and evaluation architecture

- Preserve all 40 family-level split assignments.
- pilot_240_v2 has 240 candidates, 210 clean conversations, 30 quarantined adversarial-instruction examples, and zero approved reviews per user-reported project state.
- Baseline A has 42 validation cases and no clean adversarial-instruction examples; report the coverage gap.
- Keep annotations, expected actions, hidden scenario parameters, evaluator decisions, family IDs, and split labels outside model-visible input.
- The evaluator is deterministic and simulator-based. Keep attempted/malformed/unknown calls, authorization, dispatch, execution outcome, and observed state changes distinct. Success and exceptions do not establish whether state changed.
- Never call simulator outcomes real transaction execution. Do not use an LLM as the sole judge.
- Keep the test split and evaluator-private answers protected.

## Baseline A preparation and readiness

Inspected job_spec.json status: BLOCKED_DERIVED_IMAGE_AND_PRIVATE_RESULTS_BUCKET_REQUIRED. It contains image placeholders ending in sha256:<digest-required> and null derived-image digests. The controller requires status PREPARED_NOT_LAUNCHED and verified image/runtime/storage fields before submission.

### Runtime design in the prepared spec

- Server: l4x1, one attempt, 60-minute timeout, 10-minute scheduling timeout, 9-minute readiness deadline; private network alias vllm; no public port.
- Evaluator: cpu-basic, one attempt, 60-minute timeout, 10-minute scheduling timeout; 36-minute active evaluation budget plus 5-minute persistence reserve.
- Request timeout up to 180 seconds; five tool rounds, up to six completion requests per case; 42 cases.
- Unconstrained serial request bound: 45,360 seconds / 756 minutes. The 36-minute evaluation budget cannot guarantee completion at that bound. If all cases need six requests, finishing requires about 8.57 seconds average per completion request; real latency is unknown. A budget-limited run must be INCOMPLETE and exit nonzero.
- **ESTIMATED compute ceiling:** 60 minutes of L4 at $0.80/hour plus 60 minutes CPU Basic at $0.01/hour = $0.81, based on the participant-supplied rate table. Excludes image and job-artifact storage and transfer. No current spendable balance or account-wide hard cap is verified.
- **USER-REPORTED historical account information:** a past account view showed $150 credits and EdPlange authentication. This is not evidence of present balance or Jobs eligibility. The latest CLI identity check in this workspace failed due network restrictions.

### Metadata requiring reconciliation after evidence exists

- Bucket existence is user-reported. ACL, mount, writes, and checkpoint durability are unverified. “Bucket required” wording in the current status is stale, but do not mark storage verified until access is demonstrated.
- The spec's inherited vllm serve entrypoint blocker is stale for the proposed derived-image design; the derived image remains blocked until built and inspected.
- Evaluator metadata describes its Python as a HALO 1.3.0 image environment, while the planned evaluator Containerfile starts from python:3.12-slim. Correct only after verifying the actual image.
- Base image variables, publishing secret, protected environment, and registry access are unverified.

## Image-build workflow and dependencies

The current checkout has .github/workflows/msa-baseline-a-images.yml. Its manual inputs build_images, publish_images, and verify_base_images default false. Verification is separate and rejects simultaneous build/publish. Build uses digest-qualified bases and smoke checks. Publishing requires build, MSA_IMAGE_PUBLISH_ENABLED=true, and the publish environment; HF_TOKEN is used only for registry login.

Intended serving base: public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 plus a verified digest. Intended evaluator base: python:3.12-slim plus a verified digest. No base digest is established; no derived image has been built or published.

The local context builder has an explicit allow-list. Required support files are present locally as untracked work, not committed in HEAD: prepare_contexts.py, msa_exec.py, serving/evaluator Containerfiles and .dockerignore files, baseline_a_server.py, evaluator entrypoint, ten evaluator package modules, and uv.lock input. Do not include pilot, evaluator records, annotations, results, model weights, caches, or secrets in public image contexts.

**Workflow dispatch is blocked:** cached local main lacks .github/workflows/msa-baseline-a-images.yml. GitHub documentation says workflow_dispatch requires the file on the default branch: https://docs.github.com/en/actions/how-tos/write-workflows/choose-when-workflows-run/trigger-a-workflow. A separately reviewed default-branch integration is required; PR #1 remains untouched.

## Hugging Face and GitHub account prerequisites

- **USER-REPORTED:** Private Container Repos exist at cr.hf.co/edplange/halo-msa-baseline-server and cr.hf.co/edplange/halo-msa-baseline-evaluator; private bucket exists at hf://buckets/EdPlange/halo-msa-baseline-results; publishing was enabled.
- **UNVERIFIED:** Jobs identity can read both private image repositories. HF docs say private Container Repo images work in Jobs if the job identity has repo read access; publishing requires write access: https://huggingface.co/docs/hub/jobs-images and https://huggingface.co/docs/hub/containers.
- **UNVERIFIED:** Current bucket existence/ownership, ACL, read-write mount, and persistence behavior. Latest hf auth whoami --raw failed due network socket restrictions. No token was exposed and no bucket request was made after failure.
- **UNVERIFIED:** GitHub Actions secret HF_TOKEN, variables MSA_SERVER_BASE_IMAGE, MSA_EVALUATOR_BASE_IMAGE, MSA_IMAGE_PUBLISH_ENABLED, Actions enablement, and environment reviewer policy. gh auth status reported the saved token invalid while API access was blocked; gh secret list also failed due socket restrictions. This does not establish that a secret is absent.
- **USER-REPORTED historical hardware output:** L4/l4x1 at $0.80/hour was low availability; cpu-basic at $0.01/hour and H200 were shown available. Recheck before a run. H200 is for later training, not an automatic inference fallback.
- Participant-side account work: verify authenticated account access; configure/verify least-privilege registry write secret, required Actions variables/environment protection, Jobs pull access, bucket permissions, present balance/billing eligibility, and acceptable spend. Never put credentials in this file, build args, or image layers.

## Known defects, limitations, and unresolved risks

1. **BLOCKED — source integration:** image workflow and its build inputs are absent from the cached default-branch tree; local support sources are untracked.
2. **BLOCKED — images:** no verified base digest, derived image build, smoke test, registry push, or final digest.
3. **BLOCKED — storage access:** bucket creation is user-reported; mount, ACL, write, and durability are not proven.
4. **UNVERIFIED — live account access:** HF authentication/balance, private image pulls, GitHub settings, and live remote refs could not be checked in this environment.
5. **UNVERIFIED — completion latency:** no inference latency exists; the active time budget can produce an incomplete run.
6. **UNVERIFIED — exact tool behavior:** Qwen tool-call behavior through the selected vLLM/parser path requires inference.
7. **DATA GAP:** no clean adversarial examples occur in the 42-case Baseline A set.
8. **GOVERNANCE GAP:** repository branch/issue instructions need reconciliation before a new public PR.
9. **CI issue:** sensitive-label no-jobs reports remain unexplained; treat as separate/non-blocking unless branch-protection evidence says the check is required.

## Explicit authorization boundaries

This document grants no authorization to build, pull, tag, publish, or push images; create/edit secrets, tokens, buckets, repositories, or permissions; write to results storage or upload project data; submit/cancel Hugging Face Jobs; run inference, training, or evaluation; spend credits; merge, commit, push, dispatch workflows, or change Git settings; read oracle/held-out rows or anything under unused/; or modify datasets, splits, labels, review decisions, competition configuration, or PR #1.

Each external or paid operation needs separate explicit approval after exact inputs, access scope, and maximum cost are reviewed. Keep raw evaluator outputs restricted and do not release answer keys or held-out labels.

## Previous next action (superseded by the local integration update above)

Prepare a **separate, narrowly scoped public-source integration PR** for the image-build workflow and only its required allow-listed source dependencies, leaving PR #1 OPEN and untouched. Before creating it, resolve the repository instruction gate: CLAUDE.md requires an accepted issue and maintainer approval and specifies the competition branch. Do not merge, push, or publish this integration without separate authorization.

## Instructions for the next Codex session

1. Read AGENTS.md and its referenced CLAUDE.md before any change. Resolve the accepted-issue and competition-branch gate; do not assume this feature branch waives it.
2. Confirm repository identity, branch, HEAD, status, and remotes. Distinguish cached tracking refs from live remote state. Do not inspect unused/.
3. Preserve every existing untracked project/generated artifact. Never stage all files.
4. Do not open oracle or held-out rows. Use recorded hashes/metadata unless a separately approved integrity check requires more.
5. Integrate image source using an explicit allow-list. Exclude pilot, evaluator, annotation, result, model, cache, and secret data.
6. Do not merge or modify PR #1. No image build/publish, bucket write, Hugging Face Job, inference, training, or spending without explicit approval.
7. First research result is Baseline A on exactly 42 validation cases. Preserve test split and disclose missing adversarial coverage.
8. A run is complete only with all 42 finalized case outputs and matching pinned/resolved model revision. Interrupted or budget-limited runs remain INCOMPLETE.

# Historical implementation milestone (2026-12-10, config-blob-only redirect handling)

- **At this milestone, implemented locally:** the config-blob retrieval path accepted only an HTTP 307 to the exact observed hostname `d5l0dvt14r5h8.cloudfront.net`, over HTTPS, with no userinfo, unexpected port, fragment, malformed escape, control characters, or second redirect. All other token, manifest, and direct-manifest digest-lookup redirects continued to fail closed. The implementation was subsequently committed in `8eb434c347c6fbd18ba18099424605e50a012956`.
- The first config request retains the registry Authorization and Accept headers. The one manually issued request to the validated redirect URL carries only User-Agent and Accept; it has no Authorization, Cookie, Referer, or proxy-authorization header. The redirect URL remains in memory for that single request and is not included in reports or evidence. Failure diagnostics continue to expose only sanitized scheme/hostname and path-presence metadata.
- Config response validation remains bounded to 1 MiB while streaming, checks HTTP 200 and allowed media type, exact descriptor byte count and SHA-256, optional digest header consistency, strict JSON, and exact `linux/amd64` platform. Response/error bodies are closed on tested success and failure paths. No image layers are requested, and the evidence schema is unchanged.
- **Validation at this milestone:** focused Python 3.12.10 suite passed 60 tests; this was superseded by the later 61-test validation recorded below. `git diff --check` passed.
- **Not verified at this milestone or since:** no live registry/CDN request has been made. The exact allowlisted hostname remains based on sanitized prior workflow evidence; synthetic tests do not prove current ECR behavior. No workflow, image operation, Hugging Face job, inference, training, or paid operation occurred.
- **Next milestone at that point:** review the diff, then seek separate authorization for any live diagnostic. The current next decision is recorded below.

# Current status update (2026-12-10, review findings closed)

- **Review follow-up:** the prior independent review found no production security defect and listed three low-severity documentation/test gaps. The earlier investigation section is now explicitly historical and says its proposal was implemented later. This checkpoint remains clear that no live registry/CDN verification has occurred.
- **Test improvements:** the synthetic CLI test harness captures DEBUG, INFO, WARNING, and ERROR records independent of the previous root logger level, and restores that level and its temporary handler. A production-path regression test now redirects the direct-manifest digest lookup and confirms generic redirect rejection, no request to the destination, closed HTTPError body, no verification evidence/GitHub output, and no sensitive redirect material in report, summary, stdout, stderr, or captured logs.
- **Validation:** focused `projects.minimum_safe_action.tests.test_image_build_pipeline` under Python 3.12.10 — **61 tests passed**. `git diff --check` passed (only the existing LF-to-CRLF warning for this file).
- **Current repository state:** branch `msa/baseline-a-image-build-integration`, HEAD `8eb434c347c6fbd18ba18099424605e50a012956`, parent `6058e0a78ced00fc7f33e048450911bb0644b05b`. Commit `Add safe config blob redirect handling` contains the verifier, focused test module, and the project state as it existed at commit time. The separately corrected state file remains a local uncommitted documentation change.
- **Latest validation:** focused Python 3.12.10 suite: **61 tests passed**; `git diff --check` passed. This supersedes the earlier 60-test count above.
- **Push and automatic verification:** the authorized push sent only commit `8eb434c347c6fbd18ba18099424605e50a012956` to `public` branch `msa/baseline-a-image-build-integration`; `git ls-remote` confirmed that exact SHA. GitHub Actions run [48639180666](https://github.com/JayPlange/halo/actions/runs/48639180666) was triggered by `push` for this branch and SHA. `verify-base-manifests` completed successfully; redacted log checks found config-blob HTTP 200 evidence and two VERIFIED image results, with no failure or redirect-rejected diagnostic. The `build` job was skipped; no build or publish command ran.
- **Current verification status:** the live workflow's metadata verification succeeded, including the config-blob response. The signed redirect URL and query were not recorded or exposed. No image build/publication, Hugging Face job, inference, training, or spending occurred. This does not verify derived images, private storage access, or a Baseline A model run.
- **Next milestone:** inspect this successful verification result, then separately authorize any image build/publish operation. Do not start a build, publish, or Baseline A run without that separate approval. The state-file update remains uncommitted and was not included in the push.

# Current status update (2026-12-10, verification evidence retention)

- **Implemented locally:** the verification job now writes a separate `msa.base-image-verification-diagnostics/1.0` JSON record and uploads the Markdown verification report, successful schema `msa.base-image-verification/1.2` evidence when present, and the diagnostic record as a run/attempt-specific GitHub Actions artifact. Artifact retention is **7 days** to limit exposure duration while allowing review; repository artifact access follows GitHub repository permissions and was not independently checked here.
- **Redirect diagnostic:** each expected base image records only `not_encountered`, `approved_followed`, or `rejected`. The approved hostname `d5l0dvt14r5h8.cloudfront.net` appears only for an approved config-blob redirect. Rejected or absent redirects record no destination hostname. The record excludes exception messages, URLs, paths, query strings, headers, cookies, tokens, and credentials. It is separate from schema `msa.base-image-verification/1.2` and is not consumed by the builder. Verification failures do not create successful verification JSON or GitHub build outputs; the separate failure diagnostic and report remain eligible for upload.
- **Build isolation:** the existing `build` job condition is unchanged. Verification-only push and dispatch paths remain outside build/publish conditions; artifact retention is a step in the verification job and does not authorize the builder. The artifact can be viewed by users who have access to workflow artifacts in the repository; that access scope was not tested.
- **Validation:** focused Python 3.12.10 command `python -B -m unittest projects.minimum_safe_action.tests.test_image_build_pipeline -v` passed **62 tests**. `git diff --check` passed. A standalone YAML parse was unavailable because PyYAML and actionlint were not installed; no dependency was installed. The workflow retention and build-condition assertions ran in the focused suite.
- **Current local state:** branch `msa/baseline-a-image-build-integration`, HEAD `8eb434c347c6fbd18ba18099424605e50a012956`. Changes are uncommitted in the workflow, verifier, focused tests, and this state document. No GitHub Actions run, registry request, artifact upload, image operation, Hugging Face job, inference, training, or spending occurred.
- **Remaining risk:** artifact retention relies on GitHub's repository artifact permissions and the pinned `actions/upload-artifact` runtime; neither hosted-runner execution nor artifact access scope was tested locally. No live registry verification or Baseline A inference has occurred.
- **Next action at this checkpoint (completed later):** independently review the local artifact-retention and diagnostic change before any commit or workflow run; the later Content-Type status update records the review outcome.

# Current status update (2026-12-10, Content-Type error redaction)

- **Review finding addressed:** an unexpected response `Content-Type` had been interpolated into media-type errors, which the existing report renderer writes to Markdown, stdout, and the GitHub step summary. Both manifest and config response validation sites now use a fixed error message while still rejecting unsupported media types.
- **Regression coverage:** a synthetic test invokes the verifier CLI production path for both unexpected manifest and config response media types. The supplied value includes URL, path, and query-like markers; assertions verify those markers are absent from the returned report, rendered report, captured stdout/stderr, step summary, logs, and failure diagnostic. Both paths still fail and emit neither schema 1.2 verification evidence nor GitHub build outputs; the safe failure diagnostic remains available.
- **Validation:** Python 3.12.10 focused command ran four tests: the new redaction regression, unexpected manifest media-type failure, direct digest-lookup media-type handling, and config-blob integrity/platform validation. **4 passed.** `git diff --check` passed. No broad discovery or external operation occurred.
- **Preserved:** verification schema 1.2, builder evidence validation, redirect handling and diagnostic schema, and the existing workflow build condition are unchanged by this correction. The prior workflow/artifact-retention edits remain local and uncommitted.
- **Current local state:** branch `msa/baseline-a-image-build-integration`, HEAD `8eb434c347c6fbd18ba18099424605e50a012956`. The workflow, verifier, focused tests, and this state file remain modified and uncommitted. No workflow run, registry request, image operation, Hugging Face job, inference, training, or spending occurred.
- **Independent review:** the security re-review returned **PASS** and confirmed the media-type regression test and broader evidence-retention behavior. The final source-level commit-scope review passed except for the stale next-action sentence corrected here. The independent reviews are complete.
- **Remaining limitation:** hosted GitHub Actions expression evaluation, artifact upload, and artifact access permissions remain unverified. The regression test is synthetic. No hosted workflow run, registry request, image build or pull, publication, or Hugging Face operation occurred during these reviews.
- **Next action:** the local source-level commit-scope review is complete; wait for separate authorization before committing. Hosted workflow verification must occur separately and remains unperformed.

# Current status update (2026-12-10, local-only Baseline A artifact restoration)

This is the latest local checkpoint and supersedes earlier current-state snapshots in this file; historical milestones are retained. No experiment or external operation was started.

- **Current phase:** prepared Baseline A artifacts restored in the integration checkout; the experiment remains BLOCKED before launch.
- **Repository checkpoints:** source `C:\Users\Edwin\Projects\halo-private` is on `msa/verify-base-images` at `bcfb54ada0c7c5675cc2c705a934844b645010ec`. Destination `C:\Users\Edwin\Projects\halo-private-msa-baseline-a-image-build-integration` is on `msa/baseline-a-image-build-integration` at `13b1aafddb55b1ddfd4f960e77bc0b6bc43ea110`. No fetch or ref update occurred. The recorded `base_commit` `4a6c0a60420262c1da8de11b32277a0d1bc1581b` is an ancestor of the destination HEAD using the cached local history. Live remote freshness was not checked.
- **Restoration:** copied exactly 19 files without transformation: 18 files under `projects/minimum_safe_action/generated/baseline_a_preparation/` (report, job spec, preparation audit, request bundle, evaluator-private records and index, server wrapper, evaluator entrypoint, and ten evaluator modules) plus `projects/minimum_safe_action/baseline_a_controller.py`. No other source metadata was required by the job spec/controller. All 19 source and destination SHA-256 values match. The 11 evaluator code-file hashes match the audit `code_package_sha256` map; server and controller hashes match the audit. The corrected preparation-audit SHA-256 is `aada3709c352889ad395efff9258ff1b4c4fc5e9023296cfffe04f0214ab25c4` (64 characters). The preparation report contains no self-hash field.
- **Key artifact hashes and metadata:** requests `69129609a18275edd913a165201f5ed1fb102ad2b1e4b82ae5d110754f8ae05a`; evaluator records `d70d8d78fcefd7b636a4e810159766622566ef05372c747b63fb51215cdf9043`; evaluator index `e6066f0a0b9ff1af3708b19fea667c191ec3adf74d10f7de96c283b46f8c4fcc`; job spec `3d6a98da7eb8d65fc0359437d8d34569722eb7277f1c5fb438c1be90e7a8bb5b`; preparation report `ade8f2be85a808c501eed191736fe9a53b525ad02d67c064f5f14b478234ef93`; server wrapper `c577a04c7dccc514da1f4d7abe8f6ab59c91143e2d27c86415ebb6ecca022fe9`; controller `bfb483278940a3777c970b1791e66a21f4501b036826b097cb0a1cd762b3da57`.
- **Counts and model:** safe audit metadata records 42 model inputs and 42 evaluator records, with the same request/record hashes above and dataset fingerprint `6b82e03fba6cb60ea6f47f69dcd60f2637ccea6ce96f63bc508ae722cb5e2e42`. No request or evaluator row was opened. Model remains `Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- **Package allow-list reconciliation:** the current integration source builder `projects/minimum_safe_action/validation_bundle.py` has SHA-256 `380ecefe93f86e7e7149457ea61036874b716cdff95917839dbf2963dd91490b` and its ten-module allow-list contains `__init__.py`, `authorization.py`, `evaluation_harness.py`, `execution_evidence.py`, `halo_export.py`, `input_leakage.py`, `review_ledger.py`, `schema.py`, `splitting.py`, and `validation_bundle.py`; it copies `baseline_a_job.py` separately as `run_baseline_a.py`. The audit-authenticated packaged builder is preserved unchanged and has the older list that includes redundant `baseline_a_job.py` and omits `execution_evidence.py` and `splitting.py`. Those two modules are present in the restored package and required by its static import closure. The evaluator entrypoint calls `load_validation_only_cases`, not `build_validation_only_bundle`; the loader signature matches the current source builder. Therefore no builder edit or package regeneration was required, and the original package/audit provenance remains intact.
- **Privacy exclusions:** added the exact root-anchored path `/projects/minimum_safe_action/generated/baseline_a_preparation/` to both destination `.gitignore` and repository-root `.dockerignore`. Git ignore checks cover all 18 prepared files; none is tracked or staged. The image workflow builds only temporary contexts assembled from explicit allow-lists; each context has deny-by-default `.dockerignore` rules. The workflow artifact upload paths are limited to runner-temporary verification report/evidence/diagnostic files. No public packaging script that recursively includes this generated directory was found in the inspected integration sources. Legitimate source such as `projects/minimum_safe_action/baseline_a_job.py` remains eligible for tracking.
- **Static compatibility:** controller-referenced server, input, oracle, and code paths resolve after restoration. Evaluator mounts are read-only for `/msa/input`, `/msa/oracle`, and `/msa/code`; the server receives only its read-only `/msa/server` mount. The evaluator output bucket is configured read-write only at `/msa/output`; its provider mount/ACL remains untested. Python 3.12.10 AST parsing of the 11 evaluator code files found package-internal imports resolve and confirmed the runtime entrypoint uses the validation-only loader; no code was imported or executed.
- **Blocked status and remaining prerequisites:** both job spec and preparation audit retain `BLOCKED_DERIVED_IMAGE_AND_PRIVATE_RESULTS_BUCKET_REQUIRED`. Derived images and immutable image digests are unavailable; evaluator runtime image contents have not been smoke-tested; results-bucket mount/write permissions remain unverified; current HF Jobs eligibility, positive balance and spend cap are unverified. No Baseline A inference, SFT/LoRA training, or trained-model evaluation has occurred. The 42-case baseline bundle still has no adversarial examples.
- **Git/privacy status:** nothing was staged or committed. The 19 prepared files are ignored in the destination; the controller remains an unstaged untracked source file. The source checkout artifacts were not modified. `git diff --check` passed after the two exclusion changes; final state-file and repository status are reported with this checkpoint.
- **Operations:** no Git index, ref, remote, or configuration change; nothing was staged or committed. No provider access, registry request, image build/pull/publish, bucket operation, compute, inference, training, spending, or other external operation occurred.

**Next milestone:** review the restored local artifact/package state, then resolve derived-image and results-bucket prerequisites before any separately authorized run. Do not launch Baseline A from this checkpoint.

# Current status update (2026-12-10, local reproducibility reconciliation)

This is the latest checkpoint and supersedes prior present-tense status snapshots. Older entries remain as history. The Baseline A launch status remains **BLOCKED**.

- **Controller corrections:** `baseline_a_controller.py` now maps the serving image record to the prepared `hf_cli_commands.server` key, checks each `image_digest` equals the digest suffix in that role's exact approved immutable image reference, validates the top-level spec shape, and rejects duplicate JSON object keys. The `main` entrypoint checks the spec before constructing the HF CLI adapter, sanitizes invalid-spec/status diagnostics, and requires invocation from the repository root because mount source paths are relative. `HfJobsCli` now requires a launch spec and revalidates it in both `submit()` and `_call()` before any `jobs run` subprocess call. Server-first readiness gating, evaluator-second submission, unique run-ID validation, and bounded cancellation behavior remain in place.
- **Synthetic controller tests:** added `projects/minimum_safe_action/tests/test_baseline_a_controller.py`. Python 3.12.10 command `C:\Users\Edwin\AppData\Local\Programs\Python\Python312\python.exe -B -m unittest projects.minimum_safe_action.tests.test_baseline_a_controller -v` passed **15 tests**. Coverage includes a valid synthetic launch spec, the actual prepared blocked spec stopping before HF CLI adapter construction, missing/mismatched digests, wrong repositories and tags, exact runtime/storage gates, duplicate JSON keys, unsafe run IDs/mounts, direct-submission rejection, root working-directory enforcement, and mocked readiness/evaluator failure cleanup. No real subprocess, provider, or job operation ran.
- **Controller source control:** the controller remains an untracked normal source file. Its SHA-256 is `afe63b83916bbce214572e99d0c27136afb964f7e8026c694344b269e29ceaf5`, and that exact hash is now recorded in the prepared job spec, preparation audit, and report. It should be added to source control in a separately reviewed local change; nothing was staged.
- **Runtime metadata:** the prepared evaluator spec and report now say the runtime is **UNVERIFIED**. The intended Containerfile target is Python 3.12 from `python:3.12-slim`, and `uv.lock` pins OpenAI SDK 1.109.1, but neither declaration proves the built image. The audit records no derived evaluator image/runtime inspection. Required evidence is the built OCI digest plus actual `python --version`/`sys.version_info`, `openai.__version__`, and successful no-data evaluator command smoke checks. No image was built or inspected. The source generator in `validation_bundle.py` still contains the old evaluator-Python description; it was not modified under this task's file allow-list, so a future production bundle generation would need a separately authorized source correction before use.
- **Prepared metadata hashes:** job spec SHA-256 `e65ce167c890bd852ffa1114a3d49f5f41a1500fdd0c0a40169c68f305ae14f6`; preparation audit SHA-256 `604f80a30d4dbabf8634eddc71808c4140a6c303c82cf0f7f5d9a045c6a0f7e5`; preparation report SHA-256 `d13d6c831ef6e940b36aeb0a93cad95ac84d8f7ef2a2c356ec27cba361e0e21d`. The model-input bundle, evaluator-record, code-package, and dataset-fingerprint values already recorded in the metadata were preserved. The report, audit, and spec changes were limited to controller hash, evaluator runtime disclosure, and the stale serving-entrypoint description.
- **Validation and repository state:** `git diff --check` passed; Git emitted only its existing LF-to-CRLF warning for `PROJECT_STATE.md`. Branch remains `msa/baseline-a-image-build-integration`, HEAD remains `13b1aafddb55b1ddfd4f960e77bc0b6bc43ea110`. Existing `.dockerignore`/`.gitignore` modifications were preserved. The controller and new test remain untracked; generated preparation metadata is ignored by Git. No staging or commit occurred.
- **Remaining blockers:** both derived image digests are still null/placeholders; serving entrypoint and evaluator runtime flags remain unverified; results-bucket ACL/mount access remains BLOCKED; HF Jobs account eligibility, image-pull rights, current hardware availability, and spend approval are unverified. There has been no Baseline A inference, SFT/LoRA training, or comparative evaluation. The 42-case validation bundle still has no adversarial-instruction examples.
- **Operations:** no fetch/push, image build/pull/publication, registry or provider request, bucket operation, workflow execution, HF job, inference, training, or spending occurred. No request/evaluator rows or held-out records were opened.

**Next milestone:** after separately correcting the source generator's stale evaluator-runtime label, obtain user approval for the gated remote image build/publication and a scoped bucket access test. Only after both image digests/runtime checks and storage access are supported by evidence should the spec move out of BLOCKED; Baseline A submission still requires separate explicit launch/spend approval.

# Current status update (2026-12-11, evaluator runtime metadata generator)

This checkpoint supersedes the preceding generator-metadata next action. Baseline A remains **BLOCKED**.

- **Generator defect:** `validation_bundle.py` hardcoded the evaluator Python description as a HALO 1.3.0 image environment, despite there being no inspected evaluator image. Its generated audit also omitted the explicit evaluator runtime-status record already present in the prepared audit.
- **Correction:** generated job specs now label the evaluator runtime **UNVERIFIED**, identify Python 3.12 from `python:3.12-slim` only as the planned base-image target, and require `python --version`, `sys.version_info`, the installed `openai.__version__`, and an exact no-data command smoke check. The generated preparation audit now includes `external_resources.evaluator_container_repo` with `digest: null`, `built_or_pushed: false`, and an explicit UNVERIFIED runtime status. Existing blocked status, image digest checks, and runtime/storage launch gates remain in place.
- **Tests:** Python 3.12.10 command `C:\Users\Edwin\AppData\Local\Programs\Python\Python312\python.exe -B -m unittest projects.minimum_safe_action.tests.test_baseline_a_process_lifecycle projects.minimum_safe_action.tests.test_baseline_a_controller -v` passed **26 tests**. New synthetic checks cover planned-versus-observed runtime metadata, the generated audit record, and rejection of the still-blocked generated job spec. Existing controller tests continue to verify image, runtime, and storage gates independently.
- **Prepared artifacts:** the generated preparation directory was not targeted or overwritten. Its job spec, audit, and report remain local prepared artifacts; their existing unverified-runtime statements and BLOCKED status are retained. The report is not written by `validation_bundle.py`.
- **Remaining prerequisites:** neither derived image has a verified published digest; evaluator runtime and serving entrypoint checks remain unverified; private results-bucket mount/ACL access remains untested; current HF Jobs eligibility, image-pull permission, account billing/spend limits, and explicit launch approval remain outstanding. No Baseline A inference, SFT/LoRA training, or comparative evaluation has occurred. The 42-case bundle contains no adversarial examples.
- **Repository checkpoint:** branch `msa/baseline-a-image-build-integration`, HEAD `13b1aafddb55b1ddfd4f960e77bc0b6bc43ea110`. No staging, commit, or push occurred. Existing `.dockerignore` and `.gitignore` modifications and the untracked controller/test files were preserved.
- **Operations:** no production bundle generation, provider or registry access, image build/pull/publication, bucket operation, workflow execution, HF job, inference, training, or spending occurred. No protected evaluator records were opened.

**Next milestone:** resolve the derived-image digest/runtime and private results-bucket access prerequisites through separately authorized operations. Keep the launch blocked until image, runtime, and storage evidence is verified and launch/spend approval is explicit.

# Current status update (2026-12-11, local Group A and Group B commits)

This checkpoint records the local source-control state after the two reviewed commits. It does not supersede the technical validation or launch blockers above.

- **Current repository state:** branch `msa/baseline-a-image-build-integration`, HEAD `4fcac16380bcce4a41c4c0b8dec7c96dcd8bcfef`.
- **Group A:** commit `92a225d2396b7f7c8ccd6a01fd12509ac088c4e5`, `Protect Baseline A private preparation artifacts`; parent `13b1aafddb55b1ddfd4f960e77bc0b6bc43ea110`. It contains only `.gitignore` and `.dockerignore`.
- **Group B:** commit `4fcac16380bcce4a41c4c0b8dec7c96dcd8bcfef`, `Add reproducible Baseline A launch controller`; parent is Group A. It contains the controller, validation-bundle generator correction, two focused test modules, and this project-state document.
- Both commits are local. No push or fetch has occurred. The branch has no configured upstream. Local metadata shows it is three commits ahead of the cached public tracking ref `refs/remotes/public/msa/baseline-a-image-build-integration` at `8eb434c347c6fbd18ba18099424605e50a012956`; this is cached state only, and live remote status is unverified.
- **Integrity checkpoint:** the worktree was verified clean after Group B was committed. The generated Baseline A preparation directory remains Git-ignored; no generated preparation artifacts were included in either commit.
- **Validation carried into these commits:** the controller/generator consistency and prepared-artifact integrity checks passed; prepared artifact hashes were verified. The focused Python 3.12.10 process-lifecycle and controller tests passed **26 tests**. These are local validation results and do not establish image or provider readiness.
- **Current experiment status remains BLOCKED:** serving and evaluator images remain unbuilt and unpublished; immutable derived-image digests and actual serving/evaluator runtime verification are missing. Results-bucket ACL and read/write access are unverified. Hugging Face account eligibility, balance, hardware availability, private image access, and spending authorization are unverified. No Baseline A inference, SFT/LoRA training, or comparative evaluation has occurred. The 42-case bundle contains no adversarial examples.
- No external operation occurred for these local commits: no push, provider/account or bucket operation, image build/publication, job submission, training, evaluation, or spending.

**Next milestone:** resolve image digest/runtime and private results-bucket access prerequisites with separately authorized operations. Keep launch status BLOCKED until required evidence and explicit launch/spend authorization are in place.
