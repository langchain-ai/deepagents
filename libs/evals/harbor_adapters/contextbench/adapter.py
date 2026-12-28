"""Generate Harbor tasks from Context-Bench filesystem records."""

from __future__ import annotations

import json
import re
import shlex
import shutil
from pathlib import Path

_TASK_ID_RE = re.compile(r"^cb-(?P<suite>[a-z0-9]+)-(?P<index>\d+)$")

_GROUND_TRUTH_CORRECTIONS: dict[tuple[str, str], str] = {
    # cb-cloud-78: upstream's verification query sorts the `MM/YY` expiry as
    # text, so it picks 02/26 (Katie Wells) over the earlier 06/25 (David Walker).
    (
        "Among people living in the same state as the owner of vehicle with "
        "license plate '123-DJR', whose credit card expires first?",
        "Katie Wells",
    ): "David Walker",
}
"""Corrected answers for upstream records whose ground truth is wrong.

Keyed by `(question, upstream answer)` so the vendored data stays identical to
upstream and a correction stops applying once upstream fixes the record.
"""


def vendor_dir() -> Path:
    """Return the directory containing vendored Context-Bench data.

    Defined as a function (rather than a module-level constant) so tests can
    monkeypatch it to point at a fixture directory.

    Returns:
        Path to the `vendor/` directory shipped alongside this module.
    """
    return Path(__file__).resolve().parent / "vendor"


def _templates_dir() -> Path:
    """Return the directory holding the verifier templates (`test.sh`, `judge.py`)."""
    return Path(__file__).resolve().parent / "templates"


def parse_task_id(task_id: str) -> tuple[str, int]:
    """Parse a `cb-<suite>-<i>` task id.

    Args:
        task_id: Identifier of the form `cb-<suite>-<i>`, where `<i>` is the
            zero-based line index into `filesystem_<suite>.jsonl`.

    Returns:
        A `(suite, line_index)` tuple.

    Raises:
        ValueError: If `task_id` does not match the expected `cb-<suite>-<i>` form.
    """
    match = _TASK_ID_RE.match(task_id)
    if match is None:
        msg = f"`task_id` {task_id!r} must match `cb-<suite>-<i>` (e.g. `cb-cloud-1`)"
        raise ValueError(msg)
    return match.group("suite"), int(match.group("index"))


def record_for_task_id(task_id: str) -> dict[str, object]:
    """Look up the Context-Bench record identified by a `cb-<suite>-<i>` task id.

    Args:
        task_id: Identifier of the form `cb-<suite>-<i>`.

    Returns:
        The parsed Context-Bench record (a JSON object).

    Raises:
        ValueError: If `task_id` does not match the expected `cb-<suite>-<i>` form.
        FileNotFoundError: If no vendored data exists for the parsed suite.
        IndexError: If the parsed line index does not identify a record.
    """
    suite, line_index = parse_task_id(task_id)
    source_jsonl = vendor_dir() / f"filesystem_{suite}.jsonl"
    if not source_jsonl.is_file():
        msg = f"No vendored Context-Bench data for suite {suite!r} (expected {source_jsonl})"
        raise FileNotFoundError(msg)
    return _read_record(source_jsonl, line_index)


def generate_task(
    *,
    source_jsonl: Path,
    source_files_dir: Path,
    output_dir: Path,
    task_id: str,
    line_index: int,
) -> Path:
    """Generate one self-contained Harbor task from a Context-Bench record.

    Args:
        source_jsonl: JSONL file containing Context-Bench records.
        source_files_dir: Directory containing the complete Context-Bench corpus.
        output_dir: Dataset directory that will contain the generated task.
        task_id: Identifier for the generated task directory.
        line_index: Zero-based record index in `source_jsonl`.

    Returns:
        Path to the generated Harbor task directory.

    Raises:
        TypeError: If the selected record has an unexpected shape.
        ValueError: If `task_id` can escape the output directory.
        IndexError: If `line_index` does not identify a record.
    """
    if Path(task_id).name != task_id:
        msg = "`task_id` must be a single directory name"
        raise ValueError(msg)

    record = _read_record(source_jsonl, line_index)
    task_dir = output_dir / task_id
    if task_dir.exists():
        # Regenerate cleanly: replace any existing task dir so a rerun overwrites
        # instead of failing on already-created subdirectories. Safe because the
        # guard above proved `task_id` is a single path component under output_dir.
        shutil.rmtree(task_dir)
    files_dir = task_dir / "environment" / "files"
    files_dir.mkdir(parents=True)
    _copy_corpus(source_files_dir, files_dir)

    agent_args = record.get("agent_args")
    question = record.get("input")
    answer = record.get("ground_truth")
    if (
        not isinstance(agent_args, dict)
        or not isinstance(question, str)
        or not isinstance(answer, str)
    ):
        msg = "Context-Bench record has an unexpected shape"
        raise TypeError(msg)
    answer = _GROUND_TRUTH_CORRECTIONS.get((question, answer), answer)
    extra = _extra_mapping(agent_args.get("extra"))

    _write_task_files(task_dir, question, answer, extra)
    return task_dir


def populate_corpus(dataset_dir: Path) -> int:
    """Regenerate each Context-Bench task's single-sourced, git-ignored files.

    Two kinds of per-task files are identical across every cloud task, so they
    are single-sourced and NOT committed (git-ignored per task):

    * the corpus under `environment/files/` (single-sourced in `vendor/files/`);
    * the invariant verifier files `tests/{test.sh,judge.py,rubric.txt}`
      (single-sourced in `templates/` and `vendor/rubric.txt`).

    This regenerates both from their single copies so Harbor can build and grade
    each task — run it before `harbor run --path <dataset_dir>`. The committed
    per-task `tests/case.json` (question + ground truth) is left untouched.

    Args:
        dataset_dir: Dataset directory containing generated task directories.

    Returns:
        The number of Context-Bench task directories populated.

    Raises:
        FileNotFoundError: If the vendored corpus directory does not exist.
    """
    dataset_root = dataset_dir.resolve()
    source_files_dir = vendor_dir() / "files"
    if not source_files_dir.is_dir():
        msg = f"No vendored Context-Bench corpus at {source_files_dir}"
        raise FileNotFoundError(msg)

    populated = 0
    for task_toml in sorted(dataset_root.glob("*/task.toml")):
        task_dir = task_toml.parent
        # Containment: only populate direct children of the dataset directory.
        if task_dir.resolve().parent != dataset_root:
            continue
        if 'source = "contextbench"' not in task_toml.read_text():
            continue
        files_dir = task_dir / "environment" / "files"
        files_dir.mkdir(parents=True, exist_ok=True)
        _copy_corpus(source_files_dir, files_dir)
        _copy_verifier_invariants(task_dir / "tests")
        populated += 1
    return populated


_VALID_TIERS = frozenset({"easy", "medium", "hard"})
_DIFFICULTY_LINE_RE = re.compile(r'^difficulty = ".*"$', re.MULTILINE)


def stamp_calibrated_tiers(dataset_dir: Path, calibration_path: Path) -> int:
    """Overwrite each frozen task's `difficulty` with its calibrated tier.

    The adapter writes `difficulty = source_difficulty` (the Context-Bench label)
    at generation time. After calibration this stamps the authoritative, measured
    tier from `calibration_path` into each task's `task.toml`, so the runnable
    dataset's metadata matches the calibrated composition. `source_difficulty` is
    left intact for provenance.

    Args:
        dataset_dir: Dataset directory containing generated task directories.
        calibration_path: JSON record with a `tasks` map of
            `{task_id: {"tier": "easy"|"medium"|"hard", ...}}`.

    Returns:
        The number of task directories whose difficulty was stamped.

    Raises:
        FileNotFoundError: If `calibration_path` is not a file.
        ValueError: If a task id is not a single path component or a tier is
            not one of `easy`/`medium`/`hard`.
    """
    if not calibration_path.is_file():
        msg = f"No calibration record at {calibration_path}"
        raise FileNotFoundError(msg)
    dataset_root = dataset_dir.resolve()
    tasks = json.loads(calibration_path.read_text()).get("tasks", {})
    stamped = 0
    for task_id, entry in tasks.items():
        if Path(task_id).name != task_id:
            msg = f"calibration task id {task_id!r} must be a single path component"
            raise ValueError(msg)
        tier = entry.get("tier") if isinstance(entry, dict) else None
        if tier not in _VALID_TIERS:
            msg = f"calibrated tier {tier!r} for {task_id!r} must be one of {sorted(_VALID_TIERS)}"
            raise ValueError(msg)
        task_toml = dataset_root / task_id / "task.toml"
        # Containment: only a direct child of the dataset dir with a task.toml.
        if task_toml.parent.resolve().parent != dataset_root or not task_toml.is_file():
            continue
        updated, count = _DIFFICULTY_LINE_RE.subn(
            f'difficulty = "{tier}"', task_toml.read_text(), count=1
        )
        if count:
            task_toml.write_text(updated)
            stamped += 1
    return stamped


def _read_record(source_jsonl: Path, line_index: int) -> dict[str, object]:
    records = [json.loads(line) for line in source_jsonl.read_text().splitlines() if line]
    return records[line_index]


def _extra_mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        msg = "Context-Bench record has an unexpected shape"
        raise TypeError(msg)
    return {key: item for key, item in value.items() if isinstance(key, str)}


def _copy_corpus(source_files_dir: Path, destination: Path) -> None:
    for source_file in sorted(source_files_dir.glob("*.txt")):
        shutil.copy2(source_file, destination / source_file.name)


def _copy_verifier_invariants(tests_dir: Path) -> None:
    """Copy the task-invariant verifier files into `tests_dir`.

    `test.sh`, `judge.py`, and `rubric.txt` are byte-identical across every task,
    so they are single-sourced (in `templates/` and `vendor/`) and git-ignored
    per task. Both task generation and `populate_corpus` lay them down from the
    single copy, mirroring how the shared corpus is handled. Only `case.json`
    (the per-task question + ground truth) is committed per task.
    """
    tests_dir.mkdir(parents=True, exist_ok=True)
    templates_dir = _templates_dir()
    shutil.copy2(templates_dir / "test.sh", tests_dir / "test.sh")
    shutil.copy2(templates_dir / "judge.py", tests_dir / "judge.py")
    shutil.copy2(vendor_dir() / "rubric.txt", tests_dir / "rubric.txt")


def _write_task_files(
    task_dir: Path,
    question: str,
    answer: str,
    extra: dict[str, object],
) -> None:
    environment_dir = task_dir / "environment"
    (environment_dir / "Dockerfile").write_text(
        "FROM python:3.12-slim\n\n"
        "# Pre-install curl at build time (the build phase has network) so the\n"
        "# in-sandbox agent's runtime bootstrap skips apt; runtime egress is then\n"
        "# all-HTTPS via the task's network allowlist.\n"
        "RUN apt-get update \\\n"
        "    && apt-get install -y --no-install-recommends curl ca-certificates \\\n"
        "    && rm -rf /var/lib/apt/lists/*\n\n"
        "COPY files/ /app/files/\n"
    )
    (environment_dir / ".dockerignore").write_text(
        ".env\n.env.*\n*.pem\n*.key\n*.crt\ncredentials.json\n.git\n__pycache__/\n.venv/\n.DS_Store\n"
    )
    (task_dir / "instruction.md").write_text(
        f"{question}\n\n"
        "Use only the files under `/app/files`. Write your final answer (and nothing else) "
        "to `/app/answer.txt`.\n"
    )

    solution_dir = task_dir / "solution"
    solution_dir.mkdir()
    (solution_dir / "solve.sh").write_text(
        f"#!/bin/sh\nset -eu\nprintf '%s\\n' {shlex.quote(answer)} > /app/answer.txt\n"
    )

    # Grade exactly as upstream Letta letta-evals does: an LLM `model_judge`
    # against the vendored `rubric.txt` (phrasing/name/number tolerant, buckets
    # 0.0/0.5/1.0), NOT string equality. `judge.py` reproduces the upstream
    # `RubricGrader` (OpenAI provider); it reads the per-task question and
    # ground truth from `case.json`, the rubric from `rubric.txt`, and the
    # agent's answer from `/app/answer.txt`. The judge model + credentials come
    # from the verifier environment the harness injects (`JUDGE_MODELS`,
    # `OPENAI_API_KEY`, `OPENAI_BASE_URL`); `api.openai.com` is already in the
    # task network allowlist below.
    tests_dir = task_dir / "tests"
    tests_dir.mkdir()
    _copy_verifier_invariants(tests_dir)
    # `case.json` is the only per-task verifier input (question + ground truth),
    # so it is committed; the invariant files above are single-sourced and
    # git-ignored (regenerated by `populate_corpus`), like the corpus.
    (tests_dir / "case.json").write_text(
        json.dumps({"input": question, "ground_truth": answer}, ensure_ascii=False) + "\n",
    )

    difficulty = _string_extra(extra, "difficulty")
    question_type = _string_extra(extra, "question_type")
    (task_dir / "task.toml").write_text(
        'version = "1.3"\n\n'
        "[metadata]\n"
        'source = "contextbench"\n'
        'suite = "cloud"\n'
        # `difficulty` is the authoritative bucket; it starts as the source
        # Context-Bench label and is overwritten by the measured tier via
        # `stamp_calibrated_tiers` once calibrated. `source_difficulty` preserves
        # the original label for provenance.
        f'difficulty = "{difficulty}"\n'
        f'source_difficulty = "{difficulty}"\n'
        f'question_type = "{question_type}"\n\n'
        "[environment]\n"
        # Allowlist (not no-network): the langgraph/dcode agent runs in-sandbox
        # and must reach its own infra (package mirrors + the selected model's
        # API) to bootstrap and answer. Arbitrary web stays blocked, so
        # answer-lookup is still prevented; LangSmith enforces this via its egress
        # proxy. The model-provider hosts cover every provider the scorecard
        # workflow can select (API endpoints only, never answer sources).
        'network_mode = "allowlist"\n'
        'allowed_hosts = ["astral.sh", "*.astral.sh", "github.com", '
        '"*.githubusercontent.com", "pypi.org", "*.pythonhosted.org", '
        '"api.smith.langchain.com", "api.anthropic.com", "api.openai.com", '
        '"generativelanguage.googleapis.com", "openrouter.ai", "*.baseten.co", '
        '"api.fireworks.ai", "ollama.com", "api.groq.com", '
        '"integrate.api.nvidia.com", "api.x.ai"]\n'
    )


def _string_extra(extra: dict[str, object], name: str) -> str:
    value = extra.get(name)
    if not isinstance(value, str):
        msg = f"Context-Bench record `agent_args.extra.{name}` must be a string"
        raise TypeError(msg)
    return value
