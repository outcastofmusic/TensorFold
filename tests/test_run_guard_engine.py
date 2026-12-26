"""Which engine run.sh starts for the decision model on GUARD_PORT: our KnowLine Engine (spark-engines) or
`tensorfold serve`. The tests run run.sh against a fake docker and a fake curl in PATH, and read the docker commands
it sent."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_DOCKER = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
d = Path(os.environ["FAKE_DIR"])
with open(d / "docker.log", "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
running = d / "running"
names = set(running.read_text().split()) if running.exists() else set()
a = sys.argv[1:]
if a[:1] == ["ps"]:
    print("\n".join(sorted(names)))
elif a[:1] == ["run"] and "-d" in a:
    if (d / "boot-fails").exists():
        sys.exit(0)                              # the container starts and exits at once
    names.add(a[a.index("--name") + 1])
elif a[:2] == ["rm", "-f"]:
    names.discard(a[2])
running.write_text("\n".join(sorted(names)))
"""

FAKE_CURL = """#!/bin/sh
[ -e "$FAKE_DIR/curl-fails" ] && exit 7
exit 0
"""


@pytest.fixture()
def box(tmp_path):
    """A model folder, a decision model folder, a state folder and the fakes."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL)):
        (bin_dir / name).write_text(text)
        (bin_dir / name).chmod(0o755)
    models = tmp_path / "models"
    (models / "KnowLine-4B-Gen5.5-serve").mkdir(parents=True)
    (models / "KnowLine-4B-Gen5.5-serve" / "label_readout.json").write_text("{}")
    (models / "Qwen3.8-Flash-Next-exl3-3.05bpw").mkdir()
    (models / "Qwen3.8-Flash-Next-exl3-3.05bpw" / "config.json").write_text("{}")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GUARD", "CLEF", "TF_SWAP"))}
    env.update(FAKE_DIR=str(tmp_path), PATH=f"{bin_dir}:{os.environ['PATH']}", MODELS=str(models),
               XDG_STATE_HOME=str(tmp_path / "state"), DFLASH2="0")
    return tmp_path, env


def run(box, *args, **extra):
    _, env = box
    return subprocess.run(["bash", str(ROOT / "run.sh"), *args], env={**env, **extra}, capture_output=True,
                          text=True, timeout=60, check=False)


def guard_runs(box):
    """The argv of every `docker run` that started guard-serve, in order."""
    tmp, _ = box
    log = tmp / "docker.log"
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [c for c in calls if c[:1] == ["run"] and "guard-serve" in c]


def engine_of(argv):
    if "tensorfold" in argv and argv[argv.index("tensorfold") + 1] == "serve":
        return "tensorfold"
    if "spark-knowline:serve" in argv:
        return "spark"
    return None


def test_guard_spark_starts_the_engine_image_with_the_guards_arguments(box):
    tmp, _ = box
    done = run(box, "guard", "spark")
    assert done.returncode == 0, done.stderr
    [argv] = guard_runs(box)
    image = argv.index("spark-knowline:serve")
    assert argv[image + 1:] == [str(tmp / "models" / "KnowLine-4B-Gen5.5-serve"), "--host", "127.0.0.1", "--port",
                                "30001", "--name", "knowline-4b-gen5.5", "--context", "16384"]
    assert "--gpus" in argv and "--network" in argv


def test_a_model_start_after_the_switch_starts_its_guard_on_the_engine(box):
    """The swap endpoint restarts the guard with every model load, so the switch must outlive `run.sh guard`."""
    assert run(box, "guard", "spark").returncode == 0
    done = run(box, "qwen-flash-next")
    assert done.returncode == 0, done.stderr
    assert [engine_of(a) for a in guard_runs(box)] == ["spark", "spark"]


def test_with_no_choice_kept_the_guard_runs_tensorfold_as_before(box):
    done = run(box, "qwen-flash-next")
    assert done.returncode == 0, done.stderr
    [argv] = guard_runs(box)
    serve = argv.index("tensorfold")
    assert argv[serve:] == ["tensorfold", "serve", str(box[0] / "models" / "KnowLine-4B-Gen5.5-serve"), "--host",
                            "127.0.0.1", "--port", "30001", "--name", "knowline-4b-gen5.5", "--context", "16384",
                            "--no-update-check"]


def test_rollback_is_one_command_and_sticks(box):
    assert run(box, "guard", "spark").returncode == 0
    assert run(box, "guard", "tensorfold").returncode == 0
    assert run(box, "qwen-flash-next").returncode == 0
    assert [engine_of(a) for a in guard_runs(box)] == ["spark", "tensorfold", "tensorfold"]


def test_an_engine_that_does_not_answer_is_not_kept(box):
    """A failed switch must leave later guard starts on the engine that worked."""
    tmp, _ = box
    (tmp / "boot-fails").touch()
    (tmp / "curl-fails").touch()
    done = run(box, "guard", "spark")
    assert done.returncode != 0
    (tmp / "boot-fails").unlink()
    (tmp / "curl-fails").unlink()
    assert run(box, "qwen-flash-next").returncode == 0
    assert [engine_of(a) for a in guard_runs(box)] == ["spark", "tensorfold"]


def test_an_unknown_engine_is_refused_before_anything_stops(box):
    tmp, _ = box
    done = run(box, "guard", "vllm")
    assert done.returncode != 0
    assert "spark or tensorfold" in done.stderr
    calls = (tmp / "docker.log").read_text() if (tmp / "docker.log").exists() else ""
    assert '"rm"' not in calls and '"run"' not in calls


def test_the_guard_target_restarts_the_guard_alone(box):
    """The switch must not touch the model on PORT or the swap endpoint."""
    tmp, _ = box
    (tmp / "running").write_text("tensorfold-serve\nguard-serve")
    assert run(box, "guard", "spark").returncode == 0
    calls = [json.loads(line) for line in (tmp / "docker.log").read_text().splitlines()]
    removed = {c[2] for c in calls if c[:2] == ["rm", "-f"]} | {n for c in calls if c[:2] == ["rm", "-f"] for n in c[3:]}
    assert removed <= {"guard-serve", "clef-serve"}
    assert "tensorfold-serve" in (tmp / "running").read_text()


def test_guard_engine_in_the_environment_overrides_the_kept_choice_once(box):
    assert run(box, "guard", "spark").returncode == 0
    assert run(box, "qwen-flash-next", GUARD_ENGINE="tensorfold").returncode == 0
    assert run(box, "qwen-flash-next").returncode == 0
    assert [engine_of(a) for a in guard_runs(box)] == ["spark", "tensorfold", "spark"]
