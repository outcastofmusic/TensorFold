"""Which engine `./run.sh nemochonk-nano` starts: Mia's recipe (the default) or our NemoChonk Engine (spark-engines,
NEMOCHONK_ENGINE=spark). The tests run run.sh against a fake docker, curl and systemctl in PATH, a fake recipe whose
start.sh records its environment, and a fake Engine that records its arguments and "listens" while it runs."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

FAKE_DOCKER = r"""#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
d = Path(os.environ["FAKE_DIR"])
with open(d / "docker.log", "a") as f:
    f.write(json.dumps(sys.argv[1:]) + "\n")
"""

# Answers while the fake Engine (or the fake recipe) listens; /health answers the code in health-code, 200 by default
FAKE_CURL = r"""#!/bin/sh
[ -e "$FAKE_DIR/listening" ] || exit 7
for a in "$@"; do last=$a; done
case $last in
    */health) code=$(cat "$FAKE_DIR/health-code" 2>/dev/null || echo 200); printf %s "$code" ;;
esac
exit 0
"""

FAKE_SYSTEMCTL = """#!/bin/sh
[ -e "$FAKE_DIR/mia-active" ]
"""

FAKE_ENGINE = r"""#!/usr/bin/env python3
import json, os, signal, sys, time
from pathlib import Path
d = Path(os.environ["FAKE_DIR"])
(d / "engine.argv").write_text(json.dumps(sys.argv[1:]))
(d / "engine.fds").write_text(json.dumps(sorted(int(n) for n in os.listdir("/proc/self/fd"))))
if (d / "engine-fails").exists():
    print("nemochonk: no such tensor", file=sys.stderr)
    sys.exit(1)
def bye(*_):
    (d / "listening").unlink(missing_ok=True)
    sys.exit(0)
signal.signal(signal.SIGTERM, bye)
(d / "listening").touch()
while True:
    time.sleep(0.1)
"""

FAKE_START = """#!/bin/sh
env > "$FAKE_DIR/start.env"
touch "$FAKE_DIR/listening" "$FAKE_DIR/mia-active"
"""

FAKE_STOP = """#!/bin/sh
echo stop >> "$FAKE_DIR/stop.log"
rm -f "$FAKE_DIR/listening" "$FAKE_DIR/mia-active"
"""


def script(path: Path, text: str) -> Path:
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.fixture()
def box(tmp_path):
    """Fakes in PATH, a model folder, a decision model folder, Mia's recipe, our Engine and a state folder."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, text in (("docker", FAKE_DOCKER), ("curl", FAKE_CURL), ("systemctl", FAKE_SYSTEMCTL)):
        script(bin_dir / name, text)
    models = tmp_path / "models"
    (models / "KnowLine-4B-Gen5.5-serve").mkdir(parents=True)
    (models / "KnowLine-4B-Gen5.5-serve" / "label_readout.json").write_text("{}")
    (models / "NemoChonk-Nano-95B-A7B-Preview").mkdir()
    recipe = tmp_path / "recipe"
    (recipe / "build").mkdir(parents=True)
    script(recipe / "build" / "nemochonk_engine", "#!/bin/sh\n")
    script(recipe / "start.sh", FAKE_START)
    script(recipe / "stop.sh", FAKE_STOP)
    (tmp_path / "engine").mkdir()
    engine = script(tmp_path / "engine" / "nemochonk", FAKE_ENGINE)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GUARD", "CLEF", "TF_SWAP", "NEMOCHONK"))}
    env.update(FAKE_DIR=str(tmp_path), PATH=f"{bin_dir}:{os.environ['PATH']}", MODELS=str(models),
               XDG_STATE_HOME=str(tmp_path / "state"), NEMOCHONK_RECIPE=str(recipe), NEMOCHONK_ENGINE_BIN=str(engine))
    yield tmp_path, env
    pidfile = tmp_path / "state" / "tensorfold-run" / "nemochonk-spark.pid"
    if pidfile.exists():                         # a failed test must not leave its fake Engine running
        pid = int(pidfile.read_text().split()[0])
        try:
            os.kill(pid, 9)
        except ProcessLookupError:
            pass


def run(box, *args, **extra):
    _, env = box
    return subprocess.run(["bash", str(ROOT / "run.sh"), *args], env={**env, **extra}, capture_output=True,
                          text=True, timeout=60, check=False)


def engine_pid(box) -> int:
    tmp, _ = box
    return int((tmp / "state" / "tensorfold-run" / "nemochonk-spark.pid").read_text().split()[0])


def alive(pid: int) -> bool:
    try:
        return "Z" not in Path(f"/proc/{pid}/stat").read_text().split(") ", 1)[1][:1]
    except FileNotFoundError:
        return False


def test_without_the_variable_mia_starts_as_before(box):
    """The recipe's start.sh gets the environment it got before the Engine target existed, and no Engine starts."""
    tmp, _ = box
    done = run(box, "nemochonk-nano")
    assert done.returncode == 0, done.stderr
    env = dict(line.split("=", 1) for line in (tmp / "start.env").read_text().splitlines() if "=" in line)
    assert {k: env[k] for k in ("HOST", "PORT", "MODEL_NAME", "MODEL_DIR", "MAX_SEQ_LEN", "MAX_SLOTS", "ENGINE_TIMEOUT",
                                "NC_THINKING_BUDGET", "NC_PREFIX_GLOBAL_LRU", "NC_VERIFY_SHORTLIST", "GDP_QUANT",
                                "TRUNK_QUANT")} == {
        "HOST": "127.0.0.1", "PORT": "30000", "MODEL_NAME": "nemochonk-nano",
        "MODEL_DIR": str(tmp / "models" / "NemoChonk-Nano-95B-A7B-Preview"), "MAX_SEQ_LEN": "524288",
        "MAX_SLOTS": "8", "ENGINE_TIMEOUT": "2400", "NC_THINKING_BUDGET": "8000", "NC_PREFIX_GLOBAL_LRU": "64",
        "NC_VERIFY_SHORTLIST": "1", "GDP_QUANT": "mxfp4", "TRUNK_QUANT": "mxfp4"}
    assert not (tmp / "engine.argv").exists()
    assert "nemochonk: ready on 127.0.0.1:30000" in run(box, "status").stdout


def test_spark_starts_the_engine_with_the_targets_arguments(box):
    tmp, _ = box
    done = run(box, "nemochonk-nano", NEMOCHONK_ENGINE="spark", PORT="31005", GUARD="0")
    assert done.returncode == 0, done.stderr
    assert json.loads((tmp / "engine.argv").read_text()) == [
        str(tmp / "models" / "NemoChonk-Nano-95B-A7B-Preview"), "--host", "127.0.0.1", "--port", "31005", "--name",
        "nemochonk-nano", "--context", "524288", "--slots", "8"]
    assert not (tmp / "start.env").exists()
    assert alive(engine_pid(box))


def test_the_engine_does_not_inherit_run_lock(box):
    """fd 9 is run.lock in run.sh: an Engine holding it would block every later run.sh while it serves."""
    tmp, _ = box
    assert run(box, "nemochonk-nano", NEMOCHONK_ENGINE="spark", GUARD="0").returncode == 0
    assert 9 not in json.loads((tmp / "engine.fds").read_text())
    done = subprocess.run(["flock", "-n", str(tmp / "state" / "tensorfold-run" / "run.lock"), "true"], check=False)
    assert done.returncode == 0


def test_status_reports_the_engine_and_stop_ends_it_by_pid(box):
    tmp, _ = box
    assert run(box, "nemochonk-nano", NEMOCHONK_ENGINE="spark", PORT="31005", GUARD="0").returncode == 0
    pid = engine_pid(box)
    status = run(box, "status", PORT="31005").stdout
    assert f"nemochonk (spark Engine, pid {pid}): ready on 127.0.0.1:31005" in status
    (tmp / "health-code").write_text("503")
    assert "faulted" in run(box, "status", PORT="31005").stdout
    done = run(box, "stop", PORT="31005")       # no NEMOCHONK_ENGINE: stop finds the Engine by its pid file
    assert done.returncode == 0, done.stderr
    deadline = time.time() + 5
    while alive(pid) and time.time() < deadline:
        time.sleep(0.05)
    assert not alive(pid)
    assert not (tmp / "stop.log").exists()      # Mia's recipe was not running, so its stop.sh did not run
    assert "nothing is running" in run(box, "status", PORT="31005").stdout


def test_starting_mia_stops_the_engine(box):
    assert run(box, "nemochonk-nano", NEMOCHONK_ENGINE="spark", GUARD="0").returncode == 0
    pid = engine_pid(box)
    done = run(box, "nemochonk-nano", GUARD="0")
    assert done.returncode == 0, done.stderr
    assert not alive(pid)
    assert "nemochonk: ready on 127.0.0.1:30000" in run(box, "status").stdout


def test_an_engine_that_exits_while_loading_fails_the_start(box):
    tmp, _ = box
    (tmp / "engine-fails").touch()
    done = run(box, "nemochonk-nano", NEMOCHONK_ENGINE="spark", GUARD="0")
    assert done.returncode != 0
    assert "exited while loading" in done.stderr and "no such tensor" in done.stderr
    assert not (tmp / "state" / "tensorfold-run" / "nemochonk-spark.pid").exists()


def test_a_port_that_already_answers_is_refused(box):
    """The Engine binds only after its load, so an earlier server on the port would pass the readiness probe."""
    tmp, _ = box
    (tmp / "listening").touch()
    done = run(box, "nemochonk-nano", NEMOCHONK_ENGINE="spark", GUARD="0")
    assert done.returncode != 0
    assert "already answers" in done.stderr
    assert not (tmp / "engine.argv").exists()


def test_an_unknown_engine_is_refused_before_anything_stops(box):
    tmp, _ = box
    (tmp / "mia-active").touch()
    done = run(box, "nemochonk-nano", NEMOCHONK_ENGINE="vllm")
    assert done.returncode != 0
    assert "spark or mia" in done.stderr
    assert not (tmp / "stop.log").exists()


def test_the_guard_still_starts_beside_the_engine(box):
    tmp, _ = box
    assert run(box, "nemochonk-nano", NEMOCHONK_ENGINE="spark").returncode == 0
    calls = [json.loads(line) for line in (tmp / "docker.log").read_text().splitlines()]
    assert [c for c in calls if c[:1] == ["run"] and "guard-serve" in c]
