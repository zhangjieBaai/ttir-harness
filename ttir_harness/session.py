"""Filesystem-backed experiment sessions, with isolated compiler and timing workers."""

from contextlib import contextmanager
import difflib
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from statistics import median
import tempfile

from .common import digest, read, save, write
from .storage import library_path, output_path

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def locked(run):
    run = output_path(run)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def worker(run, mode, out, seed, **paths):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), env.get("PYTHONPATH")]))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [
        sys.executable,
        "-m",
        "ttir_harness.worker",
        str(run.resolve()),
        mode,
        str(out.resolve()),
        str(seed),
        json.dumps({k: str(Path(v).resolve()) for k, v in paths.items()}),
    ]
    log = out.with_suffix(".log")
    with log.open("w") as f:
        result = subprocess.run(cmd, cwd=out.parent, stdout=f, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"{mode} exited {result.returncode}; see {log}\n" + log.read_text()[-2400:])
    return read(out)


def initialize(
    run, source, kernel, case, shape, device, policy, knowledge_dir=None, case_assumptions=None
):
    if (
        policy["pairs"] < 3
        or policy["sample_ms"] <= 0
        or policy["min_gain"] <= 0
        or not all(math.isfinite(policy[k]) for k in ("sample_ms", "min_gain"))
    ):
        raise ValueError("use >=3 pairs, positive sample duration and gain floor")
    run = output_path(run)
    library = output_path(knowledge_dir) if knowledge_dir is not None else library_path({})
    run.mkdir(parents=True, exist_ok=True)
    with locked(run):
        task = dict(
            source=str(source.absolute()),
            kernel=kernel,
            shape=shape,
            device=device,
            knowledge_dir=str(library),
            case_file=str(
                (run / "case_snapshot.py") if case_assumptions is not None else case.absolute()
            ),
            case_assumptions=case_assumptions,
            policy=policy,
            source_hash=digest(source),
            case_hash=digest(case),
        )
        if (run / "state.json").exists():
            raise ValueError("session already initialized; use drive, context or replay")
        if (run / "task.json").exists():
            previous = read(run / "task.json")
            previous.pop("baseline_hash", None)
            if previous != task:
                raise ValueError("incomplete session belongs to a different task")
            history = Path(tempfile.mkdtemp(prefix="init-retry-", dir=run))
            for name in ("init.log", "init.json", "baseline.ttir", "source_baseline.json"):
                path = run / name
                if path.exists():
                    path.replace(history / name)
        elif any(p.name != ".lock" for p in run.iterdir()):
            raise ValueError("choose an empty run directory")
        save(run / "task.json", task)
        write(run / "original_triton.py", source.read_bytes())
        write(run / "case_snapshot.py", case.read_bytes())
        worker(run, "init", run / "init.json", 41)
        task["baseline_hash"] = digest(run / "baseline.ttir")
        save(run / "task.json", task)
        save(
            run / "state.json",
            dict(
                current="baseline.ttir",
                current_hash=task["baseline_hash"],
                task_hash=digest(run / "task.json"),
                init_hash=digest(run / "init.json"),
                attempts=[],
                phase="independent",
                misses=0,
                events=[],
                final=None,
            ),
        )
        write(run / "optimized.ttir", (run / "baseline.ttir").read_bytes())


def frozen(run):
    task, state = read(run / "task.json"), read(run / "state.json")
    for key, name in (("task_hash", "task.json"), ("init_hash", "init.json")):
        if key in state and digest(run / name) != state[key]:
            raise ValueError("frozen experiment contract changed: " + name)
    if (
        digest(run / "baseline.ttir") != task["baseline_hash"]
        or digest(run / state["current"]) != state["current_hash"]
    ):
        raise ValueError("baseline or selected parent digest changed")
    # Restore the published view after an interruption between the state and file commits.
    parent = run / state["current"]
    if not (run / "optimized.ttir").exists() or digest(run / "optimized.ttir") != state["current_hash"]:
        write(run / "optimized.ttir", parent.read_bytes())
    return task, state


def ratio(block, left, right):
    return median(row["us"][left] / row["us"][right] for row in block["timing"]["rows"])


def assess(block, floor):
    rows = block["timing"]["rows"]
    ratios = [r["us"]["parent"] / r["us"]["candidate"] for r in rows]
    control = [r["us"]["baseline"] / r["us"]["control"] for r in rows]
    noise = median(abs(v - 1) for v in control)
    gain = median(ratios)
    wins = sum(v > 1 for v in ratios) / len(rows)
    # In each process require an effect beyond same-binary jitter and its declared floor.
    passed = (
        noise <= 0.05
        and gain >= 1 + max(floor, 2 * noise)
        and wins >= 0.75
        and ratio(block, "baseline", "candidate") > 1
    )
    return dict(
        passed=passed,
        marginal=gain,
        cumulative=ratio(block, "baseline", "candidate"),
        aa_noise=noise,
        win_fraction=wins,
    )


def edit_stats(path):
    import re

    s = path.read_text()
    return {
        op: len(re.findall(r"(?<![\w.])" + re.escape(op) + r"\b", s))
        for op in ("scf.for", "tt.load", "tt.store", "arith.divf", "math.sqrt", "math.rsqrt")
    } | {"lane_widths": sorted(set(int(n) for n in re.findall(r"tensor<(\d+)x", s)))}


def diff(old, new, before, after):
    return "".join(
        difflib.unified_diff(old.splitlines(True), new.splitlines(True), fromfile=before, tofile=after)
    )


def stall(run, reason):
    _, state = frozen(run)
    if not reason.strip() or state["final"]:
        raise ValueError("an active run and a concrete stall reason are required")
    state["phase"] = "knowledge"
    state["events"].append(dict(after=len(state["attempts"]), event="stalled", reason=reason))
    save(run / "state.json", state)


def submit(run, ir, method_file):
    task, state = frozen(run)
    if state["final"]:
        raise ValueError("run is finalized")
    m = read(method_file)
    for k in ("name", "hypothesis", "mechanism", "source_explanation", "parent_sha256"):
        if not isinstance(m.get(k), str) or not m[k].strip():
            raise ValueError(f"method requires {k}")
    if m["parent_sha256"] != state["current_hash"]:
        raise ValueError("stale parent; rebase the edit on the selected TTIR")
    if m.get("source_support") not in ("yes", "no"):
        raise ValueError("source_support must be yes or no, with an explanation")
    src = (method_file.parent / m["source_file"]).resolve() if m["source_support"] == "yes" else None
    if src and not src.is_file():
        raise ValueError("a source-expressible change requires the complete Triton port")
    refs = m.get("knowledge_refs", [])
    if (state["phase"] == "knowledge") != bool(refs):
        raise ValueError("cite knowledge only in the knowledge phase; mark a stall first")
    evidence = [(Path(p).resolve(), digest(Path(p))) for p in refs]
    (run / "rounds").mkdir(exist_ok=True)
    index = len(state["attempts"]) + 1
    dest = Path(tempfile.mkdtemp(prefix=f"{index:02d}-", dir=run / "rounds"))
    parent = run / state["current"]
    child = dest / "candidate.ttir"
    write(child, ir.read_bytes())
    save(dest / "method.json", {**m, "source_file": "source_port.py"} if src else m)
    write(
        dest / "change.diff",
        diff(parent.read_text(), child.read_text(), "parent.ttir", "candidate.ttir"),
    )
    if src:
        write(dest / "source_port.py", src.read_bytes())
        previous = parent.parent / "source_port.py"
        if parent == run / "baseline.ttir" or not previous.exists():
            previous = run / "original_triton.py"
        write(
            dest / "source.diff",
            diff(previous.read_text(), src.read_text(), "previous.py", "source_port.py"),
        )
    a = dict(
        index=index,
        path=str(dest.relative_to(run)),
        name=m["name"],
        phase=state["phase"],
        parent=state["current"],
        parent_hash=digest(parent),
        child_hash=digest(child),
        knowledge=[dict(path=str(p), sha256=h) for p, h in evidence],
        ir_before=edit_stats(parent),
        ir_after=edit_stats(child),
        blocks=[],
    )
    try:
        if a["child_hash"] == a["parent_hash"]:
            a.update(status="unchanged", reason="identical TTIR bytes")
        else:
            for j, label in enumerate(("screen", "confirm")):
                data = worker(
                    run,
                    "trial",
                    dest / (label + ".json"),
                    101 + index * 11 + j,
                    parent=parent,
                    candidate=child,
                )
                metric = assess(data, task["policy"]["min_gain"])
                a["blocks"].append(metric)
                if data["programs"]["parent"]["binary"] == data["programs"]["candidate"]["binary"]:
                    a.update(
                        status="identical_binary",
                        reason="parent and candidate produced identical machine code",
                    )
                    break
                if not metric["passed"]:
                    a.update(
                        status="no_stable_gain",
                        reason=label + " failed the predeclared stability policy",
                    )
                    break
            else:
                a.update(status="accepted", reason="both independent paired blocks passed")
    except RuntimeError as exc:
        a.update(status="failed", reason=str(exc))
    if src and (dest / "screen.json").exists():
        try:
            data = worker(run, "port", dest / "port.json", 173 + index, parent=parent, candidate=child)
            a["source_port"] = dict(
                status="verified",
                binary_identical=(
                    data["programs"]["candidate"]["binary"] == data["programs"]["port"]["binary"]
                ),
                gain_vs_parent=ratio(data, "parent", "port"),
                gain_vs_baseline=ratio(data, "baseline", "port"),
                child_vs_port=ratio(data, "candidate", "port"),
            )
        except RuntimeError as exc:
            a["source_port"] = dict(status="failed", reason=str(exc))
    if a["status"] == "accepted":
        state.update(
            current=str(child.relative_to(run)),
            current_hash=a["child_hash"],
            phase="independent",
            misses=0,
        )
    else:
        state["misses"] += 1
        if state["misses"] >= 2 and state["phase"] == "independent":
            state["phase"] = "knowledge"
            state["events"].append(
                dict(after=index, event="stalled", reason="two consecutive attempts without promotion")
            )
    state["attempts"].append(a)
    save(run / "state.json", state)
    frozen(run)
    from .report import knowledge_review

    knowledge_review(run, state)
    return a
