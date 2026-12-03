import json
from pathlib import Path
import subprocess
import tempfile

from .common import digest, read, save, write
from .report import knowledge_review, render
from .session import assess, frozen, locked, stall, submit, worker
from .storage import RULES_DIR, library_path


def context(run):
    task, state = frozen(run)
    current = run / state["current"]
    card = dict(
        run=str(run),
        task=task,
        phase=state["phase"],
        selected_ttir=str(current),
        parent_sha256=state["current_hash"],
        original_source=str(run / "original_triton.py"),
        original_timing=read(run / "init.json")["timing"]["median_us"],
        rounds=state["attempts"],
        events=state["events"],
        final=state["final"],
    )
    if state["phase"] == "knowledge":
        library = library_path(task)
        cards = list(RULES_DIR.glob("*.md"))
        cards.extend(library.rglob("*.md"))
        cards.extend((run / "rounds").glob("*/knowledge.md"))
        index = library / "sources.json"
        if index.exists():
            cards.extend(library / p for p in read(index))
        card["knowledge"] = [str(p) for p in sorted(set(cards)) if p.is_file()]
    return card


def finalize(run, stop_reason):
    task, state = frozen(run)
    if not state["final"]:
        final_dir = run / "final"
        final_dir.mkdir(exist_ok=True)
        fallbacks = []
        while True:
            current = run / state["current"]
            selected = next(
                (
                    a
                    for a in state["attempts"]
                    if str(Path(a["path"]) / "candidate.ttir") == state["current"]
                ),
                None,
            )
            index = selected["index"] if selected else 0
            out = final_dir / f"round-{index}.json"
            if digest(current) != state["current_hash"]:
                raise ValueError("selected lineage digest changed")
            try:
                block = worker(
                    run, "final", out, 809 + index, parent=run / "baseline.ttir", candidate=current
                )
                metric = assess(block, task["policy"]["min_gain"])
                if selected is None or metric["passed"]:
                    break
                reason = metric
                record = out
            except RuntimeError:
                record = out.with_suffix(".error.json")
                if selected is None or not record.exists() or read(record)["arm"] != "candidate":
                    raise
                reason = read(record)
            fallbacks.append(dict(round=index, decision=reason, record=str(record.relative_to(run))))
            state.update(current=selected["parent"], current_hash=selected["parent_hash"])
        state["final"] = dict(
            selected_round=index,
            record=str(out.relative_to(run)),
            fallbacks=fallbacks,
            stop_reason=stop_reason,
            decision=metric,
        )
        save(run / "state.json", state)
        frozen(run)
    render(run, task, state)
    knowledge_review(run, state)
    return state["final"]


def replay(run, seed):
    """Rebuild only the frozen file paths and test the selected program on fresh data."""
    _, state = frozen(run)
    (run / "replays").mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=f"seed-{seed}-", dir=run / "replays"))
    result = worker(run, "replay", dest / "result.json", seed, candidate=run / "optimized.ttir")
    from .session import ratio

    frozen(run)  # integrity check: verify nothing changed during the replay worker
    return dict(
        path=str(dest / "result.json"),
        sha256=state["current_hash"],
        median_us=result["timing"]["median_us"],
        speedup=ratio(result, "baseline", "candidate"),
    )


def drive(run, command, limit):
    """Invoke a real external proposer, one decision per turn. Do not hold the device lock during thinking."""
    if limit < 1:
        raise ValueError("max-rounds must be positive")
    for _ in range(2 * limit + 1):
        with locked(run):
            payload = context(run)
            if payload["final"] or len(payload["rounds"]) >= limit:
                return finalize(run, "round budget reached")
        try:
            proc = subprocess.run(
                command,
                input=json.dumps(payload, ensure_ascii=False),
                text=True,
                stdout=subprocess.PIPE,
            )
        except OSError as error:
            raise RuntimeError(f"proposer command failed to start: {' '.join(command)}: {error}")
        if proc.returncode:
            raise RuntimeError(
                f"proposer exited {proc.returncode}: {' '.join(command)}\n{proc.stdout[-2000:]}"
            )
        try:
            answer = json.loads(proc.stdout)
        except json.JSONDecodeError as error:
            raise RuntimeError(
                f"proposer printed invalid JSON: {error}\n{proc.stdout[-2000:]}"
            )
        with locked(run):
            _, state = frozen(run)
            if state["final"]:
                return finalize(run, answer.get("reason", "session finalized"))
            if (
                state["current_hash"] != payload["parent_sha256"]
                or state["phase"] != payload["phase"]
                or len(state["attempts"]) != len(payload["rounds"])
            ):
                raise ValueError(
                    "session advanced while the proposer was running; request fresh context"
                )
            if answer["action"] == "finish":
                if state["phase"] == "independent":
                    stall(run, answer["reason"])
                    continue
                return finalize(run, answer["reason"])
            if answer["action"] == "stalled" and state["phase"] == "independent":
                stall(run, answer["reason"])
            elif answer["action"] == "submit":
                submit(run, Path(answer["ttir"]), Path(answer["method"]))
            else:
                raise ValueError("agent must return submit, stalled or finish")
    raise ValueError("agent exceeded its decision budget")
