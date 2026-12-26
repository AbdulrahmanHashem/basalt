#!/usr/bin/env python3
"""Run an A B B A basalt-bench comparison and package the raw evidence."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
BASELINE_REPO = ROOT.parent / "BasaltEngine_11.3"
DEFAULT_MODEL = Path("/home/abdulrahman/Personal/Programs/LLMs/Basalt/Mistral-5-Nano-Preview-MXFP4.basalt")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE_REPO / "bin/basalt")
    parser.add_argument("--candidate", type=Path, default=ROOT / "bin/basalt")
    parser.add_argument("--bench", type=Path, help="basalt-bench binary; defaults to BASALT_BENCH or a nearby build")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--fixtures", type=Path, default=ROOT / "data/bench")
    parser.add_argument("--output", type=Path, default=ROOT.parent / "abba-results")
    parser.add_argument("--kv-resident", default="20480")
    parser.add_argument("--max-context", default="1048576")
    parser.add_argument("--max-running", default="3")
    parser.add_argument("--gpu", default="0,1")
    parser.add_argument("--gpu-mode", default="tensor")
    parser.add_argument("--vision", action="store_true",
                        help="pass bare --vision to the basalt engine binary (off by default for text-only bench)")
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--decode", default="conv,struct,prose")
    parser.add_argument("--prefill", default="16384")
    parser.add_argument("--extra-engine-arg", action="append", default=[],
                        help="additional engine argument, appended after the standard flags; repeat as needed")
    return parser.parse_args()


def executable(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file() or not os.access(path, os.X_OK):
        raise SystemExit(f"{label} is not an executable file: {path}")
    return path


def find_bench(explicit: Path | None) -> Path:
    if explicit is not None:
        return executable(explicit, "basalt-bench")
    candidates = [
        os.environ.get("BASALT_BENCH"),
        str(ROOT / "bin/basalt-bench"),
        str(BASELINE_REPO / "bin/basalt-bench"),
        shutil.which("basalt-bench"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return Path(candidate).resolve()
    raise SystemExit(
        "basalt-bench was not found; pass --bench or set BASALT_BENCH. "
        "Build it with: cmake --build build --target basalt-bench -j 2"
    )


def running_servers() -> list[str]:
    result = subprocess.run(["ps", "-eo", "args"], text=True, capture_output=True, check=True)
    return [
        line for line in result.stdout.splitlines()
        if ("basalt" in line and "--serve" in line) or "serve.server" in line
    ]


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def gpu_snapshot() -> str:
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,power.limit,power.draw,memory.used,memory.total,temperature.gpu",
        "--format=csv,noheader",
    ]
    try:
        result = subprocess.run(command, text=True, capture_output=True, check=False)
        return result.stdout + result.stderr
    except OSError as error:
        return f"nvidia-smi unavailable: {error}\n"


def git_snapshot(repo: Path, destination: Path) -> dict[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as patch:
        for args in (["status", "--short", "--branch"], ["log", "-1", "--oneline"]):
            result = subprocess.run(["git", "-C", str(repo), *args], text=True, capture_output=True)
            patch.write(f"$ git {' '.join(args)}\n{result.stdout}{result.stderr}")
        result = subprocess.run(["git", "-C", str(repo), "diff", "--binary"], capture_output=True)
        patch.write(result.stdout.decode("utf-8", errors="replace"))
        patch.write(result.stderr.decode("utf-8", errors="replace"))
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, capture_output=True)
    return {"head": head.stdout.strip(), "patch": str(destination)}


def run_one(
    *,
    order: int,
    label: str,
    engine: Path,
    bench: Path,
    args: argparse.Namespace,
    output: Path,
) -> dict[str, object]:
    run_dir = output / f"run-{order:02d}-{label}"
    run_dir.mkdir(parents=True, exist_ok=False)
    command = [
        str(bench),
        "--engine", str(engine),
        "--model", str(args.model),
        "--fixtures", str(args.fixtures),
        "--seed", str(args.seed),
        "-r", str(args.reps),
        "-t", args.decode,
        "-p", args.prefill,
        "-o", "json",
        "--logs", str(run_dir),
        "--",
        "--gpu", args.gpu,
        "--gpu-mode", args.gpu_mode,
        "--kv", "fp8",
        "--spec", "3",
        "--max-context", args.max_context,
        "--max-running", args.max_running,
        "--kv-pool", "full",
        "--kv-resident", args.kv_resident,
        "--vram-reserve-mib", "256",
        "--ram-reserve-mib", "0",
        "--grammar", "on",
    ]
    if args.vision:
        command.append("--vision")
    command.extend(args.extra_engine_arg)

    (run_dir / "gpu-before.txt").write_text(gpu_snapshot(), encoding="utf-8")
    started = dt.datetime.now(dt.timezone.utc)
    with (run_dir / "result.json").open("w", encoding="utf-8") as stdout, \
            (run_dir / "stderr.log").open("w", encoding="utf-8") as stderr:
        completed = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, env=os.environ.copy())
    finished = dt.datetime.now(dt.timezone.utc)
    (run_dir / "gpu-after.txt").write_text(gpu_snapshot(), encoding="utf-8")
    record = {
        "order": order,
        "label": label,
        "engine": str(engine),
        "command": command,
        "command_shell": shlex.join(command),
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "returncode": completed.returncode,
        "run_dir": str(run_dir),
    }
    write_json(run_dir / "command.json", record)
    print(f"[{order}] {label}: exit {completed.returncode}; logs in {run_dir}", flush=True)
    if completed.returncode != 0:
        stderr_text = (run_dir / "stderr.log").read_text(encoding="utf-8", errors="replace").strip()
        stdout_text = (run_dir / "result.json").read_text(encoding="utf-8", errors="replace").strip()
        print(f"command: {record['command_shell']}", file=sys.stderr, flush=True)
        if stderr_text:
            print(stderr_text[-2000:], file=sys.stderr, flush=True)
        elif stdout_text:
            print(stdout_text[-2000:], file=sys.stderr, flush=True)
    return record


def main() -> int:
    args = arguments()
    if args.seed <= 0 or args.reps <= 0:
        raise SystemExit("--seed and --reps must be positive")
    baseline = executable(args.baseline, "baseline engine")
    candidate = executable(args.candidate, "candidate engine")
    model = args.model.expanduser().resolve()
    fixtures = args.fixtures.expanduser().resolve()
    if not model.is_file():
        raise SystemExit(f"model file does not exist: {model}")
    if not fixtures.is_dir():
        raise SystemExit(f"fixtures directory does not exist: {fixtures}")
    bench = find_bench(args.bench)
    servers = running_servers()
    if servers:
        print("Stop all Basalt servers before running ABBA; this script will not kill them:", file=sys.stderr)
        print("\n".join(servers), file=sys.stderr)
        return 2

    output = args.output.expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        output = output.with_name(output.name + "-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
    output.mkdir(parents=True, exist_ok=False)
    started = dt.datetime.now(dt.timezone.utc)
    metadata = {
        "started_utc": started.isoformat(),
        "baseline_repo": str(BASELINE_REPO),
        "candidate_repo": str(ROOT),
        "baseline_engine": str(baseline),
        "candidate_engine": str(candidate),
        "bench": str(bench),
        "model": str(model),
        "fixtures": str(fixtures),
        "kv_resident": args.kv_resident,
        "max_context": args.max_context,
        "max_running": args.max_running,
        "gpu": args.gpu,
        "gpu_mode": args.gpu_mode,
        "vision": args.vision,
        "extra_engine_arg": args.extra_engine_arg,
        "seed": args.seed,
        "reps": args.reps,
        "decode": args.decode,
        "prefill": args.prefill,
        "environment": {
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
            "LD_PRELOAD": os.environ.get("LD_PRELOAD", ""),
        },
        "gpu_before": gpu_snapshot(),
    }
    metadata["baseline_git"] = git_snapshot(BASELINE_REPO, output / "baseline-git.patch")
    metadata["candidate_git"] = git_snapshot(ROOT, output / "candidate-git.patch")
    write_json(output / "metadata.json", metadata)

    runs = []
    complete = True
    for order, label, engine in (
        (1, "A0-baseline", baseline),
        (2, "B0-candidate", candidate),
        (3, "B1-candidate", candidate),
        (4, "A1-baseline", baseline),
    ):
        record = run_one(order=order, label=label, engine=engine, bench=bench, args=args, output=output)
        runs.append(record)
        if record["returncode"] != 0:
            complete = False
            break
    metadata["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    metadata["complete"] = complete
    write_json(output / "metadata.json", metadata)
    write_json(output / "summary.json", {"complete": complete, "runs": runs})

    archive = output / "abba-results.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(output.rglob("*")):
            if path.is_file() and path != archive:
                tar.add(path, arcname=path.relative_to(output))
    print(f"archive: {archive}")
    print(f"summary: {output / 'summary.json'}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
