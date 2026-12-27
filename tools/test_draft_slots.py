#!/usr/bin/env python3
"""Run a three-slot drafting smoke test and save the raw evidence."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path("/home/abdulrahman/Personal/Programs/LLMs/Basalt/Mistral-5-Nano-Preview-MXFP4.basalt")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "bin/basalt")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "draft-slot-results")
    parser.add_argument("--long-repeat", type=int, default=4000)
    parser.add_argument("--port", type=int, default=0, help="0 selects a free port")
    parser.add_argument("--timeout", type=int, default=240)
    return parser.parse_args()


def running_servers() -> list[str]:
    result = subprocess.run(["ps", "-eo", "args"], text=True, capture_output=True, check=True)
    servers = []
    for line in result.stdout.splitlines():
        try:
            argv = shlex.split(line)
        except ValueError:
            argv = line.split()
        if not argv:
            continue
        executable = Path(argv[0]).name
        basalt_server = executable == "basalt" and len(argv) > 1 and argv[1] in {"serve", "--serve"}
        python_server = "-m" in argv and "serve.server" in argv
        if basalt_server or python_server:
            servers.append(line)
    return servers


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def post_json(url: str, payload: dict, timeout: int) -> tuple[int, str]:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read().decode("utf-8", errors="replace")


def wait_ready(process: subprocess.Popen, port: int, timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"server exited with code {process.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                models = json.load(response).get("data", [])
            if any(model.get("status", {}).get("value") == "loaded" for model in models):
                return
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError(f"server did not become ready within {timeout}s")


def stop_server(process: subprocess.Popen | None, log) -> None:
    if process is not None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait(timeout=10)
    if log is not None:
        log.close()


def draft_summary(path: Path) -> list[dict]:
    blocks: list[list[dict]] = []
    current = None
    if not path.exists():
        return []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("R "):
            current = []
            blocks.append(current)
        elif line.startswith("W ") and current is not None:
            fields = line.split()
            if len(fields) >= 7:
                current.append({
                    "T": int(fields[1]),
                    "accepted": int(fields[2]),
                    "suffix": int(fields[3]),
                    "pre_ms": float(fields[4]),
                    "verify_ms": float(fields[5]),
                    "post_ms": float(fields[6]),
                })
    summaries = []
    for block in blocks:
        if not block:
            continue
        counts = {}
        accepted = {}
        for row in block:
            counts[row["T"]] = counts.get(row["T"], 0) + 1
            accepted[row["accepted"]] = accepted.get(row["accepted"], 0) + 1
        summaries.append({
            "windows": len(block),
            "mean_t": sum(row["T"] for row in block) / len(block),
            "T_counts": counts,
            "accepted_counts": accepted,
            "suffix_windows": sum(row["suffix"] for row in block),
            "neural_windows": sum(1 - row["suffix"] for row in block),
            "mean_verify_ms": sum(row["verify_ms"] for row in block) / len(block),
        })
    return summaries


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    args = arguments()
    if args.long_repeat <= 0 or args.timeout <= 0:
        raise SystemExit("--long-repeat and --timeout must be positive")
    engine = args.engine.expanduser().resolve()
    model = args.model.expanduser().resolve()
    if not engine.is_file() or not os.access(engine, os.X_OK):
        raise SystemExit(f"engine is not executable: {engine}")
    if not model.is_file():
        raise SystemExit(f"model does not exist: {model}")
    servers = running_servers()
    if servers:
        print("Stop all Basalt servers before running this test; it will not kill them:", file=sys.stderr)
        print("\n".join(servers), file=sys.stderr)
        return 2

    output = args.output.expanduser().resolve()
    if output.exists() and not output.is_dir():
        raise SystemExit(f"output is not a directory: {output}")
    if output.exists() and any(output.iterdir()):
        base = output.with_name(output.name + "-" + dt.datetime.now().strftime("%Y%m%d-%H%M%S"))
        output = base
        suffix = 1
        while output.exists():
            output = base.with_name(f"{base.name}-{suffix}")
            suffix += 1
    output.mkdir(parents=True, exist_ok=True)
    port = args.port or free_port()
    prompts = [
        "Explain speculative decoding in one sentence.",
        "Write a JSON array containing the numbers one through five.",
        "Basalt draft scheduling test. " * args.long_repeat,
    ]
    command = [
        str(engine), "serve", str(model),
        "--alias", "Model",
        "--gpu-mode", "tensor",
        "--gpu", "0,1",
        "--kv", "fp8",
        "--spec", "3",
        "--max-context", "1048576",
        "--max-running", "3",
        "--kv-pool", "full",
        "--kv-resident", "20480",
        "--vram-reserve-mib", "256",
        "--ram-reserve-mib", "0",
        "--vision", "dynamic",
        "--reasoning-budget-tokens", "0",
        "--fit-max-tokens",
        "--host", "127.0.0.1",
        "--port", str(port),
        "--draft-log", str(output / "draft.log"),
    ]
    write_json(output / "command.json", {"command": command, "port": port, "long_repeat": args.long_repeat})
    process = None
    log = None
    complete = False
    try:
        log = (output / "server.log").open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
            start_new_session=True,
        )
        wait_ready(process, port, args.timeout)

        def request(index: int) -> dict:
            payload = {
                "model": "Model",
                "messages": [{"role": "user", "content": prompts[index]}],
                "max_tokens": 64,
                "temperature": 0.0,
                "stream": False,
            }
            try:
                status, body = post_json(f"http://127.0.0.1:{port}/v1/chat/completions", payload, args.timeout)
                result = {"index": index, "ok": status == 200, "status": status, "body": body}
            except Exception as error:
                result = {"index": index, "ok": False, "error": str(error)}
            prompt = prompts[index]
            result["prompt"] = {
                "sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "characters": len(prompt),
                "text": prompt if index < 2 else None,
            }
            write_json(output / f"request-{index}.json", result)
            if "body" in result:
                (output / f"response-{index}.json").write_text(result["body"], encoding="utf-8")
            return result

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
            requests = list(executor.map(request, range(3)))
        for name, url in (("monitor", f"http://127.0.0.1:{port}/api/monitor"), ("status", f"http://127.0.0.1:{port}/status")):
            try:
                with urllib.request.urlopen(url, timeout=5) as response:
                    (output / f"{name}.json").write_text(response.read().decode(), encoding="utf-8")
            except Exception as error:
                (output / f"{name}.error.txt").write_text(str(error), encoding="utf-8")
        complete = all(item["ok"] for item in requests)
        write_json(output / "requests.json", requests)
    except Exception as error:
        (output / "error.txt").write_text(str(error), encoding="utf-8")
    finally:
        stop_server(process, log)
        server_log = output / "server.log"
        if server_log.exists():
            match = re.search(r"\[server\] engine log:\s+(\S+)", server_log.read_text(encoding="utf-8", errors="replace"))
            if match and Path(match.group(1)).exists():
                shutil.copy2(match.group(1), output / "engine.log")
        write_json(output / "draft-summary.json", draft_summary(output / "draft.log"))
        write_json(output / "summary.json", {
            "complete": complete,
            "command": command,
            "requests": json.loads((output / "requests.json").read_text()) if (output / "requests.json").exists() else [],
            "draft": json.loads((output / "draft-summary.json").read_text()),
        })
        archive = output / "draft-slots-results.tar.gz"
        with tarfile.open(archive, "w:gz") as tar:
            for path in sorted(output.rglob("*")):
                if path.is_file() and path != archive:
                    tar.add(path, arcname=path.relative_to(output))
        print(f"archive: {archive}")
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
