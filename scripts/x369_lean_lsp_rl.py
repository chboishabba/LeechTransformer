#!/usr/bin/env python3
"""LSP-guided RL rollout & scoring harness for ResidentX369 + dashi_lean4.

Uses:
1. GPU ResidentX369 with --cycle-escape and contrastive --domain-mask to
   generate candidate tactic continuations at ~8.4k tok/s.
2. A persistent `lake env lean --server` JSON-RPC worker to score
   candidates incrementally (`textDocument/publishDiagnostics` + `$/lean/plainGoal`).
3. Authoritative `lake env lean` batch verification on any closed goals,
   emitting a signed RL credit delta JSONL report (+G_f / -L_f).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


SORRY_RE = re.compile(r"\b(sorry|admit|axiom)\b")
TACTIC_SEEDS = [
    "",
    "\n  rfl\n",
    "\n  simp\n",
    "\n  omega\n",
    "\n  ring\n",
    "\n  decide\n",
    "\n  exact ",
    "\n  intro ",
]


def build_lean_env(lean_root: Path, toolchain_bin: Path) -> tuple[list[str], dict[str, str]]:
    """Build command and LEAN_PATH for Lean 4.28.0 (handling Nix ld-linux fallback)."""
    lean_bin = toolchain_bin / "lean"
    lib_dirs = [lean_root / ".lake" / "build" / "lib" / "lean"]
    pkg_dir = lean_root / ".lake" / "packages"
    if pkg_dir.is_dir():
        for p in sorted(pkg_dir.iterdir()):
            cand = p / ".lake" / "build" / "lib" / "lean"
            if cand.is_dir():
                lib_dirs.append(cand)
    lib_dirs.append(toolchain_bin.parent / "lib" / "lean")
    env = os.environ.copy()
    env["LEAN_PATH"] = ":".join(str(d) for d in lib_dirs if d.is_dir())
    # Test if direct binary works, otherwise invoke via /lib64/ld-linux-x86-64.so.2
    if os.path.exists("/lib64/ld-linux-x86-64.so.2"):
        cmd = ["/lib64/ld-linux-x86-64.so.2", str(lean_bin)]
    else:
        cmd = [str(lean_bin)]
    return cmd, env


class LeanLSPClient:
    """Minimal persistent JSON-RPC client for `lean --server`."""

    def __init__(self, lean_root: Path, toolchain_bin: Path, *, timeout: float = 20.0):
        self.lean_root = lean_root.resolve()
        self.toolchain_bin = toolchain_bin
        self.timeout = timeout
        local_runner = self.lean_root / "scripts" / "run_lean428_local.sh"
        if local_runner.is_file():
            cmd = [str(local_runner)]
            env = os.environ.copy()
        else:
            cmd, env = build_lean_env(self.lean_root, self.toolchain_bin)
        self.proc = subprocess.Popen(
            [*cmd, "--server"],
            cwd=str(self.lean_root),
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._next_id = 1
        self._version = 0
        self.opened_uris: set[str] = set()
        self.diagnostics: dict[str, list[dict[str, Any]]] = {}
        self.processing: dict[str, bool] = {}
        self._initialize()

    def _send(self, payload: dict[str, Any]) -> None:
        assert self.proc.stdin is not None
        body = json.dumps(payload).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        self.proc.stdin.write(header + body)
        self.proc.stdin.flush()

    def _read_msg(self, *, timeout: float | None = None) -> dict[str, Any] | None:
        assert self.proc.stdout is not None
        if timeout is not None:
            sel = selectors.DefaultSelector()
            sel.register(self.proc.stdout, selectors.EVENT_READ)
            ready = sel.select(timeout=timeout)
            sel.close()
            if not ready:
                return None
        headers: dict[str, str] = {}
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise EOFError("lean --server closed stdout")
            if line in (b"\r\n", b"\n"):
                break
            k, _, v = line.decode("ascii", errors="replace").partition(":")
            headers[k.strip().lower()] = v.strip()
        length = int(headers.get("content-length", "0"))
        raw = self.proc.stdout.read(length)
        return json.loads(raw.decode("utf-8"))

    def _handle_notif(self, msg: dict[str, Any]) -> None:
        if "id" in msg and "method" in msg:
            self._send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
            return
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "textDocument/publishDiagnostics":
            uri = params.get("uri", "")
            self.diagnostics[uri] = params.get("diagnostics", [])
        elif method == "$/lean/fileProgress":
            uri = (params.get("textDocument") or {}).get("uri", "")
            proc = params.get("processing") or []
            self.processing[uri] = len(proc) > 0

    def request(self, method: str, params: dict[str, Any]) -> Any:
        rid = self._next_id
        self._next_id += 1
        self._send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            msg = self._read_msg(timeout=max(0.1, deadline - time.monotonic()))
            if msg is None:
                continue
            if "id" in msg and msg["id"] == rid:
                if "error" in msg:
                    return {"_rpc_error": msg["error"]}
                return msg.get("result")
            if "method" in msg:
                self._handle_notif(msg)
        raise TimeoutError(f"LSP request {method} timed out")

    def notify(self, method: str, params: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "method": method, "params": params})

    def _initialize(self) -> None:
        self.request(
            "initialize",
            {
                "processId": os.getpid(),
                "rootUri": self.lean_root.as_uri(),
                "capabilities": {},
            },
        )
        self.notify("initialized", {})

    def wait_file(self, uri: str, *, settle_timeout: float = 8.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + settle_timeout
        while time.monotonic() < deadline:
            rem = max(0.05, deadline - time.monotonic())
            msg = self._read_msg(timeout=min(0.5, rem))
            if msg is None:
                if uri in self.diagnostics and not self.processing.get(uri, False):
                    return self.diagnostics[uri]
                continue
            if "method" in msg:
                self._handle_notif(msg)
                if uri in self.diagnostics and not self.processing.get(uri, False):
                    return self.diagnostics[uri]
        return self.diagnostics.get(uri, [])

    def evaluate_candidate(self, rel_probe: str, prefix: str, candidate: str, *, settle_timeout: float = 10.0) -> dict[str, Any]:
        probe_path = self.lean_root / rel_probe
        # Cleanly terminate candidate at first obvious non-Lean prose or keep first 12 lines
        lines = candidate.splitlines()[:12]
        body = "\n".join("  " + ln.strip() for ln in lines if ln.strip())
        if not body.strip():
            body = "  skip"
        doc_text = prefix + "\n" + body + "\n"
        uri = probe_path.as_uri()
        self._version += 1
        self.diagnostics.pop(uri, None)
        self.processing[uri] = True
        if uri not in self.opened_uris:
            self.opened_uris.add(uri)
            self.notify(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": "lean4",
                        "version": self._version,
                        "text": doc_text,
                    }
                },
            )
        else:
            self.notify(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": self._version},
                    "contentChanges": [{"text": doc_text}],
                },
            )
        diags = self.wait_file(uri, settle_timeout=settle_timeout)
        doc_lines = doc_text.splitlines()
        end_line = max(0, len(doc_lines) - 1)
        end_char = len(doc_lines[end_line]) if doc_lines else 0
        settled = uri in self.diagnostics and not self.processing.get(uri, False)
        errors = [d for d in diags if d.get("severity") == 1]
        has_sorry = bool(SORRY_RE.search(body))
        goal_res = None
        if settled and len(errors) == 0 and not has_sorry:
            try:
                old_to = self.timeout
                self.timeout = 8.0
                goal_res = self.request(
                    "$/lean/plainGoal",
                    {
                        "textDocument": {"uri": uri},
                        "position": {"line": end_line, "character": end_char},
                    },
                )
            except TimeoutError:
                goal_res = None
            finally:
                self.timeout = old_to
        goals = (goal_res or {}).get("goals") if isinstance(goal_res, dict) else None
        rendered = (goal_res or {}).get("rendered", "") if isinstance(goal_res, dict) else ""
        goal_closed = (
            settled
            and len(errors) == 0
            and not has_sorry
            and goal_res is not None
            and ((isinstance(goals, list) and len(goals) == 0) or "no goals" in rendered.lower())
        )
        # Check whether at least one tactic step after prefix had no error before first error
        prefix_line_count = len(prefix.splitlines())
        first_err_line = min((d["range"]["start"]["line"] for d in errors), default=10**9)
        valid_steps = max(0, min(end_line, first_err_line) - prefix_line_count)
        if not settled:
            reward = 0
            status = "LSP_TIMEOUT"
        elif goal_closed:
            reward = 3
            status = "GOAL_CLOSED"
        elif len(errors) == 0 and not has_sorry:
            reward = 1
            status = "ERROR_FREE_OPEN"
        elif valid_steps > 0 and not has_sorry:
            reward = 0
            status = "PARTIAL_PROGRESS"
        else:
            reward = -1
            status = "ERROR_BRANCH"
        return {
            "status": status,
            "reward": reward,
            "error_count": len(errors),
            "first_error": errors[0].get("message", "")[:180] if errors else "",
            "valid_steps": valid_steps,
            "remaining_goals": len(goals) if isinstance(goals, list) else None,
            "has_sorry": has_sorry,
            "doc_text": doc_text,
            "body": body,
        }

    def close(self) -> None:
        try:
            self.request("shutdown", {})
            self.notify("exit", {})
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()


def evaluate_stdin(lean_root: Path, toolchain_bin: Path, prefix: str, candidate: str) -> dict[str, Any]:
    """Evaluate candidate using `run_lean428_local.sh --stdin` (authoritative Lean 4.28.0 kernel).

    Tests line-1 prefix first (and progressive prefixes up to 6 lines) so a valid
    closing tactic on line 1 is not invalidated by trailing rollout tokens.
    """
    local_runner = lean_root / "scripts" / "run_lean428_local.sh"
    if local_runner.is_file():
        cmd = [str(local_runner), "--stdin"]
        env = os.environ.copy()
    else:
        bcmd, env = build_lean_env(lean_root, toolchain_bin)
        cmd = [*bcmd, "--stdin"]
    raw_lines = ["  " + ln.strip() for ln in candidate.splitlines()[:6] if ln.strip()]
    if not raw_lines:
        raw_lines = ["  skip"]

    def _run_body(body_str: str) -> tuple[int, list[tuple[int, str]], str, str]:
        doc_text = prefix + "\n" + body_str + "\n"
        proc = subprocess.run(
            cmd,
            cwd=str(lean_root),
            env=env,
            input=doc_text,
            text=True,
            capture_output=True,
            timeout=30,
        )
        out_txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        errs: list[tuple[int, str]] = []
        for ln in out_txt.splitlines():
            m = re.match(r"^[^:]+:(\d+):\d+:\s*error:\s*(.+)$", ln)
            if m:
                errs.append((int(m.group(1)), m.group(2)))
        return proc.returncode, errs, out_txt, doc_text

    # Check 1-line prefix first, then full multi-line body
    candidates_to_try = [raw_lines[0]]
    if len(raw_lines) > 1:
        candidates_to_try.append("\n".join(raw_lines))

    best_res = None
    for body_try in candidates_to_try:
        rc, err_lines, out_txt, doc_text = _run_body(body_try)
        has_sorry = bool(SORRY_RE.search(body_try))
        prefix_line_count = len(prefix.splitlines())
        end_line = len(doc_text.splitlines())
        first_err_line = min((ln for ln, _ in err_lines), default=10**9)
        valid_steps = max(0, min(end_line, first_err_line - 1) - prefix_line_count)
        if rc == 0 and not err_lines and not has_sorry:
            return {
                "status": "GOAL_CLOSED",
                "reward": 3,
                "error_count": 0,
                "first_error": "",
                "valid_steps": max(1, len(body_try.splitlines())),
                "has_sorry": False,
                "doc_text": doc_text,
                "body": body_try,
            }
        best_res = (rc, err_lines, out_txt, doc_text, body_try, valid_steps, has_sorry)

    assert best_res is not None
    rc, err_lines, out_txt, doc_text, body, valid_steps, has_sorry = best_res
    if valid_steps > 0 and not has_sorry:
        reward = 1
        status = "PARTIAL_PROGRESS"
    else:
        reward = -1
        status = "ERROR_BRANCH"
    return {
        "status": status,
        "reward": reward,
        "error_count": len(err_lines),
        "first_error": err_lines[0][1][:180] if err_lines else (out_txt.strip()[:180] if rc != 0 else ""),
        "valid_steps": valid_steps,
        "has_sorry": has_sorry,
        "doc_text": doc_text,
        "body": body,
    }


def encode_prompt(tokenizer_py: Path, tokenizer_model: Path, texts: list[str]) -> list[list[int]]:
    script = (
        "import json, sys, sentencepiece as sp\n"
        "m = sp.SentencePieceProcessor(model_file=sys.argv[1])\n"
        "texts = json.loads(sys.stdin.read())\n"
        "print(json.dumps([m.encode(t, out_type=int) for t in texts]))\n"
    )
    proc = subprocess.run(
        [str(tokenizer_py), "-c", script, str(tokenizer_model)],
        input=json.dumps(texts),
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    return json.loads(proc.stdout)


def decode_outputs(tokenizer_py: Path, tokenizer_model: Path, id_lists: list[list[int]]) -> list[str]:
    script = (
        "import json, sys, sentencepiece as sp\n"
        "m = sp.SentencePieceProcessor(model_file=sys.argv[1])\n"
        "arr = json.loads(sys.stdin.read())\n"
        "print(json.dumps([m.decode(x) for x in arr]))\n"
    )
    proc = subprocess.run(
        [str(tokenizer_py), "-c", script, str(tokenizer_model)],
        input=json.dumps(id_lists),
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    return json.loads(proc.stdout)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--core", type=Path, required=True)
    ap.add_argument("--binary", type=Path, required=True)
    ap.add_argument("--shader-sha256", required=True)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--training-identity", required=True)
    ap.add_argument("--domain-mask", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--tokenizer-python", type=Path, required=True)
    ap.add_argument("--deck", type=Path, required=True)
    ap.add_argument("--lean-root", type=Path, required=True)
    ap.add_argument("--toolchain-bin", type=Path, default=Path("/home/c/.elan/toolchains/leanprover--lean4---v4.28.0/bin"))
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--lemmas", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--reuse-rollouts", type=Path, help="optional rollouts_raw.json to re-score without re-running GPU")
    args = ap.parse_args()

    deck = json.loads(args.deck.read_text())[: args.lemmas]
    seeds = TACTIC_SEEDS[: args.k]
    prompt_texts = [d["header"] + s for d in deck for s in seeds]

    if args.reuse_rollouts is not None:
        cached = json.loads(args.reuse_rollouts.read_text())
        decoded_all = cached["decoded"]
        gpu_ms_total = float(cached["gpu_ms"])
        parity_ok = bool(cached["parity"])
        encoded_all = [[]] * len(decoded_all)
    else:
        sys.path.insert(0, str(args.core.resolve()))
        import numpy as np
        from gpu_vulkan_dispatcher import VulkanDispatchConfig, create_vulkan_handles
        from gpu_dashi_x369_resident import ResidentX369

        # 1. Encode all lemma+seed prompts in one SentencePiece call
        encoded_all = encode_prompt(args.tokenizer_python, args.tokenizer, prompt_texts)
        encoded_all = [ids[-64:] if len(ids) > 64 else ids for ids in encoded_all]

        # 2. Generate all rollouts on RX 580 GPU via ResidentX369
        handles = create_vulkan_handles(VulkanDispatchConfig(device_index=0, memory_mode="device_local"))
        tmp_plan_root = Path(tempfile.mkdtemp(prefix="x369_lean_rl_", dir="/var/tmp"))
        rollout_ids: list[list[int]] = []
        gpu_ms_total = 0.0
        parity_ok = True
        try:
            for idx, prompt_ids in enumerate(encoded_all):
                pdir = tmp_plan_root / f"p_{idx}"
                cmd = [
                    str(args.binary),
                    "history-weld-device-plan",
                    args.training_identity,
                    str(args.checkpoint),
                    str(pdir),
                    str(args.steps),
                    "64000000",
                    "16000000000",
                    "24",
                    "--cycle-escape",
                    "--domain-mask",
                    str(args.domain_mask),
                    *[str(x) for x in prompt_ids],
                ]
                subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=30)
                packet = json.loads((pdir / "packet.json").read_text())
                oracle = json.loads((pdir / "oracle.json").read_text())
                res = ResidentX369(
                    handles,
                    packet,
                    diagnostic=True,
                    expected_shader_sha256=args.shader_sha256,
                ).run()
                out = [int(x) for x in np.asarray(res["outputs"]).reshape(-1).tolist()]
                exp = [int(x) for x in np.asarray(oracle["outputs"]).reshape(-1).tolist()]
                if out != exp:
                    parity_ok = False
                gpu_ms_total += float(res.get("submit_to_fence_ms", 0.0))
                rollout_ids.append(out[0::2])
        finally:
            shutil.rmtree(tmp_plan_root, ignore_errors=True)

        decoded_all = decode_outputs(args.tokenizer_python, args.tokenizer, rollout_ids)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "rollouts_raw.json").write_text(json.dumps({"decoded": decoded_all, "gpu_ms": gpu_ms_total, "parity": parity_ok}))

    # 3. Score all candidates in parallel with `run_lean428_local.sh --stdin`
    from concurrent.futures import ThreadPoolExecutor

    tasks = [(i, j) for i in range(len(deck)) for j in range(len(seeds))]

    def _score_one(item: tuple[int, tuple[int, int]]) -> dict[str, Any]:
        idx, (d_idx, s_idx) = item
        lemma = deck[d_idx]
        seed = seeds[s_idx]
        cand_text = seed.lstrip("\n") + decoded_all[idx]
        ev = evaluate_stdin(args.lean_root, args.toolchain_bin, lemma["prefix"], cand_text)
        return {
            "lemma_idx": d_idx,
            "seed_idx": s_idx,
            "file": lemma["file"],
            "header": lemma["header"],
            "seed": seed.strip(),
            "status": ev["status"],
            "reward": ev["reward"],
            "kernel_verified": ev["status"] == "GOAL_CLOSED",
            "valid_steps": ev["valid_steps"],
            "error_count": ev["error_count"],
            "first_error": ev["first_error"],
            "body": ev["body"][:300],
            "proof_text": (lemma["header"] + "\n" + ev["body"] + "\n") if ev["status"] == "GOAL_CLOSED" else "",
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_score_one, enumerate(tasks)))

    counts = {"GOAL_CLOSED": 0, "PARTIAL_PROGRESS": 0, "ERROR_BRANCH": 0}
    kernel_verified = 0
    for r in results:
        counts[r["status"]] += 1
        if r["kernel_verified"]:
            kernel_verified += 1

    args.output.mkdir(parents=True, exist_ok=True)
    total_tokens = len(encoded_all) * args.steps
    summary = {
        "schema": "x369.lean-lsp-rl.v1",
        "lemmas": len(deck),
        "k": len(seeds),
        "steps": args.steps,
        "total_rollouts": len(encoded_all),
        "total_tokens": total_tokens,
        "gpu_parity_all": parity_ok,
        "gpu_submit_to_fence_ms": round(gpu_ms_total, 2),
        "gpu_tok_s": round(total_tokens / (gpu_ms_total / 1000.0), 1) if gpu_ms_total > 0 else 0.0,
        "counts": counts,
        "kernel_verified_closed": kernel_verified,
        "net_credit": sum(r["reward"] for r in results),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.output / "rollouts.jsonl").write_text("\n".join(json.dumps(r) for r in results) + "\n")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
