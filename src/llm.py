"""Thin wrapper around the `claude -p` CLI (see SPEC.md "claude -p helper").

call_claude(prompt, system, model) -> (text, cost_usd). Every call's cost is appended to
logs/llm_costs.jsonl. No credentials are read or printed here; the CLI handles auth.
"""
import json
import os
import subprocess
import tempfile
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COST_LOG = os.path.join(ROOT, "logs", "llm_costs.jsonl")
_lock = threading.Lock()
_session_cost = 0.0


class LLMError(RuntimeError):
    pass


class LLMAuthError(LLMError):
    """Not retryable: the CLI is not logged in."""


def _log_cost(model, purpose, cost, extra=None):
    global _session_cost
    os.makedirs(os.path.dirname(COST_LOG), exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "model": model, "purpose": purpose,
           "cost_usd": cost}
    if extra:
        rec.update(extra)
    with _lock:
        _session_cost += cost
        with open(COST_LOG, "a") as f:
            f.write(json.dumps(rec) + "\n")


def session_cost():
    return _session_cost


def total_logged_cost(path=COST_LOG):
    tot = 0.0
    if os.path.exists(path):
        for line in open(path):
            try:
                tot += float(json.loads(line).get("cost_usd") or 0)
            except Exception:
                pass
    return tot


def call_claude(prompt, system, model="haiku", timeout=600, purpose="", retries=2, extra=None):
    """Run one non-interactive claude call. Returns (result_text, cost_usd)."""
    last = None
    # run from an empty temp dir so no project context files are picked up
    with tempfile.TemporaryDirectory() as cwd:
        for attempt in range(retries + 1):
            try:
                p = subprocess.run(
                    ["claude", "-p", "--model", model, "--tools", "", "--system-prompt", system,
                     "--output-format", "json"],
                    input=prompt, capture_output=True, text=True, timeout=timeout, cwd=cwd)
                try:
                    d = json.loads(p.stdout)
                except json.JSONDecodeError:
                    raise LLMError(f"non-JSON CLI output (rc={p.returncode}): "
                                   f"{p.stdout[:200]!r} {p.stderr[:200]!r}")
                cost = float(d.get("total_cost_usd") or 0.0)
                _log_cost(model, purpose, cost, extra)
                if d.get("is_error") and "not logged in" in str(d.get("result", "")).lower():
                    raise LLMAuthError("claude CLI is not logged in (run `claude` /login on this machine)")
                if d.get("is_error"):
                    raise LLMError(f"claude is_error: {str(d.get('result'))[:300]}")
                return d.get("result") or "", cost
            except LLMAuthError:
                raise
            except (LLMError, subprocess.TimeoutExpired) as e:
                last = e
                time.sleep(2 + 5 * attempt)
    raise LLMError(f"claude call failed after {retries + 1} attempts: {last}")
