# flake8: noqa
"""Advanced tool for executing Python code with security, resource limits, and session support."""
import ast
import asyncio
import os
import queue
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from typing import Any, Dict, List, Optional

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import ConfigDict, Field


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _extract_imports(code: str) -> List[str]:
    """Use AST to extract all top-level imported module names."""
    imported = []
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.append(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    imported.append(node.module.split(".")[0])
    except SyntaxError:
        pass
    return imported


def _check_imports(
    code: str,
    blocked: List[str],
    allowed: Optional[List[str]],
) -> Optional[str]:
    """
    Return an error string if imports violate policy, else None.
    - blocked: always denied regardless of allowed
    - allowed: if set, only these modules are permitted
    """
    imports = _extract_imports(code)
    for mod in imports:
        if mod in blocked:
            return (
                f"SecurityError: import of '{mod}' is blocked by policy. "
                f"Blocked modules: {blocked}"
            )
    if allowed is not None:
        for mod in imports:
            if mod not in allowed:
                return (
                    f"SecurityError: import of '{mod}' is not in the allowed "
                    f"modules list: {allowed}"
                )
    return None


def _truncate_output(output: str, max_chars: int) -> tuple[str, bool]:
    """Truncate output to max_chars. Returns (output, was_truncated)."""
    if len(output) <= max_chars:
        return output, False
    return output[:max_chars] + f"\n... [truncated: {len(output)} total chars]", True


# ---------------------------------------------------------------------------
# Session — persistent subprocess
# ---------------------------------------------------------------------------

_SESSION_WORKER = textwrap.dedent("""
import sys, traceback, json, signal

# Make output unbuffered
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

END_MARKER = "__END_OF_OUTPUT__"

while True:
    try:
        raw = sys.stdin.readline()
        if not raw:
            break
        payload = json.loads(raw.strip())
        code = payload["code"]
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        import io
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        sys.stdout = buf_out
        sys.stderr = buf_err
        try:
            exec(compile(code, "<session>", "exec"), globals())
            stdout_val = buf_out.getvalue()
            stderr_val = buf_err.getvalue()
            result = {"stdout": stdout_val, "stderr": stderr_val, "error": None}
        except Exception:
            result = {"stdout": buf_out.getvalue(), "stderr": buf_err.getvalue(), "error": traceback.format_exc()}
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr
        print(json.dumps(result), flush=True)
        print(END_MARKER, flush=True)
    except Exception as e:
        print(json.dumps({"stdout": "", "stderr": "", "error": str(e)}), flush=True)
        print(END_MARKER, flush=True)
""")


class _Session:
    """A persistent Python subprocess that keeps state between calls."""

    def __init__(self, timeout: int = 10) -> None:
        self.timeout = timeout
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._start()

    def _start(self) -> None:
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _SESSION_WORKER],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def run(self, code: str) -> Dict[str, Any]:
        """Send code to the session process and collect the result."""
        import json as _json

        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                self._start()

            payload = _json.dumps({"code": code}) + "\n"
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()

            lines = []
            deadline = time.time() + self.timeout
            while True:
                if time.time() > deadline:
                    self._proc.kill()
                    self._proc = None
                    return {
                        "stdout": "",
                        "stderr": "",
                        "error": f"Execution timed out after {self.timeout}s",
                    }
                q: queue.Queue = queue.Queue()

                def _read(proc: subprocess.Popen, q: queue.Queue) -> None:
                    try:
                        line = proc.stdout.readline()
                        q.put(line)
                    except Exception as e:
                        q.put("")

                t = threading.Thread(target=_read, args=(self._proc, q), daemon=True)
                t.start()
                try:
                    line = q.get(timeout=max(0.1, deadline - time.time()))
                except queue.Empty:
                    continue

                if line.strip() == "__END_OF_OUTPUT__":
                    break
                lines.append(line)

            raw = "".join(lines).strip()
            try:
                return _json.loads(raw)
            except Exception:
                return {"stdout": raw, "stderr": "", "error": None}

    def reset(self) -> None:
        """Kill the session process so next call starts fresh."""
        if self._proc and self._proc.poll() is None:
            self._proc.kill()
        self._proc = None

    def __del__(self) -> None:
        self.reset()


# ---------------------------------------------------------------------------
# Main tool
# ---------------------------------------------------------------------------

class PythonCodeExecutorTool(BaseTool):
    """
    Advanced Python code executor with:
    - Import allowlist/blocklist (AST-based, pre-execution)
    - Stateful session mode (variables persist across calls)
    - Stateless mode (fresh subprocess each call)
    - Output truncation
    - Hard timeout with process kill
    - Structured result with metadata
    """

    name: str = "python_code_executor"
    description: str = (
        "Executes Python code and returns the output. "
        "Supports stateful sessions where variables persist between calls. "
        "Use for calculations, data analysis, logic verification, "
        "or multi-step computations. "
        "Input should be valid Python code as a string. "
        "Dangerous imports like os, sys, subprocess are blocked by default."
    )

    timeout: int = 10
    max_output_chars: int = 5000
    stateful: bool = False
    blocked_imports: List[str] = Field(
        default_factory=lambda: [
            "os", "sys", "subprocess", "shutil", "pathlib",
            "socket", "http", "urllib", "ftplib", "telnetlib",
        ]
    )
    allowed_imports: Optional[List[str]] = None

    # Internal session — not exposed as a pydantic field
    _session: Optional[_Session] = None

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_session(self) -> _Session:
        if self._session is None:
            self._session = _Session(timeout=self.timeout)
        return self._session

    def reset_session(self) -> None:
        """Reset the persistent session — clears all variables."""
        if self._session is not None:
            self._session.reset()
            self._session = None

    def _format_result(
        self,
        stdout: str,
        stderr: str,
        error: Optional[str],
        elapsed: float,
    ) -> str:
        """Format execution result into a clean string for the agent."""
        parts = []

        if error:
            parts.append(f"Error:\n{error.strip()}")
        elif stderr.strip():
            parts.append(f"Stderr:\n{stderr.strip()}")

        if stdout.strip():
            out, truncated = _truncate_output(stdout.strip(), self.max_output_chars)
            parts.append(out)
            if truncated:
                parts.append(f"[Output truncated to {self.max_output_chars} chars]")

        if not parts:
            parts.append("(no output)")

        parts.append(f"[Executed in {elapsed:.2f}s]")
        return "\n".join(parts)

    def _run_stateless(self, code: str) -> str:
        """Run code in a fresh subprocess each time."""
        tmp_path = None
        start = time.time()
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".py", mode="w", delete=False, encoding="utf-8"
            ) as f:
                f.write(code)
                tmp_path = f.name

            proc = subprocess.Popen(
                [sys.executable, tmp_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return f"Execution timed out after {self.timeout}s."

            elapsed = time.time() - start
            error = stderr if proc.returncode != 0 else None
            return self._format_result(stdout, stderr, error, elapsed)

        except Exception as e:
            return f"Failed to execute code: {e}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def _run_stateful(self, code: str) -> str:
        """Run code in the persistent session."""
        start = time.time()
        session = self._get_session()
        result = session.run(code)
        elapsed = time.time() - start
        return self._format_result(
            result.get("stdout", ""),
            result.get("stderr", ""),
            result.get("error"),
            elapsed,
        )

    def _run(
        self,
        code: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Execute Python code with full security and resource checks."""

        # Layer 1 — import check
        import_error = _check_imports(code, self.blocked_imports, self.allowed_imports)
        if import_error:
            return import_error

        # Layer 2 — syntax check before execution
        try:
            ast.parse(code)
        except SyntaxError as e:
            return f"SyntaxError: {e}"

        # Layer 3 — execute
        if self.stateful:
            return self._run_stateful(code)
        return self._run_stateless(code)

    async def _arun(
        self,
        code: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """Execute Python code asynchronously."""
        return await asyncio.to_thread(self._run, code)