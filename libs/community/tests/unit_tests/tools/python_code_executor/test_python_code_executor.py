"""Unit tests for the advanced PythonCodeExecutorTool."""
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from langchain_community.tools.python_code_executor.tool import (
    PythonCodeExecutorTool,
    _check_imports,
    _extract_imports,
    _truncate_output,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _mock_proc(stdout: str = "", stderr: str = "", returncode: int = 0) -> MagicMock:
    mock = MagicMock()
    mock.communicate.return_value = (stdout, stderr)
    mock.returncode = returncode
    mock.kill = MagicMock()
    return mock


# ---------------------------------------------------------------------------
# Unit tests for helpers
# ---------------------------------------------------------------------------

def test_extract_imports_simple() -> None:
    code = "import os\nimport sys"
    assert set(_extract_imports(code)) == {"os", "sys"}


def test_extract_imports_from() -> None:
    code = "from pathlib import Path"
    assert "pathlib" in _extract_imports(code)


def test_extract_imports_invalid_syntax() -> None:
    result = _extract_imports("def (((broken")
    assert result == []


def test_check_imports_blocked() -> None:
    error = _check_imports("import os", blocked=["os"], allowed=None)
    assert error is not None
    assert "os" in error
    assert "SecurityError" in error


def test_check_imports_allowed_list() -> None:
    error = _check_imports("import numpy", blocked=[], allowed=["pandas"])
    assert error is not None
    assert "numpy" in error


def test_check_imports_passes_when_allowed() -> None:
    error = _check_imports("import pandas", blocked=[], allowed=["pandas"])
    assert error is None


def test_check_imports_no_restrictions() -> None:
    error = _check_imports("import numpy", blocked=[], allowed=None)
    assert error is None


def test_truncate_output_no_truncation() -> None:
    out, truncated = _truncate_output("hello", 100)
    assert out == "hello"
    assert truncated is False


def test_truncate_output_truncates() -> None:
    out, truncated = _truncate_output("A" * 200, 10)
    assert truncated is True
    assert "truncated" in out


# ---------------------------------------------------------------------------
# Tool config tests
# ---------------------------------------------------------------------------

def test_tool_name() -> None:
    assert PythonCodeExecutorTool().name == "python_code_executor"


def test_tool_has_description() -> None:
    assert len(PythonCodeExecutorTool().description) > 0


def test_tool_default_timeout() -> None:
    assert PythonCodeExecutorTool().timeout == 10


def test_tool_default_blocked_imports() -> None:
    tool = PythonCodeExecutorTool()
    assert "os" in tool.blocked_imports
    assert "subprocess" in tool.blocked_imports


def test_tool_stateful_default_false() -> None:
    assert PythonCodeExecutorTool().stateful is False


# ---------------------------------------------------------------------------
# Security layer tests
# ---------------------------------------------------------------------------

def test_blocked_import_prevented() -> None:
    tool = PythonCodeExecutorTool()
    result = tool._run("import os\nprint(os.getcwd())")
    assert "SecurityError" in result
    assert "os" in result


def test_custom_blocked_import() -> None:
    tool = PythonCodeExecutorTool(blocked_imports=["numpy"])
    result = tool._run("import numpy as np")
    assert "SecurityError" in result


def test_allowed_imports_enforced() -> None:
    tool = PythonCodeExecutorTool(
        blocked_imports=[],
        allowed_imports=["math"],
    )
    result = tool._run("import pandas")
    assert "SecurityError" in result


def test_syntax_error_caught() -> None:
    tool = PythonCodeExecutorTool()
    result = tool._run("def (((broken syntax")
    assert "SyntaxError" in result


# ---------------------------------------------------------------------------
# Stateless execution tests
# ---------------------------------------------------------------------------

def test_stateless_runs_code() -> None:
    tool = PythonCodeExecutorTool(blocked_imports=[])
    with patch(
        "langchain_community.tools.python_code_executor.tool.subprocess.Popen",
        return_value=_mock_proc(stdout="42\n"),
    ):
        result = tool._run("print(42)")
    assert "42" in result


def test_stateless_no_output() -> None:
    tool = PythonCodeExecutorTool(blocked_imports=[])
    with patch(
        "langchain_community.tools.python_code_executor.tool.subprocess.Popen",
        return_value=_mock_proc(stdout=""),
    ):
        result = tool._run("x = 1 + 1")
    assert "(no output)" in result


def test_stateless_stderr_on_error() -> None:
    tool = PythonCodeExecutorTool(blocked_imports=[])
    with patch(
        "langchain_community.tools.python_code_executor.tool.subprocess.Popen",
        return_value=_mock_proc(stderr="NameError: x", returncode=1),
    ):
        result = tool._run("print(x)")
    assert "NameError" in result


def test_stateless_timeout() -> None:
    tool = PythonCodeExecutorTool(blocked_imports=[], timeout=1)
    mock_proc = _mock_proc()
    mock_proc.communicate.side_effect = subprocess.TimeoutExpired(
        cmd="python", timeout=1
    )
    with patch(
        "langchain_community.tools.python_code_executor.tool.subprocess.Popen",
        return_value=mock_proc,
    ):
        result = tool._run("while True: pass")
    assert "timed out" in result.lower()


def test_execution_time_in_output() -> None:
    tool = PythonCodeExecutorTool(blocked_imports=[])
    with patch(
        "langchain_community.tools.python_code_executor.tool.subprocess.Popen",
        return_value=_mock_proc(stdout="hello\n"),
    ):
        result = tool._run("print('hello')")
    assert "Executed in" in result


def test_output_truncation() -> None:
    tool = PythonCodeExecutorTool(blocked_imports=[], max_output_chars=10)
    with patch(
        "langchain_community.tools.python_code_executor.tool.subprocess.Popen",
        return_value=_mock_proc(stdout="A" * 500),
    ):
        result = tool._run("print('A' * 500)")
    assert "truncated" in result


# ---------------------------------------------------------------------------
# Session tests
# ---------------------------------------------------------------------------

def test_reset_session() -> None:
    tool = PythonCodeExecutorTool(stateful=True)
    tool._get_session()
    assert tool._session is not None
    tool.reset_session()
    assert tool._session is None


# ---------------------------------------------------------------------------
# Async test
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_arun_blocked_import() -> None:
    tool = PythonCodeExecutorTool()
    result = await tool._arun("import os")
    assert "SecurityError" in result


@pytest.mark.asyncio
async def test_arun_syntax_error() -> None:
    tool = PythonCodeExecutorTool()
    result = await tool._arun("def (((")
    assert "SyntaxError" in result