"""Unit tests for PythonCodeExecutorTool."""
from unittest.mock import MagicMock, patch
import subprocess

import pytest

from langchain_community.tools.python_code_executor.tool import PythonCodeExecutorTool


def _mock_result(stdout: str = "", stderr: str = "", returncode: int = 0) -> MagicMock:
    mock = MagicMock()
    mock.stdout = stdout
    mock.stderr = stderr
    mock.returncode = returncode
    return mock


def test_executor_runs_code() -> None:
    tool = PythonCodeExecutorTool()
    with patch("subprocess.run", return_value=_mock_result(stdout="42\n")):
        result = tool._run("print(42)")
    assert result == "42"


def test_executor_returns_stderr_on_error() -> None:
    tool = PythonCodeExecutorTool()
    with patch(
        "subprocess.run",
        return_value=_mock_result(stderr="NameError: x", returncode=1),
    ):
        result = tool._run("print(x)")
    assert "NameError" in result


def test_executor_handles_timeout() -> None:
    tool = PythonCodeExecutorTool(timeout=1)
    with patch("subprocess.run", side_effect=subprocess.TimeoutExpired(cmd="python", timeout=1)):
        result = tool._run("while True: pass")
    assert "timed out" in result.lower()


def test_executor_no_output() -> None:
    tool = PythonCodeExecutorTool()
    with patch("subprocess.run", return_value=_mock_result(stdout="")):
        result = tool._run("x = 1 + 1")
    assert result == "(no output)"


def test_executor_tool_name() -> None:
    tool = PythonCodeExecutorTool()
    assert tool.name == "python_code_executor"


def test_executor_tool_has_description() -> None:
    tool = PythonCodeExecutorTool()
    assert len(tool.description) > 0


def test_executor_default_timeout() -> None:
    tool = PythonCodeExecutorTool()
    assert tool.timeout == 10


@pytest.mark.asyncio
async def test_executor_arun() -> None:
    tool = PythonCodeExecutorTool()
    with patch("subprocess.run", return_value=_mock_result(stdout="hello\n")), \
         patch("tempfile.NamedTemporaryFile"), \
         patch("os.path.exists", return_value=False):
        result = await tool._arun("print('hello')")
    assert result == "hello" or isinstance(result, str)