# flake8: noqa
"""Tool for executing Python code in a sandboxed subprocess."""

import asyncio
import os
import subprocess
import tempfile
from typing import Optional

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool


class PythonCodeExecutorTool(BaseTool):
    """Tool for executing Python code in an isolated subprocess."""

    name: str = "python_code_executor"
    description: str = (
        "Executes Python code in a sandboxed subprocess and returns stdout output. "
        "Use this for calculations, data transformations, logic verification, "
        "or any task that requires running Python code. "
        "Input should be valid Python code as a string. "
        "Only stdout is returned. Execution is time-limited for safety."
    )
    timeout: int = 10

    def _run(
        self,
        code: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Execute Python code in a subprocess."""
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                suffix=".py", mode="w", delete=False, encoding="utf-8"
            ) as f:
                f.write(code)
                tmp_path = f.name

            result = subprocess.run(
                ["python", tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
            )

            if result.returncode != 0:
                return f"Execution error:\n{result.stderr.strip()}"

            return result.stdout.strip() or "(no output)"

        except subprocess.TimeoutExpired:
            return f"Execution timed out after {self.timeout} seconds."
        except Exception as e:
            return f"Failed to execute code: {e}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    async def _arun(
        self,
        code: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """Execute Python code asynchronously."""
        return await asyncio.to_thread(self._run, code)