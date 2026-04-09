# flake8: noqa
"""Tool for evaluating mathematical expressions."""

import asyncio
from typing import Optional

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool


class CalculatorTool(BaseTool):
    """Tool for evaluating mathematical expressions using numexpr."""

    name: str = "calculator"
    description: str = (
        "Evaluates a mathematical expression and returns the numeric result. "
        "Use this for arithmetic, algebra, or any numeric computation. "
        "Input should be a valid math expression like '2 + 2' or 'sqrt(9) * 4'. "
        "Supports: +, -, *, /, **, sqrt(), sin(), cos(), log(), etc."
    )

    def _run(
        self,
        expression: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Evaluate a mathematical expression."""
        try:
            import numexpr

            result = numexpr.evaluate(expression.strip())
            return str(result)
        except ImportError:
            return (
                "numexpr is not installed. "
                "Please install it with: pip install numexpr"
            )
        except Exception as e:
            return f"Error evaluating expression '{expression}': {e}"

    async def _arun(
        self,
        expression: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """Evaluate a mathematical expression asynchronously."""
        return await asyncio.to_thread(self._run, expression)