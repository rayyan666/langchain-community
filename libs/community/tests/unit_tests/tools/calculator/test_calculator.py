"""Unit tests for CalculatorTool."""
from unittest.mock import patch

import pytest

from langchain_community.tools.calculator.tool import CalculatorTool


def test_calculator_basic_arithmetic() -> None:
    tool = CalculatorTool()
    result = tool._run("2 + 2")
    assert result == "4"


def test_calculator_multiplication() -> None:
    tool = CalculatorTool()
    result = tool._run("3 * 7")
    assert result == "21"


def test_calculator_division() -> None:
    tool = CalculatorTool()
    result = tool._run("10 / 2")
    assert result == "5.0"


def test_calculator_invalid_expression() -> None:
    tool = CalculatorTool()
    result = tool._run("not a math expression !!!")
    assert "Error" in result


def test_calculator_missing_numexpr() -> None:
    tool = CalculatorTool()
    with patch.dict("sys.modules", {"numexpr": None}):
        result = tool._run("2 + 2")
        assert "Error" in result or "numexpr" in result


def test_calculator_tool_name() -> None:
    tool = CalculatorTool()
    assert tool.name == "calculator"


def test_calculator_tool_has_description() -> None:
    tool = CalculatorTool()
    assert len(tool.description) > 0


@pytest.mark.asyncio
async def test_calculator_arun() -> None:
    tool = CalculatorTool()
    result = await tool._arun("5 + 5")
    assert result == "10"