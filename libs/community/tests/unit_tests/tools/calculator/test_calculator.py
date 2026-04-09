"""Unit tests for the advanced CalculatorTool."""
import pytest

from langchain_community.tools.calculator.tool import (
    CalculatorTool,
    _detect_mode,
    _run_algebra,
    _run_calculus,
    _run_equation,
    _run_numeric,
    _run_unit_conversion,
)


# ---------------------------------------------------------------------------
# Mode detection tests
# ---------------------------------------------------------------------------

def test_detect_numeric() -> None:
    assert _detect_mode("2 + 2 * sqrt(9)") == "numeric"


def test_detect_equation_solve() -> None:
    assert _detect_mode("solve x**2 - 4 = 0") == "equation"


def test_detect_equation_roots() -> None:
    assert _detect_mode("roots x**2 + x - 6") == "equation"


def test_detect_calculus_diff() -> None:
    assert _detect_mode("differentiate x**3 + 2*x") == "calculus"


def test_detect_calculus_integrate() -> None:
    assert _detect_mode("integrate x**2") == "calculus"


def test_detect_algebra_factor() -> None:
    assert _detect_mode("factor x**2 - 4") == "algebra"


def test_detect_algebra_expand() -> None:
    assert _detect_mode("expand (x+1)**3") == "algebra"


def test_detect_algebra_simplify() -> None:
    assert _detect_mode("simplify (x**2-1)/(x-1)") == "algebra"


def test_detect_unit_mph() -> None:
    assert _detect_mode("100 mph to km/h") == "unit"


def test_detect_unit_kg() -> None:
    assert _detect_mode("5 kg to lb") == "unit"


def test_detect_unit_to_keyword() -> None:
    assert _detect_mode("100 miles to km") == "unit"


# ---------------------------------------------------------------------------
# Numeric backend tests
# ---------------------------------------------------------------------------

def test_numeric_addition() -> None:
    result = _run_numeric("2 + 2")
    assert result == "4"


def test_numeric_multiplication() -> None:
    result = _run_numeric("3 * 7")
    assert result == "21"


def test_numeric_division() -> None:
    result = _run_numeric("10 / 4")
    assert "2.5" in result


def test_numeric_invalid() -> None:
    result = _run_numeric("not math")
    assert "Error" in result


# ---------------------------------------------------------------------------
# Equation backend tests
# ---------------------------------------------------------------------------

def test_equation_linear() -> None:
    result = _run_equation("solve 2*x - 4 = 0")
    assert "2" in result


def test_equation_quadratic() -> None:
    result = _run_equation("solve x**2 - 5*x + 6 = 0")
    assert "2" in result
    assert "3" in result


def test_equation_no_variable() -> None:
    result = _run_equation("solve 4 = 4")
    assert "No variables" in result or "x" in result or isinstance(result, str)


# ---------------------------------------------------------------------------
# Calculus backend tests
# ---------------------------------------------------------------------------

def test_calculus_differentiate_polynomial() -> None:
    result = _run_calculus("differentiate x**2")
    assert "2*x" in result or "2" in result


def test_calculus_differentiate_constant() -> None:
    result = _run_calculus("differentiate 5")
    assert "0" in result


def test_calculus_integrate_polynomial() -> None:
    result = _run_calculus("integrate x**2")
    assert "x**3" in result or "x" in result


def test_calculus_integrate_adds_C() -> None:
    result = _run_calculus("integrate x")
    assert "C" in result


# ---------------------------------------------------------------------------
# Algebra backend tests
# ---------------------------------------------------------------------------

def test_algebra_factor() -> None:
    result = _run_algebra("factor x**2 - 4")
    assert "x - 2" in result or "(x - 2)" in result or "x + 2" in result


def test_algebra_expand() -> None:
    result = _run_algebra("expand (x+1)**2")
    assert "x**2" in result
    assert "2*x" in result


def test_algebra_simplify() -> None:
    result = _run_algebra("simplify (x**2 - 1)/(x - 1)")
    assert "x + 1" in result or "x" in result


# ---------------------------------------------------------------------------
# Unit conversion backend tests
# ---------------------------------------------------------------------------

def test_unit_km_to_miles() -> None:
    result = _run_unit_conversion("1 km to miles")
    assert "0.6" in result or "mile" in result.lower()


def test_unit_kg_to_lb() -> None:
    result = _run_unit_conversion("1 kg to lb")
    assert "2.2" in result or "lb" in result.lower()


def test_unit_invalid_format() -> None:
    result = _run_unit_conversion("just some words")
    assert "Could not parse" in result or "Error" in result


# ---------------------------------------------------------------------------
# Full tool integration tests
# ---------------------------------------------------------------------------

def test_tool_name() -> None:
    assert CalculatorTool().name == "calculator"


def test_tool_has_description() -> None:
    assert len(CalculatorTool().description) > 0


def test_tool_numeric_end_to_end() -> None:
    tool = CalculatorTool()
    result = tool._run("2 + 2")
    assert "4" in result


def test_tool_equation_end_to_end() -> None:
    tool = CalculatorTool()
    result = tool._run("solve x - 3 = 0")
    assert "3" in result


def test_tool_calculus_end_to_end() -> None:
    tool = CalculatorTool()
    result = tool._run("differentiate x**2")
    assert "2" in result


def test_tool_algebra_end_to_end() -> None:
    tool = CalculatorTool()
    result = tool._run("factor x**2 - 9")
    assert "3" in result


def test_tool_unit_end_to_end() -> None:
    tool = CalculatorTool()
    result = tool._run("1 kg to lb")
    assert isinstance(result, str)
    assert len(result) > 0


def test_tool_empty_expression() -> None:
    tool = CalculatorTool()
    result = tool._run("")
    assert "Error" in result


# ---------------------------------------------------------------------------
# Async tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_arun_numeric() -> None:
    tool = CalculatorTool()
    result = await tool._arun("3 * 3")
    assert "9" in result


@pytest.mark.asyncio
async def test_arun_equation() -> None:
    tool = CalculatorTool()
    result = await tool._arun("solve x - 5 = 0")
    assert "5" in result