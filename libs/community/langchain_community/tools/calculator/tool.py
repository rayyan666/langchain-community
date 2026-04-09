# flake8: noqa
"""Advanced calculator tool with symbolic math, unit conversion, and auto-detection."""

import asyncio
import re
from typing import Any, Dict, Literal, Optional, Tuple

from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from pydantic import ConfigDict


# ---------------------------------------------------------------------------
# Mode detection
# ---------------------------------------------------------------------------

_EQUATION_KEYWORDS = {"solve", "roots", "root", "zeros", "zero"}
_CALCULUS_KEYWORDS = {"diff", "differentiate", "derivative", "integrate", "integral"}
_ALGEBRA_KEYWORDS  = {"factor", "expand", "simplify", "cancel", "apart"}
_UNIT_KEYWORDS     = {
    "mph", "kph", "kmh", "km/h", "m/s", "ft/s",
    "kg", "lb", "lbs", "gram", "grams", "oz", "ounce",
    "km", "mile", "miles", "meter", "meters", "foot", "feet", "inch", "inches",
    "celsius", "fahrenheit", "kelvin",
    "liter", "litre", "gallon", "ml", "cup",
    "watt", "kilowatt", "horsepower",
    "pascal", "bar", "psi", "atm",
    "joule", "calorie", "kwh",
}

def _detect_mode(expression: str) -> Literal["numeric", "equation", "calculus", "algebra", "unit"]:
    """Auto-detect which math backend to use based on expression content."""
    lower = expression.lower()
    tokens = set(re.findall(r"[a-zA-Z_/]+", lower))

    if tokens & _EQUATION_KEYWORDS:
        return "equation"
    if tokens & _CALCULUS_KEYWORDS:
        return "calculus"
    if tokens & _ALGEBRA_KEYWORDS:
        return "algebra"
    if (tokens & _UNIT_KEYWORDS) or " to " in lower:
        return "unit"
    return "numeric"


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

def _run_numeric(expression: str) -> str:
    """Fast numeric evaluation using numexpr, with sympy fallback."""
    # Try numexpr first (fast, handles sqrt, sin, cos, etc.)
    try:
        import numexpr
        result = numexpr.evaluate(expression.strip())
        return str(result)
    except ImportError:
        pass
    except Exception:
        pass

    # Fallback to sympy numeric evaluation
    try:
        import sympy
        result = sympy.sympify(expression)
        evaluated = float(result.evalf())
        # Return int if whole number
        if evaluated == int(evaluated):
            return str(int(evaluated))
        return str(round(evaluated, 10))
    except Exception as e:
        return f"Error evaluating '{expression}': {e}"


def _run_equation(expression: str) -> str:
    """Solve equations using sympy."""
    try:
        import sympy
        from sympy.abc import x, y, z, n, t

        expr = expression.lower().strip()

        # Strip leading keywords like "solve", "roots of"
        for kw in ["solve", "find roots of", "roots of", "find roots", "zeros of"]:
            expr = expr.replace(kw, "").strip()

        # Handle "= 0" or "= value" form
        if "=" in expr:
            left, right = expr.split("=", 1)
            lhs = sympy.sympify(left.strip())
            rhs = sympy.sympify(right.strip())
            equation = sympy.Eq(lhs, rhs)
        else:
            equation = sympy.sympify(expr)

        # Detect free symbols
        if isinstance(equation, sympy.Eq):
            free_syms = equation.free_symbols
        else:
            free_syms = equation.free_symbols

        if not free_syms:
            return f"No variables found in: '{expression}'"

        var = sorted(free_syms, key=str)[0]
        solutions = sympy.solve(equation, var)

        if not solutions:
            return f"No solutions found for: '{expression}'"

        sol_strs = [str(sympy.simplify(s)) for s in solutions]
        return f"{var} = {', '.join(sol_strs)}"

    except Exception as e:
        return f"Error solving equation '{expression}': {e}"


def _run_calculus(expression: str) -> str:
    """Perform differentiation or integration using sympy."""
    try:
        import sympy
        from sympy.abc import x, y, z, t

        expr = expression.lower().strip()

        # Detect operation
        if any(k in expr for k in ["integrate", "integral"]):
            op = "integrate"
        else:
            op = "diff"

        # Strip keywords
        for kw in [
            "differentiate", "derivative of", "derivative", "diff",
            "integrate", "integral of", "integral",
            "with respect to x", "with respect to y",
        ]:
            expr = expr.replace(kw, "").strip()

        expr = expr.strip("() ").strip()
        parsed = sympy.sympify(expr)

        free_syms = parsed.free_symbols
        var = sorted(free_syms, key=str)[0] if free_syms else x

        if op == "diff":
            result = sympy.diff(parsed, var)
            return f"d/d{var}({sympy.sympify(expression.split()[-1] if ' ' in expression else expression)}) = {sympy.simplify(result)}"
        else:
            result = sympy.integrate(parsed, var)
            return f"∫({parsed}) d{var} = {sympy.simplify(result)} + C"

    except Exception as e:
        return f"Error in calculus operation '{expression}': {e}"


def _run_algebra(expression: str) -> str:
    """Perform algebraic simplification using sympy."""
    try:
        import sympy

        expr = expression.lower().strip()

        op = "simplify"
        if "factor" in expr:
            op = "factor"
        elif "expand" in expr:
            op = "expand"
        elif "cancel" in expr:
            op = "cancel"
        elif "apart" in expr:
            op = "apart"

        for kw in ["factor", "expand", "simplify", "cancel", "apart"]:
            # Replace keyword only at start of expression
            if expr.startswith(kw):
                expr = expr[len(kw):].strip()

        expr = expr.strip()
        parsed = sympy.sympify(expr)

        ops = {
            "factor": sympy.factor,
            "expand": sympy.expand,
            "simplify": sympy.simplify,
            "cancel": sympy.cancel,
            "apart": sympy.apart,
        }

        result = ops[op](parsed)
        return f"{op}({parsed}) = {result}"

    except Exception as e:
        return f"Error in algebra operation '{expression}': {e}"


def _run_unit_conversion(expression: str) -> str:
    """Convert between units using pint."""
    try:
        import pint

        ureg = pint.UnitRegistry()
        expr = expression.strip()

        # Parse "VALUE UNIT to TARGET_UNIT"
        pattern = r"^([\d.,\s\*\/\+\-\(\)]+)\s+([a-zA-Z_/°²³]+(?:\s+per\s+[a-zA-Z_]+)?)\s+to\s+([a-zA-Z_/°²³]+(?:\s+per\s+[a-zA-Z_]+)?)$"
        match = re.match(pattern, expr, re.IGNORECASE)

        if not match:
            # Try simpler "VALUE UNIT to UNIT" without spaces in unit
            parts = expr.lower().split(" to ")
            if len(parts) == 2:
                src_parts = parts[0].strip().split()
                if len(src_parts) >= 2:
                    value_str = " ".join(src_parts[:-1])
                    src_unit = src_parts[-1]
                    tgt_unit = parts[1].strip()
                    try:
                        value = float(eval(value_str))
                        quantity = value * ureg(src_unit)
                        result = quantity.to(tgt_unit)
                        return f"{value} {src_unit} = {result:.4g}"
                    except Exception:
                        pass
            return f"Could not parse unit conversion: '{expression}'. Use format: '100 km to miles'"

        value_str, src_unit, tgt_unit = match.group(1), match.group(2), match.group(3)
        value = float(eval(value_str.strip()))
        quantity = value * ureg(src_unit.strip())
        result = quantity.to(tgt_unit.strip())
        return f"{value} {src_unit.strip()} = {result:.4g}"

    except ImportError:
        return "pint is not installed. Run: pip install pint"
    except Exception as e:
        return f"Error converting units '{expression}': {e}"


# ---------------------------------------------------------------------------
# Main tool
# ---------------------------------------------------------------------------

class CalculatorTool(BaseTool):
    """
    Advanced calculator with:
    - Auto-detection of math type (numeric, equation, calculus, algebra, units)
    - Numeric evaluation via numexpr (fast) with sympy fallback
    - Symbolic equation solving via sympy
    - Differentiation and integration via sympy
    - Algebraic operations: factor, expand, simplify via sympy
    - Unit conversion via pint
    """

    name: str = "calculator"
    description: str = (
        "A unified math engine that auto-detects and handles: "
        "(1) Numeric: '2 + 2 * sqrt(9)' "
        "(2) Equations: 'solve x**2 - 5*x + 6 = 0' "
        "(3) Calculus: 'differentiate x**3 + 2*x' or 'integrate x**2' "
        "(4) Algebra: 'factor x**2 - 4' or 'simplify (x**2-1)/(x-1)' "
        "(5) Units: '100 mph to km/h' or '72 fahrenheit to celsius'. "
        "Input should be a math expression as a plain string."
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _compute(self, expression: str) -> str:
        """Detect mode and route to the correct backend."""
        expression = expression.strip()
        if not expression:
            return "Error: empty expression"

        mode = _detect_mode(expression)

        if mode == "equation":
            return _run_equation(expression)
        elif mode == "calculus":
            return _run_calculus(expression)
        elif mode == "algebra":
            return _run_algebra(expression)
        elif mode == "unit":
            return _run_unit_conversion(expression)
        else:
            return _run_numeric(expression)

    def _run(
        self,
        expression: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        """Evaluate a mathematical expression."""
        return self._compute(expression)

    async def _arun(
        self,
        expression: str,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        """Evaluate a mathematical expression asynchronously."""
        return await asyncio.to_thread(self._compute, expression)