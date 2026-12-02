"""SymPy-powered numerical question detector, electronics solver, and formula citer.

Detects numerical/calculation questions in electronics queries, parses SI-prefixed
quantities, solves textbook equations symbolically and numerically using SymPy, and
links each calculation to the supporting textbook formula and PDF page number.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import sympy as sp

from scripts.config import get_logger
from scripts.hybrid_search import SearchResult, make_snippet

logger = get_logger(__name__)

SI_PREFIXES: dict[str, float] = {
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "m": 1e-3,
    "": 1.0,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
}

# Matches quantities like "12 V", "4.7kΩ", "100 uF", "2.2 mH", "1.5 kHz", "500 mA"
QUANTITY_PATTERN = re.compile(
    r"(?P<label>(?:[RrVvIiCcLlFfPp]_?\d*)\s*=\s*)?"
    r"(?P<value>-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*"
    r"(?P<prefix>[pnuµμmkKMG])?"
    r"(?P<unit>ohms?|Ω|V|A|W|F|H|Hz|s|dB)\b",
    re.IGNORECASE,
)

CALCULATION_VERBS_PATTERN = re.compile(
    r"\b(calculate|compute|determine|solve|find|how\s+much|how\s+many|what\s+is\s+the\s+"
    r"(?:current|voltage|resistance|power|reactance|impedance|frequency|capacitance|"
    r"inductance|time\s+constant|gain|rms|peak|total|equivalent))\b",
    re.IGNORECASE,
)


@dataclass
class ParsedQuantity:
    """Represents a parsed electrical quantity converted to base SI units."""

    raw: str
    value: float
    base_unit: str
    label: str | None = None


@dataclass
class CalculationResult:
    """Result from SymPy symbolic & numerical electronics calculation."""

    is_numerical: bool
    solved: bool
    formula_name: str
    symbolic_formula: str
    substitution: str
    result_value: float | None
    result_unit: str
    formatted_result: str
    steps: list[str]
    formula_book_title: str | None = None
    formula_page_number: int | None = None
    formula_snippet: str | None = None
    formula_verified_in_books: bool = False
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize calculation result to dictionary."""
        return asdict(self)


def normalize_base_unit(unit_raw: str) -> str:
    """Normalize unit strings to canonical SI symbols."""
    lowered = unit_raw.lower()
    if lowered in ("ohm", "ohms") or unit_raw == "Ω":
        return "Ω"
    if lowered == "v":
        return "V"
    if lowered == "a":
        return "A"
    if lowered == "w":
        return "W"
    if lowered == "f":
        return "F"
    if lowered == "h":
        return "H"
    if lowered == "hz":
        return "Hz"
    if lowered == "s":
        return "s"
    if lowered == "db":
        return "dB"
    return unit_raw


def format_engineering(value: float, unit: str) -> str:
    """Format a numerical value in clean SI engineering notation."""
    if value == 0:
        return f"0 {unit}".strip()
    abs_val = abs(value)
    tiers = (
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "µ"),
        (1e-9, "n"),
        (1e-12, "p"),
    )
    for factor, prefix in tiers:
        if abs_val >= factor:
            scaled = value / factor
            return f"{scaled:.4g} {prefix}{unit}".strip()
    return f"{value:.4e} {unit}".strip()


def extract_quantities(query: str) -> list[ParsedQuantity]:
    """Extract electrical quantities and convert them to base SI units."""
    quantities: list[ParsedQuantity] = []
    for match in QUANTITY_PATTERN.finditer(query):
        raw_val = float(match.group("value"))
        prefix = match.group("prefix") or ""
        unit_raw = match.group("unit")
        # Guard against "m" + "Hz" vs "MHz" or "ms" vs "s"
        if prefix == "m" and unit_raw.lower() == "hz":
            multiplier = SI_PREFIXES["m"]
        elif prefix in SI_PREFIXES:
            multiplier = SI_PREFIXES[prefix]
        else:
            multiplier = 1.0

        base_unit = normalize_base_unit(unit_raw)
        label_raw = match.group("label")
        label = label_raw.replace("=", "").strip() if label_raw else None
        quantities.append(
            ParsedQuantity(
                raw=match.group(0).strip(),
                value=raw_val * multiplier,
                base_unit=base_unit,
                label=label,
            )
        )
    return quantities


def is_numerical_question(query: str) -> bool:
    """Detect whether a user query requires numerical or formula calculation."""
    if extract_quantities(query):
        return True
    if CALCULATION_VERBS_PATTERN.search(query) and re.search(r"\d", query):
        return True
    return False


def _match_formula_citation(
    formula_keywords: Sequence[str],
    retrieved_chunks: Sequence[SearchResult],
) -> tuple[str | None, int | None, str | None, bool]:
    """Find the highest-ranked textbook chunk supporting the formula used."""
    if not retrieved_chunks:
        return None, None, None, False

    best_chunk: SearchResult | None = None
    best_hits = 0

    for chunk in retrieved_chunks:
        text_lower = chunk.text.lower()
        hits = sum(1 for kw in formula_keywords if kw.lower() in text_lower)
        # Prefer primary Fiore textbooks over optional reference pack on ties
        weighted_hits = hits * (2 if chunk.source_type == "primary_textbook" else 1)
        if hits > 0 and weighted_hits > best_hits:
            best_hits = weighted_hits
            best_chunk = chunk

    if best_chunk is None:
        return None, None, None, False

    snippet = make_snippet(best_chunk.text, " ".join(formula_keywords), max_chars=220)
    return best_chunk.book_title, best_chunk.page_number, snippet, True


class ElectronicsCalculator:
    """SymPy-backed symbolic and numerical solver for textbook electronics problems."""

    def solve_query(
        self,
        query: str,
        retrieved_chunks: Sequence[SearchResult] = (),
    ) -> CalculationResult | None:
        """Detect numerical queries, solve with SymPy, and cite the textbook formula."""
        if not is_numerical_question(query):
            return None

        q_lower = query.lower()
        quantities = extract_quantities(query)
        by_unit: dict[str, list[ParsedQuantity]] = {}
        for q in quantities:
            by_unit.setdefault(q.base_unit, []).append(q)

        try:
            # 1. Resonant Frequency: f0 = 1 / (2 * pi * sqrt(L * C))
            if (
                any(k in q_lower for k in ("resonan", "f0", "fr"))
                and "H" in by_unit
                and "F" in by_unit
            ):
                L_val = by_unit["H"][0].value
                C_val = by_unit["F"][0].value
                L_sym, C_sym, f_sym = sp.symbols("L C f_0", positive=True)
                eq = sp.Eq(f_sym, 1 / (2 * sp.pi * sp.sqrt(L_sym * C_sym)))
                solved_expr = sp.solve(eq, f_sym)[0]
                numeric = float(
                    solved_expr.subs({L_sym: L_val, C_sym: C_val}).evalf()
                )
                return self._finalize(
                    formula_name="Series/Parallel Resonant Frequency",
                    symbolic_formula="f_0 = 1 / (2 * pi * sqrt(L * C))",
                    substitution=f"1 / (2 * pi * sqrt({L_val:.4g} H * {C_val:.4g} F))",
                    result_value=numeric,
                    result_unit="Hz",
                    steps=[
                        f"SymPy equation: {eq}",
                        f"Given L = {format_engineering(L_val, 'H')}, C = {format_engineering(C_val, 'F')}",
                        f"f_0 = {format_engineering(numeric, 'Hz')}",
                    ],
                    keywords=("resonant", "resonance", "sqrt", "lc", "frequency"),
                    retrieved_chunks=retrieved_chunks,
                )

            # 2. Capacitive Reactance: X_C = 1 / (2 * pi * f * C)
            if (
                any(k in q_lower for k in ("capacitive reactance", "reactance", "xc", "x_c"))
                and "Hz" in by_unit
                and "F" in by_unit
                and "H" not in by_unit
            ):
                f_val = by_unit["Hz"][0].value
                C_val = by_unit["F"][0].value
                f_sym, C_sym, Xc_sym = sp.symbols("f C X_C", positive=True)
                eq = sp.Eq(Xc_sym, 1 / (2 * sp.pi * f_sym * C_sym))
                solved_expr = sp.solve(eq, Xc_sym)[0]
                numeric = float(
                    solved_expr.subs({f_sym: f_val, C_sym: C_val}).evalf()
                )
                return self._finalize(
                    formula_name="Capacitive Reactance",
                    symbolic_formula="X_C = 1 / (2 * pi * f * C)",
                    substitution=f"1 / (2 * pi * {f_val:.4g} Hz * {C_val:.4g} F)",
                    result_value=numeric,
                    result_unit="Ω",
                    steps=[
                        f"SymPy equation: {eq}",
                        f"Given f = {format_engineering(f_val, 'Hz')}, C = {format_engineering(C_val, 'F')}",
                        f"X_C = {format_engineering(numeric, 'Ω')}",
                    ],
                    keywords=("capacitive reactance", "reactance", "xc", "capacitor"),
                    retrieved_chunks=retrieved_chunks,
                )

            # 3. Inductive Reactance: X_L = 2 * pi * f * L
            if (
                any(k in q_lower for k in ("inductive reactance", "reactance", "xl", "x_l"))
                and "Hz" in by_unit
                and "H" in by_unit
                and "F" not in by_unit
            ):
                f_val = by_unit["Hz"][0].value
                L_val = by_unit["H"][0].value
                f_sym, L_sym, Xl_sym = sp.symbols("f L X_L", positive=True)
                eq = sp.Eq(Xl_sym, 2 * sp.pi * f_sym * L_sym)
                solved_expr = sp.solve(eq, Xl_sym)[0]
                numeric = float(
                    solved_expr.subs({f_sym: f_val, L_sym: L_val}).evalf()
                )
                return self._finalize(
                    formula_name="Inductive Reactance",
                    symbolic_formula="X_L = 2 * pi * f * L",
                    substitution=f"2 * pi * {f_val:.4g} Hz * {L_val:.4g} H",
                    result_value=numeric,
                    result_unit="Ω",
                    steps=[
                        f"SymPy equation: {eq}",
                        f"Given f = {format_engineering(f_val, 'Hz')}, L = {format_engineering(L_val, 'H')}",
                        f"X_L = {format_engineering(numeric, 'Ω')}",
                    ],
                    keywords=("inductive reactance", "reactance", "xl", "inductor"),
                    retrieved_chunks=retrieved_chunks,
                )

            # 4. Series RLC Impedance: Z = sqrt(R^2 + (X_L - X_C)^2)
            if (
                "impedance" in q_lower
                and "Hz" in by_unit
                and "Ω" in by_unit
                and ("H" in by_unit or "F" in by_unit)
            ):
                f_val = by_unit["Hz"][0].value
                R_val = by_unit["Ω"][0].value
                L_val = by_unit["H"][0].value if "H" in by_unit else 0.0
                C_val = by_unit["F"][0].value if "F" in by_unit else None

                R_sym, Xl_sym, Xc_sym, Z_sym = sp.symbols("R X_L X_C Z", real=True)
                Xl_val = 2.0 * math.pi * f_val * L_val
                Xc_val = (1.0 / (2.0 * math.pi * f_val * C_val)) if C_val else 0.0
                expr = sp.sqrt(R_sym**2 + (Xl_sym - Xc_sym) ** 2)
                numeric = float(
                    expr.subs({R_sym: R_val, Xl_sym: Xl_val, Xc_sym: Xc_val}).evalf()
                )
                theta_deg = math.degrees(math.atan2(Xl_val - Xc_val, R_val))
                return self._finalize(
                    formula_name="Series RLC Impedance Magnitude",
                    symbolic_formula="|Z| = sqrt(R^2 + (X_L - X_C)^2)",
                    substitution=f"sqrt({R_val:.4g}^2 + ({Xl_val:.4g} - {Xc_val:.4g})^2)",
                    result_value=numeric,
                    result_unit="Ω",
                    steps=[
                        f"X_L = {format_engineering(Xl_val, 'Ω')}, X_C = {format_engineering(Xc_val, 'Ω')}",
                        f"|Z| = {format_engineering(numeric, 'Ω')} at phase angle {theta_deg:.2f}°",
                    ],
                    keywords=("impedance", "reactance", "phase", "rlc"),
                    retrieved_chunks=retrieved_chunks,
                )

            # 5. RC / RL Time Constant: tau = R * C or tau = L / R
            if any(k in q_lower for k in ("time constant", "tau")) and "Ω" in by_unit:
                R_val = by_unit["Ω"][0].value
                if "F" in by_unit:
                    C_val = by_unit["F"][0].value
                    R_sym, C_sym, tau_sym = sp.symbols("R C tau", positive=True)
                    eq = sp.Eq(tau_sym, R_sym * C_sym)
                    numeric = float(
                        sp.solve(eq, tau_sym)[0].subs({R_sym: R_val, C_sym: C_val}).evalf()
                    )
                    return self._finalize(
                        formula_name="RC Time Constant",
                        symbolic_formula="tau = R * C",
                        substitution=f"{R_val:.4g} Ω * {C_val:.4g} F",
                        result_value=numeric,
                        result_unit="s",
                        steps=[
                            f"SymPy equation: {eq}",
                            f"tau = {format_engineering(numeric, 's')} (5*tau ≈ {format_engineering(5 * numeric, 's')})",
                        ],
                        keywords=("time constant", "tau", "rc", "capacitor"),
                        retrieved_chunks=retrieved_chunks,
                    )
                if "H" in by_unit:
                    L_val = by_unit["H"][0].value
                    L_sym, R_sym, tau_sym = sp.symbols("L R tau", positive=True)
                    eq = sp.Eq(tau_sym, L_sym / R_sym)
                    numeric = float(
                        sp.solve(eq, tau_sym)[0].subs({L_sym: L_val, R_sym: R_val}).evalf()
                    )
                    return self._finalize(
                        formula_name="RL Time Constant",
                        symbolic_formula="tau = L / R",
                        substitution=f"{L_val:.4g} H / {R_val:.4g} Ω",
                        result_value=numeric,
                        result_unit="s",
                        steps=[
                            f"SymPy equation: {eq}",
                            f"tau = {format_engineering(numeric, 's')}",
                        ],
                        keywords=("time constant", "tau", "inductor", "rl"),
                        retrieved_chunks=retrieved_chunks,
                    )

            # 6. Voltage Divider: Vout = Vin * R2 / (R1 + R2)
            if (
                "divider" in q_lower
                and "V" in by_unit
                and len(by_unit.get("Ω", [])) >= 2
            ):
                Vin_val = by_unit["V"][0].value
                R1_val = by_unit["Ω"][0].value
                R2_val = by_unit["Ω"][1].value
                Vin_s, R1_s, R2_s, Vout_s = sp.symbols("V_in R_1 R_2 V_out", positive=True)
                eq = sp.Eq(Vout_s, Vin_s * R2_s / (R1_s + R2_s))
                numeric = float(
                    sp.solve(eq, Vout_s)[0]
                    .subs({Vin_s: Vin_val, R1_s: R1_val, R2_s: R2_val})
                    .evalf()
                )
                return self._finalize(
                    formula_name="Voltage Divider Rule",
                    symbolic_formula="V_out = V_in * R_2 / (R_1 + R_2)",
                    substitution=f"{Vin_val:.4g} V * {R2_val:.4g} / ({R1_val:.4g} + {R2_val:.4g})",
                    result_value=numeric,
                    result_unit="V",
                    steps=[
                        f"SymPy equation: {eq}",
                        f"Assuming V_out across R_2 = {format_engineering(R2_val, 'Ω')}",
                        f"V_out = {format_engineering(numeric, 'V')}",
                    ],
                    keywords=("voltage divider", "divider", "r1", "r2"),
                    retrieved_chunks=retrieved_chunks,
                )

            # 7. Series or Parallel Resistors
            if "Ω" in by_unit and len(by_unit["Ω"]) >= 2 and (
                "parallel" in q_lower or "series" in q_lower
            ):
                resistors = [q.value for q in by_unit["Ω"]]
                if "parallel" in q_lower:
                    syms = sp.symbols(f"R1:{len(resistors) + 1}", positive=True)
                    inv_sum = sum(1 / s for s in syms)
                    req_expr = 1 / inv_sum
                    subs_map = dict(zip(syms, resistors))
                    numeric = float(req_expr.subs(subs_map).evalf())
                    return self._finalize(
                        formula_name="Parallel Equivalent Resistance",
                        symbolic_formula="1 / R_eq = sum(1 / R_i)",
                        substitution="1 / (" + " + ".join(f"1/{r:.4g}" for r in resistors) + ")",
                        result_value=numeric,
                        result_unit="Ω",
                        steps=[
                            f"SymPy expression: {req_expr}",
                            f"R_eq = {format_engineering(numeric, 'Ω')}",
                        ],
                        keywords=("parallel", "equivalent resistance", "resistor"),
                        retrieved_chunks=retrieved_chunks,
                    )
                syms = sp.symbols(f"R1:{len(resistors) + 1}", positive=True)
                req_expr = sum(syms)
                numeric = float(req_expr.subs(dict(zip(syms, resistors))).evalf())
                return self._finalize(
                    formula_name="Series Equivalent Resistance",
                    symbolic_formula="R_eq = sum(R_i)",
                    substitution=" + ".join(f"{r:.4g} Ω" for r in resistors),
                    result_value=numeric,
                    result_unit="Ω",
                    steps=[
                        f"SymPy expression: {req_expr}",
                        f"R_eq = {format_engineering(numeric, 'Ω')}",
                    ],
                    keywords=("series", "equivalent resistance", "resistor"),
                    retrieved_chunks=retrieved_chunks,
                )

            # 8. AC RMS / Peak Conversion
            if ("rms" in q_lower and "peak" in q_lower) and "V" in by_unit:
                V_val = by_unit["V"][0].value
                Vp, Vrms = sp.symbols("V_p V_rms", positive=True)
                eq = sp.Eq(Vrms, Vp / sp.sqrt(2))
                asking_peak = any(
                    phrase in q_lower
                    for phrase in (
                        "find peak",
                        "find the peak",
                        "calculate peak",
                        "calculate the peak",
                        "peak voltage",
                        "what is the peak",
                    )
                ) and "from peak" not in q_lower
                if asking_peak:
                    numeric = float(sp.solve(eq, Vp)[0].subs({Vrms: V_val}).evalf())
                    return self._finalize(
                        formula_name="Peak Voltage from RMS Voltage",
                        symbolic_formula="V_p = V_rms * sqrt(2)",
                        substitution=f"{V_val:.4g} V * sqrt(2)",
                        result_value=numeric,
                        result_unit="V",
                        steps=[
                            f"SymPy equation: {eq} -> V_p = V_rms * sqrt(2)",
                            f"V_p = {format_engineering(numeric, 'V')}",
                        ],
                        keywords=("rms", "peak", "sine", "effective"),
                        retrieved_chunks=retrieved_chunks,
                    )
                numeric = float(sp.solve(eq, Vrms)[0].subs({Vp: V_val}).evalf())
                return self._finalize(
                    formula_name="RMS Voltage from Peak Voltage",
                    symbolic_formula="V_rms = V_p / sqrt(2)",
                    substitution=f"{V_val:.4g} V / sqrt(2)",
                    result_value=numeric,
                    result_unit="V",
                    steps=[
                        f"SymPy equation: {eq}",
                        f"V_rms = {format_engineering(numeric, 'V')}",
                    ],
                    keywords=("rms", "peak", "sine", "effective"),
                    retrieved_chunks=retrieved_chunks,
                )

            # 9. Electrical Power: P = V * I, P = I^2 * R, P = V^2 / R
            if "power" in q_lower:
                V_s, I_s, R_s, P_s = sp.symbols("V I R P", positive=True)
                if "V" in by_unit and "A" in by_unit:
                    v_val, i_val = by_unit["V"][0].value, by_unit["A"][0].value
                    eq = sp.Eq(P_s, V_s * I_s)
                    numeric = float(sp.solve(eq, P_s)[0].subs({V_s: v_val, I_s: i_val}).evalf())
                    return self._finalize(
                        formula_name="Electrical Power (V * I)",
                        symbolic_formula="P = V * I",
                        substitution=f"{v_val:.4g} V * {i_val:.4g} A",
                        result_value=numeric,
                        result_unit="W",
                        steps=[f"SymPy equation: {eq}", f"P = {format_engineering(numeric, 'W')}"],
                        keywords=("power", "watt", "p = v", "p = i"),
                        retrieved_chunks=retrieved_chunks,
                    )
                if "V" in by_unit and "Ω" in by_unit:
                    v_val, r_val = by_unit["V"][0].value, by_unit["Ω"][0].value
                    eq = sp.Eq(P_s, V_s**2 / R_s)
                    numeric = float(sp.solve(eq, P_s)[0].subs({V_s: v_val, R_s: r_val}).evalf())
                    return self._finalize(
                        formula_name="Electrical Power (V^2 / R)",
                        symbolic_formula="P = V^2 / R",
                        substitution=f"({v_val:.4g} V)^2 / {r_val:.4g} Ω",
                        result_value=numeric,
                        result_unit="W",
                        steps=[f"SymPy equation: {eq}", f"P = {format_engineering(numeric, 'W')}"],
                        keywords=("power", "watt", "v^2", "resistance"),
                        retrieved_chunks=retrieved_chunks,
                    )
                if "A" in by_unit and "Ω" in by_unit:
                    i_val, r_val = by_unit["A"][0].value, by_unit["Ω"][0].value
                    eq = sp.Eq(P_s, I_s**2 * R_s)
                    numeric = float(sp.solve(eq, P_s)[0].subs({I_s: i_val, R_s: r_val}).evalf())
                    return self._finalize(
                        formula_name="Electrical Power (I^2 * R)",
                        symbolic_formula="P = I^2 * R",
                        substitution=f"({i_val:.4g} A)^2 * {r_val:.4g} Ω",
                        result_value=numeric,
                        result_unit="W",
                        steps=[f"SymPy equation: {eq}", f"P = {format_engineering(numeric, 'W')}"],
                        keywords=("power", "watt", "i^2", "current"),
                        retrieved_chunks=retrieved_chunks,
                    )

            # 10. Ohm's Law: V = I * R
            V_s, I_s, R_s = sp.symbols("V I R", positive=True)
            ohms_eq = sp.Eq(V_s, I_s * R_s)
            if "V" in by_unit and "Ω" in by_unit and "A" not in by_unit:
                v_val, r_val = by_unit["V"][0].value, by_unit["Ω"][0].value
                solved_i = sp.solve(ohms_eq, I_s)[0]
                numeric = float(solved_i.subs({V_s: v_val, R_s: r_val}).evalf())
                return self._finalize(
                    formula_name="Ohm's Law (Current)",
                    symbolic_formula="I = V / R",
                    substitution=f"{v_val:.4g} V / {r_val:.4g} Ω",
                    result_value=numeric,
                    result_unit="A",
                    steps=[
                        f"SymPy equation: {ohms_eq} -> I = {solved_i}",
                        f"I = {format_engineering(numeric, 'A')}",
                    ],
                    keywords=("ohm", "current", "voltage", "resistance"),
                    retrieved_chunks=retrieved_chunks,
                )
            if "A" in by_unit and "Ω" in by_unit and "V" not in by_unit:
                i_val, r_val = by_unit["A"][0].value, by_unit["Ω"][0].value
                solved_v = sp.solve(ohms_eq, V_s)[0]
                numeric = float(solved_v.subs({I_s: i_val, R_s: r_val}).evalf())
                return self._finalize(
                    formula_name="Ohm's Law (Voltage)",
                    symbolic_formula="V = I * R",
                    substitution=f"{i_val:.4g} A * {r_val:.4g} Ω",
                    result_value=numeric,
                    result_unit="V",
                    steps=[
                        f"SymPy equation: {ohms_eq}",
                        f"V = {format_engineering(numeric, 'V')}",
                    ],
                    keywords=("ohm", "voltage", "current", "resistance"),
                    retrieved_chunks=retrieved_chunks,
                )
            if "V" in by_unit and "A" in by_unit and "Ω" not in by_unit:
                v_val, i_val = by_unit["V"][0].value, by_unit["A"][0].value
                solved_r = sp.solve(ohms_eq, R_s)[0]
                numeric = float(solved_r.subs({V_s: v_val, I_s: i_val}).evalf())
                return self._finalize(
                    formula_name="Ohm's Law (Resistance)",
                    symbolic_formula="R = V / I",
                    substitution=f"{v_val:.4g} V / {i_val:.4g} A",
                    result_value=numeric,
                    result_unit="Ω",
                    steps=[
                        f"SymPy equation: {ohms_eq} -> R = {solved_r}",
                        f"R = {format_engineering(numeric, 'Ω')}",
                    ],
                    keywords=("ohm", "resistance", "voltage", "current"),
                    retrieved_chunks=retrieved_chunks,
                )

            return CalculationResult(
                is_numerical=True,
                solved=False,
                formula_name="Numerical Query Detected",
                symbolic_formula="N/A",
                substitution="",
                result_value=None,
                result_unit="",
                formatted_result="Could not automatically map all quantities to a standard circuit equation.",
                steps=[
                    f"Detected quantities: {', '.join(q.raw for q in quantities) or 'None'}"
                ],
                error_message="Please refer to the retrieved textbook excerpts for problem-specific topology.",
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("SymPy calculation error: %s", exc)
            return CalculationResult(
                is_numerical=True,
                solved=False,
                formula_name="Calculation Error",
                symbolic_formula="",
                substitution="",
                result_value=None,
                result_unit="",
                formatted_result="Unable to evaluate expression.",
                steps=[],
                error_message=str(exc),
            )

    def _finalize(
        self,
        formula_name: str,
        symbolic_formula: str,
        substitution: str,
        result_value: float,
        result_unit: str,
        steps: list[str],
        keywords: Sequence[str],
        retrieved_chunks: Sequence[SearchResult],
    ) -> CalculationResult:
        """Attach textbook formula citation and format the final CalculationResult."""
        book_title, page_num, snippet, verified = _match_formula_citation(
            keywords, retrieved_chunks
        )
        return CalculationResult(
            is_numerical=True,
            solved=True,
            formula_name=formula_name,
            symbolic_formula=symbolic_formula,
            substitution=substitution,
            result_value=result_value,
            result_unit=result_unit,
            formatted_result=format_engineering(result_value, result_unit),
            steps=steps,
            formula_book_title=book_title,
            formula_page_number=page_num,
            formula_snippet=snippet,
            formula_verified_in_books=verified,
        )
