
"""
AI Data Cleaning Agent
======================
Python + LLM API (Anthropic Claude).

How it works
------------
1. PROFILE  : pandas profiles the dataset (types, nulls, duplicates, samples, stats).
2. PLAN     : the LLM reads the profile and returns a JSON cleaning plan.
3. EXECUTE  : a whitelisted executor applies each step (the LLM never runs code).
4. VERIFY   : the data is re-profiled; the LLM may request another round.
5. REPORT   : cleaned CSV + a JSON/Markdown audit log of every change.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

DEFAULT_MODEL = os.getenv("CLEANING_AGENT_MODEL", "claude-sonnet-5-5")
MAX_ROUNDS = 3


# ---------------------------------------------------------------------------
# 1. PROFILER
# ---------------------------------------------------------------------------
def profile_dataframe(df: pd.DataFrame, max_samples: int = 8) -> dict[str, Any]:
    """Build a compact, LLM-friendly summary of the dataframe."""
    cols = {}
    for c in df.columns:
        s = df[c]
        info: dict[str, Any] = {
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_pct": round(float(s.isna().mean() * 100), 2),
            "unique": int(s.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(s):
            d = s.describe()
            info["stats"] = {k: (None if pd.isna(v) else round(float(v), 4))
                             for k, v in d.items()}
        else:
            vc = s.dropna().astype(str).value_counts().head(max_samples)
            info["top_values"] = {k: int(v) for k, v in vc.items()}
            info["has_leading_trailing_ws"] = bool(
                s.dropna().astype(str).ne(s.dropna().astype(str).str.strip()).any()
            )
        cols[str(c)] = info
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicate_rows": int(df.duplicated().sum()),
        "column_profiles": cols,
        "head": json.loads(df.head(5).to_json(orient="records", date_format="iso")),
    }


# ---------------------------------------------------------------------------
# 2. SAFE OPERATIONS (the only things the LLM can ask for)
# ---------------------------------------------------------------------------
def _cols(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    if not columns:
        return list(df.columns)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Unknown column(s): {missing}")
    return columns


def op_drop_duplicates(df, subset=None, keep="first", **_):
    before = len(df)
    df = df.drop_duplicates(subset=subset or None, keep=keep)
    return df, f"Removed {before - len(df)} duplicate rows"


def op_strip_whitespace(df, columns=None, **_):
    n = 0
    for c in _cols(df, columns):
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            new = df[c].map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)
            n += int((new.fillna("") != df[c].fillna("")).sum())
            df[c] = new
    return df, f"Trimmed/collapsed whitespace in {n} cells"


def op_standardize_case(df, columns, case="lower", **_):
    fn: dict[str, Callable[[str], str]] = {
        "lower": str.lower, "upper": str.upper, "title": str.title,
    }[case]
    for c in _cols(df, columns):
        df[c] = df[c].map(lambda v: fn(v) if isinstance(v, str) else v)
    return df, f"Converted {columns} to {case} case"


def op_replace_null_tokens(df, columns=None, tokens=None, **_):
    tokens = tokens or ["", "na", "n/a", "nan", "null", "none", "-", "--", "?", "unknown", "missing"]
    tset = {t.lower() for t in tokens}
    n = 0
    for c in _cols(df, columns):
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            mask = df[c].map(lambda v: isinstance(v, str) and v.strip().lower() in tset)
            n += int(mask.sum())
            df.loc[mask, c] = np.nan
    return df, f"Converted {n} placeholder strings to NaN"


def op_convert_type(df, columns, to, date_format=None, **_):
    for c in _cols(df, columns):
        if to == "numeric":
            cleaned = df[c].astype(str).str.replace(r"[,$€£%\s]", "", regex=True)
            df[c] = pd.to_numeric(cleaned.replace({"nan": np.nan, "None": np.nan}), errors="coerce")
        elif to == "datetime":
            df[c] = pd.to_datetime(df[c], errors="coerce", format=date_format)
        elif to == "string":
            df[c] = df[c].astype("string")
        elif to == "boolean":
            m = {"true": True, "yes": True, "y": True, "1": True, "t": True,
                 "false": False, "no": False, "n": False, "0": False, "f": False}
            df[c] = df[c].map(lambda v: m.get(str(v).strip().lower(), np.nan)).astype("object")
        elif to == "category":
            df[c] = df[c].astype("category")
        else:
            raise ValueError(f"Unsupported type '{to}'")
    return df, f"Converted {columns} to {to}"


def op_fill_missing(df, columns, strategy="median", value=None, **_):
    for c in _cols(df, columns):
        if strategy == "mean":
            df[c] = df[c].fillna(df[c].mean())
        elif strategy == "median":
            df[c] = df[c].fillna(df[c].median())
        elif strategy == "mode":
            mode = df[c].mode(dropna=True)
            if not mode.empty:
                df[c] = df[c].fillna(mode.iloc[0])
        elif strategy == "constant":
            df[c] = df[c].fillna(value)
        elif strategy == "ffill":
            df[c] = df[c].ffill()
        elif strategy == "bfill":
            df[c] = df[c].bfill()
        else:
            raise ValueError(f"Unsupported strategy '{strategy}'")
    return df, f"Filled missing values in {columns} using {strategy}"


def op_drop_missing(df, columns=None, threshold_pct=None, axis="rows", **_):
    before = (len(df), df.shape[1])
    if axis == "columns":
        limit = float(threshold_pct if threshold_pct is not None else 60)
        drop = [c for c in df.columns if df[c].isna().mean() * 100 > limit]
        df = df.drop(columns=drop)
        return df, f"Dropped {len(drop)} columns with >{limit}% missing: {drop}"
    df = df.dropna(subset=columns or None)
    return df, f"Dropped {before[0] - len(df)} rows with missing values in {columns or 'any column'}"


def op_handle_outliers(df, columns, method="iqr", action="clip", factor=1.5, **_):
    total = 0
    for c in _cols(df, columns):
        if not pd.api.types.is_numeric_dtype(df[c]):
            continue
        if method == "zscore":
            mu, sd = df[c].mean(), df[c].std()
            lo, hi = mu - factor * sd, mu + factor * sd
        else:
            q1, q3 = df[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - factor * iqr, q3 + factor * iqr
        mask = (df[c] < lo) | (df[c] > hi)
        total += int(mask.sum())
        if action == "clip":
            df[c] = df[c].clip(lo, hi)
        elif action == "nullify":
            df.loc[mask, c] = np.nan
        elif action == "drop":
            df = df[~mask]
    return df, f"{action.title()} {total} outliers ({method}) in {columns}"


def op_map_values(df, column, mapping, case_insensitive=True, **_):
    _cols(df, [column])
    lowered = {str(k).lower(): v for k, v in mapping.items()}

    def fn(v):
        if not isinstance(v, str):
            return v
        return lowered.get(v.strip().lower(), v) if case_insensitive else mapping.get(v, v)

    changed = int((df[column].map(fn).astype(str) != df[column].astype(str)).sum())
    df[column] = df[column].map(fn)
    return df, f"Normalized {changed} values in '{column}' via mapping"


def op_regex_replace(df, columns, pattern, replacement="", **_):
    re.compile(pattern)  # validate
    for c in _cols(df, columns):
        df[c] = df[c].astype("string").str.replace(pattern, replacement, regex=True)
    return df, f"Regex '{pattern}' -> '{replacement}' on {columns}"


def op_rename_columns(df, style="snake_case", mapping=None, **_):
    if mapping:
        df = df.rename(columns=mapping)
    else:
        def snake(s: str) -> str:
            s = re.sub(r"[^\w\s]", "", str(s)).strip()
            s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", s)
            return re.sub(r"\s+", "_", s).lower()
        df.columns = [snake(c) for c in df.columns]
    return df, "Renamed columns"


def op_drop_columns(df, columns, **_):
    df = df.drop(columns=_cols(df, columns))
    return df, f"Dropped columns {columns}"


OPERATIONS: dict[str, Callable] = {
    "drop_duplicates": op_drop_duplicates,
    "strip_whitespace": op_strip_whitespace,
    "standardize_case": op_standardize_case,
    "replace_null_tokens": op_replace_null_tokens,
    "convert_type": op_convert_type,
    "fill_missing": op_fill_missing,
    "drop_missing": op_drop_missing,
    "handle_outliers": op_handle_outliers,
    "map_values": op_map_values,
    "regex_replace": op_regex_replace,
    "rename_columns": op_rename_columns,
    "drop_columns": op_drop_columns,
}

OPERATION_DOCS = """
- drop_duplicates(subset?: [cols], keep?: "first"|"last")
- strip_whitespace(columns?: [cols])
- standardize_case(columns: [cols], case: "lower"|"upper"|"title")
- replace_null_tokens(columns?: [cols], tokens?: [strings])   # "N/A", "-", "null" -> NaN
- convert_type(columns: [cols], to: "numeric"|"datetime"|"string"|"boolean"|"category", date_format?: str)
- fill_missing(columns: [cols], strategy: "mean"|"median"|"mode"|"constant"|"ffill"|"bfill", value?: any)
- drop_missing(columns?: [cols], axis?: "rows"|"columns", threshold_pct?: number)
- handle_outliers(columns: [cols], method?: "iqr"|"zscore", action?: "clip"|"nullify"|"drop", factor?: number)
- map_values(column: str, mapping: {"variant": "canonical"}, case_insensitive?: bool)
- regex_replace(columns: [cols], pattern: str, replacement?: str)
- rename_columns(style?: "snake_case", mapping?: {"old": "new"})
- drop_columns(columns: [cols])
""".strip()


# ---------------------------------------------------------------------------
# 3. LLM PLANNER
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = f"""You are an expert data-cleaning agent. You receive a JSON profile of a
tabular dataset and must return a cleaning plan as STRICT JSON (no prose, no markdown fences).

Allowed operations (use ONLY these names and parameters):
{OPERATION_DOCS}

Output schema:
{{
  "summary": "one-sentence description of the main data-quality issues",
  "steps": [
    {{"op": "<operation name>", "params": {{...}}, "reason": "why this step is needed"}}
  ],
  "done": true | false
}}

Rules:
- Be conservative: never delete data unless clearly invalid or duplicated.
- Order matters: whitespace/null tokens -> type conversion -> value normalization ->
  missing values -> outliers -> duplicates -> column renaming (last).
- Use map_values to merge spelling variants of the same category (e.g. "USA", "U.S.A", "united states").
- Only reference columns that exist in the profile (use current names).
- Set "done": true and "steps": [] when the data is already clean.
- Respect any user instructions provided.
"""


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in LLM response")
    return json.loads(text[start:end + 1])


class LLMPlanner:
    def __init__(self, model: str = DEFAULT_MODEL):
        try:
            import anthropic
        except ImportError:
            sys.exit("Missing dependency: pip install anthropic")
        if not os.getenv("ANTHROPIC_API_KEY"):
            sys.exit("Set the ANTHROPIC_API_KEY environment variable (or use --no-llm).")
        self.client = anthropic.Anthropic()
        self.model = model

    def plan(self, profile: dict, instructions: str, history: list[str], round_no: int) -> dict:
        user_msg = (
            f"Round {round_no}/{MAX_ROUNDS}.\n"
            f"User instructions: {instructions or 'None'}\n"
            f"Steps already applied: {json.dumps(history) if history else 'None'}\n\n"
            f"Dataset profile:\n{json.dumps(profile, default=str)}"
        )
        for attempt in range(2):
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=4000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_msg}],
            )
            text = "".join(b.text for b in resp.content if b.type == "text")
            try:
                return _extract_json(text)
            except (ValueError, json.JSONDecodeError) as e:
                user_msg += f"\n\nYour previous reply was not valid JSON ({e}). Return ONLY the JSON object."
        raise RuntimeError("LLM failed to return valid JSON")


class HeuristicPlanner:
    """Fallback planner that works without any API."""

    def plan(self, profile: dict, instructions: str, history: list[str], round_no: int) -> dict:
        if round_no > 1:
            return {"summary": "Heuristic pass complete", "steps": [], "done": True}
        steps = [
            {"op": "strip_whitespace", "params": {}, "reason": "Trim stray spaces"},
            {"op": "replace_null_tokens", "params": {}, "reason": "Standardize missing markers"},
            {"op": "drop_duplicates", "params": {}, "reason": "Remove exact duplicates"},
        ]
        for col, p in profile["column_profiles"].items():
            if "stats" in p:
                if p["missing"]:
                    steps.append({"op": "fill_missing",
                                  "params": {"columns": [col], "strategy": "median"},
                                  "reason": f"Impute numeric '{col}'"})
            elif p["missing"] and p["unique"] <= 20:
                steps.append({"op": "fill_missing",
                              "params": {"columns": [col], "strategy": "mode"},
                              "reason": f"Impute categorical '{col}'"})
        steps.append({"op": "rename_columns", "params": {"style": "snake_case"},
                      "reason": "Consistent column names"})
        return {"summary": "Heuristic cleaning plan", "steps": steps, "done": True}


# ---------------------------------------------------------------------------
# 4. AGENT
# ---------------------------------------------------------------------------
@dataclass
class CleaningReport:
    input_shape: tuple[int, int]
    output_shape: tuple[int, int] = (0, 0)
    rounds: list[dict] = field(default_factory=list)

    def to_markdown(self) -> str:
        lines = ["# Data Cleaning Report", "",
                 f"- Input shape: {self.input_shape}",
                 f"- Output shape: {self.output_shape}", ""]
        for r in self.rounds:
            lines += [f"## Round {r['round']}", f"**Summary:** {r['summary']}", ""]
            for s in r["results"]:
                icon = "✅" if s["status"] == "ok" else "⚠️"
                lines.append(f"- {icon} `{s['op']}` — {s['message']}  \n  _Reason: {s['reason']}_")
            lines.append("")
        return "\n".join(lines)


class DataCleaningAgent:
    def __init__(self, planner, verbose: bool = True):
        self.planner = planner
        self.verbose = verbose

    def log(self, msg: str):
        if self.verbose:
            print(msg)

    def _execute(self, df: pd.DataFrame, steps: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
        results = []
        for step in steps:
            op, params = step.get("op"), step.get("params", {}) or {}
            reason = step.get("reason", "")
            fn = OPERATIONS.get(op)
            if fn is None:
                results.append({"op": op, "status": "skipped",
                                "message": "Unknown operation", "reason": reason})
                continue
            snapshot = df.copy()
            try:
                df, msg = fn(df, **params)
                results.append({"op": op, "params": params, "status": "ok",
                                "message": msg, "reason": reason})
                self.log(f"   ✓ {op}: {msg}")
            except Exception as e:  # roll back this step only
                df = snapshot
                results.append({"op": op, "params": params, "status": "error",
                                "message": f"{type(e).__name__}: {e}", "reason": reason})
                self.log(f"   ✗ {op} failed ({e}); rolled back")
        return df, results

    def run(self, df: pd.DataFrame, instructions: str = "") -> tuple[pd.DataFrame, CleaningReport]:
        report = CleaningReport(input_shape=df.shape)
        history: list[str] = []
        for round_no in range(1, MAX_ROUNDS + 1):
            self.log(f"\n🔍 Round {round_no}: profiling & planning...")
            plan = self.planner.plan(profile_dataframe(df), instructions, history, round_no)
            steps = plan.get("steps", [])
            self.log(f"   Plan: {plan.get('summary', '')} ({len(steps)} steps)")
            if not steps:
                break
            df, results = self._execute(df, steps)
            history += [f"{r['op']}: {r['message']}" for r in results if r["status"] == "ok"]
            report.rounds.append({"round": round_no, "summary": plan.get("summary", ""),
                                  "results": results})
            if plan.get("done"):
                break
        report.output_shape = df.shape
        return df, report


# ---------------------------------------------------------------------------
# 5. CLI
# ---------------------------------------------------------------------------
def load_any(path: str) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    if ext == ".json":
        return pd.read_json(path)
    return pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser(description="AI Data Cleaning Agent")
    ap.add_argument("input", help="CSV / Excel / JSON file")
    ap.add_argument("-o", "--output", default="cleaned.csv")
    ap.add_argument("--report", default="cleaning_report", help="Report file prefix")
    ap.add_argument("--instructions", default="", help="Extra natural-language guidance")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--no-llm", action="store_true", help="Use heuristic planner only")
    args = ap.parse_args()

    df = load_any(args.input)
    print(f"Loaded {args.input}: {df.shape[0]} rows × {df.shape[1]} columns")

    planner = HeuristicPlanner() if args.no_llm else LLMPlanner(args.model)
    agent = DataCleaningAgent(planner)
    cleaned, report = agent.run(df, args.instructions)

    cleaned.to_csv(args.output, index=False)
    with open(f"{args.report}.json", "w") as f:
        json.dump(report.__dict__, f, indent=2, default=str)
    with open(f"{args.report}.md", "w") as f:
        f.write(report.to_markdown())

    print(f"\n✅ Done. {report.input_shape} → {report.output_shape}")
    print(f"   Cleaned data : {args.output}")
    print(f"   Reports      : {args.report}.json / {args.report}.md")


if __name__ == "__main__":
    main()
