#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ast
import math
import sys

import numpy as np
import pandas as pd

_STRIP_PARENS = str.maketrans("", "", "()[]")


def _parse_cell(val):
    if not isinstance(val, str):
        return val
    s = val.strip()
    if not s:
        return s
    if s == "set()":
        return set()
    if s[0] not in "([{0123456789-+.":
        return s
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


def _is_number(val) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, (bool, np.bool_))


def _values_equal(a, b, abs_tol: float, rel_tol: float) -> bool:
    if _is_number(a) and _is_number(b):
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(
            _values_equal(x, y, abs_tol, rel_tol) for x, y in zip(a, b)
        )
    return a == b


def _try_parse_numeric_tuples(values: np.ndarray) -> np.ndarray | None:
    """Fast C-level parse for fixed-width numeric tuple strings like '(1.0, 2.0, 3.0, 4.0)'."""
    if len(values) == 0:
        return np.empty((0, 0), dtype=np.float64)

    first = values[0]
    if not isinstance(first, str):
        return None
    s_first = first.strip()
    if not (s_first.startswith("(") or s_first.startswith("[")):
        return None

    parts = s_first.translate(_STRIP_PARENS).split(",")
    try:
        for p in parts:
            float(p)
    except ValueError:
        return None

    width = len(parts)
    try:
        joined = ",".join(values).translate(_STRIP_PARENS)
        arr = np.fromstring(joined, dtype=np.float64, sep=",")
    except (TypeError, ValueError):
        return None

    if arr.size != len(values) * width:
        return None
    return arr.reshape(len(values), width)


def _compare_object_series(
    s1: pd.Series, s2: pd.Series, abs_tol: float, rel_tol: float
) -> np.ndarray:
    """Return a boolean mask where True indicates a mismatch."""
    a1 = s1.to_numpy()
    a2 = s2.to_numpy()

    na1 = pd.isna(a1)
    na2 = pd.isna(a2)
    both_na = na1 & na2
    one_na = na1 ^ na2

    # Fast path: exact match skips all parsing
    exact_eq = both_na | (~(na1 | na2) & (a1 == a2))
    if exact_eq.all():
        return np.zeros(len(a1), dtype=bool)

    mismatches = one_na.copy()
    check_idx = np.flatnonzero(~exact_eq & ~one_na)
    if len(check_idx) == 0:
        return mismatches

    v1 = a1[check_idx]
    v2 = a2[check_idx]

    # Fast path 1: numeric tuple strings (e.g. bounding boxes)
    t1 = _try_parse_numeric_tuples(v1)
    t2 = _try_parse_numeric_tuples(v2) if t1 is not None else None
    if t1 is not None and t2 is not None and t1.shape == t2.shape:
        row_eq = np.all(
            np.isclose(t1, t2, rtol=rel_tol, atol=abs_tol, equal_nan=True),
            axis=1,
        )
        mismatches[check_idx[~row_eq]] = True
        return mismatches

    # Fast path 2: set strings (e.g. color sets), memoized by string
    first1 = v1[0]
    if isinstance(first1, str) and (
        first1.lstrip().startswith("{") or first1.strip() == "set()"
    ):
        cache: dict[object, object] = {}

        def parse_cached(x):
            if x not in cache:
                cache[x] = _parse_cell(x)
            return cache[x]

        for idx, x, y in zip(check_idx, v1, v2):
            if parse_cached(x) != parse_cached(y):
                mismatches[idx] = True
        return mismatches

    # General fallback for anything else
    for idx, x, y in zip(check_idx, v1, v2):
        if not _values_equal(_parse_cell(x), _parse_cell(y), abs_tol, rel_tol):
            mismatches[idx] = True
    return mismatches


def _compare_series(
    s1: pd.Series, s2: pd.Series, abs_tol: float, rel_tol: float
) -> np.ndarray:
    num1 = pd.api.types.is_numeric_dtype(s1) and not pd.api.types.is_bool_dtype(s1)
    num2 = pd.api.types.is_numeric_dtype(s2) and not pd.api.types.is_bool_dtype(s2)

    if num1 and num2:
        if pd.api.types.is_integer_dtype(s1) and pd.api.types.is_integer_dtype(s2):
            return s1.to_numpy() != s2.to_numpy()
        a1 = s1.to_numpy(dtype=np.float64)
        a2 = s2.to_numpy(dtype=np.float64)
        return ~np.isclose(a1, a2, rtol=rel_tol, atol=abs_tol, equal_nan=True)

    return _compare_object_series(s1, s2, abs_tol, rel_tol)


def compare_csvs(
    file1: str,
    file2: str,
    abs_tol: float = 1e-6,
    rel_tol: float = 0.0,
    max_diffs: int = 20,
    sort_cols: list[str] | None = None,
) -> bool:
    df1 = pd.read_csv(file1)
    df2 = pd.read_csv(file2)

    if list(df1.columns) != list(df2.columns):
        print(f"Headers differ:\n  {file1}: {list(df1.columns)}\n  {file2}: {list(df2.columns)}")
        return False

    if len(df1) != len(df2):
        print(f"Row count differs:\n  {file1}: {len(df1)} rows\n  {file2}: {len(df2)} rows")
        return False

    if sort_cols:
        missing = [c for c in sort_cols if c not in df1.columns]
        if missing:
            sys.exit(f"Error: sort column(s) {missing} not found")
        df1 = df1.sort_values(by=sort_cols, kind="mergesort", ignore_index=True)
        df2 = df2.sort_values(by=sort_cols, kind="mergesort", ignore_index=True)

    total_diffs = 0
    printed = 0

    for col in df1.columns:
        mismatches = _compare_series(df1[col], df2[col], abs_tol, rel_tol)
        n_bad = int(mismatches.sum())
        if n_bad == 0:
            continue

        total_diffs += n_bad
        if printed < max_diffs:
            bad_indices = np.flatnonzero(mismatches)[: max_diffs - printed]
            for idx in bad_indices:
                if sort_cols:
                    key_str = ", ".join(f"{k}={df1[k].iat[idx]}" for k in sort_cols)
                    loc = f"Sorted row {idx} ({key_str})"
                else:
                    loc = f"Row {idx + 2}"
                print(
                    f"{loc}, col '{col}':\n"
                    f"  {file1}: {df1[col].iat[idx]}\n"
                    f"  {file2}: {df2[col].iat[idx]}"
                )
                printed += 1

    if total_diffs == 0:
        print(f"MATCH: Files are identical (abs_tol={abs_tol}, rel_tol={rel_tol}).")
        return True

    if total_diffs > printed:
        print(f"... and {total_diffs - printed} more difference(s).")
    print(f"MISMATCH: Found {total_diffs} difference(s).")
    return False


def main():
    parser = argparse.ArgumentParser(
        description="Fast CSV comparison with float tolerance (including nested tuples/sets)."
    )
    parser.add_argument("file1", help="First CSV file")
    parser.add_argument("file2", help="Second CSV file")
    parser.add_argument("--abs-tol", type=float, default=1e-6, help="Absolute tolerance (default: 1e-6)")
    parser.add_argument("--rel-tol", type=float, default=0.0, help="Relative tolerance (default: 0.0)")
    parser.add_argument("--sort-by", type=str, default=None, help="Comma-separated columns to sort by (e.g., frame,id)")
    parser.add_argument("--max-diffs", type=int, default=20, help="Max differences to print (default: 20)")
    args = parser.parse_args()

    sort_cols = [c.strip() for c in args.sort_by.split(",")] if args.sort_by else None
    same = compare_csvs(
        args.file1,
        args.file2,
        abs_tol=args.abs_tol,
        rel_tol=args.rel_tol,
        max_diffs=args.max_diffs,
        sort_cols=sort_cols,
    )
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
