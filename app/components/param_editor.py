"""Dynamic hyperparameter widgets and search-space editors generated from ModelSpec."""
from __future__ import annotations

import ast
from typing import Any

import streamlit as st

from src.registry.specs import ModelSpec


def render_param_editor(
    spec: ModelSpec,
    key_prefix: str = "pe",
    preset_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Render appropriate Streamlit widgets for every ParamSpec on a ModelSpec."""
    values: dict[str, Any] = dict(spec.default_param_dict())
    if preset_values:
        values.update(preset_values)

    if not spec.params:
        st.caption("This model has no editable hyperparameters.")
        return values

    cols = st.columns(min(3, len(spec.params)))
    for idx, p in enumerate(spec.params):
        cur = values.get(p.name, p.default)
        wkey = f"{key_prefix}_{spec.task}_{spec.model_id}_{p.name}"
        with cols[idx % len(cols)]:
            if p.kind == "bool":
                values[p.name] = st.checkbox(p.label, value=bool(cur), help=p.help, key=wkey)
            elif p.kind == "choice":
                opts = list(p.choices)
                values[p.name] = st.selectbox(
                    p.label,
                    options=opts,
                    index=opts.index(cur) if cur in opts else 0,
                    help=p.help,
                    key=wkey,
                )
            elif p.kind == "int":
                low_i = int(p.low) if p.low is not None else 0
                high_i = int(p.high) if p.high is not None else 1000
                step_i = int(p.step) if p.step is not None else 1
                cur_i = max(low_i, min(high_i, int(cur if cur is not None else p.default)))
                values[p.name] = int(
                    st.number_input(
                        p.label, min_value=low_i, max_value=high_i, value=cur_i, step=step_i, help=p.help, key=wkey
                    )
                )
            else:
                low_f = float(p.low) if p.low is not None else 0.0
                high_f = float(p.high) if p.high is not None else 100.0
                cur_f = max(low_f, min(high_f, float(cur if cur is not None else p.default)))
                fmt = "%.6g" if p.kind == "log_float" else "%.3f"
                step_f = float(p.step) if p.step is not None else (cur_f * 0.1 if cur_f > 0 else 0.01)
                values[p.name] = float(
                    st.number_input(
                        p.label,
                        min_value=low_f,
                        max_value=high_f,
                        value=cur_f,
                        step=step_f,
                        format=fmt,
                        help=p.help,
                        key=wkey,
                    )
                )
    return values


def format_search_space_values(default_list: list[Any]) -> str:
    """Format search-space candidate values (`;` for tuple/list grids, `,` for scalars)."""
    has_seq = any(isinstance(v, (tuple, list)) for v in default_list)
    if has_seq:
        return "; ".join("None" if v is None else repr(v) for v in default_list)
    return ", ".join("None" if v is None else str(v) for v in default_list)


def _split_top_level_commas(raw: str) -> list[str]:
    """Split on commas outside parentheses/brackets."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in raw:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            parts.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
    parts.append("".join(buf))
    return parts


def parse_search_space_values(raw: str, default_list: list[Any]) -> list[Any]:
    """Parse user-entered candidate values into typed Python objects."""
    has_seq = any(isinstance(v, (tuple, list)) for v in default_list)
    expect_tuple = any(isinstance(x, tuple) for x in default_list)
    parsed: list[Any] = []

    if has_seq or ";" in raw:
        tokens = raw.split(";") if ";" in raw else _split_top_level_commas(raw)
        for tok in tokens:
            t = tok.strip()
            if not t:
                continue
            if t.lower() == "none":
                parsed.append(None)
                continue
            try:
                val = ast.literal_eval(t)
                if isinstance(val, int) and not isinstance(val, bool) and expect_tuple:
                    parsed.append((val,))
                elif isinstance(val, list):
                    parsed.append(tuple(val))
                else:
                    parsed.append(val)
            except (ValueError, SyntaxError):
                if "-" in t:
                    parts = [p.strip() for p in t.split("-") if p.strip()]
                    try:
                        parsed.append(tuple(int(p) for p in parts))
                        continue
                    except ValueError:
                        pass
                parsed.append(t)
        return parsed

    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        low = t.lower()
        if low == "none":
            parsed.append(None)
        elif low in ("true", "false"):
            parsed.append(low == "true")
        else:
            try:
                if "." not in t and "e" not in low:
                    parsed.append(int(t))
                else:
                    parsed.append(float(t))
            except ValueError:
                parsed.append(t)
    return parsed


def render_search_space_editor(spec: ModelSpec, key_prefix: str = "sse") -> dict[str, list[Any]]:
    """Display and optionally customize candidate grids for hyperparameter tuning."""
    edited: dict[str, list[Any]] = {}
    st.caption(
        "Edit comma-separated candidate values per parameter "
        "(use `;` between tuple entries e.g. `(64,); (128, 64)`, and `None` for unbounded depth/weight):"
    )
    cols = st.columns(min(2, max(1, len(spec.search_space))))
    for idx, (param_key, default_list) in enumerate(spec.search_space.items()):
        default_str = format_search_space_values(default_list)
        with cols[idx % len(cols)]:
            raw = st.text_input(
                f"`{param_key}`",
                value=default_str,
                key=f"{key_prefix}_{spec.task}_{spec.model_id}_{param_key}",
            )
            parsed = parse_search_space_values(raw, default_list)
            edited[param_key] = parsed or list(default_list)
    return edited
