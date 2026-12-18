"""Stateless feature engineering and configuration for the XGBoost cancellation classifier.

Starts from the strict 13-column classification leakage boundary (`CLF_FEATURES`
in `src/classification/bayes_preprocessing.py`), with Stage 1 ablation flags
for legitimate pre-booking columns (`Agent`, `DistributionChannel`,
`ArrivalDateDayOfMonth`), while strictly excluding `DepositType`, `ADR`, and all
post-booking/outcome columns.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Iterable

import numpy as np
import pandas as pd

from src.classification.bayes_preprocessing import (
    categorical_features as CLF_CAT_FEATURES,
    features as CLF_FEATURES,
    numerical_features as CLF_NUM_FEATURES,
)
from src.data.schema import MONTHS, TASK_FORBIDDEN_COLUMNS

TARGET = "IsCanceled"

CORE_CLF_FEATURES: list[str] = list(CLF_FEATURES)
OPTIONAL_CLF_FEATURES: tuple[str, ...] = (
    "Agent",
    "DistributionChannel",
    "ArrivalDateDayOfMonth",
)

# Strict classification forbidden inputs (matches GaussianNB ModelSpec.forbidden_inputs)
CLF_FORBIDDEN_COLUMNS: list[str] = list(TASK_FORBIDDEN_COLUMNS["classification"])

# Extended leakage & boundary guard checked on every transformed feature name
GUARDED_EXCLUDED_COLUMNS: tuple[str, ...] = (
    *TASK_FORBIDDEN_COLUMNS["classification"],
    "ADR",
    "Company",
    "Country",
    "TotalOfSpecialRequests",
    "ArrivalDateYear",
    "HasBabies",
    "RequiredCarParkingSpaces",
)

MONTH_TO_NUM: dict[str, int] = {name: i for i, name in enumerate(MONTHS, start=1)}

FEATURE_SET_OPTIONS = ("gnb_exact", "tree_rich")
CAT_ENCODING_OPTIONS = ("ohe", "native_cat", "target_ohe")


@dataclass
class XGBClassificationConfig:
    """Data-representation configuration selected in Stage 1 ablations."""

    feature_set: str = "tree_rich"
    cat_encoding: str = "ohe"
    include_agent: bool = False
    include_channel: bool = False
    include_day_of_month: bool = False
    agent_min_frequency: int = 10
    other_min_frequency: int = 20

    def __post_init__(self) -> None:
        if self.feature_set not in FEATURE_SET_OPTIONS:
            raise ValueError(f"feature_set must be one of {FEATURE_SET_OPTIONS}")
        if self.cat_encoding not in CAT_ENCODING_OPTIONS:
            raise ValueError(f"cat_encoding must be one of {CAT_ENCODING_OPTIONS}")
        if self.agent_min_frequency < 1 or self.other_min_frequency < 1:
            raise ValueError("min_frequency thresholds must be >= 1")

    def required_raw_columns(self) -> list[str]:
        cols = list(CORE_CLF_FEATURES)
        if self.include_agent:
            cols.append("Agent")
        if self.include_channel:
            cols.append("DistributionChannel")
        if self.include_day_of_month:
            cols.append("ArrivalDateDayOfMonth")
        return cols

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "XGBClassificationConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def assert_no_leakage(feature_names: Iterable[str]) -> None:
    """Fail loudly if any forbidden or excluded column reaches the classifier."""
    for name in feature_names:
        base = str(name).split("__", 1)[-1]
        for bad in GUARDED_EXCLUDED_COLUMNS:
            if base == bad or base.startswith(bad + "_"):
                raise AssertionError(f"Forbidden or excluded column reached classifier: {name}")


def _clean_text(series: pd.Series) -> pd.Series:
    """Strip padding and normalize missing / 'NULL' / empty values to 'Unknown'."""
    text = series.astype("string").str.strip()
    is_missing = text.isna() | text.str.upper().isin(["NULL", "NAN", ""]).fillna(False)
    return text.mask(is_missing, "Unknown").astype(object)


def _clean_agent(series: pd.Series) -> pd.Series:
    """Normalize Agent IDs as text ('9.0' and ' 9' -> '9'; missing/'NULL' -> 'null')."""
    text = series.astype("string").str.strip()
    is_null = text.isna() | text.str.upper().isin(["NULL", "NAN", ""]).fillna(False)
    cleaned = text.mask(is_null, "null")
    num = pd.to_numeric(series, errors="coerce")
    is_int = num.notna() & (num == num.round())
    as_int = num.round().astype("Int64").astype(str)
    return cleaned.where(~is_int, as_int).astype(object)


def _month_numbers(series: pd.Series) -> pd.Series:
    """Convert month names ('July', ' july ') or ints (7) to 1..12 float64."""
    names = series.astype("string").str.strip().str.capitalize()
    num = names.map(MONTH_TO_NUM).astype("float64")
    num = num.fillna(pd.to_numeric(series, errors="coerce"))
    return num.clip(lower=1.0, upper=12.0)


def xgb_clf_feature_groups(cfg: XGBClassificationConfig) -> dict[str, list[str]]:
    """Return engineered column groups selected for a given XGBClassificationConfig."""
    if cfg.feature_set == "gnb_exact":
        numeric = list(CLF_NUM_FEATURES)
        categorical = list(CLF_CAT_FEATURES)
    else:  # "tree_rich"
        numeric = [
            "LeadTime",
            "StaysInWeekNights",
            "StaysInWeekendNights",
            "TotalNights",
            "WeekendShare",
            "IsZeroNightStay",
            "LeadTimePerNight",
            "Adults",
            "Children",
            "TotalGuests",
            "HasChildren",
            "ChildrenShare",
            "IsRepeatedGuest",
            "PreviousCancellations",
            "PreviousBookingsNotCanceled",
            "TotalPriorBookings",
            "PriorCancelRate",
            "HasPriorCancel",
            "HasPriorCompleted",
            "ArrivalMonthNum",
            "MonthSin",
            "MonthCos",
        ]
        categorical = list(CLF_CAT_FEATURES)

    if cfg.include_day_of_month:
        numeric = [*numeric, "ArrivalDateDayOfMonth"]
    if cfg.include_channel:
        categorical = [*categorical, "DistributionChannel"]

    agent = ["Agent"] if cfg.include_agent else []
    return {
        "numeric": numeric,
        "categorical": categorical,
        "agent": agent,
    }


def engineer_xgb_clf_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless raw-booking -> candidate engineered DataFrame transformer.

    Reads only the 13 core `CLF_FEATURES` plus optional pre-booking columns
    (`Agent`, `DistributionChannel`, `ArrivalDateDayOfMonth`) when present.
    Never reads `DepositType`, `ADR`, or any post-booking/outcome column.
    """
    missing = [c for c in CORE_CLF_FEATURES if c not in X.columns]
    if missing:
        raise ValueError(f"Missing required classification columns: {missing}")

    lead = pd.to_numeric(X["LeadTime"], errors="coerce").astype("float64")
    week = pd.to_numeric(X["StaysInWeekNights"], errors="coerce").astype("float64")
    weekend = pd.to_numeric(X["StaysInWeekendNights"], errors="coerce").astype("float64")
    total_nights = week.fillna(0.0) + weekend.fillna(0.0)
    weekend_share = (
        weekend.fillna(0.0) / total_nights.where(total_nights > 0.0)
    ).where(total_nights > 0.0, 0.0)
    is_zero_night = (total_nights == 0.0).astype("float64")
    lead_per_night = (lead.fillna(0.0) / (total_nights + 1.0)).astype("float64")

    adults = pd.to_numeric(X["Adults"], errors="coerce").astype("float64")
    children = pd.to_numeric(X["Children"], errors="coerce").astype("float64")
    total_guests = adults.fillna(0.0) + children.fillna(0.0)
    has_children = (children.fillna(0.0) > 0.0).astype("float64")
    children_share = (
        children.fillna(0.0) / total_guests.where(total_guests > 0.0)
    ).where(total_guests > 0.0, 0.0)

    is_repeated = pd.to_numeric(X["IsRepeatedGuest"], errors="coerce").fillna(0.0).astype("float64")
    prev_canc = pd.to_numeric(X["PreviousCancellations"], errors="coerce").fillna(0.0).astype("float64")
    prev_ok = pd.to_numeric(X["PreviousBookingsNotCanceled"], errors="coerce").fillna(0.0).astype("float64")
    total_prior = prev_canc + prev_ok
    prior_cancel_rate = (
        prev_canc / total_prior.where(total_prior > 0.0)
    ).where(total_prior > 0.0, 0.0)
    has_prior_cancel = (prev_canc > 0.0).astype("float64")
    has_prior_completed = (prev_ok > 0.0).astype("float64")

    month_num = _month_numbers(X["ArrivalDateMonth"]).astype("float64")
    month_angle = 2.0 * np.pi * (month_num - 1.0) / 12.0

    if "ArrivalDateDayOfMonth" in X.columns:
        day_of_month = pd.to_numeric(X["ArrivalDateDayOfMonth"], errors="coerce").astype("float64")
    else:
        day_of_month = pd.Series(np.nan, index=X.index, dtype="float64")

    if "Agent" in X.columns:
        agent_col = _clean_agent(X["Agent"])
    else:
        agent_col = pd.Series("null", index=X.index, dtype=object)

    if "DistributionChannel" in X.columns:
        channel_col = _clean_text(X["DistributionChannel"])
    else:
        channel_col = pd.Series("Unknown", index=X.index, dtype=object)

    out: dict[str, object] = {
        "LeadTime": lead,
        "StaysInWeekNights": week,
        "StaysInWeekendNights": weekend,
        "TotalNights": total_nights.astype("float64"),
        "WeekendShare": weekend_share.astype("float64"),
        "IsZeroNightStay": is_zero_night,
        "LeadTimePerNight": lead_per_night,
        "Adults": adults,
        "Children": children,
        "TotalGuests": total_guests.astype("float64"),
        "HasChildren": has_children,
        "ChildrenShare": children_share.astype("float64"),
        "IsRepeatedGuest": is_repeated,
        "PreviousCancellations": prev_canc,
        "PreviousBookingsNotCanceled": prev_ok,
        "TotalPriorBookings": total_prior.astype("float64"),
        "PriorCancelRate": prior_cancel_rate.astype("float64"),
        "HasPriorCancel": has_prior_cancel,
        "HasPriorCompleted": has_prior_completed,
        "ArrivalMonthNum": month_num,
        "MonthSin": np.sin(month_angle).astype("float64"),
        "MonthCos": np.cos(month_angle).astype("float64"),
        "ArrivalDateDayOfMonth": day_of_month,
        "Agent": agent_col,
        "DistributionChannel": channel_col,
    }
    for col in CLF_CAT_FEATURES:
        out[col] = _clean_text(X[col])

    return pd.DataFrame(out, index=X.index)


__all__ = [
    "CAT_ENCODING_OPTIONS",
    "CLF_CAT_FEATURES",
    "CLF_FEATURES",
    "CLF_FORBIDDEN_COLUMNS",
    "CLF_NUM_FEATURES",
    "CORE_CLF_FEATURES",
    "FEATURE_SET_OPTIONS",
    "GUARDED_EXCLUDED_COLUMNS",
    "OPTIONAL_CLF_FEATURES",
    "TARGET",
    "XGBClassificationConfig",
    "assert_no_leakage",
    "engineer_xgb_clf_features",
    "xgb_clf_feature_groups",
]
