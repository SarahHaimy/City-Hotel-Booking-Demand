"""Stateless feature engineering and configuration for the XGBoost ADR regressor.

Keeps the exact same booking-time leakage boundary as Linear Regression
(`RAW_INPUT_COLUMNS` / `FORBIDDEN_COLUMNS`), with an optional Stage 1 ablation
flag for `PreviousBookingsNotCanceled`, while providing tree-tailored numeric,
calendar, and domain-ratio representations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Optional

import numpy as np
import pandas as pd

from src.regression.linear_regression.features import (
    DAYS_PER_YEAR,
    FORBIDDEN_COLUMNS,
    RAW_CATEGORICAL,
    RAW_INPUT_COLUMNS,
    START_DATE,
    TARGET,
    _clean_agent,
    _clean_text,
    _month_numbers,
    assert_no_leakage,
)

XGB_RAW_INPUT_COLUMNS = list(RAW_INPUT_COLUMNS)

FEATURE_SET_OPTIONS = ("ols_exact", "tree_basic", "tree_rich")
CAT_ENCODING_OPTIONS = ("ohe", "native_cat", "target_ohe")
OBJECTIVE_OPTIONS = ("reg:squarederror", "reg:pseudohubererror")


@dataclass
class XGBRegressionConfig:
    """Data-representation and target configuration selected in Stage 1 ablations."""

    feature_set: str = "tree_basic"
    cat_encoding: str = "ohe"
    log_target: bool = False
    objective: str = "reg:squarederror"
    iqr_factor: Optional[float] = None
    agent_min_frequency: int = 10
    other_min_frequency: int = 20
    use_prev_not_canceled: bool = False

    def __post_init__(self) -> None:
        if self.feature_set not in FEATURE_SET_OPTIONS:
            raise ValueError(f"feature_set must be one of {FEATURE_SET_OPTIONS}")
        if self.cat_encoding not in CAT_ENCODING_OPTIONS:
            raise ValueError(f"cat_encoding must be one of {CAT_ENCODING_OPTIONS}")
        if self.objective not in OBJECTIVE_OPTIONS:
            raise ValueError(f"objective must be one of {OBJECTIVE_OPTIONS}")
        if self.iqr_factor is not None and self.iqr_factor <= 0:
            raise ValueError("iqr_factor must be positive or None")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "XGBRegressionConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


def xgb_feature_groups(cfg: XGBRegressionConfig) -> dict[str, list[str]]:
    """Return engineered column groups selected for a given XGBRegressionConfig."""
    if cfg.feature_set == "ols_exact":
        numeric = [
            "Adults",
            "Children",
            "LeadTimeLog",
            "TotalNightsLog",
            "WeekendShare",
            "DaysSinceStart",
            "IsRepeatedGuest",
        ]
        categorical = [*RAW_CATEGORICAL, "ArrivalDayOfWeek", "ArrivalMonth"]
    elif cfg.feature_set == "tree_basic":
        numeric = [
            "Adults",
            "Children",
            "LeadTime",
            "StaysInWeekendNights",
            "StaysInWeekNights",
            "TotalNights",
            "WeekendShare",
            "DaysSinceStart",
            "ArrivalMonthNum",
            "ArrivalDayOfWeekNum",
            "IsRepeatedGuest",
            "PreviousCancellations",
        ]
        categorical = list(RAW_CATEGORICAL)
    else:  # "tree_rich"
        numeric = [
            "Adults",
            "Children",
            "TotalGuests",
            "HasChildren",
            "ChildrenShare",
            "LeadTime",
            "StaysInWeekendNights",
            "StaysInWeekNights",
            "TotalNights",
            "WeekendShare",
            "DaysSinceStart",
            "BookingDaysSinceStart",
            "ArrivalDateYear",
            "ArrivalMonthNum",
            "ArrivalDateDayOfMonth",
            "ArrivalDayOfYear",
            "ArrivalDayOfWeekNum",
            "IsWeekendArrival",
            "IsRepeatedGuest",
            "PreviousCancellations",
            "HadPriorCancel",
        ]
        categorical = list(RAW_CATEGORICAL)

    if cfg.use_prev_not_canceled:
        numeric = [*numeric, "PreviousBookingsNotCanceled"]

    return {
        "numeric": numeric,
        "categorical": categorical,
        "agent": ["Agent"],
    }


def engineer_xgb_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless raw-booking -> candidate engineered DataFrame transformer.

    Reads only `RAW_INPUT_COLUMNS` (plus optional `PreviousBookingsNotCanceled`
    if present in X), so forbidden leakage columns can never reach the model.
    """
    missing = [c for c in RAW_INPUT_COLUMNS if c not in X.columns]
    if missing:
        raise ValueError(f"Missing raw booking fields: {missing}")

    year = pd.to_numeric(X["ArrivalDateYear"], errors="coerce").astype(int)
    month_num = _month_numbers(X["ArrivalDateMonth"])
    day_of_month = pd.to_numeric(X["ArrivalDateDayOfMonth"], errors="coerce").astype(int)
    arrival = pd.to_datetime(
        pd.DataFrame({"year": year, "month": month_num, "day": day_of_month}, index=X.index)
    )

    lead = pd.to_numeric(X["LeadTime"], errors="coerce")
    weekend = pd.to_numeric(X["StaysInWeekendNights"], errors="coerce")
    week = pd.to_numeric(X["StaysInWeekNights"], errors="coerce")
    total_nights = weekend + week
    weekend_share = (weekend / total_nights.where(total_nights != 0)).where(total_nights != 0, 0.0)

    adults = pd.to_numeric(X["Adults"], errors="coerce")
    children = pd.to_numeric(X["Children"], errors="coerce")
    total_guests = adults.fillna(0) + children.fillna(0)
    children_share = (
        children.fillna(0) / total_guests.where(total_guests > 0)
    ).where(total_guests > 0, 0.0)

    days_since_start = (arrival - START_DATE).dt.days.astype("float64")
    booking_days_since_start = days_since_start - lead.astype("float64")
    dow_num = arrival.dt.day_of_week.astype("float64")
    doy = arrival.dt.day_of_year.astype("float64")

    prior_cancel = pd.to_numeric(X["PreviousCancellations"], errors="coerce").fillna(0)
    repeated = pd.to_numeric(X["IsRepeatedGuest"], errors="coerce").fillna(0)
    if "PreviousBookingsNotCanceled" in X.columns:
        prev_not_canceled = pd.to_numeric(
            X["PreviousBookingsNotCanceled"], errors="coerce"
        ).fillna(0).astype("float64")
    else:
        prev_not_canceled = pd.Series(0.0, index=X.index, dtype="float64")

    out: dict[str, object] = {
        "Adults": adults.astype("float64"),
        "Children": children.astype("float64"),
        "TotalGuests": total_guests.astype("float64"),
        "HasChildren": (children.fillna(0) > 0).astype("float64"),
        "ChildrenShare": children_share.astype("float64"),
        "LeadTime": lead.astype("float64"),
        "LeadTimeLog": np.log1p(lead.clip(lower=0)).astype("float64"),
        "StaysInWeekendNights": weekend.astype("float64"),
        "StaysInWeekNights": week.astype("float64"),
        "TotalNights": total_nights.astype("float64"),
        "TotalNightsLog": np.log1p(total_nights.clip(lower=0)).astype("float64"),
        "WeekendShare": weekend_share.astype("float64"),
        "DaysSinceStart": days_since_start,
        "BookingDaysSinceStart": booking_days_since_start,
        "ArrivalDateYear": year.astype("float64"),
        "ArrivalMonthNum": month_num.astype("float64"),
        "ArrivalDateDayOfMonth": day_of_month.astype("float64"),
        "ArrivalDayOfYear": doy,
        "ArrivalDayOfWeekNum": dow_num,
        "IsWeekendArrival": dow_num.isin([4.0, 5.0]).astype("float64"),
        "ArrivalDayOfWeek": arrival.dt.day_name().astype(object),
        "ArrivalMonth": arrival.dt.month_name().astype(object),
        "IsRepeatedGuest": (repeated > 0).astype("float64"),
        "PreviousCancellations": prior_cancel.astype("float64"),
        "HadPriorCancel": (prior_cancel > 0).astype("float64"),
        "PreviousBookingsNotCanceled": prev_not_canceled,
        "Agent": _clean_agent(X["Agent"]),
    }
    for col in RAW_CATEGORICAL:
        out[col] = _clean_text(X[col])

    return pd.DataFrame(out, index=X.index)


__all__ = [
    "CAT_ENCODING_OPTIONS",
    "DAYS_PER_YEAR",
    "FEATURE_SET_OPTIONS",
    "FORBIDDEN_COLUMNS",
    "OBJECTIVE_OPTIONS",
    "RAW_CATEGORICAL",
    "RAW_INPUT_COLUMNS",
    "TARGET",
    "XGBRegressionConfig",
    "XGB_RAW_INPUT_COLUMNS",
    "assert_no_leakage",
    "engineer_xgb_features",
    "xgb_feature_groups",
]
