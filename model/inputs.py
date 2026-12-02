# -*- coding: utf-8 -*-
"""
zyquant.model.inputs — Shared input structures and validation for all models

Common validation only; model-specific data processing belongs to models.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite
from numbers import Real
from typing import Union

import numpy as np

__all__ = [
    "Kind", "Style", "Number",
    "OptionType", "ExerciseStyle", "PayoffType", "BarrierType",
    "OptionInputs", "check_inputs", "check_steps"]

Kind = Union[str, "OptionType"]
Style = Union[str, "ExerciseStyle"]
Number = Union[float, int, np.ndarray]
ArrayInput = Union[Number, list, tuple]


class OptionType(str, Enum):
    """Option type: call or put."""

    CALL = "call"
    PUT = "put"

    @classmethod
    def parse(cls, value: Kind) -> "OptionType":
        return _parse(value, cls, _OPTION_ALIASES, "option type")


class ExerciseStyle(str, Enum):
    """
    Exercise style.

    EUROPEAN  European: Exercise only at maturity.
    AMERICAN  American: Exercise at any time up to and including maturity.
    BERMUDAN  Bermudan: Exercise on specified dates.
    """

    EUROPEAN = "european"
    AMERICAN = "american"
    BERMUDAN = "bermudan"

    @classmethod
    def parse(cls, value: Style) -> "ExerciseStyle":
        return _parse(value, cls, _STYLE_ALIASES, "exercise style")


class PayoffType(str, Enum):
    """Option payoff structure."""

    VANILLA = "vanilla"
    ASIAN = "asian"
    BARRIER = "barrier"
    DIGITAL = "digital"
    LOOKBACK = "lookback"

    @classmethod
    def parse(cls, value: str | PayoffType) -> PayoffType:
        return _parse(value, cls, _PAYOFF_ALIASES, "payoff type")


class BarrierType(str, Enum):
    """
    Barrier types:

    UP_AND_OUT    Up-and-Out: Knocked out if the underlying price reaches or exceeds the barrier.
    UP_AND_IN     Up-and-In: Activated if the underlying price reaches or exceeds the barrier.
    DOWN_AND_OUT  Down-and-Out: Knocked out if the underlying price reaches or falls below the barrier.
    DOWN_AND_IN   Down-and-In: Activated if the underlying price reaches or falls below the barrier.
    """

    UP_AND_OUT = "up_and_out"
    UP_AND_IN = "up_and_in"
    DOWN_AND_OUT = "down_and_out"
    DOWN_AND_IN = "down_and_in"

    @classmethod
    def parse(cls, value) -> "BarrierType":
        return _parse(value, cls, _BARRIER_ALIASES, "barrier type")


_OPTION_ALIASES = {
    "call": OptionType.CALL, "c": OptionType.CALL, "ce": OptionType.CALL,
    "涨": OptionType.CALL, "看涨": OptionType.CALL,
    "put": OptionType.PUT, "p": OptionType.PUT, "pe": OptionType.PUT,
    "跌": OptionType.PUT, "看跌": OptionType.PUT}

_STYLE_ALIASES = {
    "european": ExerciseStyle.EUROPEAN, "eu": ExerciseStyle.EUROPEAN,
    "欧式": ExerciseStyle.EUROPEAN, "欧": ExerciseStyle.EUROPEAN,
    "american": ExerciseStyle.AMERICAN, "am": ExerciseStyle.AMERICAN,
    "美式": ExerciseStyle.AMERICAN, "美": ExerciseStyle.AMERICAN,
    "bermudan": ExerciseStyle.BERMUDAN, "百慕大": ExerciseStyle.BERMUDAN}

_PAYOFF_ALIASES = {
    "vanilla": PayoffType.VANILLA, "普通": PayoffType.VANILLA,
    "香草": PayoffType.VANILLA,
    "asian": PayoffType.ASIAN, "average": PayoffType.ASIAN,
    "亚式": PayoffType.ASIAN, "亚": PayoffType.ASIAN,
    "barrier": PayoffType.BARRIER, "障碍": PayoffType.BARRIER,
    "敲入敲出": PayoffType.BARRIER,
    "digital": PayoffType.DIGITAL, "数字": PayoffType.DIGITAL,
    "lookback": PayoffType.LOOKBACK, "回望": PayoffType.LOOKBACK}

_BARRIER_ALIASES = {
    "up_and_out": BarrierType.UP_AND_OUT, "uo": BarrierType.UP_AND_OUT,
    "向上敲出": BarrierType.UP_AND_OUT,
    "up_and_in": BarrierType.UP_AND_IN, "ui": BarrierType.UP_AND_IN,
    "向上敲入": BarrierType.UP_AND_IN,
    "down_and_out": BarrierType.DOWN_AND_OUT, "do": BarrierType.DOWN_AND_OUT,
    "向下敲出": BarrierType.DOWN_AND_OUT,
    "down_and_in": BarrierType.DOWN_AND_IN, "di": BarrierType.DOWN_AND_IN,
    "向下敲入": BarrierType.DOWN_AND_IN}

_INPUT_NAMES = ("S", "K", "r", "sigma", "T", "q")


def _parse(value, enum, aliases, name):
    if isinstance(value, enum):
        return value
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string or enum member")
    result = aliases.get(value.strip().lower())
    if result is not None:
        return result
    raise ValueError(f"Invalid {name}: {value!r}; expected one of {sorted(aliases)}")


def _check_scalar(value, name: str) -> None:
    if isinstance(value, (bool, np.bool_, np.timedelta64)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    try:
        finite = np.isfinite(value) if isinstance(value, np.floating) else isfinite(value)
    except OverflowError:
        raise ValueError(f"{name} exceeds the supported numeric range, got {value!r}") from None
    if not finite:
        raise ValueError(f"{name} must be finite, got {value!r}")


def _check_parameter(value, name: str, *, minimum=None, strict=False) -> None:
    if isinstance(value, np.ma.MaskedArray):
        raise TypeError(f"{name} must not be a masked array")

    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError(f"{name} must not be empty")
        for item in value:
            _check_parameter(item, name, minimum=minimum, strict=strict)
        return

    if isinstance(value, np.ndarray):
        if value.size == 0:
            raise ValueError(f"{name} must not be empty")

        if value.dtype.kind in "iuf":
            if not np.isfinite(value).all():
                raise ValueError(f"{name} must be finite, got {value!r}")
            if minimum is not None:
                invalid = value <= minimum if strict else value < minimum
                if np.any(invalid):
                    raise ValueError(f"{name} is outside its allowed range, got {value!r}")
            return

        if value.dtype.kind != "O":
            raise TypeError(f"{name} must contain real numbers")

        for item in value.flat:
            _check_scalar(item, name)
            if minimum is not None:
                if (item <= minimum if strict else item < minimum):
                    raise ValueError(f"{name} is outside its allowed range, got {item!r}")
        return

    _check_scalar(value, name)
    if minimum is not None:
        if (value <= minimum if strict else value < minimum):
            raise ValueError(f"{name} is outside its allowed range, got {value!r}")
        

def check_inputs(S: ArrayInput, K: ArrayInput, r: ArrayInput, sigma: ArrayInput,
                 T: ArrayInput, q: ArrayInput = 0.0) -> None:
    """Validate each parameter."""
    _check_parameter(S, "S", minimum=0, strict=True)
    _check_parameter(K, "K", minimum=0, strict=True)
    _check_parameter(r, "r")
    _check_parameter(sigma, "sigma", minimum=0)
    _check_parameter(T, "T", minimum=0)
    _check_parameter(q, "q")


def check_steps(n) -> int:
    """Validate and return a positive integer step count."""
    if isinstance(n, (bool, np.bool_, np.timedelta64)) or not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an int, got {type(n).__name__} ({n!r})")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")
    return int(n)


@dataclass(frozen=True, slots=True)
class OptionInputs:
    """Parameters for a single option contract."""

    S: float
    K: float
    T: float                                        # Time to maturity in years (e.g., 0.25 for 3 months)
    r: float                                        # Annualized risk-free rate expressed as a decimal (e.g., 0.05 for 5%)
    sigma: float                                    # Annualized volatility expressed as a decimal (e.g., 0.20 for 20%)
    q: float = 0.0                                  # Annualized continuous dividend yield
    barrier: float | None = None                    # Barrier price; only for barrier options
    barrier_type: BarrierType | str | None = None   # Accepts a BarrierType member or a string
    rebate: float = 0.0                             # Rebate payable under the barrier option's contract terms

    def __post_init__(self) -> None:
        for name in _INPUT_NAMES:
            value = getattr(self, name)
            _check_scalar(value, name)
            if name in ("S", "K") and value <= 0:
                raise ValueError(f"{name} must be strictly positive, got {value!r}")
            if name in ("sigma", "T") and value < 0:
                raise ValueError(f"{name} must be non-negative, got {value!r}")

        if (self.barrier is None) != (self.barrier_type is None):
            raise ValueError("barrier and barrier_type must be provided together")

        _check_scalar(self.rebate, "rebate")
        if self.rebate < 0:
            raise ValueError(f"rebate must be non-negative, got {self.rebate!r}")

        if self.barrier is None:
            if self.rebate != 0:
                raise ValueError(f"Non-zero rebate requires a barrier, got {self.rebate!r}")
        else:
            _check_scalar(self.barrier, "barrier")
            if self.barrier <= 0:
                raise ValueError(f"barrier must be strictly positive, got {self.barrier!r}")
            object.__setattr__(self, "barrier_type", BarrierType.parse(self.barrier_type))
