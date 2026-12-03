# -*- coding: utf-8 -*-
"""
zyquant.model.binomial — Binomial Option Pricing (CRR Model)

Provides three functional APIs and one object-oriented interface:
    - binomial_price       Return the option price at the root node.
    - binomial_option      Return a selected binomial tree matrix.
    - plot_binomial_tree   Plot the binomial tree nodes.
    - BinomialModel        Provide an object-oriented pricing interface.

Supports European and American vanilla options with scalar inputs and
vectorized computations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy import special, stats

from zyquant.model.inputs import (ExerciseStyle, OptionInputs, OptionType, Kind, Style, check_steps)

__all__ = ["binomial_price", "binomial_option", "BinomialModel", "plot_binomial_tree"]

_OUTPUT = ("spot", "payoff", "price", "delta")
_TINY = np.finfo(float).tiny

class _State(NamedTuple):
    """Validated and converted parameters for a single option."""

    S: float
    K: float
    r: float
    sigma: float
    T: float
    n: int
    kind: OptionType
    style: ExerciseStyle
    q: float


def _setup(S: float, K: float, r: float, sigma: float,
           T: float, n: int, kind: Kind, style: Style, q: float) -> _State:
    """Validate and prepare the CRR model inputs."""
    inputs = OptionInputs(S=S, K=K, T=T, r=r, sigma=sigma, q=q)

    params = []
    for name in ("S", "K", "r", "sigma", "T", "q"):
        value = getattr(inputs, name)
        try:
            converted = float(value)
        except (OverflowError, ValueError):
            raise ValueError(f"{name} exceeds the float64 range, got {value!r}") from None
        if not np.isfinite(converted) or (converted == 0 and value != 0):
            raise ValueError(f"{name} exceeds the float64 range, got {value!r}")
        params.append(converted)
    S, K, r, sigma, T, q = params

    n = check_steps(n)
    kind = OptionType.parse(kind)
    style = ExerciseStyle.parse(style)
    if style not in (ExerciseStyle.EUROPEAN, ExerciseStyle.AMERICAN):
        raise ValueError(f"CRR only supports European and American options, got {style.value!r}")

    return _State(S, K, r, sigma, T, n, kind, style, q)


def _check_output(output: str) -> str:
    if not isinstance(output, str):
        raise TypeError(f"output must be a string, got {output!r}")
    key = output.strip().lower()
    if key not in _OUTPUT:
        raise ValueError(f"output must be one of {_OUTPUT}, got {output!r}")
    return key


def _check_keep(n: int, max_steps: int | None) -> int:
    if max_steps is None:
        return n
    if (isinstance(max_steps, (bool, np.bool_, np.timedelta64)) or not isinstance(max_steps, (int, np.integer))):
        raise TypeError(f"max_steps must be an int or None, got {max_steps!r}")
    if max_steps < 0:
        raise ValueError(f"max_steps must be non-negative, got {max_steps!r}")
    return min(n, int(max_steps))


def _crr_params(r: float, sigma: float, T: float, n: int, q: float) -> tuple[float, float, float, float, float, float]:
    """Compute the one-step CRR parameters and risk-neutral probabilities."""
    if T == 0:
        return 0.0, 0.0, 0.0, 1.0, 0.0, 1.0

    try:
        dt = T / n
    except OverflowError:
        raise ValueError(f"n exceeds numerical limits, got {n!r}") from None

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        log_u = sigma * np.sqrt(dt)
        drift = (r - q) * dt
        df = np.exp(-r * dt)

    if (dt < _TINY or not np.all(np.isfinite((log_u, drift, df))) or df < _TINY or (sigma != 0 and log_u < _TINY)):
        raise ValueError(f"CRR parameters exceed numerical limits, got dt={dt!r}, log_u={log_u!r}, drift={drift!r}, df={df!r}")

    if r != q and abs(drift) < _TINY:
        raise ValueError(f"CRR drift exceeds numerical limits, got drift={drift!r}")

    if sigma == 0:
        return dt, 0.0, drift, 1.0, 0.0, df

    if log_u <= 0 or abs(drift) >= log_u:
        raise ValueError(f"CRR requires |(r-q)dt| < sigma*sqrt(dt), got drift={drift!r}, log_u={log_u!r}")

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        denom = -np.expm1(-2 * log_u)
        up = np.exp(drift - log_u) * (-np.expm1(-drift - log_u)) / denom
        down = -np.expm1(drift - log_u) / denom

    if not (_TINY <= up <= 1 and _TINY <= down <= 1):
        raise ValueError(f"CRR probabilities exceed numerical limits, got up={up!r}, down={down!r}")

    return dt, log_u, drift, up, down, df


def _asset_probs(log_u: float, drift: float, down: float) -> tuple[float, float]:
    """Compute the up and down probabilities under the stock measure."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        up_star = -np.expm1(-drift - log_u) / -np.expm1(-2 * log_u)
        down_star = np.exp(-drift - log_u) * down
     
    if not (_TINY <= up_star <= 1 and _TINY <= down_star <= 1):
        raise ValueError(f"Asset probabilities exceed numerical limits, got up={up_star!r}, down={down_star!r}")

    return up_star, down_star


def _spot(S: float, moves: np.ndarray) -> np.ndarray:
    """Compute underlying asset prices from log-price changes."""
    near = np.abs(moves) <= 0.5

    try:
        with np.errstate(over="raise", under="ignore", invalid="raise"):
            local = S + S * np.expm1(np.where(near, moves, 0.0))
            distant = np.exp(np.log(S) + np.where(near, 0.0, moves))
            spot = np.where(near, local, distant)
    except FloatingPointError:
        raise ValueError(f"Tree node prices exceed numerical limits, got S={S!r}") from None

    if not np.all(np.isfinite(spot)) or np.any(spot < _TINY):
        raise ValueError(f"Tree node prices exceed numerical limits, got S={S!r}")

    return spot


def _nodes(S: float, j: int, log_u: float, drift: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute log-price changes and underlying prices at time step j."""
    if log_u == 0:
        moves = np.full(j + 1, j * drift)
    else:
        moves = (j - 2 * np.arange(j + 1)) * log_u

    return moves, _spot(S, moves)


def _difference(S: float, K: float, moves: np.ndarray, spot: np.ndarray) -> np.ndarray:
    """Compute node prices minus the strike with reduced cancellation."""
    near = np.abs(moves) <= 0.5
    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            relative = (S - K) + S * np.expm1(np.where(near, moves, 0.0))
            difference = np.where(near, relative, spot - K)
    except FloatingPointError:
        raise ValueError("Node payoff difference exceeds numerical limits") from None

    if np.any((difference != 0) & (np.abs(difference) < _TINY)):
        raise ValueError("Node payoff difference exceeds numerical limits")
    return difference


def _payoff(difference: float | np.ndarray, sign: float) -> float | np.ndarray:
    """Compute the intrinsic value of the option."""
    return np.maximum(sign * difference, 0.0)


def _payoff_delta(difference: float | np.ndarray, sign: float, spread: np.ndarray | None = None) -> np.ndarray:
    """Compute the payoff derivative or the slope between adjacent nodes."""
    if spread is None:
        return np.where(difference == 0, np.nan, np.where(sign * difference > 0, sign, 0.0))
    distance = difference[:-1] if sign > 0 else -difference[1:]

    return sign * np.divide(np.clip(distance, 0, spread), spread)


def _spread(spot: np.ndarray, log_u: float) -> np.ndarray:
    """Compute adjacent underlying price differences with reduced cancellation."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        spread = -spot[:-1] * np.expm1(-2 * log_u)

    if np.any(spread < _TINY) or not np.isfinite(spread).all():
        raise ValueError(f"Node price spread exceeds numerical limits, got log_u={log_u!r}")

    return spread


def _deterministic(S: float, K: float, n: int, sign: float,
                   american: bool, drift: float, df: float,
                   carry_df: float, keep: int, need_delta: bool) -> np.ndarray:
    """Compute the price or Delta lattice for zero volatility."""
     
    moves = np.arange(n + 1) * drift
    spot = _spot(S, moves)
    difference = _difference(S, K, moves, spot)
    payoff = _payoff(difference, sign)

    if need_delta:
        eps = np.finfo(float).eps

        with np.errstate(under="ignore"):
            relative = np.abs(difference) / np.maximum(spot, K)

        tol = 8 * eps * (1 + abs(np.log(S)) + np.abs(moves))
        uncertain = (S != K) & (moves != 0) & (relative <= tol)

        if np.any(uncertain if american else uncertain[-1:]):
            raise ValueError("Delta loses precision near the deterministic exercise boundary")
        deltas = _payoff_delta(difference, sign)
        delta = deltas[n]

    tree = np.zeros((keep + 1, keep + 1))
    price = payoff[n]
    if keep == n:
        tree[:, n] = delta if need_delta else price

    for j in range(n - 1, -1, -1):
        cont = df * price
        if 0 < cont < _TINY:
            raise ValueError(f"Option value exceeds numerical limits, got step={j!r}")
        if need_delta:
            delta = carry_df * delta

        if american and payoff[j] > cont:
            price = payoff[j]
            if need_delta:
                delta = deltas[j]
        else:
            price = cont
            if need_delta and american and payoff[j] == cont and delta != deltas[j]:
                delta = np.nan

        if not np.isfinite(price):
            raise ValueError(f"Option value exceeds numerical limits, got {price!r}")
        if need_delta and np.isinf(delta):
            raise ValueError(f"Delta exceeds numerical limits, got {delta!r}")
        if j <= keep:
            tree[:j + 1, j] = delta if need_delta else price

    return tree


def _backward(S: float, K: float, n: int, sign: float,
              american: bool, log_u: float, drift: float,
              up: float, down: float, df: float, carry_df: float,
              keep: int, need_delta: bool) -> np.ndarray:
    """Compute the price or Delta lattice by backward induction."""
    if log_u == 0:
        return _deterministic(S, K, n, sign, american, drift, df, carry_df, keep, need_delta)

    eps = np.finfo(float).eps

    tree = np.zeros((keep + 1, keep + 1))
    moves, spot = _nodes(S, n, log_u, drift)
    difference = _difference(S, K, moves, spot)
    price = _payoff(difference, sign)

    if need_delta:
        up_star, down_star = _asset_probs(log_u, drift, down)
        slopes = _payoff_delta(difference, sign, _spread(spot, log_u))

    if keep == n:
        tree[:, n] = _payoff_delta(difference, sign) if need_delta else price

    for j in range(n - 1, -1, -1):
        cont = df * (up * price[:-1] + down * price[1:])
        if np.any((cont > 0) & (cont < _TINY)):
            raise ValueError(f"Option values exceed numerical limits, got step={j!r}")

        if american:
            moves, spot = _nodes(S, j, log_u, drift)
            difference = _difference(S, K, moves, spot)
            payoff = _payoff(difference, sign)
            exercise = payoff > cont

        price = np.maximum(payoff, cont) if american else cont

        if not np.isfinite(price).all():
            raise ValueError(f"Option values exceed numerical limits, got step={j!r}")

        if need_delta:
            delta = carry_df * slopes
            if american:
                delta = np.where(exercise, _payoff_delta(difference, sign), delta)

            if np.isinf(delta).any():
                raise ValueError(f"Delta exceeds numerical limits, got step={j!r}")

            if j <= keep:
                tree[:j + 1, j] = delta

            if j > 0:
                slopes = carry_df * (up_star * slopes[:-1] + down_star * slopes[1:])

                if american and exercise.any():
                    spread = _spread(spot, log_u)
                    both = exercise[:-1] & exercise[1:]
                    mixed = exercise[:-1] != exercise[1:]
                    slopes = np.where(both, _payoff_delta(difference, sign, spread), slopes)

                    if mixed.any():
                        error = eps * (np.maximum(price[:-1][mixed], price[1:][mixed]) / spread[mixed])
                        if np.any(error > 1e-7):
                            raise ValueError(f"Delta loses precision near the exercise boundary, got step={j!r}, log_u={log_u!r}")
                        slopes[mixed] = (price[:-1][mixed] - price[1:][mixed]) / spread[mixed]

                if not np.isfinite(slopes).all():
                    raise ValueError(f"Delta slopes exceed numerical limits, got step={j!r}")
        elif j <= keep:
            tree[:j + 1, j] = price

    return tree


def _lattice(S: float, K: float, r: float, sigma: float,
             T: float, n: int, kind: OptionType, style: ExerciseStyle,
             q: float, keep: int, output: str) -> np.ndarray:
    """Select the lattice calculation for the requested output."""
    sign = 1.0 if kind is OptionType.CALL else -1.0

    if T == 0:
        value = S if output == "spot" else float(_payoff(S - K, sign))
        if output == "delta":
            value = float(_payoff_delta(S - K, sign))

        tree = np.zeros((keep + 1, keep + 1))
        for j in range(keep + 1):
            tree[:j + 1, j] = value
        return tree

    dt, log_u, drift, up, down, df = _crr_params(r, sigma, T, n, q)

    if output in ("spot", "payoff"):
        tree = np.zeros((keep + 1, keep + 1))
        for j in range(keep + 1):
            moves, spot = _nodes(S, j, log_u, drift)
            if output == "spot":
                tree[:j + 1, j] = spot
            else:
                tree[:j + 1, j] = _payoff(_difference(S, K, moves, spot), sign)
        return tree

    carry_df = 1.0
    if output == "delta":
        with np.errstate(over="ignore", under="ignore"):
            carry_df = np.exp(-q * dt)
        if not np.isfinite(carry_df) or carry_df < _TINY:
            raise ValueError(f"Dividend discount exceeds numerical limits, got {carry_df!r}")

    try:
        with np.errstate(over="raise", under="raise", invalid="raise"):
            return _backward(S, K, n, sign, style is ExerciseStyle.AMERICAN, log_u, drift, up, down, df, carry_df, keep, output == "delta")
    except FloatingPointError:
        raise ValueError(f"CRR backward calculation exceeds numerical limits, got output={output!r}, n={n!r}") from None


def _tail(n: int, m: int, up: float, down: float, kind: OptionType) -> float:
    """Compute the binomial tail probability for the exercise region."""
    if up <= down:
        if kind is OptionType.CALL:
            return stats.binom.sf(m - 1, n, up)
        return stats.binom.cdf(m - 1, n, up)

    if kind is OptionType.CALL:
        return stats.binom.cdf(n - m, n, down)
    return stats.binom.sf(n - m, n, down)


def _european_price(S: float, K: float, r: float, sigma: float,
                    T: float, n: int, kind: OptionType, q: float) -> float:
    """Price a European option using binomial tail probabilities."""
    _, log_u, drift, up, down, _ = _crr_params(r, sigma, T, n, q)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        asset = np.exp(np.log(S) - q * T)
        strike = np.exp(np.log(K) - r * T)

    if not np.all(np.isfinite((asset, strike))) or min(asset, strike) <  _TINY:
        raise ValueError(f"Discounted prices exceed numerical limits, got asset={asset!r}, strike={strike!r}")

    if abs(S - K) <= 0.5 * K:
        lm = np.log1p((S - K) / K)
    else:
        lm = np.log(S) - np.log(K)

    if log_u == 0:
        x = lm + (r - q) * T
        if kind is OptionType.CALL:
            if x <= 0:
                return 0.0
            price = -asset * np.expm1(-x)
        else:
            if x >= 0:
                return 0.0
            price = -strike * np.expm1(x)

        if not np.isfinite(price) or price < _TINY:
            raise ValueError(f"Option price exceeds numerical limits, got {price!r}")
        return float(price)

    up_star, down_star = _asset_probs(log_u, drift, down)
    if n > 2**52:
        raise ValueError(f"n exceeds the supported binomial count range, got {n!r}")
    with np.errstate(over="ignore", divide="ignore"):
        m = int(np.clip(np.ceil((n - lm / log_u) / 2), 0, n + 1))

    pa = _tail(n, m, up_star, down_star, kind)
    pk = _tail(n, m, up, down, kind)

    if kind is OptionType.CALL:
        first, second = asset * pa, strike * pk
    else:
        first, second = strike * pk, asset * pa

    price = first - second

    if min(pa, pk) < _TINY or price <= 1e-7 * max(first, second):
        call = kind is OptionType.CALL

        k = np.arange(m, n + 1) if call else np.arange(m)
        x = lm + (2 * k - n) * log_u

        valid = x > 0 if call else x < 0
        k, x = k[valid], x[valid]

        if k.size == 0:
            return 0.0

        log_payoff = np.log(K) + np.log(-np.expm1(-np.abs(x)))
        if call:
            log_payoff += x

        if up <= down:
            weights = stats.binom.logpmf(k, n, up)
        else:
            weights = stats.binom.logpmf(n - k, n, down)

        log_price = special.logsumexp(weights + log_payoff) - r * T
        if not np.isfinite(log_price) or log_price < np.log(_TINY):
            raise ValueError(f"Option log price exceeds numerical limits, got {log_price!r}")
        with np.errstate(over="ignore", under="ignore"):
            price = float(np.exp(log_price))

    if not np.isfinite(price) or price < _TINY:
        raise ValueError(f"Option price exceeds numerical limits, got {price!r}")

    return float(price)


def _root_price(state: _State) -> float:
    """Select the pricing method for the option at the root node."""
    S, K, r, sigma, T, n, kind, style, q = state

    if T == 0:
        sign = 1.0 if kind is OptionType.CALL else -1.0
        return float(_payoff(S - K, sign))

    if style is ExerciseStyle.EUROPEAN:
        return _european_price(S, K, r, sigma, T, n, kind, q)

    return float(_lattice(*state, 0, "price")[0, 0])


def _draw_tree(spot: np.ndarray, matrix: np.ndarray,
               kind: OptionType, style: ExerciseStyle, output: str,
               figsize: Sequence[float] | None, show: bool, ax):
    """Draw the binomial tree on the specified axes."""
    if show:
        import matplotlib.pyplot as plt

    if ax is None:
        if show:
            fig, ax = plt.subplots(figsize=figsize)
        else:
            from matplotlib.figure import Figure

            fig = Figure(figsize=figsize)
            ax = fig.add_subplot(111)
    else:
        fig = ax.figure

    steps = matrix.shape[0] - 1
    name = output.capitalize()
    ax.set_title(f"Binomial Tree ({kind.value.title()} - {style.value.title()}) - {name}")

    for j in range(steps + 1):
        for i in range(j + 1):
            y = (j - 2 * i) / 2

            if j < steps:
                ax.plot([j, j + 1], [y, y + 0.5], "k-", lw=1)
                ax.plot([j, j + 1], [y, y - 0.5], "k-", lw=1)

            ax.text(j, y, f"S: {spot[i, j]:.2f}\n{name}: {matrix[i, j]:.4f}",
                    ha="center", va="center", fontsize=10, zorder=2,
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray"))

    ax.set_xlim(-0.5, steps + 0.5)
    ax.set_ylim(-steps / 2 - 0.6, steps / 2 + 0.6)
    ax.axis("off")

    if show:
        plt.show()

    return fig


def binomial_price(S: float, K: float, r: float, sigma: float,
                   T: float, n: int, *, kind: Kind = "call",
                   style: Style = "european", q: float = 0.0) -> float:
    """
    Price an option using the CRR binomial model.

    Parameters
    ----------
    S, K : float
        Current underlying price and strike price.
    r : float
        Annualized, continuously compounded risk-free rate (decimal).
    sigma : float
        Annualized volatility (decimal).
    T : float
        Time to maturity in years.
    n : int
        Number of time steps; must be a positive integer.
    kind : Kind, optional
        Option type: "call" or "put" (default is "call").
    style : Style, optional
        Exercise style: "european" or "american" (default is "european").
    q : float, optional
        Annualized continuous dividend yield (decimal); default is 0.0.

    Returns
    -------
    float
        Option price at the root node.

    Notes
    -----
    Raises an exception if extreme inputs prevent reliable numerical results.
    """
    state = _setup(S, K, r, sigma, T, n, kind, style, q)
    return _root_price(state)


def binomial_option(S: float, K: float, r: float, sigma: float,
                    T: float, n: int, *, kind: Kind = "call",
                    style: Style = "european", output: str = "price",
                    max_steps: int | None = None,
                    q: float = 0.0) -> np.ndarray:
    """
    Return a selected node matrix from the CRR binomial model.

    Parameters
    ----------
    S, K, r, sigma, T, n, kind, style, q
        See `binomial_price` for the contract parameters and their units.
    output : str, optional
        Matrix type to return:
        - "spot": underlying asset prices.
        - "payoff": intrinsic values.
        - "price": option prices.
        - "delta": node hedge ratios.
        Default is "price".
    max_steps : int or None, optional
        Last time step to retain. None returns the full tree; 0 returns
        only the root node. Does not change the pricing time steps.

    Returns
    -------
    np.ndarray
        Upper-triangular matrix of shape (keep + 1, keep + 1), where keep
        is the last retained time step. Column j is time step j; row i
        represents i down moves. Entries below the diagonal are zero.

    Notes
    -----
    At early-exercise nodes, Delta is the derivative of the payoff.
    Where a payoff derivative is required but undefined, Delta is NaN.
    Raises an exception when numerical precision is insufficient.
    Subnormal intermediate values may be rejected.
    """
    state = _setup(S, K, r, sigma, T, n, kind, style, q)
    output = _check_output(output)
    keep = _check_keep(state.n, max_steps)

    return _lattice(*state, keep, output)


def plot_binomial_tree(S: float, K: float, r: float, sigma: float,
                       T: float, n: int, *, kind: Kind = "call",
                       style: Style = "european", output: str = "price",
                       max_steps_plot: int | None = 5,
                       figsize: Sequence[float] | None = (10, 6),
                       q: float = 0.0, show: bool = True, ax=None):
    """
    Plot the nodes of a CRR binomial tree.

    Parameters
    ----------
    S, K, r, sigma, T, n, kind, style, q
        See `binomial_price` for the contract parameters and their units.
    output : str, optional
        Node quantity to plot: "spot", "payoff", "price", or "delta".
    max_steps_plot : int or None, optional
        Last time step to plot; default is 5. None plots the entire tree.
        Does not change the pricing time steps.
    figsize : sequence of float or None, optional
        Figure size in inches; default is (10, 6).
    show : bool, optional
        Whether to display the figure immediately; default is True.
    ax : matplotlib.axes.Axes or None, optional
        Axes to plot on. If None, create a new figure.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the binomial tree.
    """
    state = _setup(S, K, r, sigma, T, n, kind, style, q)
    output = _check_output(output)
    keep = _check_keep(state.n, max_steps_plot)

    spot = _lattice(*state, keep, "spot")
    matrix = spot if output == "spot" else _lattice(*state, keep, output)

    return _draw_tree(spot, matrix, state.kind, state.style, output, figsize, show, ax)


@dataclass(frozen=True, slots=True)
class BinomialModel:
    """Price a single CRR contract and cache node matrices on demand."""

    inputs: OptionInputs
    n: int = 4
    option_type: Kind = OptionType.CALL
    exercise_style: Style = ExerciseStyle.EUROPEAN

    _state: _State = field(init=False, repr=False, compare=False)
    _cache: dict[str, np.ndarray | float] = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        a = self.inputs
        if not isinstance(a, OptionInputs):
            raise TypeError(f"inputs must be OptionInputs, got {a!r}")
        if a.barrier is not None or a.barrier_type is not None or a.rebate != 0:
            raise ValueError("CRR only supports vanilla options")

        state = _setup(a.S, a.K, a.r, a.sigma, a.T, self.n, self.option_type, self.exercise_style, a.q)

        _crr_params(state.r, state.sigma, state.T, state.n, state.q)

        object.__setattr__(self, "n", state.n)
        object.__setattr__(self, "option_type", state.kind)
        object.__setattr__(self, "exercise_style", state.style)
        object.__setattr__(self, "_state", state)

    def _matrix(self, output: str,
                max_steps: int | None = None) -> np.ndarray:
        """Compute and cache node matrices on demand."""
        keep = _check_keep(self.n, max_steps)
        cached = self._cache.get(output)

        if isinstance(cached, np.ndarray) and cached.shape[0] >= keep + 1:
            return cached[:keep + 1, :keep + 1]

        tree = _lattice(*self._state, keep, output)
        self._cache[output] = tree
        return tree

    @property
    def spot_tree(self) -> np.ndarray:
        """Return the underlying asset price matrix."""
        return self._matrix("spot").copy()

    @property
    def payoff_tree(self) -> np.ndarray:
        """Return the intrinsic value matrix."""
        return self._matrix("payoff").copy()

    @property
    def price_tree(self) -> np.ndarray:
        """Return the option price matrix."""
        return self._matrix("price").copy()

    @property
    def delta_tree(self) -> np.ndarray:
        """Return the node Delta matrix."""
        return self._matrix("delta").copy()

    @property
    def spot(self) -> float:
        return self._state.S

    @property
    def payoff(self) -> float:
        sign = 1.0 if self.option_type is OptionType.CALL else -1.0
        return float(_payoff(self._state.S - self._state.K, sign))

    @property
    def price(self) -> float:
        """Compute and cache the root option price on demand."""
        if "root_price" not in self._cache:

            cached = self._cache.get("price")
            if isinstance(cached, np.ndarray):
                price = float(cached[0, 0])
            elif self.exercise_style is ExerciseStyle.AMERICAN:
                price = float(self._matrix("price", 0)[0, 0])
            else:
                price = _root_price(self._state)

            self._cache["root_price"] = price

        return float(self._cache["root_price"])

    @property
    def delta(self) -> float:
        return float(self._matrix("delta", 0)[0, 0])

    def plot(self, output: str = "price",
             max_steps_plot: int | None = 5,
             figsize: Sequence[float] | None = (10, 6),
             show: bool = True, ax=None):
        """Plot the binomial tree using cached node matrices."""
        output = _check_output(output)
        keep = _check_keep(self.n, max_steps_plot)

        spot = self._matrix("spot", keep)
        matrix = spot if output == "spot" else self._matrix(output, keep)

        return _draw_tree(spot, matrix, self.option_type, self.exercise_style, output, figsize, show, ax)

    def __str__(self) -> str:
        state = self._state
        kind, style = state.kind, state.style

        lines = [
            f"{'─' * 54}",
            f"  Binomial Tree ({kind.value.title()} - {style.value.title()})",
            f"{'─' * 54}",
            f"  Steps = {state.n:<10d} Model = CRR",
            f"{'─' * 54}",
            f"  {'Spot':22s}  {self.spot:>10.6f}",
            f"  {'Payoff':22s}  {self.payoff:>10.6f}",
            f"  {'Price':22s}  {self.price:>10.6f}",
            f"  {'Delta':22s}  {self.delta:>10.6f}",
            f"{'─' * 54}"]
        return "\n".join(lines)


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=110)

    for name in _OUTPUT:
        print(f"\n--- {name.title()} (Matrix) ---")
        print(binomial_option(100, 100, 0.05, 0.2, 1, 4, output=name))

    my_inputs = OptionInputs(S=100, K=100, T=1, r=0.05, sigma=0.2)
    model = BinomialModel(inputs=my_inputs, n=4)
    print(model)
    model.plot()
