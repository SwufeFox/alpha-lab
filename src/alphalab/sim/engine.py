"""BRAIN-style simulation of one FASTEXPR expression on the local FeatureStore.

Steps 4-12 run as numpy operations on the aligned sessions × sec_id matrix (the store's window columns):

 1. Load the referenced fields for [start - 300 sessions, end], clipped at the first calendar session, with
    ``conv.price_adjustment`` (back-adjusted levels are as of the store's last session: a look-ahead in levels,
    as in BRAIN); ``vwap`` is read from ``_vwap_all`` when ``conv.vwap_source == "all"``.
 2. Shift every input by ``settings.delay`` sessions (rows). The neutralization group field is an input too and is
    shifted; the universe mask is not (membership on a session is already point-in-time for that session).
 3. Evaluate ``prepare(expr)`` with the DSL. VECTOR fields contain a list per cell and may appear only as the whole
    first positional argument of ``vec_avg`` or ``vec_sum``. With pasteurization ON and ``conv.pasteurize_inputs``,
    scope "inputs" nulls non-group inputs outside the row's members after the shift. Scope "operators" leaves
    inputs intact so time-series operators can read pre-entry history, while ``MASKED_OPERATORS`` receive values
    only for members on each row. Scalar numeric and boolean results broadcast to universe members.
 4. +-inf -> null.
 5. Universe mask, always applied: null outside ``universe_override`` or else ``settings.universe``, so positions
    exist only in universe members (also with pasteurization OFF and in sub-universe runs). A file-backed universe
    must have been built under ``conv.universe_rule`` (its meta's rule), else ``ValueError``.
 6. Linear decay ``n = settings.decay > 0`` at ``conv.decay_stage``: weights n, n-1, ..., 1 over today and the
    previous n-1 values, renormalised over the non-null ones; a null today stays null (no carried position).
    Stages: "before_neutralize" (on the alpha), "after_neutralize", "after_scale" (on the booksize-scaled
    weights, which are then scaled again).
 7. Neutralize: MARKET subtracts the row mean of non-null values; SECTOR/INDUSTRY/SUBINDUSTRY subtract the group
    mean using the group field (a null group code -> null); NONE does nothing.
    Both early truncation modes scale and clip before neutralization, preserving nulls. ``clip_once_pre_neutralize``
    requires ``decay_stage == "before_neutralize"``. ``clip_before_neutralize`` supports all decay stages.
 8. Scale each row to sum|w| = booksize; an all-null or all-zero row gets weights 0. Null -> weight 0 from here
    on (nanHandling OFF).
 9. Truncate at cap = truncation × booksize (truncation <= 0: off). "clip_rescale_iter" clips and rescales to
    booksize until max|w| <= cap + 1e-9, at most 50 times; when the cap cannot be met (fewer than 1/truncation
    names) the row is left clipped (max|w| <= cap) with sum|w| < booksize. "clip_once" clips without rescaling.
    Both early truncation modes skip this later clip. Neutralization and book scaling can lift weights above cap.
10. pnl_t = sum_i w_{t-pnl_lag,i} · returns_{t,i}, ``returns`` unshifted and unadjusted, null and +-inf returns -> 0.
    ``execution == "vwap"`` requires ``pnl_lag == 1`` and adds the mark-to-close PnL on today's target changes,
    ``(w_t - w_{t-1}) · (raw_close_t / raw_vwap_t - 1)``. Invalid prices contribute zero intraday PnL.
    ``execution_price == "vwap"`` uses ``w[t-lag-1]`` for the total return and ``w[t-lag] - w[t-lag-1]`` for the
    trade at the current session's raw VWAP. Invalid prices contribute zero intraday PnL on that name, retaining
    the total return on incoming holdings, including return-only delisting rows. An unusable price feed raises.
11. Turnover is the dollar change in targets, starting flat at startDate. Under ``execution == "vwap"`` it is the
    dollar change in the held book (targets lagged one session), also starting flat at startDate.
12. Trim to [startDate, endDate] and drop ``conv.excluded_windows`` (inclusive): rows removed, PnL not carried.
13. ``pnl_extended`` = ``pnl`` plus the first calendar session after endDate (BRAIN's overall IS stats include
    it), unless that session is excluded, the calendar ends at endDate, or the session is after ``read_until``.
    It includes the VWAP fill term only for ``execution_price == "vwap"``. With ``pnl_lag == 0`` the next session
    uses targets from a second pass.
    In-window inputs are loaded through endDate. Back-adjustment uses the store's last calendar session as its
    anchor, limited by ``read_until`` when supplied, so varying endDate alone leaves in-window levels unchanged.

unitHandling is not checked (warn-only in the spec); nanHandling ON is not implemented.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import polars as pl
from numba import njit, prange

from alphalab.dsl import Alpha, Scalar, operators
from alphalab.dsl.parser import _evaluate
from alphalab.sim.expr import prepare, variable_names, vector_misuse
from alphalab.sim.settings import Conventions, SimSettings
from alphalab.sim.store import FeatureStore

WARMUP_SESSIONS = 300
MAX_TRUNCATION_ITER = 50
CAP_TOL = 1e-9
GROUP_FIELDS = {"SECTOR": "sector", "INDUSTRY": "industry", "SUBINDUSTRY": "subindustry"}
# group-code fields (features_pv1 GROUPS + exchange + CONSTANTS): never pasteurized as inputs
GROUP_INPUTS = frozenset({"sector", "industry", "subindustry", "exchange", "market", "country", "currency"})
NEUTRALIZATIONS = ("NONE", "MARKET", *GROUP_FIELDS)
DECAY_STAGES = ("before_neutralize", "after_neutralize", "after_scale")
TRUNCATION_MODES = ("clip_rescale_iter", "clip_once", "clip_before_neutralize", "clip_once_pre_neutralize")
VWAP_SOURCES = ("rth", "all")
EXECUTIONS = ("close", "vwap")
PASTEURIZE_SCOPES = ("inputs", "operators")
# operators whose first argument is masked to each row's universe members under pasteurize_scope "operators"
MASKED_OPERATORS = frozenset({
    "rank", "zscore", "scale", "normalize", "quantile", "winsorize", "bucket",
    "group_neutralize", "group_zscore", "group_scale", "group_rank", "group_mean", "group_backfill",
})


def _member_ops(member: pl.DataFrame) -> SimpleNamespace:
    """The DSL operator namespace with ``MASKED_OPERATORS`` seeing only each row's universe members.

    Built once per evaluation with stable function objects: the DSL evaluator registers the namespace's callables
    to know which calls take DataFrames.
    """

    def masked(f):
        def g(x, *args, **kwargs):
            if isinstance(x, pl.DataFrame) and x.height == member.height:
                x = _mask(x, member)
            return f(x, *args, **kwargs)

        return g

    ns = {n: getattr(operators, n) for n in operators.__all__}
    return SimpleNamespace(**{n: masked(f) if n in MASKED_OPERATORS else f for n, f in ns.items()})


@dataclass(frozen=True, eq=False)
class SimResult:
    """Daily series over [startDate, endDate] minus the excluded windows, all aligned with ``dates``."""

    dates: list[date]
    weights: pl.DataFrame  # date + str(sec_id) columns, dollars; 0.0 where there is no position
    pnl: pl.DataFrame  # date, pnl (daily dollars, not cumulative)
    pnl_extended: pl.DataFrame  # pnl plus the first session after endDate, when the calendar has it
    traded: pl.Series  # dollars traded
    long_count: pl.Series
    short_count: pl.Series
    settings: SimSettings
    conventions: Conventions
    max_abs_weight: float | None = None  # max(|w|) in dollars across kept days and instruments


@dataclass(frozen=True, eq=False)
class _Simulation:
    dates: np.ndarray
    pnl: np.ndarray
    extended_dates: np.ndarray
    pnl_extended: np.ndarray
    traded: np.ndarray
    cols: list[str]
    targets: np.ndarray
    keep: np.ndarray
    long_count: np.ndarray | None = None
    short_count: np.ndarray | None = None
    max_abs_weight: float | None = None


def _validate(s: SimSettings, c: Conventions) -> None:
    for name, val, ok in [
        ("neutralization", s.neutralization, NEUTRALIZATIONS),
        ("pasteurization", s.pasteurization, ("ON", "OFF")),
        ("decay_stage", c.decay_stage, DECAY_STAGES),
        ("truncation_mode", c.truncation_mode, TRUNCATION_MODES),
        ("vwap_source", c.vwap_source, VWAP_SOURCES),
        ("execution", c.execution, EXECUTIONS),
        ("execution_price", c.execution_price, EXECUTIONS),
        ("pasteurize_scope", c.pasteurize_scope, PASTEURIZE_SCOPES),
        ("region", s.region, ("USA",)),
    ]:
        if val not in ok:
            raise ValueError(f"{name} must be one of {ok}, got {val!r}")
    if s.nanHandling != "OFF":
        raise NotImplementedError(f"nanHandling {s.nanHandling!r} is not implemented (OFF only)")
    if min(s.delay, s.decay, c.pnl_lag) < 0:
        raise ValueError("delay, decay and pnl_lag must be >= 0")
    if c.execution == c.execution_price == "vwap":
        raise ValueError("invalid conventions: execution and execution_price cannot both be 'vwap'")
    if c.execution == "vwap" and c.pnl_lag != 1:
        raise ValueError("execution 'vwap' needs pnl_lag 1 (a row's weights are traded on that row's session)")
    if c.truncation_mode == "clip_once_pre_neutralize" and c.decay_stage != "before_neutralize":
        raise ValueError("truncation_mode 'clip_once_pre_neutralize' needs decay_stage 'before_neutralize'")


def _shift(df: pl.DataFrame, n: int) -> pl.DataFrame:
    return df if n == 0 else df.select(pl.col("date"), pl.exclude("date").shift(n))


def _mask(df: pl.DataFrame, member: pl.DataFrame, shift: int = 0) -> pl.DataFrame:
    """Shift each input and mask it against membership on the destination session."""
    dates, *values = _shift(df, shift).get_columns()
    dtype = values[0].dtype if values else None
    null = pl.Series([None], dtype=dtype if isinstance(dtype, pl.List) else None)
    return pl.DataFrame([dates, *(v.zip_with(m, null) for v, m in zip(values, member.get_columns()[1:], strict=True))])


def _matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    """Fresh writable float64 sessions × cols array (null -> NaN); never a view of a cached store frame."""
    data = df[cols]
    if any(dtype != pl.Float64 for dtype in data.dtypes):
        data = data.cast(pl.Float64)
    return data.to_numpy(order="c", writable=True)


def _finite_or_zero(a: np.ndarray) -> np.ndarray:
    """Null, NaN and +-inf -> 0 (a non-finite return earns nothing)."""
    invalid = ~np.isfinite(a)
    if invalid.any():
        if not a.flags.writeable:
            a = a.copy(order="C")
        a[invalid] = 0.0
    return a


def _vwap_trade_returns(close: np.ndarray, vwap: np.ndarray) -> np.ndarray:
    """Raw fill-to-close returns for trades with positive, finite prices."""
    valid = np.isfinite(close) & (close > 0) & np.isfinite(vwap) & (vwap > 0)
    trade_ret = np.ones(close.shape, dtype=np.float64)
    with np.errstate(over="ignore"):
        np.divide(close, vwap, out=trade_ret, where=valid)
    trade_ret -= 1.0
    return _finite_or_zero(trade_ret)


def _vwap_pnl(
    incoming: np.ndarray, target: np.ndarray, ret: np.ndarray, close: np.ndarray, vwap: np.ndarray,
) -> np.ndarray:
    """Dollar PnL at close, with each signed trade sized in dollars at its fill."""
    trade_ret = _vwap_trade_returns(close, vwap)
    return np.einsum("ij,ij->i", incoming, ret) + np.einsum("ij,ij->i", target - incoming, trade_ret)


@njit(cache=True, inline="always")
def _resync_decay_col(a: np.ndarray, t: int, n: int, j: int) -> tuple[float, float, float, float, float]:  # pragma: no cover
    """Recompute exact linear-decay window sums at (t, j) with Neumaier compensation."""
    start = t - n + 1
    if start < 0:
        start = 0
    rn, rn_c = 0.0, 0.0
    wv, wv_c = 0.0, 0.0
    rd = 0.0
    wo = 0.0
    max_abs = 0.0
    for s in range(start, t + 1):
        val = a[s, j]
        if not np.isnan(val):
            w = float(n - (t - s))
            av = abs(val)
            if av > max_abs:
                max_abs = av
            wval = w * val
            upd = rn + wval
            if abs(rn) >= abs(wval):
                rn_c += (rn - upd) + wval
            else:
                rn_c += (wval - upd) + rn
            rn = upd
            supd = wv + val
            if abs(wv) >= abs(val):
                wv_c += (wv - supd) + val
            else:
                wv_c += (val - supd) + wv
            wv = supd
            rd += w
            wo += 1.0
    return rn + rn_c, rd, wv + wv_c, wo, max_abs


@njit(parallel=True, cache=True, nogil=True)
def _decay_kernel(a: np.ndarray, n: int) -> np.ndarray:  # pragma: no cover
    t_len, n_cols = a.shape
    out = np.empty((t_len, n_cols), dtype=np.float64)
    tile = 64
    n_tiles = (n_cols + tile - 1) // tile
    fn = float(n)
    resync_interval = max(n * 4, 64)
    for ti in prange(n_tiles):
        c0 = ti * tile
        c1 = c0 + tile
        if c1 > n_cols:
            c1 = n_cols
        width = c1 - c0
        run_num = np.zeros(width, dtype=np.float64)
        run_den = np.zeros(width, dtype=np.float64)
        win_v = np.zeros(width, dtype=np.float64)
        win_ok = np.zeros(width, dtype=np.float64)
        inf_cnt = np.zeros(width, dtype=np.int64)
        had_inf = np.zeros(width, dtype=np.bool_)
        max_abs = np.zeros(width, dtype=np.float64)
        steps = np.zeros(width, dtype=np.int64)
        for t in range(t_len):
            has_old = t >= n
            old_t = t - n
            for k in range(width):
                j = c0 + k
                rn = run_num[k] - win_v[k]
                rd = run_den[k] - win_ok[k]
                wv = win_v[k]
                wo = win_ok[k]
                ic = inf_cnt[k]
                hi = had_inf[k]
                ma = max_abs[k]
                st = steps[k] + 1
                need_resync = False
                if has_old:
                    old = a[old_t, j]
                    if np.isinf(old):
                        ic -= 1
                        wo -= 1.0
                    elif not np.isnan(old):
                        wv -= old
                        wo -= 1.0
                        if abs(old) > 0.0 and abs(wv) * 1e4 < ma:
                            need_resync = True
                if wo == 0.0:
                    rn = 0.0
                    rd = 0.0
                    wv = 0.0
                    ic = 0
                    hi = False
                    ma = 0.0
                    st = 0
                val = a[t, j]
                if np.isinf(val):
                    ic += 1
                    hi = True
                    wo += 1.0
                    rd += fn
                elif not np.isnan(val):
                    av = abs(val)
                    if av > ma:
                        ma = av
                    rn += fn * val
                    rd += fn
                    wv += val
                    wo += 1.0
                if ic > 0:
                    if np.isnan(val):
                        out[t, j] = np.nan
                    else:
                        start = t - n + 1
                        if start < 0:
                            start = 0
                        num_direct = 0.0
                        den_direct = 0.0
                        for s in range(start, t + 1):
                            sv = a[s, j]
                            if not np.isnan(sv):
                                w = float(n - (t - s))
                                num_direct += w * sv
                                den_direct += w
                        out[t, j] = num_direct / den_direct
                elif not np.isnan(val):
                    if hi or need_resync or st >= resync_interval:
                        rn, rd, wv, wo, ma = _resync_decay_col(a, t, n, j)
                        hi = False
                        st = 0
                    out[t, j] = rn / rd
                else:
                    if hi or need_resync or st >= resync_interval:
                        rn, rd, wv, wo, ma = _resync_decay_col(a, t, n, j)
                        hi = False
                        st = 0
                    out[t, j] = np.nan
                run_num[k] = rn
                run_den[k] = rd
                win_v[k] = wv
                win_ok[k] = wo
                inf_cnt[k] = ic
                had_inf[k] = hi
                max_abs[k] = ma
                steps[k] = st
    return out


def _decay(a: np.ndarray, n: int) -> np.ndarray:
    if n <= 0:
        return a
    if n > (1 << 62):
        raise ValueError("decay window is too large")
    arr = np.ascontiguousarray(a, dtype=np.float64)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.empty_like(arr)
    if n == 1:
        return np.array(arr, dtype=np.float64, order="C", copy=True)
    return _decay_kernel(arr, int(n))


def _group_codes(
    store: FeatureStore, group: str, delay: int, lo: date, hi: date, cols: list[str],
) -> tuple[np.ndarray, int]:
    """Encode the shifted neutralization group frame once into dense int32 codes (-1 for null) and group count."""

    def encode() -> tuple[np.ndarray, int]:
        raw = store.matrix(group, lo, hi, cols)
        codes = np.full(raw.shape, -1, dtype=np.int32)
        n_groups = 0
        if delay < raw.shape[0]:
            src = raw if delay == 0 else raw[:-delay]
            valid = ~np.isnan(src)
            if valid.any():
                uniq, inv = np.unique(src[valid], return_inverse=True)
                target = codes if delay == 0 else codes[delay:]
                target[valid] = inv.astype(np.int32, copy=False)
                n_groups = len(uniq)
        codes.setflags(write=False)
        return codes, n_groups

    return store.derived(("group_codes", group, delay, lo, hi), encode)


@njit(parallel=True, cache=True, nogil=True)
def _neutralize_market_kernel(a: np.ndarray) -> np.ndarray:  # pragma: no cover
    n_rows, n_cols = a.shape
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    for i in prange(n_rows):
        total = 0.0
        cnt = 0
        for j in range(n_cols):
            val = a[i, j]
            if not np.isnan(val):
                total += val
                cnt += 1
        if cnt == 0:
            for j in range(n_cols):
                out[i, j] = np.nan
        else:
            mean = total / cnt
            for j in range(n_cols):
                out[i, j] = a[i, j] - mean
    return out


@njit(parallel=True, cache=True, nogil=True)
def _neutralize_group_kernel(a: np.ndarray, codes: np.ndarray, n_groups: int) -> np.ndarray:  # pragma: no cover
    n_rows, n_cols = a.shape
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    chunk_size = 64
    n_chunks = (n_rows + chunk_size - 1) // chunk_size
    for chunk in prange(n_chunks):
        start = chunk * chunk_size
        end = start + chunk_size
        if end > n_rows:
            end = n_rows
        g_sum = np.zeros(n_groups, dtype=np.float64)
        g_cnt = np.zeros(n_groups, dtype=np.int64)
        for i in range(start, end):
            for j in range(n_cols):
                g = codes[i, j]
                if 0 <= g < n_groups:
                    val = a[i, j]
                    if not np.isnan(val):
                        g_sum[g] += val
                        g_cnt[g] += 1
            for g in range(n_groups):
                c = g_cnt[g]
                if c > 0:
                    g_sum[g] /= c
            for j in range(n_cols):
                g = codes[i, j]
                if 0 <= g < n_groups:
                    val = a[i, j]
                    if not np.isnan(val):
                        out[i, j] = val - g_sum[g]
                    else:
                        out[i, j] = np.nan
                else:
                    out[i, j] = np.nan
            if n_groups <= n_cols:
                for g in range(n_groups):
                    g_sum[g] = 0.0
                    g_cnt[g] = 0
            else:
                for j in range(n_cols):
                    g = codes[i, j]
                    if 0 <= g < n_groups:
                        g_sum[g] = 0.0
                        g_cnt[g] = 0
    return out


def _neutralize(a: np.ndarray, groups: tuple[np.ndarray, int] | None) -> np.ndarray:
    """Subtract the mean of the non-null values of each row, or of each (row, group) when ``groups`` is given.

    Row sums are accumulated sequentially in column order inside parallel Numba kernels.
    """
    arr = np.ascontiguousarray(a, dtype=np.float64)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.empty_like(arr)
    if groups is None:
        return _neutralize_market_kernel(arr)
    codes, n_groups = groups
    if n_groups <= 0:
        return np.full(arr.shape, np.nan, dtype=np.float64)
    codes_c = np.ascontiguousarray(codes, dtype=np.int32)
    if codes_c.shape != arr.shape:
        raise ValueError(f"group codes shape {codes_c.shape} does not match signal shape {arr.shape}")
    return _neutralize_group_kernel(arr, codes_c, int(n_groups))


@njit(parallel=True, cache=True, nogil=True)
def _scale_kernel(a: np.ndarray, booksize: float, zero_nan: bool) -> np.ndarray:  # pragma: no cover
    n_rows, n_cols = a.shape
    out = np.empty((n_rows, n_cols), dtype=np.float64)
    for i in prange(n_rows):
        gross = 0.0
        for j in range(n_cols):
            val = a[i, j]
            if not np.isnan(val):
                gross += abs(val)
        if gross > 0.0:
            factor = booksize / gross
            if zero_nan:
                for j in range(n_cols):
                    val = a[i, j]
                    out[i, j] = 0.0 if np.isnan(val) else val * factor
            else:
                for j in range(n_cols):
                    out[i, j] = a[i, j] * factor
        elif zero_nan:
            for j in range(n_cols):
                out[i, j] = 0.0
        else:
            for j in range(n_cols):
                val = a[i, j]
                out[i, j] = np.nan if np.isnan(val) else 0.0
    return out


def _scale(a: np.ndarray, booksize: float, *, zero_nan: bool = False) -> np.ndarray:
    arr = np.ascontiguousarray(a, dtype=np.float64)
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        return np.empty_like(arr)
    return _scale_kernel(arr, float(booksize), bool(zero_nan))


@njit(parallel=True, cache=True, nogil=True)
def _truncate_kernel(
    w: np.ndarray, cap: float, booksize: float, clip_once: bool, max_iter: int, cap_tol: float,
) -> None:  # pragma: no cover
    n_rows, n_cols = w.shape
    neg_cap = -cap
    if clip_once:
        for i in prange(n_rows):
            for j in range(n_cols):
                v = w[i, j]
                if v > cap:
                    w[i, j] = cap
                elif v < neg_cap:
                    w[i, j] = neg_cap
        return

    limit = cap + cap_tol
    for i in prange(n_rows):
        row_max = 0.0
        for j in range(n_cols):
            av = abs(w[i, j])
            if av > row_max:
                row_max = av
        if row_max <= limit:
            continue

        converged = False
        for _ in range(max_iter):
            gross = 0.0
            for j in range(n_cols):
                v = w[i, j]
                if v > cap:
                    v = cap
                    w[i, j] = cap
                elif v < neg_cap:
                    v = neg_cap
                    w[i, j] = neg_cap
                gross += abs(v)
            scale = booksize / gross
            row_max = 0.0
            for j in range(n_cols):
                v = w[i, j] * scale
                w[i, j] = v
                av = abs(v)
                if av > row_max:
                    row_max = av
            if row_max <= limit:
                converged = True
                break

        if not converged:
            for j in range(n_cols):
                v = w[i, j]
                if v > cap:
                    w[i, j] = cap
                elif v < neg_cap:
                    w[i, j] = neg_cap


def _truncate(w: np.ndarray, cap: float, booksize: float, mode: str) -> np.ndarray:
    """Cap |w| in place (NaNs are preserved under ``clip_once``; iterative mode expects no NaNs); see module docstring step 9."""
    if cap <= 0 or w.shape[0] == 0 or w.shape[1] == 0:
        return w
    if not w.flags.c_contiguous or w.dtype != np.float64:
        w = np.ascontiguousarray(w, dtype=np.float64)
    _truncate_kernel(w, float(cap), float(booksize), mode == "clip_once", MAX_TRUNCATION_ITER, CAP_TOL)
    return w


_BOOK_ROWS = 256  # rows per block in _book


def _blocks(n: int, size: int) -> list[tuple[int, int]]:
    """[a, b) row ranges of ``size`` rows covering ``n`` rows; a lone last row is added to the range before it, so
    a range has one row only when ``n`` is 1."""
    out = [(a, min(a + size, n)) for a in range(0, n, size)]
    if len(out) > 1 and out[-1][1] - out[-1][0] == 1:
        out[-2:] = [(out[-2][0], n)]
    return out


@njit(parallel=True, cache=True, nogil=True)
def _book_kernel(
    w: np.ndarray,
    ret: np.ndarray,
    fill: np.ndarray,
    has_fill: bool,
    return_lag: int,
    fill_lag: int,
    turnover_lag: int,
    first: int,
    keep: np.ndarray,
    compute_stats: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:  # pragma: no cover
    n, k = w.shape
    pnl = np.zeros(n, dtype=np.float64)
    fill_pnl = np.zeros(n, dtype=np.float64)
    raw_traded = np.empty(n, dtype=np.float64)
    row_long = np.zeros(n, dtype=np.int64)
    row_short = np.zeros(n, dtype=np.int64)
    row_max_abs = np.zeros(n, dtype=np.float64)
    initial = first - turnover_lag

    for i in prange(n):
        r_row = i + return_lag
        has_ret = r_row < n
        f_row = i + fill_lag
        has_f = has_fill and f_row < n
        do_stats = compute_stats and keep[i]

        r_acc = 0.0
        f_acc = 0.0
        t_acc = 0.0
        lc = 0
        sc = 0
        rmax = 0.0

        if i == 0:
            for j in range(k):
                wi = w[0, j]
                if has_ret:
                    r_acc += wi * ret[r_row, j]
                if has_f:
                    f_acc += wi * fill[f_row, j]
                aw = abs(wi)
                t_acc += aw
                if do_stats:
                    if wi > 0.0:
                        lc += 1
                    elif wi < 0.0:
                        sc += 1
                    if aw > rmax:
                        rmax = aw
        elif i != initial and has_ret and has_f and do_stats:
            for j in range(k):
                wi = w[i, j]
                diff = wi - w[i - 1, j]
                r_acc += wi * ret[r_row, j]
                f_acc += diff * fill[f_row, j]
                t_acc += abs(diff)
                if wi > 0.0:
                    lc += 1
                elif wi < 0.0:
                    sc += 1
                aw = abs(wi)
                if aw > rmax:
                    rmax = aw
        elif i != initial and has_ret and not has_fill and do_stats:
            for j in range(k):
                wi = w[i, j]
                diff = wi - w[i - 1, j]
                r_acc += wi * ret[r_row, j]
                t_acc += abs(diff)
                if wi > 0.0:
                    lc += 1
                elif wi < 0.0:
                    sc += 1
                aw = abs(wi)
                if aw > rmax:
                    rmax = aw
        else:
            is_init = i == initial
            for j in range(k):
                wi = w[i, j]
                diff = wi - w[i - 1, j]
                if has_ret:
                    r_acc += wi * ret[r_row, j]
                if has_f:
                    f_acc += diff * fill[f_row, j]
                if is_init:
                    t_acc += abs(wi)
                else:
                    t_acc += abs(diff)
                if do_stats:
                    if wi > 0.0:
                        lc += 1
                    elif wi < 0.0:
                        sc += 1
                    aw = abs(wi)
                    if aw > rmax:
                        rmax = aw

        if has_ret:
            pnl[r_row] = r_acc
        if has_f:
            fill_pnl[f_row] = f_acc
        raw_traded[i] = t_acc
        if do_stats:
            row_long[i] = lc
            row_short[i] = sc
            row_max_abs[i] = rmax

    if has_fill:
        for i in range(fill_lag, n):
            pnl[i] += fill_pnl[i]

    if turnover_lag > 0:
        traded = np.zeros(n, dtype=np.float64)
        start_t = first if first > turnover_lag else turnover_lag
        if start_t < n:
            for i in range(start_t, n):
                traded[i] = raw_traded[i - turnover_lag]
    else:
        traded = raw_traded
        zero_end = first if first < n else n
        if zero_end > 0:
            for i in range(zero_end):
                traded[i] = 0.0

    max_abs = 0.0
    if compute_stats:
        for i in range(n):
            if keep[i]:
                v = row_max_abs[i]
                if v > max_abs:
                    max_abs = v

    return pnl, traded, row_long, row_short, max_abs


def _book(
    w: np.ndarray,
    ret: np.ndarray,
    fill: np.ndarray | None,
    lag: int,
    first: int,
    *,
    lagged_vwap: bool = False,
    keep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute PnL, turnover, and optional kept-row summary stats in one parallel Numba pass.

    A lagged fill earns the incoming book's return, then trades to the lagged target. A target-day
    fill trades today and charges turnover on the held book. Other modes charge turnover on targets.
    The first scored book starts flat for turnover only.
    """
    n, k = w.shape
    if n == 0 or k == 0:
        pnl = np.zeros(n, dtype=np.float64)
        traded = np.zeros(n, dtype=np.float64)
        if keep is None:
            return pnl, traded
        n_kept = int(np.count_nonzero(keep)) if n > 0 else 0
        return pnl, traded, np.zeros(n_kept, dtype=np.int64), np.zeros(n_kept, dtype=np.int64), 0.0

    return_lag = lag + int(lagged_vwap)
    fill_lag = lag if lagged_vwap else 0
    turnover_lag = lag if fill is not None and not lagged_vwap else 0
    w_c = np.ascontiguousarray(w, dtype=np.float64)
    ret_c = np.ascontiguousarray(ret[:n], dtype=np.float64)
    has_fill = fill is not None
    fill_c = np.ascontiguousarray(fill, dtype=np.float64) if has_fill else np.empty((0, 0), dtype=np.float64)
    if keep is None:
        keep_c = np.empty(0, dtype=np.bool_)
        compute_stats = False
    else:
        keep_c = np.ascontiguousarray(keep, dtype=np.bool_)
        compute_stats = bool(keep_c.any())

    pnl, traded, row_long, row_short, max_abs = _book_kernel(
        w_c, ret_c, fill_c, has_fill, return_lag, fill_lag, turnover_lag, first, keep_c, compute_stats,
    )
    if keep is None:
        return pnl, traded
    if not compute_stats:
        return pnl, traded, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), 0.0
    return pnl, traded, row_long[keep_c], row_short[keep_c], float(max_abs)


def _kept(days: np.ndarray, start: date, windows: tuple[tuple[str, str], ...]) -> np.ndarray:
    ok = days >= np.datetime64(start, "D")
    for a0, b0 in windows:
        ok &= ~((days >= np.datetime64(a0, "D")) & (days <= np.datetime64(b0, "D")))
    return ok


def _signal(
    expr: str, settings: SimSettings, store: FeatureStore, conv: Conventions, universe: str, lo: date, hi: date,
    inspect_output: Callable[[str, pl.DataFrame, pl.DataFrame], None] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Evaluate the expression and mask positions to the universe before portfolio processing."""
    rows, delay = len(store.sessions(lo, hi)), settings.delay
    cols = store.columns(lo, hi)
    member = store.universe(universe, lo, hi, rule=conv.universe_rule)
    pasteurize = settings.pasteurization == "ON" and conv.pasteurize_inputs
    mask_inputs = pasteurize and conv.pasteurize_scope == "inputs"
    ops = _member_ops(member) if pasteurize and conv.pasteurize_scope == "operators" else operators

    known = store.fields()
    if "_vwap_all" in known:
        known.add("vwap")
    reads = variable_names(expr)
    sources = {name: "_vwap_all" if name == "vwap" and conv.vwap_source == "all" else name
               for name in sorted(reads & known)}
    vectors = {name for name, src in sources.items() if store.kind(src, lo, hi) == "VECTOR"}
    if vectors and (bad := vector_misuse(expr, vectors)) is not None:
        raise ValueError(f"VECTOR field {bad} must be wrapped in vec_avg or vec_sum")

    def field(name: str) -> pl.DataFrame:
        src = sources[name]
        masked = mask_inputs and name not in GROUP_INPUTS

        def load() -> pl.DataFrame:
            raw = (store.load_vector(src, lo, hi) if name in vectors
                   else store.load(src, lo, hi, adjust=conv.price_adjustment))
            return _mask(raw, member, delay) if masked else _shift(raw, delay)

        if inspect_output is not None or (not delay and not masked):
            return load()
        key = (src, lo, hi, conv.price_adjustment, delay, universe if masked else None)
        return store._inputs.lookup(key, load)

    def observe_assignment(name: str, value: object) -> None:
        frame = value.data if isinstance(value, Alpha) else value
        if (inspect_output is not None and isinstance(frame, pl.DataFrame)
                and frame.shape == member.shape and frame.columns == member.columns):
            inspect_output(name, frame, member)

    def broadcast(value: Scalar) -> pl.DataFrame:
        scalar = pl.lit(float(value))
        return member.select("date", *(pl.when(pl.col(c)).then(scalar).alias(c) for c in cols))

    out = _evaluate(
        prepare(expr), {name: field(name) for name in sources}, ops=ops, broadcast_scalar=broadcast,
        inspect_assignment=observe_assignment if inspect_output is not None else None,
    ).data
    if out.height != rows or out.columns[1:] != cols:
        raise ValueError(f"expression output {out.shape} is not aligned with the store window ({rows} rows)")
    if inspect_output is not None:
        inspect_output("Expression output", out, member)
    a = _matrix(out, cols)
    a[~np.isfinite(a)] = np.nan
    a[~member[cols].to_numpy()] = np.nan  # positions only in universe members, whatever pasteurization
    return cols, a


def _position_targets(
    a: np.ndarray, settings: SimSettings, store: FeatureStore, conv: Conventions, lo: date, hi: date,
    cols: list[str], *, post_truncate: bool = True,
) -> np.ndarray:
    """Compute writable dollar positions while keeping the input signal reusable."""
    book, delay = conv.booksize, settings.delay

    n, stage, neut = settings.decay, conv.decay_stage, settings.neutralization
    if stage == "before_neutralize":
        a = _decay(a, n)
    cap = settings.truncation * book
    mode = conv.truncation_mode
    early_clip = mode in ("clip_before_neutralize", "clip_once_pre_neutralize")
    if mode == "clip_once_pre_neutralize" or (early_clip and cap > 0):
        a = _scale(a, book)
        if cap > 0:
            a = _truncate(a, cap, book, "clip_once")
    if neut != "NONE":
        group = GROUP_FIELDS.get(neut)
        a = _neutralize(a, _group_codes(store, group, delay, lo, hi, cols) if group else None)
    if stage == "after_neutralize":
        a = _decay(a, n)
    if stage == "after_scale" and n > 0:
        w = _scale(_decay(_scale(a, book), n), book, zero_nan=True)
    else:
        w = _scale(a, book, zero_nan=True)
    return _truncate(w, cap, book, conv.truncation_mode) if post_truncate and not early_clip else w


def simulate(
    expr: str,
    settings: SimSettings,
    store: FeatureStore,
    conv: Conventions | None = None,
    universe_override: str | None = None,
    read_until: date | None = None,
    *,
    inspect_output: Callable[[str, pl.DataFrame, pl.DataFrame], None] | None = None,
    include_next_session: bool = True,
    keep_weights: bool = True,
    signal_cache: dict[tuple, tuple[list[str], np.ndarray]] | None = None,
) -> SimResult:
    """Simulate ``expr`` (BRAIN FASTEXPR) under ``settings``; the steps are in the module docstring.

    ``conv`` defaults to ``Conventions.load()`` (configs/sim_conventions.yaml). ``universe_override`` replaces
    ``settings.universe`` for both universe masks (sub-universe runs).
    ``inspect_output`` can sample aligned DSL assignments and the final output before portfolio processing.
    Set ``include_next_session`` to false when the local returns end with the requested window.
    Set ``read_until`` to cap preview and back-adjustment reads at that date. EndDate must be on or before it.
    With ``keep_weights=False`` the result keeps just dates in ``weights``. PnL, turnover, position
    counts, and ``max_abs_weight`` remain available for checks.
    When ``signal_cache`` is supplied (and ``inspect_output`` is ``None``), evaluated signals are cached
    read-only and reused across variants that share expression, universe, window, and signal-affecting settings.
    """
    conv = Conventions.load() if conv is None else conv
    if read_until is not None:
        end = date.fromisoformat(settings.endDate)
        if end > read_until:
            raise ValueError(f"endDate {end} is after read_until {read_until}")
        if conv.price_adjustment == "backadjusted":
            store = store.as_of(read_until)
    universe = universe_override or settings.universe

    def weights(c: Conventions, lo: date, hi: date) -> tuple[list[str], np.ndarray]:
        if signal_cache is not None and inspect_output is None:
            key = (
                expr, settings.delay, settings.pasteurization, universe, lo, hi,
                c.price_adjustment, c.vwap_source, c.pasteurize_inputs, c.pasteurize_scope, c.universe_rule,
            )
            cached = signal_cache.get(key)
            if cached is None:
                cols, signal = _signal(expr, settings, store, c, universe, lo, hi, inspect_output)
                signal.setflags(write=False)
                signal_cache[key] = (cols, signal)
            else:
                cols, signal = cached
        else:
            cols, signal = _signal(expr, settings, store, c, universe, lo, hi, inspect_output)
        return cols, _position_targets(signal, settings, store, c, lo, hi, cols)

    sim = _simulate(settings, store, conv, include_next_session, weights, read_until=read_until, with_stats=True)
    days = pl.Series("date", sim.dates)
    if keep_weights:
        idx = np.flatnonzero(sim.keep)
        if idx.size == 0 or sim.targets.shape[1] == 0:
            result_weights = pl.DataFrame(
                np.empty((idx.size, sim.targets.shape[1]), dtype=np.float64),
                schema=sim.cols,
                orient="row",
            ).insert_column(0, days)
        elif idx[-1] - idx[0] + 1 == idx.size:
            kept_view = sim.targets[int(idx[0]) : int(idx[-1]) + 1]
            result_weights = pl.DataFrame(kept_view, schema=sim.cols, orient="row").insert_column(0, days)
        else:
            result_weights = pl.DataFrame(sim.targets[sim.keep], schema=sim.cols, orient="row").insert_column(0, days)
    else:
        result_weights = pl.DataFrame([days])
    return SimResult(
        dates=sim.dates.tolist(),
        weights=result_weights,
        pnl=pl.DataFrame({"date": days, "pnl": sim.pnl}),
        pnl_extended=pl.DataFrame({"date": pl.Series("date", sim.extended_dates), "pnl": sim.pnl_extended}),
        traded=pl.Series("traded", sim.traded),
        long_count=pl.Series("long_count", sim.long_count),
        short_count=pl.Series("short_count", sim.short_count),
        settings=settings,
        conventions=conv,
        max_abs_weight=sim.max_abs_weight,
    )


def _simulate_variants(
    expr: str, settings: SimSettings, store: FeatureStore, conventions: Sequence[Conventions],
) -> Iterator[_Simulation]:
    """Replay one alpha across conventions sharing a universe and expression inputs."""
    base = conventions[0]
    shared_late = settings.truncation > 0 and {"clip_once", "clip_rescale_iter"}.issubset(
        c.truncation_mode for c in conventions
    )

    @lru_cache(maxsize=2)
    def signal(lo: date, hi: date) -> tuple[list[str], np.ndarray]:
        return _signal(expr, settings, store, base, settings.universe, lo, hi)

    @lru_cache(maxsize=2)
    def scaled_late(c: Conventions, lo: date, hi: date) -> tuple[list[str], np.ndarray, float]:
        cols, a = signal(lo, hi)
        w = _position_targets(a, settings, store, c, lo, hi, cols, post_truncate=False)
        max_abs = max(w.max(initial=0.0), -w.min(initial=0.0))
        return cols, w, max_abs

    @lru_cache(maxsize=2)
    def targets(c: Conventions, lo: date, hi: date) -> tuple[list[str], np.ndarray]:
        if shared_late and c.truncation_mode in ("clip_once", "clip_rescale_iter"):
            cols, w, max_abs = scaled_late(replace(c, truncation_mode="clip_once"), lo, hi)
            cap = settings.truncation * c.booksize
            limit = cap if c.truncation_mode == "clip_once" else cap + CAP_TOL
            return cols, w if max_abs <= limit else _truncate(w.copy(), cap, c.booksize, c.truncation_mode)
        cols, a = signal(lo, hi)
        return cols, _position_targets(a, settings, store, c, lo, hi, cols)

    def weights(c: Conventions, lo: date, hi: date) -> tuple[list[str], np.ndarray]:
        return targets(replace(c, execution="close", execution_price="close", pnl_lag=0), lo, hi)

    for c in conventions:
        yield _simulate(settings, store, c, True, weights)


def _simulate(
    settings: SimSettings, store: FeatureStore, conv: Conventions, include_next_session: bool,
    weights: Callable[[Conventions, date, date], tuple[list[str], np.ndarray]],
    *, read_until: date | None = None, with_stats: bool = False,
) -> _Simulation:
    _validate(settings, conv)
    start, end = date.fromisoformat(settings.startDate), date.fromisoformat(settings.endDate)
    cal = store.sessions(date.min, end)
    i0 = int(np.searchsorted(cal, np.datetime64(start, "D")))
    if i0 >= len(cal):
        raise ValueError(f"no sessions in [{start}, {end}]")
    warmup = min(i0, WARMUP_SESSIONS)
    sess = cal[i0 - warmup:]
    lo, lag = sess[0].item(), conv.pnl_lag
    cols, w = weights(conv, lo, end)

    nxt = store.sessions(end + timedelta(days=1), read_until or date.max)[:1] if include_next_session else sess[:0]
    next_end = nxt[0].item() if len(nxt) else end

    def returns() -> np.ndarray:
        values = _finite_or_zero(store.matrix("returns", lo, next_end, cols))
        values.setflags(write=False)
        return values

    ret = store.derived(("pnl_returns", lo, end, next_end), returns)
    fill = None
    lagged_vwap = conv.execution_price == "vwap"
    target_vwap = conv.execution == "vwap"
    if lagged_vwap or target_vwap:
        vwap_field = "_vwap_all" if conv.vwap_source == "all" else "vwap"

        def ratios() -> np.ndarray:
            close = store.matrix("close", lo, end)
            vwap = store.matrix(vwap_field, lo, end)
            if lagged_vwap:
                for name, price in (("close", close), (vwap_field, vwap)):
                    if not (np.isfinite(price) & (price > 0)).any():
                        raise ValueError(f"VWAP execution requires positive finite {name!r} data in the simulation window")
            values = _vwap_trade_returns(close, vwap)
            values.setflags(write=False)
            return values

        # A cached target-day fill has not passed the stricter lagged-feed checks.
        fill = store.derived(("fill_ratio", vwap_field, lo, end, lagged_vwap), ratios)
    keep = _kept(sess, start, conv.excluded_windows)
    if with_stats:
        pnl, traded, long_count, short_count, max_abs_weight = _book(
            w, ret, fill, lag, warmup, lagged_vwap=lagged_vwap, keep=keep,
        )
    else:
        pnl, traded = _book(w, ret, fill, lag, warmup, lagged_vwap=lagged_vwap)
        long_count = short_count = max_abs_weight = None

    days, daily_pnl = sess[keep], pnl[keep]
    ext_days, ext_pnl = days, daily_pnl
    if len(nxt) and _kept(nxt, start, conv.excluded_windows)[0]:
        if lag == 0:  # the next session's own weights: steps 1-9 through it
            cols_n, w_n = weights(conv, lo, next_end)
            target = w_n[-1:]
        else:
            cols_n = cols
            target = w[len(w) - lag : len(w) - lag + 1] if lag <= len(w) else np.zeros((1, len(cols)))
        extra_ret = (ret[-1:] if cols_n == cols else
                     _finite_or_zero(store._raw_numeric("returns", lo, next_end, cols_n, last_row=True)))
        if lagged_vwap:
            old = w[-lag - 1:len(w) - lag] if lag < len(w) else np.zeros((1, len(cols)))
            if cols_n != cols:
                by_col = dict(zip(cols, old[0], strict=True))
                old = np.array([[by_col.get(col, 0.0) for col in cols_n]])
            close_n = store._raw_numeric("close", lo, next_end, cols_n, last_row=True)
            vwap_n = store._raw_numeric(vwap_field, lo, next_end, cols_n, last_row=True)
            extra = _vwap_pnl(old, target, extra_ret, close_n, vwap_n).item()
        else:
            extra = float(target[0] @ extra_ret[0])
        ext_days, ext_pnl = np.append(ext_days, nxt), np.append(ext_pnl, extra)
    return _Simulation(
        days, daily_pnl, ext_days, ext_pnl, traded[keep], cols, w, keep,
        long_count=long_count, short_count=short_count, max_abs_weight=max_abs_weight,
    )
