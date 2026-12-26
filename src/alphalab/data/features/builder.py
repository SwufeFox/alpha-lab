"""Feature builder orchestrator — builds all features in dependency order."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import polars as pl

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    class _NoOpPbar:
        def __init__(self, iterable, **_kwargs) -> None:
            self._iterable = iterable

        def __iter__(self):
            return iter(self._iterable)

        def set_postfix(self, **_kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    def tqdm(iterable, **kwargs):  # type: ignore[misc]
        return _NoOpPbar(iterable, **kwargs)

from alphalab.data.features.registry import (
    ALL_FIELDS,
    FieldCategory,
    FieldSource,
    get_build_order,
)
from alphalab.data.features.builders.ticks import TicksFeatureBuilder
from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
from alphalab.data.features.builders.groups import GroupFeatureBuilder
from alphalab.data.short_volume.features import ShortVolumeFeatureBuilder
from alphalab.data.insiders.features import EdgarEventsFeatureBuilder
from alphalab.data.macro.features import MacroFeatureBuilder


class FeatureBuilder:
    """Orchestrates building all feature wide tables in dependency-safe order."""

    def __init__(
        self,
        data_path: str,
        security_master,
        logger: logging.Logger | None = None,
    ) -> None:
        self._data_path = Path(data_path)
        self._logger = logger or logging.getLogger(__name__)
        self._security_master = security_master
        self._ticks = TicksFeatureBuilder(data_path, self._logger)
        self._fundamental = FundamentalFeatureBuilder(data_path, self._logger)
        self._groups = GroupFeatureBuilder(security_master, self._logger)
        self._short_volume = ShortVolumeFeatureBuilder(data_path, self._logger)
        self._edgar_events = EdgarEventsFeatureBuilder(data_path, self._logger)
        self._macro = MacroFeatureBuilder(data_path, self._logger)
        self._built: dict[str, pl.DataFrame] = {}

    def _symbol_to_sid_map(self) -> dict[str, str] | None:
        master_tb = getattr(self._security_master, "master_tb", None)
        if not isinstance(master_tb, pl.DataFrame):
            return None
        if "symbol" not in master_tb.columns or "security_id" not in master_tb.columns:
            return None
        mapping: dict[str, str] = {}
        for sym, sid in master_tb.select("symbol", "security_id").iter_rows():
            if sym is not None and sid is not None:
                mapping[str(sym).strip().upper()] = str(sid)
        return mapping or None

    def build_all(
        self,
        trading_days: list[date],
        security_ids: list[str],
        overwrite: bool = False,
    ) -> dict[str, str]:
        """Build all features, writing Arrow IPC files.

        Returns:
            Dict mapping field_name → output file path.
        """
        out_dir = self._data_path / "data" / "features"
        out_dir.mkdir(parents=True, exist_ok=True)
        order = get_build_order()
        written: dict[str, str] = {}

        # Count how many fields that will actually be built depend on each upstream field,
        # so unused wide tables are never loaded and finished dependencies are freed promptly.
        will_build = {
            field_name
            for field_name in order
            if overwrite or not (out_dir / f"{field_name}.arrow").exists()
        }
        remaining_consumers: dict[str, int] = {}
        for field_name in will_build:
            for dep in ALL_FIELDS[field_name].depends_on:
                remaining_consumers[dep] = remaining_consumers.get(dep, 0) + 1

        pending_ticks: list[tuple[str, str]] = []
        pending_fundamental: list[tuple[str, str]] = []
        pending_short_volume: list[str] = []
        pending_form4: list[str] = []
        pending_form8k: list[str] = []
        pending_macro: list[str] = []
        for field_name in order:
            if field_name not in will_build:
                continue
            spec = ALL_FIELDS[field_name]
            if spec.source == FieldSource.TICKS and spec.ticks_column:
                pending_ticks.append((field_name, spec.ticks_column))
            elif spec.source == FieldSource.FUNDAMENTAL_RAW and spec.concept:
                pending_fundamental.append((field_name, spec.concept))
            elif spec.source == FieldSource.FINRA_SHORT_VOLUME:
                pending_short_volume.append(field_name)
            elif spec.source == FieldSource.SEC_FORM4:
                pending_form4.append(field_name)
            elif spec.source == FieldSource.SEC_FORM8K:
                pending_form8k.append(field_name)
            elif spec.source == FieldSource.FRED_MACRO:
                pending_macro.append(field_name)

        ticks_batch = (
            self._ticks.build_direct_batch(
                pending_ticks, trading_days, security_ids
            )
            if pending_ticks
            else {}
        )

        fundamental_batch = (
            self._fundamental.build_raw_batch(
                pending_fundamental, trading_days, security_ids
            )
            if pending_fundamental
            else {}
        )

        sym_map = (
            self._symbol_to_sid_map()
            if (pending_short_volume or pending_form4 or pending_form8k)
            else None
        )
        short_vol_batch = (
            self._short_volume.build_batch(
                pending_short_volume, trading_days, security_ids, symbol_to_sid=sym_map
            )
            if pending_short_volume
            else {}
        )
        form4_batch = (
            self._edgar_events.build_form4_batch(
                pending_form4, trading_days, security_ids, symbol_to_sid=sym_map
            )
            if pending_form4
            else {}
        )
        form8k_batch = (
            self._edgar_events.build_8k_batch(
                pending_form8k, trading_days, security_ids, symbol_to_sid=sym_map
            )
            if pending_form8k
            else {}
        )
        macro_batch = (
            self._macro.build_batch(
                pending_macro, trading_days, security_ids
            )
            if pending_macro
            else {}
        )

        pbar = tqdm(order, desc="Features build", unit="field", leave=False)
        for field_name in pbar:
            out_path = out_dir / f"{field_name}.arrow"
            pbar.set_postfix(field=field_name[:15])

            if field_name not in will_build:
                if remaining_consumers.get(field_name, 0) > 0:
                    self._built[field_name] = pl.read_ipc(str(out_path))
                written[field_name] = str(out_path)
                self._logger.debug(f"Skipped (exists): {field_name}")
                continue

            if field_name in ticks_batch:
                df = ticks_batch.pop(field_name)
            elif field_name in fundamental_batch:
                df = fundamental_batch.pop(field_name)
            elif field_name in short_vol_batch:
                df = short_vol_batch.pop(field_name)
            elif field_name in form4_batch:
                df = form4_batch.pop(field_name)
            elif field_name in form8k_batch:
                df = form8k_batch.pop(field_name)
            elif field_name in macro_batch:
                df = macro_batch.pop(field_name)
            else:
                df = self._build_single(field_name, trading_days, security_ids)

            df.write_ipc(str(out_path))
            written[field_name] = str(out_path)
            if remaining_consumers.get(field_name, 0) > 0:
                self._built[field_name] = df
            for dep in ALL_FIELDS[field_name].depends_on:
                left = remaining_consumers.get(dep, 0) - 1
                if left <= 0:
                    remaining_consumers.pop(dep, None)
                    self._built.pop(dep, None)
                else:
                    remaining_consumers[dep] = left
            self._logger.debug(f"Built: {field_name} → {out_path}")

        pbar.close()
        return written

    def _build_single(
        self,
        field_name: str,
        trading_days: list[date],
        security_ids: list[str],
    ) -> pl.DataFrame:
        """Build a single feature field."""
        spec = ALL_FIELDS[field_name]

        # Direct ticks column
        if spec.source == FieldSource.TICKS and spec.ticks_column:
            return self._ticks.build_direct(
                field_name, spec.ticks_column, trading_days, security_ids
            )

        # Computed price/volume
        if spec.category == FieldCategory.PRICE_VOLUME and spec.source == FieldSource.COMPUTED:
            return self._ticks.build_computed(
                field_name, self._built, trading_days, security_ids
            )

        # Derived (arithmetic)
        if spec.category == FieldCategory.DERIVED:
            return self._fundamental.build_derived(
                field_name, self._built, trading_days, security_ids
            )

        # Group masks
        if spec.category == FieldCategory.GROUP:
            return self._groups.build(field_name, trading_days, security_ids)

        # FINRA short volume
        if spec.source == FieldSource.FINRA_SHORT_VOLUME:
            return self._short_volume.build_batch(
                [field_name], trading_days, security_ids, symbol_to_sid=self._symbol_to_sid_map()
            )[field_name]

        # SEC Form 4 insider trading
        if spec.source == FieldSource.SEC_FORM4:
            return self._edgar_events.build_form4_batch(
                [field_name], trading_days, security_ids, symbol_to_sid=self._symbol_to_sid_map()
            )[field_name]

        # SEC Form 8-K corporate events
        if spec.source == FieldSource.SEC_FORM8K:
            return self._edgar_events.build_8k_batch(
                [field_name], trading_days, security_ids, symbol_to_sid=self._symbol_to_sid_map()
            )[field_name]

        # FRED macro regime
        if spec.source == FieldSource.FRED_MACRO:
            return self._macro.build_batch(
                [field_name], trading_days, security_ids
            )[field_name]

        raise ValueError(f"Don't know how to build field: {field_name}")
