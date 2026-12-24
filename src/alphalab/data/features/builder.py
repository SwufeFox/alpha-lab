"""Feature builder orchestrator — builds all features in dependency order."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import polars as pl
from tqdm import tqdm

from alphalab.data.features.registry import (
    ALL_FIELDS,
    FieldCategory,
    FieldSource,
    get_build_order,
)
from alphalab.data.features.builders.ticks import TicksFeatureBuilder
from alphalab.data.features.builders.fundamental import FundamentalFeatureBuilder
from alphalab.data.features.builders.groups import GroupFeatureBuilder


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
        self._ticks = TicksFeatureBuilder(data_path, self._logger)
        self._fundamental = FundamentalFeatureBuilder(data_path, self._logger)
        self._groups = GroupFeatureBuilder(security_master, self._logger)
        self._built: dict[str, pl.DataFrame] = {}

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
        for field_name in order:
            if field_name not in will_build:
                continue
            spec = ALL_FIELDS[field_name]
            if spec.source == FieldSource.TICKS and spec.ticks_column:
                pending_ticks.append((field_name, spec.ticks_column))
            elif spec.source == FieldSource.FUNDAMENTAL_RAW and spec.concept:
                pending_fundamental.append((field_name, spec.concept))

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

        raise ValueError(f"Don't know how to build field: {field_name}")
