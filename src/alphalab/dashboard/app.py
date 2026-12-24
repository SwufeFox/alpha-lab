"""Local FastAPI endpoint for editing, simulating and recording alpha versions."""

from __future__ import annotations

from contextlib import closing
from dataclasses import replace
from datetime import date
from importlib.resources import files
from math import isfinite
from pathlib import Path
from threading import Lock
from uuid import uuid4

import polars as pl
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from alphalab.brain.journal.correlation import SubmittedCorrelationIndex
from alphalab.brain.journal.models import Alpha, Correlation, Version
from alphalab.brain.journal.repository import AlphaRepository, SubmittedFingerprint
from alphalab.dashboard.models import (
    AlphaCreate,
    AlphaPatch,
    AlphaResponse,
    CorrelationResponse,
    DashboardConfig,
    EvaluationRequest,
    EvaluationResponse,
    SubmissionResponse,
    VersionResponse,
)
from alphalab.dashboard.simulation import DashboardDataError, DashboardSimulation, api_metrics
from alphalab.dsl import AlphaError, AlphaParseError
from alphalab.sim.engine import SimResult
from alphalab.sim.metrics import Metrics, metrics
from alphalab.sim.settings import Conventions


class SubmittedCorrelationCache:
    """Thread-safe cache for SubmittedCorrelationIndex validated by a consistent SQLite snapshot."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._fingerprint: SubmittedFingerprint | None = None
        self._index: SubmittedCorrelationIndex | None = None
        self._gen = 0

    def get(self, repo: AlphaRepository) -> SubmittedCorrelationIndex:
        if repo.has_uncommitted_writes:
            _, pnls = repo.get_submitted_snapshot(None)
            return SubmittedCorrelationIndex.from_versions(pnls or [])
        with self._lock:
            cached_fp = self._fingerprint
            cached_index = self._index
            start_gen = self._gen
        fingerprint, pnls = repo.get_submitted_snapshot(
            cached_fp if cached_index is not None else None
        )
        if pnls is None and cached_index is not None:
            return cached_index
        index = SubmittedCorrelationIndex.from_versions(pnls or [])
        with self._lock:
            if self._gen == start_gen:
                self._fingerprint = fingerprint
                self._index = index
                self._gen += 1
        return index


def _correlations_for_series(
    repo: AlphaRepository,
    pnl: pl.Series,
    sharpe: float,
    dates: list[date],
    *,
    alpha_id: str | None = None,
    cache: SubmittedCorrelationCache | None = None,
) -> tuple[list[Correlation], list[CorrelationResponse]]:
    index = (
        cache.get(repo)
        if cache is not None
        else SubmittedCorrelationIndex.from_versions(repo.get_submitted_pnl())
    )
    check = index.check(pnl, sharpe, dates, exclude_alpha_id=alpha_id)
    by_version = index.version_to_alpha
    names = repo.get_alpha_names() if check.details else {}
    response = [
        CorrelationResponse(
            id=c.exist_alpha_id, name=names.get(by_version[c.exist_alpha_id], by_version[c.exist_alpha_id]),
            correlation=c.corr, blocking=not c.passed,
        )
        for c in sorted(check.details, key=lambda item: item.corr, reverse=True)
    ]
    return check.details, response


def _correlations(
    repo: AlphaRepository,
    result: SimResult,
    overall: Metrics,
    *,
    alpha_id: str | None = None,
    cache: SubmittedCorrelationCache | None = None,
) -> tuple[list[Correlation], list[CorrelationResponse]]:
    return _correlations_for_series(
        repo, result.pnl["pnl"], overall.sharpe, result.dates, alpha_id=alpha_id, cache=cache,
    )


def _stored_pnl(version: Version) -> tuple[pl.Series, list[date], float] | None:
    if (
        not version.pnl_data
        or version.sharpe is None
        or isinstance(version.sharpe, bool)
        or not isinstance(version.sharpe, (int, float))
        or not isfinite(version.sharpe)
    ):
        return None
    dates: list[date] = []
    returns: list[float] = []
    for point in version.pnl_data:
        if not isinstance(point, dict):
            return None
        raw_date = point.get("date")
        raw_ret = point.get("ret")
        if (
            not isinstance(raw_date, str)
            or isinstance(raw_ret, bool)
            or not isinstance(raw_ret, (int, float))
            or not isfinite(raw_ret)
        ):
            return None
        try:
            parsed = date.fromisoformat(raw_date)
        except ValueError:
            return None
        dates.append(parsed)
        returns.append(float(raw_ret))
    return pl.Series("pnl", returns, dtype=pl.Float64), dates, float(version.sharpe)


def _saved_query(version: Version) -> EvaluationRequest:
    if version.universe is None or version.start_date is None or version.end_date is None:
        raise HTTPException(409, "Save this expression as a new version with a universe and date range first.")
    return EvaluationRequest(
        expression=version.expression, universe=version.universe, startDate=version.start_date, endDate=version.end_date,
    )


def create_app(storage_root: Path | str, *, conventions: Conventions | None = None) -> FastAPI:
    root = Path(storage_root).expanduser().resolve()
    simulation = DashboardSimulation(root, conventions)
    db_path = root / "alphas" / "alphas.db"
    if not db_path.resolve().is_relative_to(root):
        raise ValueError("the alpha journal must be inside LOCAL_STORAGE_PATH")
    with closing(AlphaRepository(db_path)):
        pass
    correlation_cache = SubmittedCorrelationCache()

    app = FastAPI(title="AlphaLab Dashboard", docs_url=None, redoc_url=None, openapi_url=None)
    assets = files("alphalab.dashboard").joinpath("static")
    asset_routes = {
        "/": ("index.html", "text/html"),
        "/app.js": ("app.js", "text/javascript"),
        "/styles.css": ("styles.css", "text/css"),
    }

    @app.middleware("http")
    async def protect_local_data(request: Request, call_next):
        origin = request.headers.get("origin")
        foreign_api = request.url.path.startswith("/api/") and request.headers.get("sec-fetch-site") in {
            "cross-site", "same-site",
        }
        if foreign_api or (
            origin is not None and origin != f"{request.url.scheme}://{request.url.netloc}"
        ):
            return JSONResponse({"detail": "Cross-origin access to the local dashboard is forbidden."}, status_code=403)
        response = await call_next(request)
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, exc: RequestValidationError) -> JSONResponse:
        details = [{"loc": error["loc"], "msg": error["msg"]} for error in exc.errors()]
        return JSONResponse({"detail": details}, status_code=422)

    def validate_window(query: EvaluationRequest) -> None:
        try:
            simulation.validate_window(query)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    def run(query: EvaluationRequest, *, preview: bool = False):
        try:
            result, samples = simulation.run(query, preview=preview)
            return result, metrics(result), samples
        except (OSError, pl.exceptions.PolarsError) as exc:
            raise HTTPException(503, f"Could not read or process the local market data: {exc}") from exc
        except (AlphaError, AlphaParseError, DashboardDataError, ArithmeticError, KeyError, TypeError, ValueError, RecursionError) as exc:
            raise HTTPException(422, str(exc)) from exc

    def serve_asset(request: Request) -> Response:
        filename, media_type = asset_routes[request.url.path]
        asset = assets.joinpath(filename)
        if not asset.is_file():
            raise HTTPException(503, f"The AlphaLab dashboard package is missing {filename}.")
        return Response(asset.read_bytes(), media_type=media_type)

    for route in asset_routes:
        app.add_api_route(route, serve_asset, methods=["GET"], include_in_schema=False)

    def open_repo() -> AlphaRepository:
        return AlphaRepository(db_path, initialize=False)

    @app.get("/api/config")
    def config() -> DashboardConfig:
        return simulation.config

    @app.post("/api/evaluate", response_model=EvaluationResponse)
    def evaluate(query: EvaluationRequest) -> dict:
        result, overall, preview = run(query, preview=True)
        with closing(open_repo()) as repo:
            _, correlations = _correlations(repo, result, overall, cache=correlation_cache)
        return {**api_metrics(overall, result), "preview": preview, "correlations": correlations}

    @app.get("/api/alphas", response_model=list[AlphaResponse])
    def list_alphas() -> list[Alpha]:
        with closing(open_repo()) as repo:
            return repo.list_alphas()

    @app.post("/api/alphas", status_code=201, response_model=AlphaResponse)
    def create_alpha(body: AlphaCreate) -> Alpha:
        alpha = Alpha(id=uuid4().hex, **body.model_dump())
        with closing(open_repo()) as repo:
            repo.create_alpha(alpha)
        return alpha

    @app.patch("/api/alphas/{alpha_id}", response_model=AlphaResponse)
    def edit_alpha(alpha_id: str, body: AlphaPatch) -> Alpha:
        with closing(open_repo()) as repo:
            alpha = repo.update_metadata(alpha_id, body.model_dump(exclude_unset=True))
        if alpha is None:
            raise HTTPException(404, "Alpha not found.")
        return alpha

    @app.delete("/api/alphas/{alpha_id}", status_code=204)
    def delete_alpha(alpha_id: str) -> Response:
        with closing(open_repo()) as repo:
            if not repo.delete_alpha(alpha_id):
                raise HTTPException(404, "Alpha not found.")
        return Response(status_code=204)

    @app.get("/api/alphas/{alpha_id}/versions", response_model=list[VersionResponse])
    def list_versions(alpha_id: str) -> list[Version]:
        with closing(open_repo()) as repo:
            if repo.get_alpha(alpha_id) is None:
                raise HTTPException(404, "Alpha not found.")
            return repo.list_versions(alpha_id, include_pnl=False)

    @app.post("/api/alphas/{alpha_id}/versions", status_code=201, response_model=VersionResponse)
    def create_version(alpha_id: str, query: EvaluationRequest) -> Version:
        validate_window(query)
        with closing(open_repo()) as repo:
            version = repo.append_version(
                alpha_id, query.expression, query.universe, query.startDate.isoformat(), query.endDate.isoformat(),
            )
        if version is None:
            raise HTTPException(404, "Alpha not found.")
        return version

    @app.get("/api/alphas/{alpha_id}/correlations")
    def correlations(alpha_id: str) -> list[CorrelationResponse]:
        with closing(open_repo()) as repo:
            if repo.get_alpha(alpha_id) is None:
                raise HTTPException(404, "Alpha not found.")
            version = repo.latest_version(alpha_id)
            if version is None:
                return []
            stored = _stored_pnl(version)
            if stored is not None:
                pnl, dates, sharpe = stored
                return _correlations_for_series(
                    repo, pnl, sharpe, dates, alpha_id=alpha_id, cache=correlation_cache,
                )[1]
            result, overall, _ = run(_saved_query(version))
            return _correlations(repo, result, overall, alpha_id=alpha_id, cache=correlation_cache)[1]

    @app.post("/api/alphas/{alpha_id}/submit")
    def submit(alpha_id: str) -> SubmissionResponse:
        with closing(open_repo()) as repo:
            if repo.get_alpha(alpha_id) is None:
                raise HTTPException(404, "Alpha not found.")
            version = repo.latest_version(alpha_id)
            if version is None:
                raise HTTPException(409, "Save a version before submitting.")
            result, overall, _ = run(_saved_query(version))
            # Pre-warm the correlation index before acquiring the SQLite write lock.
            correlation_cache.get(repo)
            with repo.writing():
                latest = repo.latest_version(alpha_id)
                if latest is None or latest.id != version.id:
                    raise HTTPException(409, "The latest saved version changed during evaluation. Submit again to use it.")
                checks, response = _correlations(
                    repo, result, overall, alpha_id=alpha_id, cache=correlation_cache,
                )
                if any(item.blocking for item in response):
                    raise HTTPException(409, {
                        "message": "The latest version failed the local self-correlation check.",
                        "correlations": [item.model_dump() for item in response],
                    })
                evaluated = replace(
                    version, sharpe=overall.sharpe, turnover=overall.turnover, fitness=overall.fitness,
                    returns=overall.returns, drawdown=overall.drawdown,
                    pnl_data=[{"date": day.isoformat(), "ret": pnl} for day, pnl in result.pnl.iter_rows()],
                )
                repo.record_submission(evaluated, [replace(item, new_alpha_id=version.id) for item in checks])
        return SubmissionResponse(passed=True, correlations=response)

    return app
