import logging
import sqlite3

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes.dashboard import router as dashboard_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.history import router as history_router
from backend.app.api.routes.models import router as models_router
from backend.app.api.routes.prediction import router as prediction_router
from backend.app.api.routes.reports import router as reports_router
from backend.app.api.routes.scan import router as scan_router
from backend.app.api.routes.url_features import router as url_features_router
from backend.app.core.settings import get_frontend_origin
from backend.app.core.logging_config import configure_logging
from backend.app.middleware import (
    RateLimitMiddleware,
    RequestLoggingMiddleware,
    SlidingWindowRateLimiter,
)

configure_logging()
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Quantum-Assisted Phishing Website Detection",
    description=(
        "Local-only phishing URL analysis with persisted scan history. "
        "Submitted URLs are never visited or executed."
    ),
    version="0.1.0",
)
app.state.rate_limit_store = SlidingWindowRateLimiter()
app.add_middleware(
    CORSMiddleware,
    allow_origins=[get_frontend_origin()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
    allow_credentials=False,
)
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RateLimitMiddleware)
app.include_router(health_router, prefix="/api")
app.include_router(url_features_router, prefix="/api")
app.include_router(prediction_router, prefix="/api")
app.include_router(scan_router, prefix="/api")
app.include_router(history_router, prefix="/api")
app.include_router(dashboard_router, prefix="/api")
app.include_router(models_router, prefix="/api")
app.include_router(reports_router, prefix="/api")


@app.exception_handler(sqlite3.Error)
async def handle_database_exception(
    request: Request, exc: sqlite3.Error
) -> JSONResponse:
    logger.error(
        "Database error while processing %s %s",
        request.method,
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return JSONResponse(
        status_code=503,
        content={"detail": "The scan-history database is unavailable."},
    )


@app.exception_handler(Exception)
async def handle_unexpected_exception(
    request: Request, exc: Exception
) -> JSONResponse:
    logger.error(
        "Unhandled error while processing %s %s",
        request.method,
        request.url.path,
        exc_info=(type(exc), exc, exc.__traceback__),
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )
