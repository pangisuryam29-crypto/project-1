"""Request logging and bounded in-process API rate limiting."""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict, deque
from typing import Deque

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

logger = logging.getLogger(__name__)

RATE_WINDOW_SECONDS = 60.0
SCAN_REQUESTS_PER_WINDOW = 10
OTHER_API_REQUESTS_PER_WINDOW = 60


class SlidingWindowRateLimiter:
    """Small per-process sliding-window limiter with a bounded client table."""

    def __init__(self, maximum_clients: int = 10_000) -> None:
        self._maximum_clients = maximum_clients
        self._requests: OrderedDict[tuple[str, str], Deque[float]] = OrderedDict()
        self._lock = threading.Lock()
        self._last_prune = 0.0

    def allow(
        self,
        key: tuple[str, str],
        limit: int,
        window_seconds: float,
        now: float | None = None,
    ) -> tuple[bool, int]:
        current = time.monotonic() if now is None else now
        with self._lock:
            if current - self._last_prune >= window_seconds:
                cutoff = current - window_seconds
                for client_key in list(self._requests):
                    timestamps = self._requests[client_key]
                    while timestamps and timestamps[0] <= cutoff:
                        timestamps.popleft()
                    if not timestamps:
                        del self._requests[client_key]
                self._last_prune = current

            timestamps = self._requests.get(key)
            if timestamps is None:
                timestamps = deque()
                self._requests[key] = timestamps
            else:
                while timestamps and current - timestamps[0] >= window_seconds:
                    timestamps.popleft()
                self._requests.move_to_end(key)

            if len(timestamps) >= limit:
                retry_after = max(
                    1,
                    math.ceil(window_seconds - (current - timestamps[0])),
                )
                return False, retry_after

            timestamps.append(current)
            while len(self._requests) > self._maximum_clients:
                self._requests.popitem(last=False)
            return True, 0


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log request metadata without logging query strings or submitted URL bodies."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "Request failed: method=%s path=%s duration_ms=%.1f",
                request.method,
                request.url.path,
                (time.perf_counter() - started) * 1000,
            )
            raise
        logger.info(
            "Request completed: method=%s path=%s status=%d duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Limit requests by socket peer and route family; do not trust proxy headers."""

    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
        path = request.url.path
        if not path.startswith("/api/"):
            return await call_next(request)

        peer = request.client.host if request.client is not None else "unknown"
        expensive_scan = path in {"/api/scan", "/api/predict"}
        limit = (
            SCAN_REQUESTS_PER_WINDOW
            if expensive_scan
            else OTHER_API_REQUESTS_PER_WINDOW
        )
        store: SlidingWindowRateLimiter = request.app.state.rate_limit_store
        allowed, retry_after = store.allow(
            (peer, "scan" if expensive_scan else "api"),
            limit,
            RATE_WINDOW_SECONDS,
        )
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded; retry after the window."},
                headers={"Retry-After": str(retry_after)},
            )
        return await call_next(request)
