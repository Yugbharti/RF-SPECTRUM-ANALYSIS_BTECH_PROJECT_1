from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse


class AppError(Exception):
    """Base application error with HTTP status and machine-readable code."""

    def __init__(self, message: str, code: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.status_code = status_code


class InvalidSignalError(AppError):
    """Raised when an uploaded or loaded IQ signal fails validation."""

    def __init__(self, message: str, code: str = "invalid_signal") -> None:
        super().__init__(message=message, code=code, status_code=422)


class SignalNotFoundError(AppError):
    """Raised when a requested signal does not exist."""

    def __init__(self, signal_id: str) -> None:
        super().__init__(
            message=f"Signal '{signal_id}' not found.",
            code="signal_not_found",
            status_code=404,
        )


class ModelNotReadyError(AppError):
    """Raised when an ML model has not been trained or loaded yet."""

    def __init__(self, message: str = "No trained model. Run `make train`.") -> None:
        super().__init__(message=message, code="model_not_ready", status_code=503)


async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.message, "code": exc.code},
    )


async def http_exception_handler(_request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": str(exc.detail), "code": "http_error"},
    )
