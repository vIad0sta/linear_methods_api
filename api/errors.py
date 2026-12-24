from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from engine.errors import pydantic_message


class ApiError(Exception):
    """
    Помилка API у форматі схеми `Error` з openapi.yaml:
        {"error": {"code": ..., "message": ..., "field": ...}}
    """
    def __init__(self, status_code: int, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.field = field


def error_body(code: str, message: str, field: str | None = None) -> dict:
    error = {'code': code, 'message': message}
    if field is not None:
        error['field'] = field
    return {'error': error}


async def _api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(exc.code, exc.message, exc.field),
    )


def validation_error(errors: list) -> ApiError:
    """Перша помилка валідації pydantic як ApiError з кодом 400 (а не 422, згідно зі специфікацією)."""
    first = errors[0] if errors else {}
    loc = [str(p) for p in first.get('loc', []) if p not in ('body', 'query', 'path')]
    return ApiError(400, 'VALIDATION_ERROR', pydantic_message(first) if first else 'Некоректний запит',
                    field='.'.join(loc) or None)


async def _validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    return await _api_error_handler(request, validation_error(exc.errors()))


async def _http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    codes = {400: 'BAD_REQUEST', 404:'NOT_FOUND', 405: 'METHOD_NOT_ALLOWED', 501: 'NOT_IMPLEMENTED'}
    return JSONResponse(
        status_code=exc.status_code,
        content=error_body(codes.get(exc.status_code, 'HTTP_ERROR'), str(exc.detail)),
    )


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, _http_error_handler)
