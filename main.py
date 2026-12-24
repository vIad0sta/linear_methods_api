"""
Вхідна точка API програмного забезпечення побудови багатовимірної лінійної регресії.

Запуск:
    python main.py
    або
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Інтерфейс:    http://localhost:8000/ui
Документація: http://localhost:8000/docs (зі специфікації openapi.yaml)
"""
import mimetypes
import os
from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
import yaml
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from api.errors import register_error_handlers
from api.routers import all_routers
from storage import init_db
from ui.routes import UI_DIR
from ui.routes import router as ui_router

OPENAPI_PATH = Path(__file__).resolve().parent / 'openapi.yaml'

# У Windows тип .js береться з реєстру і буває text/plain -- віддаємо скрипти як JavaScript.
mimetypes.add_type('text/javascript', '.js')


def load_openapi() -> dict:
    with OPENAPI_PATH.open(encoding='utf-8') as f:
        return yaml.safe_load(f)


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    spec = load_openapi()
    app = FastAPI(
        lifespan=lifespan,
        title=spec['info']['title'],
        version=spec['info']['version'],
        description=spec['info'].get('description', ''),
    )
    register_error_handlers(app)
    for router in all_routers:
        app.include_router(router)

    # Браузерний інтерфейс -- рівноправна з API точка входу до тих самих сервісів.
    app.include_router(ui_router)
    app.mount('/ui/static', StaticFiles(directory=UI_DIR / 'static'), name='ui-static')
    app.add_api_route('/', lambda: RedirectResponse('/ui'), include_in_schema=False)
    # /openapi.json і /docs віддають openapi.yaml -- єдине джерело опису API,
    # а не схему, яку FastAPI генерує з коду (у ній 422 замість 400 і нетипізоване тіло /experiments/run).
    app.openapi = lambda: spec
    return app


app = create_app()


if __name__ == '__main__':
    uvicorn.run(
        'main:app',
        host=os.getenv('HOST', '127.0.0.1'),
        port=int(os.getenv('PORT', '8000')),
        reload=os.getenv('RELOAD', '0') == '1',
    )
