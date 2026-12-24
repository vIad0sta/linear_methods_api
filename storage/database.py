"""
Підключення до бази даних.

URL задається змінною середовища DATABASE_URL (або у файлі .env у корені проєкту), наприклад:
    postgresql+psycopg2://user:password@localhost:5432/linear_methods
Якщо її не задано, використовується локальний файл SQLite experiments.db у корені проєкту.
"""
import os
from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import JSON, create_engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_env_file(path: Path) -> None:
    """Читає KEY=VALUE з .env; змінні, вже задані в оточенні, не перезаписуються."""
    if not path.is_file():
        return
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"\''))


_load_env_file(PROJECT_ROOT / '.env')

DEFAULT_DB_PATH = PROJECT_ROOT / 'experiments.db'
DATABASE_URL = os.getenv('DATABASE_URL', f'sqlite:///{DEFAULT_DB_PATH.as_posix()}')

# JSONB у PostgreSQL, звичайний JSON (TEXT) в інших СУБД.
JSONType = JSON().with_variant(JSONB(), 'postgresql')


class Base(DeclarativeBase):
    pass


def _make_engine(url: str):
    connect_args = {'check_same_thread': False} if url.startswith('sqlite') else {}
    engine = create_engine(url, connect_args=connect_args, pool_pre_ping=True)

    if engine.dialect.name == 'sqlite':
        # SQLite за замовчуванням ігнорує зовнішні ключі та ON DELETE CASCADE.
        @event.listens_for(engine, 'connect')
        def _enable_foreign_keys(dbapi_connection, _):
            cursor = dbapi_connection.cursor()
            cursor.execute('PRAGMA foreign_keys=ON')
            cursor.close()

    return engine


engine = _make_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def init_db() -> None:
    """Створює таблиці, яких ще немає в базі, і оновлює схему наявних."""
    from storage import tables  # noqa: F401 -- реєструє таблиці в Base.metadata
    from storage.migrations import upgrade_schema

    Base.metadata.create_all(engine)
    upgrade_schema(engine)


def get_session() -> Iterator[Session]:
    """Залежність FastAPI: одна сесія на запит."""
    with SessionLocal() as session:
        yield session
