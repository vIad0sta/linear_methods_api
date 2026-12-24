from fastapi import Depends
from sqlalchemy.orm import Session

from storage.database import get_session, init_db
from storage.repository import ExperimentRepository


def get_repository(session: Session = Depends(get_session)) -> ExperimentRepository:
    """Залежність FastAPI для доступу до сховища експериментів."""
    return ExperimentRepository(session)


__all__ = ['ExperimentRepository', 'get_repository', 'get_session', 'init_db']
