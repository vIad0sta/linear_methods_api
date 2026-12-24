from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from storage.database import Base, JSONType


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Experiment(Base):
    """Збережений експеримент: конфігурація, дані та граф переваг."""
    __tablename__ = 'experiments'

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid4()))
    name: Mapped[str] = mapped_column(String(255))
    mode: Mapped[str] = mapped_column(String(16), index=True)
    seed: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    config: Mapped[dict] = mapped_column(JSONType)
    data: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    graph: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)
    # Повторний запуск -- окремий експеримент із посиланням на оригінал (null для оригіналу).
    parent_id: Mapped[str | None] = mapped_column(
        ForeignKey('experiments.id', ondelete='SET NULL'), nullable=True, index=True,
    )

    # Ознаки задачі, винесені з config для пошуку близьких експериментів (GET /methods/best).
    num_variables: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    n_multiplier: Mapped[int | None] = mapped_column(Integer, nullable=True)
    noise_distribution: Mapped[str | None] = mapped_column(String(16), nullable=True)
    sigma: Mapped[float | None] = mapped_column(Float, nullable=True)
    positive_only: Mapped[bool] = mapped_column(Boolean, default=False)
    sparsity: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_rate: Mapped[float | None] = mapped_column(Float, nullable=True)

    methods: Mapped[list['ExperimentMethod']] = relationship(
        back_populates='experiment', cascade='all, delete-orphan', passive_deletes=True,
    )
    results: Mapped[list['ExperimentResult']] = relationship(
        back_populates='experiment', cascade='all, delete-orphan', passive_deletes=True,
        order_by='ExperimentResult.id',  # порядок вставки = порядок комірок сітки
    )
    best_model: Mapped['BestModel | None'] = relationship(
        back_populates='experiment', cascade='all, delete-orphan', passive_deletes=True,
        uselist=False,
    )
    parent: Mapped['Experiment | None'] = relationship(back_populates='reruns', remote_side='Experiment.id')
    reruns: Mapped[list['Experiment']] = relationship(
        back_populates='parent', order_by='Experiment.created_at', passive_deletes=True,
    )

    @property
    def method_ids(self) -> list[str]:
        # Порядок, заданий користувачем у config, а не порядок рядків у таблиці.
        return list(dict.fromkeys(self.config.get('methods', [])))


class Method(Base):
    """Довідник методів -- плагінів мікроядра; під час старту синхронізується з реєстром PLUGINS."""
    __tablename__ = 'methods'

    id: Mapped[str] = mapped_column(String(16), primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    section: Mapped[str] = mapped_column(String(8))
    description: Mapped[str] = mapped_column(String(255))


class ExperimentMethod(Base):
    """Методи, обрані в експерименті: посилання на довідник methods (фільтр ?method=)."""
    __tablename__ = 'experiment_methods'

    experiment_id: Mapped[str] = mapped_column(
        ForeignKey('experiments.id', ondelete='CASCADE'), primary_key=True,
    )
    method_id: Mapped[str] = mapped_column(ForeignKey('methods.id'), primary_key=True, index=True)

    experiment: Mapped[Experiment] = relationship(back_populates='methods')
    method: Mapped[Method] = relationship()


class ExperimentResult(Base):
    """
    Результат одного алгоритму в одній комірці сітки (розподіл × σ) експерименту.
    payload -- SingleRunResult (оперативний режим) або SeriesResult (дослідницький).
    distribution і sigma -- null, якщо шум не імітувався (готове y).
    """
    __tablename__ = 'experiment_results'

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        ForeignKey('experiments.id', ondelete='CASCADE'), index=True,
    )
    method: Mapped[str] = mapped_column(String(16))
    distribution: Mapped[str | None] = mapped_column(String(16), nullable=True)
    sigma: Mapped[float | None] = mapped_column(Float, nullable=True)
    kind: Mapped[str] = mapped_column(String(8))  # 'single' | 'series'
    payload: Mapped[dict] = mapped_column(JSONType)
    # Денормалізовані показники для агрегації без розбору JSON:
    # mean_measure для серії або measure для одиночного запуску.
    mean_measure: Mapped[float | None] = mapped_column(Float, nullable=True)
    win_rate_vs_ols: Mapped[float | None] = mapped_column(Float, nullable=True)

    experiment: Mapped[Experiment] = relationship(back_populates='results')


class BestModel(Base):
    """Найкраща модель експерименту, обрана за результатами алгоритмів."""
    __tablename__ = 'best_models'

    experiment_id: Mapped[str] = mapped_column(
        ForeignKey('experiments.id', ondelete='CASCADE'), primary_key=True,
    )
    method_id: Mapped[str] = mapped_column(ForeignKey('methods.id'), index=True)
    criterion: Mapped[str] = mapped_column(String(16))
    score: Mapped[float] = mapped_column(Float)
    theta_hat: Mapped[list | None] = mapped_column(JSONType, nullable=True)
    ranking: Mapped[list] = mapped_column(JSONType)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    experiment: Mapped[Experiment] = relationship(back_populates='best_model')
    method: Mapped[Method] = relationship()
