import math
from datetime import UTC, date, datetime, time, timedelta
from enum import Enum

import numpy as np
from sqlalchemy import and_, func, select
from sqlalchemy.orm import Session, selectinload

from engine.validation import has_intercept, mmpp_settings
from storage.best_model import select_best_grid
from storage.tables import BestModel, Experiment, ExperimentMethod, ExperimentResult

SORT_FIELDS = {
    'created_at': Experiment.created_at,
    'name': Experiment.name,
    'mode': Experiment.mode,
    'seed': Experiment.seed,
}

# Допуски, у межах яких експеримент вважається «близьким» до заданої задачі.
NUM_VARIABLES_REL_TOLERANCE = 0.25
SIGMA_REL_TOLERANCE = 0.5
SIGMA_ABS_TOLERANCE = 0.5

_EAGER = (
    selectinload(Experiment.methods),
    selectinload(Experiment.results),
    selectinload(Experiment.best_model),
    selectinload(Experiment.parent),
    selectinload(Experiment.reruns),
)


def to_jsonable(value):
    """Приводить numpy-типи, Enum та NaN/inf до значень, які можна зберегти в JSON/JSONB."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {to_jsonable(k) if isinstance(k, Enum) else str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def sigma_bounds(sigma: float) -> tuple[float, float]:
    """Діапазон σ, у межах якого комірка експерименту вважається близькою до заданої."""
    tolerance = max(sigma * SIGMA_REL_TOLERANCE, SIGMA_ABS_TOLERANCE)
    return sigma - tolerance, sigma + tolerance


def result_cells(experiment: Experiment) -> list[dict]:
    """Рядки результатів, згруповані назад у комірки сітки (розподіл, σ) у порядку запису."""
    cells: dict[tuple, dict] = {}
    for row in experiment.results:
        key = (row.distribution, row.sigma)
        cell = cells.setdefault(key, {'distribution': row.distribution, 'sigma': row.sigma, 'results': {}})
        cell['results'][row.method] = row.payload
    return list(cells.values())


def extract_features(config: dict, data: dict | None) -> dict:
    """Ознаки задачі з RunConfig для пошуку близьких експериментів."""
    generation = config.get('generation') or {}
    noise = config.get('noise') or {}
    A = (config.get('data') or {}).get('A') or (data or {}).get('A')

    intercept = has_intercept(config)
    num_variables = generation.get('num_variables')
    if num_variables is None and A:
        num_variables = len(A[0]) - (1 if intercept else 0)

    n_multiplier = generation.get('n_multiplier')
    n = generation.get('n') or (len(A) if A else None)
    if n_multiplier is None and n and num_variables:
        n_multiplier = round(n / (num_variables + (1 if intercept else 0)))

    features = {
        'num_variables': num_variables,
        'n_multiplier': n_multiplier,
        # Для сітки -- перша комірка; пошук близьких ведеться за рядками результатів.
        'noise_distribution': noise.get('distribution') or (noise.get('distributions') or [None])[0],
        'sigma': noise['sigma'] if noise.get('sigma') is not None else (noise.get('sigmas') or [None])[0],
        'positive_only': bool(generation.get('positive_only', False)),
        'sparsity': None,
        'error_rate': None,
    }
    if 'lad_mmpp' in config.get('methods', []):
        features.update(mmpp_settings(config))
    return features


class ExperimentRepository:
    """Сховище експериментів, їх результатів та найкращих моделей."""

    def __init__(self, session: Session):
        self.session = session

    def create(
        self,
        *,
        name: str,
        mode: str,
        config: dict,
        data: dict | None = None,
        cells: list[dict] | None = None,
        graph: dict | None = None,
        seed: int | None = None,
        parent_id: str | None = None,
    ) -> Experiment:
        """
        cells -- [{'distribution', 'sigma', 'results': {method: payload}}] у порядку сітки;
        parent_id -- оригінал, якщо експеримент є його повторним запуском.
        """
        config = to_jsonable(config)
        data = to_jsonable(data)
        experiment = Experiment(
            name=name,
            mode=to_jsonable(mode),
            seed=seed if seed is not None else config.get('seed'),
            config=config,
            data=data,
            graph=to_jsonable(graph),
            parent_id=parent_id,
            **extract_features(config, data),
        )
        experiment.methods = [ExperimentMethod(method_id=m) for m in dict.fromkeys(config['methods'])]
        self.session.add(experiment)
        if cells:
            self._replace_results(experiment, to_jsonable(cells))
        self.session.commit()
        return experiment

    def save_results(
        self,
        experiment: Experiment,
        cells: list[dict],
        *,
        data: dict | None = None,
        graph: dict | None = None,
        seed: int | None = None,
    ) -> Experiment:
        """Замінює результати експерименту та перераховує найкращу модель."""
        if data is not None:
            experiment.data = to_jsonable(data)
        if graph is not None:
            experiment.graph = to_jsonable(graph)
        if seed is not None:
            experiment.seed = seed
        self._replace_results(experiment, to_jsonable(cells))
        self.session.commit()
        return experiment

    def get(self, experiment_id: str) -> Experiment | None:
        return self.session.scalar(
            select(Experiment).where(Experiment.id == experiment_id).options(*_EAGER)
        )

    def delete(self, experiment_id: str) -> bool:
        experiment = self.session.get(Experiment, experiment_id)
        if experiment is None:
            return False
        self.session.delete(experiment)
        self.session.commit()
        return True

    def list_page(
        self,
        *,
        page: int = 1,
        limit: int = 20,
        mode: str | None = None,
        method: str | None = None,
        created_from: date | None = None,
        created_to: date | None = None,
        sort: str | None = None,
        parent_id: str | None = None,
        originals_only: bool = False,
    ) -> tuple[list[Experiment], int]:
        """
        Сторінка експериментів і загальна кількість за фільтрами.
        Викидає ValueError для невідомого поля сортування.
        """
        stmt = select(Experiment)
        if mode is not None:
            stmt = stmt.where(Experiment.mode == mode)
        if method is not None:
            stmt = stmt.where(Experiment.methods.any(ExperimentMethod.method_id == method))
        if created_from is not None:
            stmt = stmt.where(Experiment.created_at >= _day_start(created_from))
        if created_to is not None:
            stmt = stmt.where(Experiment.created_at < _day_start(created_to + timedelta(days=1)))
        if parent_id is not None:
            stmt = stmt.where(Experiment.parent_id == parent_id)
        if originals_only:
            stmt = stmt.where(Experiment.parent_id.is_(None))

        total = self.session.scalar(select(func.count()).select_from(stmt.subquery()))

        items = self.session.scalars(
            stmt.options(*_EAGER)
            .order_by(*_parse_sort(sort))
            .offset((page - 1) * limit)
            .limit(limit)
        ).all()
        return list(items), total

    def find_similar(
        self,
        *,
        num_variables: int,
        n_multiplier: int,
        noise_distribution: str,
        sigma: float,
    ) -> list[Experiment]:
        """
        Дослідницькі експерименти з близькими параметрами задачі, у яких є хоча б одна
        комірка сітки з тим самим розподілом і близьким σ (див. sigma_bounds).
        """
        r_tol = max(1, round(num_variables * NUM_VARIABLES_REL_TOLERANCE))
        low, high = sigma_bounds(sigma)
        stmt = (
            select(Experiment)
            .where(
                Experiment.mode == 'research',
                # Повтори мають ті самі результати, що й оригінал, -- не рахуються двічі.
                Experiment.parent_id.is_(None),
                Experiment.n_multiplier == n_multiplier,
                Experiment.num_variables.between(num_variables - r_tol, num_variables + r_tol),
                Experiment.results.any(and_(
                    ExperimentResult.distribution == noise_distribution,
                    ExperimentResult.sigma.between(low, high),
                )),
            )
            .options(*_EAGER)
        )
        return list(self.session.scalars(stmt).all())

    def _replace_results(self, experiment: Experiment, cells: list[dict]) -> None:
        # Спершу видаляємо старі рядки, інакше вставка нової найкращої моделі
        # порушить первинний ключ best_models.
        experiment.results.clear()
        experiment.best_model = None
        self.session.flush()

        experiment.results = [
            ExperimentResult(
                method=method,
                distribution=cell.get('distribution'),
                sigma=cell.get('sigma'),
                kind='series' if 'mean_measure' in payload else 'single',
                payload=payload,
                mean_measure=payload.get('mean_measure', payload.get('measure')),
                win_rate_vs_ols=payload.get('win_rate_vs_ols'),
            )
            for cell in cells
            for method, payload in cell['results'].items()
        ]

        choice = select_best_grid(cells, experiment.data)
        if choice is not None:
            experiment.best_model = BestModel(
                method_id=choice.method,
                criterion=choice.criterion,
                score=choice.score,
                theta_hat=choice.theta_hat,
                ranking=choice.ranking,
            )


def _day_start(day: date) -> datetime:
    return datetime.combine(day, time.min, tzinfo=UTC)


def _parse_sort(sort: str | None) -> list:
    if not sort:
        return [Experiment.created_at.desc(), Experiment.id]
    field = sort.removeprefix('-')
    if field not in SORT_FIELDS:
        raise ValueError(f'Невідоме поле сортування: {field}. Допустимі: {", ".join(SORT_FIELDS)}')
    column = SORT_FIELDS[field]
    return [column.desc() if sort.startswith('-') else column.asc(), Experiment.id]
