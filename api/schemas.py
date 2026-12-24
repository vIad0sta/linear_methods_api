from datetime import datetime
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, model_validator

# seed: SeedSequence приймає лише невід'ємні цілі, сховище -- BIGINT.
MAX_SEED = 2**63 - 1
# Найбільша кількість повторень серії (той самий ліміт перевіряє engine/validation.py).
MAX_REPETITIONS = 200


class MethodId(str, Enum):
    OLS = 'ols'
    LAD = 'lad'
    LAD_SIGNS = 'lad_signs'
    LAD_MMPP = 'lad_mmpp'


class NoiseDistributionId(str, Enum):
    NORMAL = 'normal'
    UNIFORM = 'uniform'
    MIXED = 'mixed'


class ExperimentMode(str, Enum):
    OPERATIONAL = 'operational'
    RESEARCH = 'research'


class MethodInfo(BaseModel):
    id: MethodId
    name: str
    section: str
    requires: list[str] = []
    nonnegative_only: bool = False
    description: str


class GraphRequest(BaseModel):
    """Рівно одне з полів `preference_matrix` або `expert_rankings` (+ `num_factors`)."""
    preference_matrix: list[list[int]] | None = None
    expert_rankings: list[list[int]] | None = None
    num_factors: int | None = Field(default=None, ge=2)

    @model_validator(mode='after')
    def _exactly_one_source(self):
        if (self.preference_matrix is None) == (self.expert_rankings is None):
            raise ValueError('Потрібно задати або матрицю переваг, або впорядкування експертів')
        if self.expert_rankings is not None and self.num_factors is None:
            raise ValueError('Для впорядкувань експертів потрібна кількість факторів')
        return self


class GraphEdge(BaseModel):
    from_: int = Field(alias='from')
    to: int

    model_config = {'populate_by_name': True}


class LinearConstraints(BaseModel):
    B: list[list[float]]
    b: list[float]


class GraphResponse(BaseModel):
    nodes: list[int]
    edges: list[GraphEdge]
    is_acyclic: bool
    cycles: list[list[int]]
    constraints: LinearConstraints | None
    message: str


def _check_interval(interval: tuple[float, float], label: str) -> None:
    if interval[0] >= interval[1]:
        raise ValueError(f'{label}: нижня межа має бути меншою за верхню')


MAX_SIGMAS = 10


class NoiseConfig(BaseModel):
    """
    Випадковий фактор. Один розподіл і σ (distribution, sigma) або сітка
    distributions × sigmas -- експеримент виконується для кожної комбінації.
    """
    distribution: NoiseDistributionId | None = None
    sigma: float | None = Field(default=None, ge=0)
    distributions: list[NoiseDistributionId] | None = Field(default=None, min_length=1,
                                                           max_length=len(NoiseDistributionId))
    sigmas: list[Annotated[float, Field(ge=0)]] | None = Field(default=None, min_length=1, max_length=MAX_SIGMAS)
    c: float | None = Field(default=None, gt=0)

    @model_validator(mode='after')
    def _check(self):
        if (self.distribution is None) == (self.distributions is None):
            raise ValueError('Потрібно задати або один розподіл, або список розподілів')
        if (self.sigma is None) == (self.sigmas is None):
            raise ValueError('Потрібно задати або одне СКВ, або список СКВ')
        if self.distributions is not None and len(set(self.distributions)) != len(self.distributions):
            raise ValueError('Список розподілів містить повтори')
        if self.sigmas is not None and len(set(self.sigmas)) != len(self.sigmas):
            raise ValueError('Список СКВ містить повтори')
        return self


class GenerationConfig(BaseModel):
    num_variables: int = Field(ge=1, le=50)
    n_multiplier: int | None = Field(default=None, ge=2, le=5)
    n: int | None = Field(default=None, ge=1)
    theta_interval: tuple[float, float]
    x_interval: tuple[float, float]
    positive_only: bool = False
    theta0: float | None = None
    # Модель без вільного члена (приклад 2, примітка 2): A без стовпця одиниць, r коефіцієнтів.
    include_intercept: bool = True

    @model_validator(mode='after')
    def _check(self):
        if self.n_multiplier is None and self.n is None:
            raise ValueError('Потрібно задати кратність кількості спостережень або саму кількість спостережень')
        _check_interval(self.theta_interval, 'Інтервал коефіцієнтів')
        _check_interval(self.x_interval, 'Інтервал вхідних змінних')
        return self


class ProvidedData(BaseModel):
    A: list[list[float]]
    y: list[float] | None = None
    theta_true: list[float] | None = None
    # Реалізація випадкової величини, задана окремо: спостереження = y + E або A·theta_true + E.
    E: list[float] | None = None

    @model_validator(mode='after')
    def _exactly_one_target(self):
        if (self.y is None) == (self.theta_true is None):
            raise ValueError('Потрібно задати або спостереження, або істинні коефіцієнти')
        return self


class MmppSynthesis(BaseModel):
    sparsity: float = Field(default=0.0, ge=0, le=1)
    error_rate: float = Field(default=0.0, ge=0, le=1)
    # Експерти порівнюють лише фактори (приклад 2); true -- й вільний член (експерименти, збережені раніше).
    compare_intercept: bool = False


class RunConfig(BaseModel):
    methods: list[MethodId] = Field(min_length=1)
    data_source: Literal['generated', 'provided']
    generation: GenerationConfig | None = None
    data: ProvidedData | None = None
    noise: NoiseConfig | None = None
    repetitions: int = Field(ge=1, le=MAX_REPETITIONS)
    sign_constraints: list[Literal['+', '-'] | None] | None = None
    # Генерація для lad_signs: частка коефіцієнтів при вхідних змінних із відомим знаком
    # і чи відомий знак вільного члена (у прикладі 1 вільний член не обмежується).
    known_signs_share: float = Field(default=1.0, ge=0, le=1)
    intercept_sign_known: bool = False
    preferences: GraphRequest | None = None
    mmpp: MmppSynthesis | None = None
    extra_constraints: LinearConstraints | None = None
    accuracy_threshold: float = 0.12
    seed: int | None = Field(default=None, ge=0, le=MAX_SEED)
    save: bool = False
    name: str | None = None
    validate_only: bool = False
    generate_only: bool = False
    return_data: bool = False

    @model_validator(mode='after')
    def _check(self):
        if self.data_source == 'generated' and self.generation is None:
            raise ValueError('Для згенерованих даних потрібні параметри генерації')
        if self.data_source == 'provided' and self.data is None:
            raise ValueError('Для даних користувача потрібні самі дані')
        if self.validate_only and self.generate_only:
            raise ValueError('Режими «лише перевірка» і «лише генерація даних» взаємовиключні')
        return self


class RunRequest(BaseModel):
    """Рівно одне з полів `experiment_id` або `config`."""
    experiment_id: str | None = None
    config: RunConfig | None = None

    @model_validator(mode='after')
    def _exactly_one_source(self):
        if (self.experiment_id is None) == (self.config is None):
            raise ValueError('Потрібно передати або ідентифікатор експерименту, або конфігурацію запуску')
        return self


class ExperimentData(BaseModel):
    """Дані імпортованого експерименту; додаткові поля (E, preference_matrix, ...) зберігаються як є."""
    model_config = ConfigDict(extra='allow')

    A: list[list[float]]
    y: list[float]
    theta: list[float] | None = None


class SingleRunResultIn(BaseModel):
    """Результат одиночного запуску (схема SingleRunResult); додаткові поля дозволені."""
    model_config = ConfigDict(extra='allow')

    status: Literal['optimal', 'infeasible']
    theta_hat: list[float] | None = None
    objective: float | None = None
    measure: float | None = None
    time_ms: float | None = None
    all_signs_correct: bool | None = None


class SeriesResultIn(BaseModel):
    """Результат серії повторень (схема SeriesResult); додаткові поля дозволені."""
    model_config = ConfigDict(extra='allow')

    mean_measure: float | None
    min_measure: float | None = None
    max_measure: float | None = None
    win_rate_vs_ols: float | None = Field(default=None, ge=0, le=1)
    share_within_threshold: float | None = Field(default=None, ge=0, le=1)
    failed_runs: int | None = Field(default=None, ge=0)
    mean_time_ms: float | None = None
    cycle_detected_share: float | None = Field(default=None, ge=0, le=1)
    all_signs_correct_runs: int | None = Field(default=None, ge=0)
    all_signs_correct_share: float | None = Field(default=None, ge=0, le=1)


def _result_kind(value: Any) -> str | None:
    """Варіант oneOf: SingleRunResult має status, SeriesResult -- mean_measure."""
    if isinstance(value, SingleRunResultIn):  # серіалізація вже провалідованих моделей
        return 'SingleRunResult'
    if isinstance(value, SeriesResultIn):
        return 'SeriesResult'
    if not isinstance(value, dict):
        return None
    return 'SeriesResult' if 'mean_measure' in value and 'status' not in value else 'SingleRunResult'


ResultIn = Annotated[
    Annotated[SingleRunResultIn, Tag('SingleRunResult')] | Annotated[SeriesResultIn, Tag('SeriesResult')],
    Discriminator(_result_kind),
]


class GridCellIn(BaseModel):
    """Комірка сітки distributions × sigmas з результатами (схема GridCell)."""
    distribution: NoiseDistributionId | None = None
    sigma: float | None = Field(default=None, ge=0)
    results: dict[MethodId, ResultIn]


class ExperimentCreate(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    mode: ExperimentMode
    config: RunConfig
    data: ExperimentData | None = None
    results: dict[MethodId, ResultIn] | None = None
    grid: list[GridCellIn] | None = Field(default=None, min_length=1)

    @model_validator(mode='after')
    def _results_or_grid(self):
        if self.results is not None and self.grid is not None:
            raise ValueError('Потрібно передати не більше одного з полів: результати або сітка результатів')
        return self


class ExperimentCreated(BaseModel):
    id: str


class BestModel(BaseModel):
    method: MethodId
    criterion: Literal['mean_measure', 'measure', 'residual_mae']
    score: float
    theta_hat: list[float] | None = None
    ranking: list[dict[str, Any]]
    updated_at: datetime


class ExperimentSummary(BaseModel):
    id: str
    name: str
    mode: ExperimentMode
    methods: list[MethodId]
    seed: int | None = None
    parent_id: str | None = None
    created_at: datetime
    summary: dict[str, Any]


class ExperimentList(BaseModel):
    items: list[ExperimentSummary]
    total: int


class RerunInfo(BaseModel):
    id: str
    name: str
    created_at: datetime


class ExperimentDetail(BaseModel):
    id: str
    name: str
    mode: ExperimentMode
    parent_id: str | None = None
    parent_name: str | None = None
    reruns: list[RerunInfo] = []
    config: dict[str, Any]
    seed: int | None = None
    data: dict[str, Any] | None = None
    results: dict[str, dict[str, Any]]
    grid: list[dict[str, Any]]
    graph: dict[str, Any] | None = None
    best_model: BestModel | None = None
    created_at: datetime


class RankingItem(BaseModel):
    method: MethodId
    expected_mean_measure: float
    win_rate_vs_ols: float | None = None
    experiments_used: list[str]


class NotApplicable(BaseModel):
    method: MethodId
    reason: str


class Recommendation(BaseModel):
    recommended: MethodId
    ranking: list[RankingItem]
    not_applicable: list[NotApplicable]
    rationale: str
