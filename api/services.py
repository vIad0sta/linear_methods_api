"""
Сценарії застосунку, спільні для HTTP API (api/routers) і браузерного інтерфейсу (ui/).

Обидві точки входу викликають ці функції, тож поведінка, валідація та коди помилок
однакові. Помилки повертаються як ApiError (формат схеми Error з openapi.yaml).
"""
from collections import defaultdict
from datetime import UTC, date, datetime
from statistics import mean
from typing import Any

from pydantic import ValidationError

from api.errors import ApiError, validation_error
from api.schemas import MethodId, RunRequest
from engine.methods import PLUGINS
from engine.runner import execute, first_cell_config, generate, generated_data, new_seed
from engine.validation import (
    has_intercept,
    mmpp_settings,
    noise_grid,
    preferences_compare_intercept,
    report_from_schema_errors,
    separate_mmpp_data,
    validate,
)
from storage import ExperimentRepository
from storage.best_model import select_best
from storage.repository import result_cells, sigma_bounds, to_jsonable
from storage.tables import Experiment

# Допуск для sparsity / error_rate при підборі експериментів з lad_mmpp.
MMPP_PARAM_TOLERANCE = 0.1


def not_found(experiment_id: str) -> ApiError:
    return ApiError(404, 'NOT_FOUND', f'Експеримент {experiment_id} не знайдено', field='id')


def _utc(value: datetime) -> datetime:
    # SQLite не зберігає часовий пояс; усі мітки часу в сховищі -- UTC.
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


# --- Подання експериментів ----------------------------------------------------------

def grid_view(cells: list[dict]) -> list[dict]:
    """Комірки сітки (схема GridCell) з найкращим методом кожної комірки."""
    view = []
    for cell in cells:
        choice = select_best(cell['results'])
        view.append({**cell, 'best_method': choice.method if choice else None})
    return view


def _mean_measures(experiment: Experiment) -> dict[str, float]:
    """Середня міра кожного методу за комірками сітки (для однієї комірки -- сама міра)."""
    values: dict[str, list[float]] = defaultdict(list)
    for row in experiment.results:
        if row.mean_measure is not None:
            values[row.method].append(row.mean_measure)
    return {method: mean(v) for method, v in values.items()}


def experiment_summary(experiment: Experiment) -> dict:
    """Схема ExperimentSummary."""
    best = experiment.best_model
    return {
        'id': experiment.id,
        'name': experiment.name,
        'mode': experiment.mode,
        'methods': experiment.method_ids,
        'seed': experiment.seed,
        'parent_id': experiment.parent_id,
        'created_at': _utc(experiment.created_at),
        'summary': {
            'mean_measure': _mean_measures(experiment),
            'best_method': best.method_id if best else None,
        },
    }


def effective_config(experiment: Experiment) -> dict:
    """
    Збережена конфігурація з фактичними параметрами синтезу переваг. Експерименти, збережені
    до появи явного mmpp у конфігурації, рахувалися зі значеннями, записаними в сховищі
    (experiment.sparsity / error_rate), -- вони й підставляються, щоб повторний запуск
    відтворював ті самі результати.
    """
    config = experiment.config
    if ('lad_mmpp' in config.get('methods', []) and 'mmpp' not in config
            and experiment.sparsity is not None and experiment.error_rate is not None):
        config = {**config, 'mmpp': {'sparsity': experiment.sparsity, 'error_rate': experiment.error_rate}}
    if ('lad_signs' in config.get('methods', []) and config.get('data_source') == 'generated'
            and 'intercept_sign_known' not in config):
        # До появи known_signs_share / intercept_sign_known знаки бралися для всіх коефіцієнтів.
        config = {**config, 'known_signs_share': 1.0, 'intercept_sign_known': True}
    if ('lad_mmpp' in config.get('methods', []) and config.get('data_source') == 'generated'
            and 'compare_intercept' not in (config.get('mmpp') or {})):
        # До появи compare_intercept синтетичні експерти порівнювали й вільний член.
        config = {**config, 'mmpp': {**(config.get('mmpp') or {}), 'compare_intercept': True}}
    return config


def with_mmpp_settings(config: dict) -> dict:
    """
    Конфігурація з фактичними параметрами синтезу переваг (для збереження й імпорту), щоб
    відтворення не залежало від значень за замовчуванням.
    """
    if 'lad_mmpp' not in config.get('methods', []):
        return config
    return {**config, 'mmpp': {**mmpp_settings(config),
                               'compare_intercept': preferences_compare_intercept(config)}}


def data_view(data: dict | None) -> dict | None:
    """
    Дані експерименту для відповіді. Реалізація випадкової величини -- поле E; в експериментах,
    збережених або імпортованих раніше, вона записана як delta і перейменовується тут.
    """
    if not data or 'delta' not in data:
        return data
    view = {key: value for key, value in data.items() if key != 'delta'}
    view.setdefault('E', data['delta'])
    return view


def experiment_detail(experiment: Experiment) -> dict:
    """Схема ExperimentDetail."""
    best = experiment.best_model
    cells = result_cells(experiment)
    return {
        'id': experiment.id,
        'name': experiment.name,
        'mode': experiment.mode,
        'parent_id': experiment.parent_id,
        'parent_name': experiment.parent.name if experiment.parent is not None else None,
        'reruns': [{'id': r.id, 'name': r.name, 'created_at': _utc(r.created_at)} for r in experiment.reruns],
        'config': effective_config(experiment),
        'seed': experiment.seed,
        'data': data_view(experiment.data),
        'results': cells[0]['results'] if cells else {},
        'grid': grid_view(cells),
        'graph': experiment.graph,
        'best_model': None if best is None else {
            'method': best.method_id,
            'criterion': best.criterion,
            'score': best.score,
            'theta_hat': best.theta_hat,
            'ranking': best.ranking,
            'updated_at': _utc(best.updated_at),
        },
        'created_at': _utc(experiment.created_at),
    }


def list_experiments(
    repo: ExperimentRepository,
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
) -> dict:
    """Схема ExperimentList."""
    try:
        items, total = repo.list_page(page=page, limit=limit, mode=mode, method=method,
                                      created_from=created_from, created_to=created_to, sort=sort,
                                      parent_id=parent_id, originals_only=originals_only)
    except ValueError as exc:
        raise ApiError(400, 'INVALID_SORT', str(exc), field='sort') from exc
    return {'items': [experiment_summary(e) for e in items], 'total': total}


def get_experiment(repo: ExperimentRepository, experiment_id: str) -> dict:
    experiment = repo.get(experiment_id)
    if experiment is None:
        raise not_found(experiment_id)
    return experiment_detail(experiment)


def import_cells(config: dict, results: dict | None, grid: list[dict] | None) -> list[dict] | None:
    """
    Комірки для POST /experiments: grid як є, а results -- як одна комірка з першим
    розподілом і σ конфігурації (так зберігались експерименти до появи сітки).
    """
    if grid is not None:
        return grid
    if not results:
        return None
    distribution, sigma = noise_grid(config.get('noise'))[0]
    return [{'distribution': distribution, 'sigma': sigma, 'results': results}]


def delete_experiment(repo: ExperimentRepository, experiment_id: str) -> None:
    """
    Видалення експерименту разом із результатами й найкращою моделлю.

    Службовий метод: через API та інтерфейс користувача недоступний (маршрути видалення
    не реєструються), лишений для адміністрування сховища з коду.
    """
    if not repo.delete(experiment_id):
        raise not_found(experiment_id)


# --- Запуск ---------------------------------------------------------------------------

def _wants_validation_only(body: Any) -> bool:
    config = body.get('config') if isinstance(body, dict) else None
    return isinstance(config, dict) and config.get('validate_only') is True


def _stored_config(config: dict, seed: int) -> dict:
    """Конфігурація для збереження з фактичним seed і параметрами синтезу переваг."""
    return with_mmpp_settings({**config, 'seed': seed})


def _default_name(config: dict) -> str:
    stamp = datetime.now(UTC).strftime('%Y-%m-%d %H:%M')
    return f'Експеримент {stamp} ({", ".join(config["methods"])})'


def run_experiment(body: Any, repo: ExperimentRepository) -> dict:
    """
    POST /experiments/run: тіло RunRequest -> ValidationReport | GeneratedData | RunResult.
    """
    try:
        request = RunRequest.model_validate(body)
    except ValidationError as exc:
        # validate_only: звіт з кодом 200 навіть для запиту, що не відповідає схемі.
        if _wants_validation_only(body):
            return report_from_schema_errors(exc.errors())
        raise validation_error(exc.errors()) from exc

    experiment = None
    if request.experiment_id is not None:
        experiment = repo.get(request.experiment_id)
        if experiment is None:
            raise not_found(request.experiment_id)
        config = effective_config(experiment)
    else:
        config = request.config.model_dump(mode='json', exclude_none=True)

    report = validate(config)
    if config.get('validate_only'):
        return report.as_dict()
    if not report.valid:
        first = report.errors[0]
        raise ApiError(400, first['code'], first['message'], field=first['field'])

    seed = config.get('seed')
    if seed is None:
        seed = experiment.seed if experiment is not None and experiment.seed is not None else new_seed()

    if config.get('generate_only'):
        # Для сітки -- дані першої комбінації розподіл × σ.
        return to_jsonable(generated_data(generate(first_cell_config(config), seed, 0), seed))

    output = execute(config, seed)
    single = config['repetitions'] == 1
    data = generated_data(output.first, seed)
    response = {'experiment_id': None, 'parent_id': None, 'seed': seed, 'results': output.results,
                'grid': grid_view(output.cells)}
    if separate_mmpp_data(config):
        # ММПП і решта методів працювали на різних даних -- для застереження в інтерфейсі.
        response['separate_mmpp_data'] = True
    if config.get('return_data'):
        response['data'] = data
        if output.first.graph is not None:
            response['graph'] = output.first.graph

    # Дані зберігаються для одиночного запуску (потрібні для вибору найкращої моделі)
    # або на явний запит return_data; для серії -- лише перше повторення.
    stored_data = data if single or config.get('return_data') else None
    stored_graph = output.first.graph if stored_data is not None else None

    if experiment is not None and not experiment.results:
        # Перший запуск експерименту без результатів (напр., імпортованої конфігурації) заповнює його самого.
        repo.save_results(experiment, output.cells, data=stored_data, graph=stored_graph, seed=seed)
        response['experiment_id'] = experiment.id
    elif experiment is not None:
        # Повторний запуск -- окремий експеримент із посиланням на оригінал; оригінал не змінюється.
        # Повтор повтору теж посилається на оригінал, тож усі повтори зібрано в одному місці.
        original = experiment.parent or experiment
        rerun = repo.create(
            name=f'{original.name} (повтор {len(original.reruns) + 1})',
            mode=experiment.mode,
            config=_stored_config(config, seed),
            data=stored_data,
            cells=output.cells,
            graph=stored_graph,
            seed=seed,
            parent_id=original.id,
        )
        response['experiment_id'] = rerun.id
        response['parent_id'] = original.id
    elif config.get('save'):
        created = repo.create(
            name=config.get('name') or _default_name(config),
            mode='operational' if single else 'research',
            config=_stored_config(config, seed),
            data=stored_data,
            cells=output.cells,
            graph=stored_graph,
            seed=seed,
        )
        response['experiment_id'] = created.id

    return to_jsonable(response)


# --- Рекомендація методу --------------------------------------------------------------

def _not_applicable(has_sign_info: bool, has_expert_info: bool, nonnegative: bool) -> dict[str, str]:
    reasons = {}
    if not has_sign_info:
        reasons[MethodId.LAD_SIGNS.value] = 'Знаки коефіцієнтів невідомі'
    if not has_expert_info:
        reasons[MethodId.LAD_MMPP.value] = 'Немає експертних переваг'
    elif not nonnegative:
        reasons[MethodId.LAD_MMPP.value] = 'ММПП вимагає невід\'ємних коефіцієнтів'
    return reasons


def _close(stored: float | None, requested: float | None) -> bool:
    return stored is None or requested is None or abs(stored - requested) <= MMPP_PARAM_TOLERANCE


def recommend_method(
    repo: ExperimentRepository,
    *,
    num_variables: int,
    n_multiplier: int,
    noise_distribution: str,
    sigma: float,
    has_sign_info: bool = False,
    has_expert_info: bool = False,
    nonnegative: bool = False,
    sparsity: float | None = None,
    error_rate: float | None = None,
    include_intercept: bool = True,
) -> dict:
    """GET /methods/best: схема Recommendation або ApiError NOT_ENOUGH_DATA."""
    not_applicable = _not_applicable(has_sign_info, has_expert_info, nonnegative)
    similar = repo.find_similar(
        num_variables=num_variables,
        n_multiplier=n_multiplier,
        noise_distribution=noise_distribution,
        sigma=sigma,
    )

    # Серійні результати близьких комірок (той самий розподіл, близьке σ) за застосовними методами.
    low, high = sigma_bounds(sigma)
    measures: dict[str, list[float]] = defaultdict(list)
    win_rates: dict[str, list[float]] = defaultdict(list)
    used: dict[str, list[str]] = defaultdict(list)
    cell_best: list[str] = []  # найкращий застосовний метод кожної близької комірки
    for experiment in similar:
        if has_intercept(experiment.config) != include_intercept:
            continue  # модель з вільним членом і без нього -- різні задачі
        cells: dict[tuple, list] = defaultdict(list)
        for result in experiment.results:
            if result.kind != 'series' or result.mean_measure is None:
                continue
            if result.distribution != noise_distribution or result.sigma is None:
                continue
            if not low <= result.sigma <= high or result.method in not_applicable:
                continue
            if result.method == MethodId.LAD_MMPP.value and not (
                _close(experiment.sparsity, sparsity) and _close(experiment.error_rate, error_rate)
            ):
                continue
            cells[(result.distribution, result.sigma)].append(result)
        for rows in cells.values():
            cell_best.append(min(rows, key=lambda row: row.mean_measure).method)
            for row in rows:
                measures[row.method].append(row.mean_measure)
                if row.win_rate_vs_ols is not None:
                    win_rates[row.method].append(row.win_rate_vs_ols)
                used[row.method].append(experiment.id)

    if not measures:
        raise ApiError(404, 'NOT_ENOUGH_DATA',
                       'У сховищі немає близьких експериментів. '
                       'Спершу проведіть дослідження зі збереженням результатів.')

    ranking = sorted(
        (
            {
                'method': method,
                'expected_mean_measure': mean(values),
                'win_rate_vs_ols': mean(win_rates[method]) if win_rates[method] else None,
                'experiments_used': list(dict.fromkeys(used[method])),
            }
            for method, values in measures.items()
        ),
        key=lambda item: item['expected_mean_measure'],
    )
    recommended = ranking[0]
    wins = sum(best == recommended['method'] for best in cell_best)
    rationale = (
        f'За {len(recommended["experiments_used"])} близькими експериментами '
        f'({len(measures[recommended["method"]])} комбінацій розподілу та СКВ) метод '
        f'«{PLUGINS[recommended["method"]].name}» '
        f'має найменшу очікувану міру порівнянь {recommended["expected_mean_measure"]:.4f}; '
        f'найкращим він був у {wins} з {len(cell_best)} комбінацій'
    )

    return {
        'recommended': recommended['method'],
        'ranking': ranking,
        'not_applicable': [{'method': m, 'reason': r} for m, r in not_applicable.items()],
        'rationale': rationale + '.',
    }
