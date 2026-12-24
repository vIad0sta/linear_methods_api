"""
Браузерний інтерфейс: сторінки (Jinja2) і фрагменти, які HTMX вставляє без перезавантаження.

Інтерфейс -- рівноправна з API точка входу: обидва викликають api/services.py,
тож валідація, обчислення і збереження однакові. Помилки (ApiError) показуються
фрагментом partials/error.html з кодом 200, бо HTMX не вставляє відповіді 4xx.
"""
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, Request, Response
from fastapi.templating import Jinja2Templates
from jinja2 import Undefined
from pydantic import BaseModel, Field, ValidationError

from api import services
from api.errors import ApiError, validation_error
from api.schemas import ExperimentMode, GraphRequest, MethodId, NoiseDistributionId
from engine.errors import InputError
from engine.methods import PLUGINS
from engine.preferences import analyze, preference_matrix
from engine.validation import Report, separate_mmpp_data
from storage import ExperimentRepository, get_repository
from ui.forms import form_to_config, form_to_preferences, variables_from_coefficients
from ui.labels import (
    CRITERION_NAMES,
    DISTRIBUTION_NAMES,
    MODE_NAMES,
    config_summary,
    distribution_name,
    field_label,
    method_name,
)

router = APIRouter(prefix='/ui', include_in_schema=False)

PAGE_SIZE = 20
UI_DIR = Path(__file__).parent
templates = Jinja2Templates(directory=UI_DIR / 'templates')


def _missing(value) -> bool:
    # Undefined -- поле відсутнє у відповіді (напр. win_rate_vs_ols для самого ols).
    return value is None or isinstance(value, Undefined)


def _num(value, digits: int = 4) -> str:
    if _missing(value):
        return '—'
    if isinstance(value, (bool, int)):
        return str(value)
    return f'{value:.{digits}f}'


def _pct(value) -> str:
    return '—' if _missing(value) else f'{value * 100:.0f}%'


templates.env.filters['num'] = _num
templates.env.filters['pct'] = _pct
templates.env.filters['method'] = method_name
templates.env.filters['dist'] = distribution_name
templates.env.filters['field'] = field_label
templates.env.globals['PLUGINS'] = PLUGINS
templates.env.globals['DISTRIBUTION_NAMES'] = DISTRIBUTION_NAMES
templates.env.globals['MODE_NAMES'] = MODE_NAMES
templates.env.globals['CRITERION_NAMES'] = CRITERION_NAMES


def asset_version(path: str) -> int:
    """Версія статичного файлу (час зміни): після правки app.js браузер не бере стару копію з кешу."""
    return int((UI_DIR / 'static' / path).stat().st_mtime)


templates.env.globals['asset_version'] = asset_version


def render(request: Request, name: str, **context) -> Response:
    return templates.TemplateResponse(request, name, context)


def render_error(request: Request, exc: ApiError) -> Response:
    return render(request, 'partials/error.html', error=exc)


# --- Подання результатів --------------------------------------------------------------

def results_view(results: dict, data: dict | None = None) -> dict:
    """Таблиця результатів, найкращий метод і дані для графіка (Chart.js)."""
    single = any('status' in r for r in results.values())
    key = 'measure' if single else 'mean_measure'
    scored = {m: r.get(key) for m, r in results.items() if r.get(key) is not None}
    best = min(scored, key=scored.get) if scored else None

    if single:
        thetas = {m: r['theta_hat'] for m, r in results.items() if r.get('theta_hat')}
        size = max((len(t) for t in thetas.values()), default=0)
        datasets = [{'label': method_name(m), 'data': t} for m, t in thetas.items()]
        if data and data.get('theta'):
            datasets.insert(0, {'label': 'Істинні значення', 'data': data['theta']})
            if data.get('mmpp'):
                # Окремі дані ММПП: його оцінки порівнюються з коефіцієнтами за модулем.
                datasets.insert(1, {'label': 'Істинні значення (дані ММПП)', 'data': data['mmpp']['theta']})
        first = 1 if data and data.get('intercept') is False else 0  # без вільного члена -- з 1
        chart = {'labels': [f'Коефіцієнт {j + first}' for j in range(size)], 'datasets': datasets,
                 'title': 'Оцінки коефіцієнтів'} if datasets else None
    else:
        methods = list(results)
        chart = {
            'labels': [method_name(m) for m in methods],
            'datasets': [
                {'label': label, 'data': [results[m].get(field) for m in methods]}
                for label, field in (('середня міра', 'mean_measure'), ('мінімальна', 'min_measure'),
                                     ('максимальна', 'max_measure'))
            ],
            'title': 'Міра порівнянь за методами (менше — краще)',
        }
    return {'single': single, 'best': best, 'chart': chart, 'chart_id': _chart_id()}


def _chart_id() -> str:
    return f'chart-{uuid4().hex[:8]}'


def grid_view(cells: list[dict]) -> dict | None:
    """Зведення сітки розподілів і СКВ: таблиця мір за комбінаціями і графіки; None для однієї комбінації."""
    if len(cells) <= 1:
        return None
    single = any('status' in r for cell in cells for r in cell['results'].values())
    key = 'measure' if single else 'mean_measure'
    methods = list(dict.fromkeys(m for cell in cells for m in cell['results']))
    distributions = list(dict.fromkeys(cell['distribution'] for cell in cells))
    sigmas = list(dict.fromkeys(cell['sigma'] for cell in cells))
    value = {(c['distribution'], c['sigma'], m): r.get(key) for c in cells for m, r in c['results'].items()}

    def series(d, values, m):
        return [value.get((d, s, m)) for s in values] if d is not None else []

    if len(sigmas) > 1:
        charts = [{
            'id': _chart_id(), 'type': 'line',
            'title': f'Розподіл «{distribution_name(d)}»: міра залежно від СКВ (менше — краще)',
            'labels': [f'СКВ {s:g}' for s in sigmas],
            'datasets': [{'label': method_name(m), 'data': series(d, sigmas, m)} for m in methods],
        } for d in distributions]
    else:
        charts = [{
            'id': _chart_id(), 'type': 'bar',
            'title': f'Міра за розподілами, СКВ = {sigmas[0]:g} (менше — краще)',
            'labels': [distribution_name(d) for d in distributions],
            'datasets': [{'label': method_name(m), 'data': [value.get((d, sigmas[0], m)) for d in distributions]}
                         for m in methods],
        }]
    return {
        'single': single, 'methods': methods, 'charts': charts,
        'rows': [{**cell, 'values': {m: cell['results'].get(m, {}).get(key) for m in methods},
                  'view': results_view(cell['results'])} for cell in cells],
    }


def render_results(request: Request, response: dict, **extra) -> Response:
    view = results_view(response['results'], response.get('data'))
    return render(request, 'partials/results.html', response=response, view=view,
                  grid=grid_view(response.get('grid') or []), **extra)


# --- Запуск ----------------------------------------------------------------------------

EXAMPLE_DATA_PATH = UI_DIR / 'static' / 'example_data.json'
# Приклад з реалізацією випадкової величини, заданою окремо від відгуку (поле E).
EXAMPLE_E_PATH = UI_DIR / 'static' / 'example_data_E.json'


@router.get('')
def run_page(request: Request):
    return render(request, 'run.html', distributions=[d.value for d in NoiseDistributionId],
                  example_data=EXAMPLE_DATA_PATH.read_text(encoding='utf-8').strip(),
                  example_data_e=EXAMPLE_E_PATH.read_text(encoding='utf-8').strip())


def _form_error(exc: InputError) -> ApiError:
    return ApiError(400, exc.code, exc.message, field=exc.field)


@router.post('/validate')
async def validate_form(request: Request, repo: ExperimentRepository = Depends(get_repository)):
    try:
        config = form_to_config(await request.form())
    except InputError as exc:
        # Помилка структури даних користувача -- у тому ж звіті, що й решта перевірок.
        report = Report()
        report.error('dimensions', exc.field, exc.code, exc.message)
        return render(request, 'partials/report.html', report=report.as_dict())
    report = services.run_experiment(
        {'config': {**config, 'validate_only': True, 'generate_only': False}}, repo)
    return render(request, 'partials/report.html', report=report)


@router.post('/generate')
async def generate_form(request: Request, repo: ExperimentRepository = Depends(get_repository)):
    try:
        config = form_to_config(await request.form())
        data = services.run_experiment(
            {'config': {**config, 'generate_only': True, 'validate_only': False}}, repo)
    except InputError as exc:
        return render_error(request, _form_error(exc))
    except ApiError as exc:
        return render_error(request, exc)
    return render(request, 'partials/generated.html', data=data)


@router.post('/run')
async def run_form(request: Request, repo: ExperimentRepository = Depends(get_repository)):
    try:
        config = form_to_config(await request.form())
    except InputError as exc:
        return render_error(request, _form_error(exc))
    # Для одиночного запуску дані потрібні графіку оцінок проти істинних коефіцієнтів.
    if str(config.get('repetitions')) == '1':
        config['return_data'] = True
    try:
        response = services.run_experiment(
            {'config': {**config, 'validate_only': False, 'generate_only': False}}, repo)
    except ApiError as exc:
        return render_error(request, exc)
    return render_results(request, response)


# --- Експерименти ---------------------------------------------------------------------

def _experiment_table(request: Request, repo: ExperimentRepository, *, page: int, mode: str | None,
                      method: str | None, kind: str | None, template: str) -> Response:
    listing = services.list_experiments(repo, page=page, limit=PAGE_SIZE, mode=mode, method=method,
                                        originals_only=kind == 'originals')
    pages = max(1, -(-listing['total'] // PAGE_SIZE))
    return render(request, template, listing=listing, page=page, pages=pages,
                  mode=mode or '', method=method or '', kind=kind or '',
                  modes=[m.value for m in ExperimentMode], methods=[m.value for m in MethodId])


def _filters(request: Request) -> dict:
    params = request.query_params
    page = params.get('page', '1')
    return {
        'page': max(1, int(page)) if page.isdigit() else 1,
        'mode': params.get('mode') if params.get('mode') in {m.value for m in ExperimentMode} else None,
        'method': params.get('method') if params.get('method') in {m.value for m in MethodId} else None,
        'kind': 'originals' if params.get('kind') == 'originals' else None,
    }


@router.get('/experiments')
def experiments_page(request: Request, repo: ExperimentRepository = Depends(get_repository)):
    return _experiment_table(request, repo, template='experiments.html', **_filters(request))


@router.get('/experiments/table')
def experiments_table(request: Request, repo: ExperimentRepository = Depends(get_repository)):
    return _experiment_table(request, repo, template='partials/experiment_table.html', **_filters(request))


@router.get('/experiments/{experiment_id}')
def experiment_page(request: Request, experiment_id: str,
                    repo: ExperimentRepository = Depends(get_repository)):
    try:
        detail = services.get_experiment(repo, experiment_id)
    except ApiError as exc:
        return render(request, 'not_found.html', error=exc)
    # Посилання на збереження в заголовку результатів на сторінці самого експерименту не потрібне.
    response = {'experiment_id': None, 'seed': detail['seed'], 'results': detail['results'],
                'grid': detail['grid'], 'data': detail['data'], 'graph': detail['graph'],
                'separate_mmpp_data': separate_mmpp_data(detail['config'])}
    view = results_view(detail['results'], detail['data']) if detail['results'] else None
    return render(request, 'experiment.html', detail=detail, response=response, view=view,
                  grid=grid_view(detail['grid']), summary=config_summary(detail['config']))


@router.post('/experiments/{experiment_id}/rerun')
def rerun_experiment(request: Request, experiment_id: str,
                     repo: ExperimentRepository = Depends(get_repository)):
    try:
        response = services.run_experiment({'experiment_id': experiment_id}, repo)
    except ApiError as exc:
        return render_error(request, exc)
    return render_results(request, response)


# Видалення експериментів в інтерфейсі недоступне (див. services.delete_experiment).


# --- Рекомендація ---------------------------------------------------------------------

class RecommendQuery(BaseModel):
    """Ті самі обмеження, що й у параметрів GET /methods/best."""
    num_variables: int = Field(ge=1, le=50)
    n_multiplier: int = Field(ge=2, le=5)
    noise_distribution: NoiseDistributionId
    sigma: float = Field(ge=0)
    has_sign_info: bool = False
    has_expert_info: bool = False
    nonnegative: bool = False
    sparsity: float | None = Field(default=None, ge=0, le=1)
    error_rate: float | None = Field(default=None, ge=0, le=1)


@router.get('/recommend')
def recommend_page(request: Request):
    return render(request, 'recommend.html', distributions=[d.value for d in NoiseDistributionId])


@router.get('/recommend/result')
def recommend_result(request: Request, repo: ExperimentRepository = Depends(get_repository)):
    params = {k: v for k, v in request.query_params.items() if v != ''}
    try:
        if 'num_coefficients' in params:
            params['num_variables'] = variables_from_coefficients(params.pop('num_coefficients'), 'num_variables')
        query = RecommendQuery.model_validate(params)
        recommendation = services.recommend_method(
            repo, **{**query.model_dump(), 'noise_distribution': query.noise_distribution.value})
    except InputError as exc:
        return render_error(request, _form_error(exc))
    except ValidationError as exc:
        return render_error(request, validation_error(exc.errors()))
    except ApiError as exc:
        return render_error(request, exc)
    return render(request, 'partials/recommendation.html', rec=recommendation)


# --- Граф ММПП ------------------------------------------------------------------------

@router.get('/mmpp')
def mmpp_page(request: Request):
    return render(request, 'mmpp.html')


@router.post('/mmpp/graph')
async def mmpp_graph(request: Request):
    try:
        body = GraphRequest.model_validate(form_to_preferences(await request.form()))
        graph = analyze(preference_matrix(body.model_dump()))
    except ValidationError as exc:
        return render_error(request, validation_error(exc.errors()))
    except InputError as exc:
        return render_error(request, ApiError(400, exc.code, exc.message, field=exc.field))
    return render(request, 'partials/graph.html', graph=graph)
