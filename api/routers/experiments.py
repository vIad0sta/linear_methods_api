from datetime import date
from typing import Any

from fastapi import APIRouter, Body, Depends, Query, status

from api import services
from api.schemas import (
    ExperimentCreate,
    ExperimentCreated,
    ExperimentDetail,
    ExperimentList,
    ExperimentMode,
    MethodId,
)
from storage import ExperimentRepository, get_repository

router = APIRouter(prefix='/experiments', tags=['experiments'])


@router.post('/run', operation_id='runExperiment',
             summary='Запуск дослідження (оперативний і дослідницький режими)')
def run_experiment(
    body: Any = Body(...),
    repo: ExperimentRepository = Depends(get_repository),
):
    # Тіло розбирається в сервісі: validate_only має повертати звіт навіть для запиту поза схемою.
    return services.run_experiment(body, repo)


@router.get('', response_model=ExperimentList, operation_id='listExperiments',
            summary='Список збережених експериментів')
def list_experiments(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    mode: ExperimentMode | None = None,
    method: MethodId | None = None,
    created_from: date | None = None,
    created_to: date | None = None,
    sort: str | None = Query(None, examples=['-created_at']),
    parent_id: str | None = None,
    originals_only: bool = False,
    repo: ExperimentRepository = Depends(get_repository),
):
    return services.list_experiments(
        repo, page=page, limit=limit,
        mode=mode.value if mode else None,
        method=method.value if method else None,
        created_from=created_from, created_to=created_to, sort=sort,
        parent_id=parent_id, originals_only=originals_only,
    )


@router.post('', status_code=status.HTTP_201_CREATED, response_model=ExperimentCreated,
             operation_id='createExperiment', summary='Збереження чи імпорт експерименту')
def create_experiment(
    experiment: ExperimentCreate,
    repo: ExperimentRepository = Depends(get_repository),
):
    payload = experiment.model_dump(mode='json', exclude_none=True, exclude={'results', 'grid'})
    # Результати -- як їх передано: явні null (напр. mean_measure: null) зберігаються.
    imported = experiment.model_dump(mode='json', exclude_unset=True, include={'results', 'grid'})
    created = repo.create(
        name=payload['name'],
        mode=payload['mode'],
        config=services.with_mmpp_settings(payload['config']),
        data=payload.get('data'),
        cells=services.import_cells(payload['config'], imported.get('results'), imported.get('grid')),
    )
    return {'id': created.id}


@router.get('/{id}', response_model=ExperimentDetail, operation_id='getExperiment',
            summary='Експеримент з результатами')
def get_experiment(id: str, repo: ExperimentRepository = Depends(get_repository)):
    return services.get_experiment(repo, id)


# Видалення експериментів через API недоступне: маршрут DELETE /experiments/{id} не реєструється
# (запит отримує 405). Сам метод залишено -- services.delete_experiment.
