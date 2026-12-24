from fastapi import APIRouter, Depends, Query

from api import services
from api.schemas import MethodInfo, NoiseDistributionId, Recommendation
from engine.methods import PLUGINS
from storage import ExperimentRepository, get_repository

router = APIRouter(prefix='/methods', tags=['methods'])

# Алгоритми, зареєстровані в мікроядрі (підрозділ 2.1).
METHODS: list[MethodInfo] = [MethodInfo(**plugin.info()) for plugin in PLUGINS.values()]


@router.get('', response_model=list[MethodInfo], operation_id='listMethods',
            summary='Список алгоритмів')
def list_methods():
    return METHODS


@router.get('/best', response_model=Recommendation, operation_id='recommendMethod',
            summary='Рекомендація методу')
def recommend_method(
    num_variables: int = Query(..., ge=1, le=50),
    n_multiplier: int = Query(..., ge=2, le=5),
    noise_distribution: NoiseDistributionId = Query(...),
    sigma: float = Query(..., ge=0),
    has_sign_info: bool = False,
    has_expert_info: bool = False,
    nonnegative: bool = False,
    sparsity: float | None = Query(None, ge=0, le=1),
    error_rate: float | None = Query(None, ge=0, le=1),
    include_intercept: bool = True,
    repo: ExperimentRepository = Depends(get_repository),
):
    return services.recommend_method(
        repo,
        num_variables=num_variables, n_multiplier=n_multiplier,
        noise_distribution=noise_distribution.value, sigma=sigma,
        has_sign_info=has_sign_info, has_expert_info=has_expert_info, nonnegative=nonnegative,
        sparsity=sparsity, error_rate=error_rate, include_intercept=include_intercept,
    )
