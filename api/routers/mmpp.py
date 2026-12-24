from fastapi import APIRouter

from api.errors import ApiError
from api.schemas import GraphRequest, GraphResponse
from engine.errors import InputError
from engine.preferences import analyze, preference_matrix

router = APIRouter(prefix='/mmpp', tags=['mmpp'])


@router.post('/graph', response_model=GraphResponse, response_model_by_alias=True,
             operation_id='buildPreferenceGraph',
             summary='Граф переваг, пошук циклів, формування обмежень')
def build_preference_graph(request: GraphRequest):
    try:
        matrix = preference_matrix(request.model_dump())
    except InputError as exc:
        raise ApiError(400, exc.code, exc.message, field=exc.field) from exc
    return analyze(matrix)
