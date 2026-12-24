"""
Модифікований метод парних порівнянь (ММПП): матриця переваг, граф, цикли, обмеження.
"""
import numpy as np

from engine.errors import InputError
from models.mmpp import ModifiedPairwiseComparison, TransitivityViolationError


def matrix_from_rankings(rankings: list[list[int]], num_factors: int) -> np.ndarray:
    """
    Колективна матриця переваг: [i][j] = 1, лише якщо ВСІ експерти
    одноголосно ставлять фактор i вище за j.
    """
    matrix = np.ones((num_factors, num_factors), dtype=int)
    np.fill_diagonal(matrix, 0)
    for k, ranking in enumerate(rankings):
        if sorted(ranking) != list(range(num_factors)):
            raise InputError('INVALID_RANKING',
                             f'Впорядкування експерта № {k + 1} має містити кожен фактор '
                             f'від 0 до {num_factors - 1} рівно один раз',
                             field=f'expert_rankings.{k}')
        position = {factor: pos for pos, factor in enumerate(ranking)}
        for i in range(num_factors):
            for j in range(num_factors):
                if i != j and position[i] > position[j]:
                    matrix[i, j] = 0
    return matrix


def check_matrix(matrix: list[list[int]]) -> np.ndarray:
    n = len(matrix)
    if n < 2 or any(len(row) != n for row in matrix):
        raise InputError('NOT_SQUARE', 'Матриця переваг має бути квадратною розміром не менше 2×2',
                         field='preference_matrix')
    arr = np.array(matrix, dtype=int)
    if not np.isin(arr, (0, 1)).all():
        raise InputError('INVALID_VALUE', 'Матриця переваг може містити лише 0 та 1',
                         field='preference_matrix')
    return arr


def preference_matrix(preferences: dict) -> np.ndarray:
    """Матриця переваг зі схеми Preferences (preference_matrix або expert_rankings)."""
    if preferences.get('preference_matrix') is not None:
        return check_matrix(preferences['preference_matrix'])
    return matrix_from_rankings(preferences['expert_rankings'], preferences['num_factors'])


def analyze(matrix: np.ndarray) -> dict:
    """
    Граф переваг, прості цикли та система обмежень θ_i ≥ θ_j у вигляді Bθ ≤ b
    (ModifiedPairwiseComparison). Результат -- схема GraphResponse.
    """
    n = matrix.shape[0]
    mmpp = ModifiedPairwiseComparison(preference_matrix=matrix)
    try:
        pairs = mmpp.solve()['constraints']
        cycles = []
    except TransitivityViolationError as exc:
        pairs = None
        cycles = [[int(v) for v in cycle] for cycle in exc.cycles]
    edges = [(int(i), int(j)) for i, j in mmpp.graph.edges()]

    constraints = None
    if pairs is not None:
        # θ_i ≥ θ_j  <=>  -θ_i + θ_j ≤ 0
        B = np.zeros((len(pairs), n))
        for row, (i, j) in enumerate(pairs):
            B[row, i] = -1.0
            B[row, j] = 1.0
        constraints = {'B': B.tolist(), 'b': [0.0] * len(pairs)}
        message = (f'Граф ациклічний; сформовано обмежень виду «коефіцієнт важливішого фактора '
                   f'не менший за коефіцієнт менш важливого»: {len(pairs)}.')
    else:
        message = (f'Виявлено {len(cycles)} цикл(ів): експертна інформація суперечлива, '
                   f'обмеження не сформовано.')

    return {
        'nodes': [int(v) for v in mmpp.graph.nodes()],
        'edges': [{'from': i, 'to': j} for i, j in edges],
        'is_acyclic': not cycles,
        'cycles': cycles,
        'constraints': constraints,
        'message': message,
    }
