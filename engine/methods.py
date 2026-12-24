"""
Мікроядро алгоритмів: кожен алгоритм підрозділу 2.1 реєструється як плагін у PLUGINS.

Плагіни -- тонкі адаптери над класами з models/:
    ols        -- LeastSquares._solve_ols (нормальні рівняння θ̂ = (AᵀA)⁻¹Aᵀy);
    lad        -- AdaptiveAlg1Step2 без обмежень на знаки;
    lad_signs  -- AdaptiveAlg1Step2 з ideal_theta_values (знаки θ);
    lad_mmpp   -- AdaptiveAlg1Step2MMPP з матрицею переваг (ММПП).
"""
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from models.adaptivealg2step2_v2 import AdaptiveAlg1Step2
from models.adaptivealg_mmpp import AdaptiveAlg1Step2MMPP
from models.least_squares import LeastSquares
from models.mmpp import TransitivityViolationError

# Рівень значущості для довірчого інтервалу в класах models/ (як у study.py).
ALPHA = 0.1


@dataclass
class Outcome:
    theta_hat: np.ndarray | None
    status: str  # 'optimal' | 'infeasible'
    objective: float | None
    cycles_detected: bool = False


@dataclass
class Context:
    """Дані одного повторення, доступні плагіну."""
    A: np.ndarray
    y: np.ndarray
    sigma: float = 0.0
    signs: list[str | None] | None = None
    preference_matrix: np.ndarray | None = None
    extra: dict | None = None

    @property
    def num_theta(self) -> int:
        return self.A.shape[1]

    @property
    def extra_constraints(self) -> tuple[np.ndarray, np.ndarray] | None:
        if self.extra is None:
            return None
        return np.asarray(self.extra['B'], dtype=float), np.asarray(self.extra['b'], dtype=float)


_INFEASIBLE = Outcome(None, 'infeasible', None)


def _theta(result: dict, num_theta: int) -> np.ndarray:
    return np.array([result[f'theta_{j}'] for j in range(num_theta)])


def _lp_outcome(result: dict, num_theta: int) -> Outcome:
    """Результат класів AdaptiveAlg1Step2* -> Outcome; objective = Σ z_i."""
    if 'message' in result:
        return _INFEASIBLE
    return Outcome(_theta(result, num_theta), 'optimal', float(result['z_sum']))


def _ols(ctx: Context) -> Outcome:
    try:
        theta = LeastSquares._solve_ols(ctx.A, ctx.y)
    except np.linalg.LinAlgError:  # AᵀA вироджена
        return _INFEASIBLE
    return Outcome(theta, 'optimal', float(np.sum((ctx.y - ctx.A @ theta) ** 2)))


def _lad(ctx: Context) -> Outcome:
    solver = AdaptiveAlg1Step2(ctx.A, ctx.y, ctx.num_theta, ctx.sigma, alpha=ALPHA,
                               extra_constraints=ctx.extra_constraints)
    return _lp_outcome(solver.solve(), ctx.num_theta)


def _lad_signs(ctx: Context) -> Outcome:
    # ideal_theta_values: знак значення задає обмеження θ_j ≥ 0 (> 0) або θ_j ≤ 0 (< 0).
    ideal = [1 if s == '+' else -1 if s == '-' else 0 for s in (ctx.signs or [])]
    solver = AdaptiveAlg1Step2(ctx.A, ctx.y, ctx.num_theta, ctx.sigma, alpha=ALPHA,
                               ideal_theta_values=ideal, extra_constraints=ctx.extra_constraints)
    return _lp_outcome(solver.solve(), ctx.num_theta)


def _lad_mmpp(ctx: Context) -> Outcome:
    try:
        solver = AdaptiveAlg1Step2MMPP(ctx.A, ctx.y, ctx.num_theta, ctx.sigma, alpha=ALPHA,
                                       preference_matrix=ctx.preference_matrix,
                                       extra_constraints=ctx.extra_constraints)
    except TransitivityViolationError:
        # Суперечлива експертна інформація: обмеження не сформовано, розв'язку немає.
        return Outcome(None, 'infeasible', None, cycles_detected=True)
    return _lp_outcome(solver.solve(), ctx.num_theta)


@dataclass(frozen=True)
class MethodPlugin:
    id: str
    name: str
    section: str
    description: str
    solve: Callable[[Context], Outcome]
    requires: tuple[str, ...] = field(default=())
    nonnegative_only: bool = False
    # Чи рахувати для методу частку повторень з правильно визначеними знаками всіх коефіцієнтів.
    # Для ММПП коефіцієнти невід'ємні за постановкою, тож міра знаків не має змісту.
    reports_signs: bool = False

    def info(self) -> dict:
        return {
            'id': self.id, 'name': self.name, 'section': self.section,
            'requires': list(self.requires), 'nonnegative_only': self.nonnegative_only,
            'description': self.description,
        }


PLUGINS: dict[str, MethodPlugin] = {
    plugin.id: plugin for plugin in (
        MethodPlugin(
            id='ols', name='МНК', section='2.1.1', solve=_ols, reports_signs=True,
            description='Метод найменших квадратів (мінімізація L2-норми залишків).',
        ),
        MethodPlugin(
            id='lad', name='МСМ без обмежень', section='2.1.2', solve=_lad, reports_signs=True,
            description='Метод найменших модулів як задача лінійного програмування.',
        ),
        MethodPlugin(
            id='lad_signs', name='МСМ з обмеженнями на знаки', section='2.1.3', solve=_lad_signs,
            requires=('sign_constraints',), reports_signs=True,
            description='ЗЛП з обмеженнями на знаки коефіцієнтів θ.',
        ),
        MethodPlugin(
            id='lad_mmpp', name='МСМ з обмеженнями ММПП', section='2.1.5', solve=_lad_mmpp,
            requires=('expert_preferences',), nonnegative_only=True,
            description='ЗЛП з обмеженнями θᵢ ≥ θⱼ, породженими модифікованим методом парних порівнянь.',
        ),
    )
}
