"""
Вибір найкращої моделі експерименту.

Критерії в порядку пріоритету (менше значення -- краще):
  1. mean_measure  -- середня міра порівнянь серії (дослідницький режим);
  2. measure       -- міра порівнянь (2.19) одиночного запуску, якщо відомий theta_true;
  3. residual_mae  -- середній модуль залишків |y - Aθ̂| на даних експерименту.
     Використовується лише тоді, коли істинне θ невідоме. Критерій зміщений на
     користь МСМ, бо МСМ саме його і мінімізує.
Нездійсненні розв'язки (status = infeasible) не розглядаються.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass
class BestChoice:
    method: str
    criterion: str
    score: float
    theta_hat: list[float] | None
    ranking: list[dict]


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _usable(payload: dict) -> bool:
    return payload.get('status') != 'infeasible'


def _metric_scores(results: dict[str, dict], key: str) -> dict[str, float]:
    return {
        method: float(payload[key])
        for method, payload in results.items()
        if _usable(payload) and _is_finite_number(payload.get(key))
    }


def _residual_scores(results: dict[str, dict], data: dict | None) -> dict[str, float]:
    if not data or data.get('A') is None or data.get('y') is None:
        return {}
    try:
        A = np.asarray(data['A'], dtype=float)
        y = np.asarray(data['y'], dtype=float)
    except (TypeError, ValueError):
        return {}
    if A.ndim != 2 or A.shape[0] != y.shape[0]:
        return {}

    scores = {}
    for method, payload in results.items():
        theta = payload.get('theta_hat')
        if not _usable(payload) or not theta or len(theta) != A.shape[1]:
            continue
        scores[method] = float(np.mean(np.abs(y - A @ np.asarray(theta, dtype=float))))
    return scores


def select_best(results: dict[str, dict], data: dict | None = None) -> BestChoice | None:
    """Повертає найкращу модель або None, якщо жоден критерій не можна обчислити."""
    for criterion, scores in (
        ('mean_measure', _metric_scores(results, 'mean_measure')),
        ('measure', _metric_scores(results, 'measure')),
        ('residual_mae', _residual_scores(results, data)),
    ):
        if scores:
            break
    else:
        return None

    # За рівних значень перевага методу з більшою часткою перемог над МНК.
    ordered = sorted(
        scores,
        key=lambda m: (scores[m], -(results[m].get('win_rate_vs_ols') or 0.0), m),
    )
    best = ordered[0]
    return BestChoice(
        method=best,
        criterion=criterion,
        score=scores[best],
        theta_hat=results[best].get('theta_hat'),
        ranking=[{'method': m, 'score': scores[m]} for m in ordered],
    )


def select_best_grid(cells: list[dict], data: dict | None = None) -> BestChoice | None:
    """
    Найкраща модель експерименту з сіткою розподіл × σ.

    Одна комірка -- як select_best. Для кількох комірок оцінка методу -- середнє його
    оцінок за комірками (критерій першої комірки); враховуються лише методи, оцінені
    в усіх таких комірках. θ̂ для сітки не зберігається: у кожній комірці вона своя.
    Дані (A, y) стосуються лише першої комірки, тому для сітки критерій residual_mae
    не використовується.
    """
    if len(cells) == 1:
        return select_best(cells[0]['results'], data)

    choices = [c for c in (select_best(cell['results']) for cell in cells) if c is not None]
    if not choices:
        return None
    criterion = choices[0].criterion
    per_cell = [{r['method']: r['score'] for r in c.ranking} for c in choices if c.criterion == criterion]
    common = set.intersection(*(set(scores) for scores in per_cell))
    if not common:
        return None
    scores = {m: sum(cell[m] for cell in per_cell) / len(per_cell) for m in common}
    ordered = sorted(scores, key=lambda m: (scores[m], m))
    return BestChoice(
        method=ordered[0],
        criterion=criterion,
        score=scores[ordered[0]],
        theta_hat=None,
        ranking=[{'method': m, 'score': scores[m]} for m in ordered],
    )
