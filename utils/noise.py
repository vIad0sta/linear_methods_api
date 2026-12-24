from enum import Enum
import numpy as np


class NoiseDistribution(Enum):
    NORMAL = "normal"
    UNIFORM = "uniform"
    MIXED = "mixed"


def generate_noise(distribution: NoiseDistribution, n: int, sigma: float, c: float = None, rng=None) -> np.ndarray:
    """
    Генерує вектор шуму E довжини n для заданого розподілу.

    Параметри:
    distribution (NoiseDistribution): Тип розподілу.
    n (int): Кількість спостережень.
    sigma (float): СКВ нормального розподілу.
    c (float | None): Півширина рівномірного розподілу [-c, c].
                      Якщо None і потрібен UNIFORM/MIXED — c = σ·√3
                      (рівномірний з тим самим СКВ, що й нормальний).
    rng (np.random.Generator | None): Генератор для відтворюваності.

    Повертає:
    np.ndarray: Вектор шуму форми (n,).
    """
    if rng is None:
        rng = np.random.default_rng()

    if c is None:
        c = sigma * np.sqrt(3)

    if distribution == NoiseDistribution.NORMAL:
        return rng.normal(loc=0.0, scale=sigma, size=n)

    elif distribution == NoiseDistribution.UNIFORM:
        return rng.uniform(low=-c, high=c, size=n)

    elif distribution == NoiseDistribution.MIXED:
        e_normal = rng.normal(loc=0.0, scale=sigma, size=n)
        e_uniform = rng.uniform(low=-c, high=c, size=n)
        return e_normal + e_uniform

    else:
        raise ValueError(f"Невідомий тип розподілу: {distribution}")