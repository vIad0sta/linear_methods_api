from ortools.linear_solver import pywraplp
import numpy as np
from sympy.integrals.transforms import inverse_laplace_transform
from sympy.abc import s, t
from scipy.stats import norm

from utils.noise import NoiseDistribution, generate_noise


class AdaptiveAlg1Step2:
    def __init__(
        self,
        A,
        y,
        num_theta,
        sigma,
        alpha=0.1,
        ideal_theta_values=None,
        distribution: NoiseDistribution = NoiseDistribution.NORMAL,
        c: float = None,
        rng=None,
        extra_constraints=None,
    ):
        """
        Розв'язує ЗЛП для МНК з обмеженнями на знаки коефіцієнтів.

        Параметри:
        A (np.ndarray): Матриця A зі значеннями psi_j(x) для кожного експерименту.
        y (np.ndarray): Вектор спостережень y (без шуму або вже зашумлений).
        num_theta (int): Кількість невідомих коефіцієнтів theta.
        sigma (float): СКВ шуму спостережень.
        alpha (float): Рівень значущості для довірчого інтервалу.
        ideal_theta_values (list | None): Знаки ідеальних значень theta (обмеження знаків).
        distribution (NoiseDistribution): Розподіл випадкової величини E:
            NORMAL  — нормальний N(0, σ²);
            UNIFORM — рівномірний на [-c, c];
            MIXED   — сума нормального та рівномірного.
        c (float | None): Півширина рівномірного розподілу.
            Якщо None — c = σ·√3 (рівне СКВ з нормальним).
        rng (np.random.Generator | None): Генератор для відтворюваності результатів.
        extra_constraints (tuple | None): Додаткові обмеження Bθ ≤ b у вигляді (B, b).
        """
        self.A = A
        self.y = y
        self.num_theta = num_theta
        self.sigma = sigma
        self.alpha = alpha
        self.ideal_theta_values = ideal_theta_values
        self.extra_constraints = extra_constraints
        self.solver = pywraplp.Solver.CreateSolver('CLP')

        n = len(y)
        laplas_value = self.inv_laplace((1 - alpha) / 2)
        laplas_value = float(str(laplas_value).split("*")[0])
        self.t_n_alpha_sigma = (self.sigma / np.sqrt(n)) * laplas_value

    def inv_laplace(self, M):
        return inverse_laplace_transform(M, s, t)

    def solve(self):
        """
        Розв'язує ЗЛП з обмеженнями на знаки theta.

        Повертає:
        dict: Оптимальні значення theta_j, z_i, z_sum та метадані шуму,
              або повідомлення про відсутність розв'язку.
        """
        theta = [
            self.solver.NumVar(-self.solver.infinity(), self.solver.infinity(), f'theta_{j}')
            for j in range(self.num_theta)
        ]
        z = [self.solver.NumVar(0, self.solver.infinity(), f'z_{i}') for i in range(len(self.y))]

        self.solver.Minimize(self.solver.Sum(z))

        for i in range(len(self.y)):
            internal_sum = self.solver.Sum(
                theta[j] * self.A[i, j] for j in range(self.num_theta)
            )
            self.solver.Add(self.y[i] - internal_sum <= z[i])
            self.solver.Add(self.y[i] - internal_sum >= -z[i])

        if self.ideal_theta_values is not None:
            for idx, val in enumerate(self.ideal_theta_values):
                if val > 0:
                    self.solver.Add(theta[idx] >= 0)
                elif val < 0:
                    self.solver.Add(theta[idx] <= 0)

        if self.extra_constraints is not None:
            B, b = self.extra_constraints
            for row, bound in zip(B, b):
                self.solver.Add(self.solver.Sum(row[j] * theta[j] for j in range(self.num_theta)) <= bound)

        status = self.solver.Solve()

        if status == pywraplp.Solver.OPTIMAL:
            result = {'z_sum': sum(z[i].solution_value() for i in range(len(z)))}
            for j in range(self.num_theta):
                result[f'theta_{j}'] = theta[j].solution_value()
            for i in range(len(z)):
                result[f'z_{i}'] = z[i].solution_value()
            return result

        return {'message': 'The problem does not have an optimal solution.'}