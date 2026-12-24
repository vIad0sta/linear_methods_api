from ortools.linear_solver import pywraplp
import numpy as np
from sympy.integrals.transforms import inverse_laplace_transform
from sympy.abc import s, t

from models.mmpp import ModifiedPairwiseComparison
from utils.noise import NoiseDistribution, generate_noise


class AdaptiveAlg1Step2MMPP:
    def __init__(
        self,
        A,
        y,
        num_theta,
        sigma,
        alpha=0.1,
        preference_matrix=None,
        variable_names=None,
        c: float = None,
        rng=None,
        extra_constraints=None,
    ):
        """
        Розв'язує ЗЛП з обмеженнями {θ_i ≥ θ_j} з ММПП.

        Параметри:
        A (np.ndarray): Матриця A зі значеннями psi_j(x) для кожного експерименту.
        y (np.ndarray): Вектор спостережень y (без шуму або вже зашумлений).
        num_theta (int): Кількість невідомих коефіцієнтів theta.
        sigma (float): СКВ шуму спостережень.
        alpha (float): Рівень значущості для довірчого інтервалу.
        preference_matrix (np.ndarray | None): Матриця колективних переваг для ММПП.
            Якщо None — обмеження (17) не додаються.
        variable_names (list | None): Імена змінних для ММПП (необов'язково).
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
        self.extra_constraints = extra_constraints
        self.solver = pywraplp.Solver.CreateSolver('CLP')


        self.pairwise_constraints = []
        self.mmpp_result = None

        if preference_matrix is not None:
            mmpp = ModifiedPairwiseComparison(
                preference_matrix=preference_matrix,
                variable_names=variable_names,
            )
            self.mmpp_result = mmpp.solve()
            self.pairwise_constraints = self.mmpp_result['constraints']

        n = len(y)
        laplas_value = self.inv_laplace((1 - alpha) / 2)
        laplas_value = float(str(laplas_value).split("*")[0])
        self.t_n_alpha_sigma = (self.sigma / np.sqrt(n)) * laplas_value

    def inv_laplace(self, M):
        return inverse_laplace_transform(M, s, t)

    def solve(self):
        """
        Розв'язує ЗЛП з обмеженнями парних порівнянь {θ_i ≥ θ_j}.

        Повертає:
        dict: Оптимальні значення theta_j, z_i, z_sum та метадані шуму і ММПП,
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
                theta[j] * self.A[i, j]
                for j in range(self.num_theta)
            )
            self.solver.Add(self.y[i] - internal_sum <= z[i])
            self.solver.Add(self.y[i] - internal_sum >= -z[i])

        for i, j in self.pairwise_constraints:
            if i < self.num_theta and j < self.num_theta:
                self.solver.Add(theta[i] >= theta[j])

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

            # result['distribution'] = self.distribution.value
            # result['noise'] = self.noise.tolist()

            if self.mmpp_result is not None:
                result['mmpp_constraints'] = self.mmpp_result['constraints_str']
                result['mmpp_is_transitive'] = self.mmpp_result['is_transitive']
                result['mmpp_removed_pairs'] = self.mmpp_result['removed_pairs_str']

            return result

        return {'message': 'The problem does not have an optimal solution.'}