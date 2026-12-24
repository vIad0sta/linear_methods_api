from scipy.stats import norm
import numpy as np


class LeastSquares:
    def __init__(self, A, y, num_theta, sigma, alpha=0.1, ideal_theta_values=None):
        """
        Ініціалізує клас для розв'язання задачі методом найменших квадратів (МНК).

        Параметри:
        A (np.ndarray): Матриця A, що містить значення psi_j(x) для кожного експерименту.
        y (np.ndarray): Вектор спостережень y.
        num_theta (int): Кількість невідомих коефіцієнтів theta.
        sigma (float): Середньоквадратичне відхилення.
        alpha (float): Рівень значущості для довірчого інтервалу.
        ideal_theta_values (list | None): Знаки ідеальних значень theta для обмежень.
        """
        self.A = A
        self.y = y
        self.num_theta = num_theta
        self.sigma = sigma
        self.alpha = alpha
        self.ideal_theta_values = ideal_theta_values

        n = len(y)
        z_value = norm.ppf((1 - alpha) / 2 + 0.5)
        self.t_n_alpha_sigma = (self.sigma / np.sqrt(n)) * z_value

    def _residuals(self, theta):
        """
        Обчислює вектор залишків r_i = y_i - sum_j(theta_j * A[i, j]).

        Параметри:
        theta (np.ndarray): Поточний вектор коефіцієнтів.

        Повертає:
        np.ndarray: Вектор залишків.
        """
        predicted = np.array([
            theta[0] + sum(theta[j] * self.A[i, j] for j in range(1, self.num_theta))
            for i in range(len(self.y))
        ])
        return self.y - predicted

    def _build_bounds(self):
        """
        Формує нижні та верхні межі для theta на основі ideal_theta_values.

        Повертає:
        tuple: (lower_bounds, upper_bounds) — списки меж для кожного theta_j.
        """
        lower = [-np.inf] * self.num_theta
        upper = [np.inf] * self.num_theta

        if self.ideal_theta_values is not None:
            for idx, val in enumerate(self.ideal_theta_values):
                if val > 0:
                    lower[idx] = 0.0
                elif val < 0:
                    upper[idx] = 0.0

        return lower, upper

    @staticmethod
    def _solve_ols(A: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        МНК за нормальними рівняннями відповідно до теорії (формула (2)):

            θ̂ = (AᵀA)⁻¹ Aᵀy,

        де матриця A (розмір n x (r+1)) вже містить перший стовбець
        одиниць, що відповідає вільному члену θ₀ -- тобто A формується
        як [1 | X] ще на рівні DataGenerator і сюди надходить готовою.

        Обчислення:
            1. AᵀA  -- матриця Ґраму, розмір (r+1) x (r+1).
            2. Aᵀy  -- вектор правої частини, розмір (r+1,).
            3. θ̂ = (AᵀA)⁻¹ Aᵀy -- розв'язання через np.linalg.solve
               (еквівалентно явному обчисленню оберненої матриці, але
               чисельно стабільніше: solve розв'язує AᵀA * θ̂ = Aᵀy
               без явного формування (AᵀA)⁻¹).

        Повертає: theta_hat -- np.ndarray форми (r+1,).

        Викидає: np.linalg.LinAlgError -- якщо AᵀA вироджена.
        """
        AtA = A.T @ A          # (r+1) x (r+1)
        Aty = A.T @ y          # (r+1,)
        theta_hat = np.linalg.solve(AtA, Aty)
        return theta_hat

    def solve(self):
        """
        Розв'язує задачу МНК за нормальними рівняннями (_solve_ols) і повертає
        оптимальні значення theta_j та z_i.

        Повертає:
        dict: Оптимальні значення theta_j, z_i і сума z_sum, або повідомлення про невдачу
              (якщо AᵀA вироджена).
        """
        try:
            theta_opt = self._solve_ols(np.asarray(self.A, dtype=float), np.asarray(self.y, dtype=float))
        except np.linalg.LinAlgError:
            return {'message': 'The problem does not have an optimal solution.'}

        residuals = np.abs(self._residuals(theta_opt))

        result = {'z_sum': float(np.sum(residuals))}
        for j in range(self.num_theta):
            result[f'theta_{j}'] = float(theta_opt[j])
        for i, z_val in enumerate(residuals):
            result[f'z_{i}'] = float(z_val)

        return result