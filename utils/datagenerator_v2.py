import numpy as np
from utils.noise import NoiseDistribution, generate_noise


class DataGenerator:
    def __init__(self):
        self.x_interval_2 = (1, 5)
        self.theta_interval_235_polosa_steps = (1, 5)

        # self.x_interval_2 = (1, 10)
        # self.theta_interval_235_polosa_steps = (1, 10)

        # self.x_interval_2 = (-10, 10)
        # self.theta_interval_235_polosa_steps = (-10, 10)
        
        # self.x_interval_2 = (-20, 20)
        # self.theta_interval_235_polosa_steps = (-20, 20)

    def generate_random_error(self, std_dev):
        return float(np.random.normal(0, std_dev))

    def generate_theta_coefficients_random_sign_fixed_range(self, num_theta, interval):
        """
        Генерує коефіцієнти theta з ВИПАДКОВИМ знаком: магнітуда береться
        з interval, потім множиться на випадковий знак (+1/-1). Фактичний
        розподіл -- білобальний на [-interval[1],-interval[0]] U
        [interval[0],interval[1]], НЕ Uniform(interval[0], interval[1])
        напряму (докладніше -- див. обговорення в дисертації щодо різниці
        між номінальним і фактичним діапазоном theta).

        Використовується для OLS та LP (зі знаковими обмеженнями чи без).
        НЕ використовується для LP_MMPP -- див.
        generate_theta_coefficients_positive_fixed_range.
        """
        signs = np.random.choice([-1, 1], size=num_theta)
        magnitudes = np.random.uniform(interval[0], interval[1], num_theta)
        return signs * magnitudes

    def generate_theta_coefficients_positive_fixed_range(self, num_theta, interval):
        """
        Генерує ЛИШЕ ДОДАТНІ коефіцієнти theta -- Uniform(interval[0],
        interval[1]) НАПРЯМУ, без знакової рандомізації.

        Призначено для методу з обмеженнями на порядок коефіцієнтів
        (ЗЛП+ММПП): парні порівняння за важливістю {x_i >_p x_j} і
        обмеження {theta_i >= theta_j} методологічно коректні лише для
        додатних вагових коефіцієнтів -- від'ємні theta для цього методу
        не допускаються.

        Параметри:
        num_theta (int): Кількість коефіцієнтів.
        interval (tuple[float, float]): (нижня, верхня) межа. Нижня межа
            МАЄ бути >= 0.

        Викидає:
        ValueError -- якщо interval[0] < 0.
        """
        if interval[0] < 0:
            raise ValueError(
                f"generate_theta_coefficients_positive_fixed_range вимагає "
                f"невід'ємної нижньої межі інтервалу, отримано "
                f"interval={interval}. Для методу з обмеженнями на порядок "
                f"коефіцієнтів (ЗЛП+ММПП) від'ємні theta методологічно "
                f"неприпустимі -- налаштуйте "
                f"theta_interval_235_polosa_steps на невід'ємний діапазон "
                f"(наприклад, (1, 5) або (0, 10))."
            )
        return np.random.uniform(interval[0], interval[1], num_theta)

    def generate_input_variables(self, num_variables, interval):
        """
        Генерує значення регресорів x -- Uniform(interval[0], interval[1])
        напряму, без знакової рандомізації (на відміну від theta).

        За постановкою задачі регресори невід'ємні для всіх методів (x_j ∈ [a_j; b_j],
        a_j ≥ 0), тому interval[0] ≥ 0 (перевіряється під час валідації конфігурації).
        """
        return np.random.uniform(interval[0], interval[1], num_variables)

    def psi_function(self, x, index, include_intercept=True):
        """
        Значення j-го стовпця матриці A для одного спостереження.

        Параметри:
        include_intercept (bool): Якщо True (за замовчуванням) -- index=0
            завжди повертає 1 (стовпець вільного члена theta_0), а решта
            індексів зсунуті на x[index-1]. Якщо False -- вільного члена
            в моделі НЕМАЄ ВЗАГАЛІ: index=0 теж повертає РЕАЛЬНЕ значення
            регресора x[0], без спеціального випадку. У цьому режимі
            модель точно відповідає формулі (Приклад 2 дисертації)
            Y = sum_{j=1}^{r} theta_j * x_j -- без окремого доданка
            theta_0, а не лише з theta_0=0 (яке б і надалі ОЦІНЮВАЛОСЯ
            методом, лише з істинним значенням 0 -- статистично інша
            річ, ніж повна відсутність цього параметра в моделі).
        """
        if include_intercept:
            if index == 0:
                return 1
            return x[index - 1]
        return x[index]

    def generate_synthetic_preference_matrix(self, theta_ideal, sparsity=0.3, error_rate=0.1):
        """
        Синтезує матрицю колективних переваг експертів на основі ідеальних theta.

        Параметри:
        theta_ideal (np.ndarray): Вектор ідеальних коефіцієнтів.
        sparsity (float): Ймовірність того, що пара НЕ буде порівняна експертом.
        error_rate (float): Ймовірність помилки експерта при порівнянні.

        Повертає:
        np.ndarray: Квадратна матриця переваг (n x n).
        """
        n = len(theta_ideal)
        matrix = np.zeros((n, n), dtype=int)

        for i in range(n):
            for j in range(i + 1, n):
                if np.random.rand() > sparsity:
                    true_i_greater = theta_ideal[i] > theta_ideal[j]

                    if np.random.rand() < error_rate:
                        i_greater = not true_i_greater
                    else:
                        i_greater = true_i_greater

                    if i_greater:
                        matrix[i, j] = 1
                    else:
                        matrix[j, i] = 1
        return matrix

    def generate_data(self, num_experiments, num_theta, std_dev_error, theta_0_value=None,
                      distribution: NoiseDistribution = NoiseDistribution.NORMAL,
                      c_uniform=None, rng=None, positive_only: bool = False,
                      include_intercept: bool = True):
        """
        Генерує синтетичні дані (A, y, theta_true, error_values).

        Параметри (додатково до наявних):
        positive_only (bool): Якщо True -- theta_true генерується ЛИШЕ
            додатним (без знакової рандомізації), а
            theta_interval_235_polosa_steps має бути невід'ємним (інакше
            ValueError). Призначено для методу з обмеженнями на порядок
            коефіцієнтів (ЗЛП+ММПП) -- там від'ємні коефіцієнти
            методологічно неприпустимі. Регресори x (x_interval_2) за
            постановкою задачі невід'ємні для всіх методів. За замовчуванням
            False -- зберігається стара поведінка (випадковий знак theta)
            для OLS та LP.
        include_intercept (bool): Якщо True (за замовчуванням) -- модель
            містить вільний член theta_0, як і раніше (num_theta коефіцієнтів
            відповідають r=num_theta-1 регресорам плюс theta_0). Якщо
            False -- вільного члена НЕМАЄ структурно: усі num_theta
            коефіцієнтів відповідають рівно num_theta регресорам (r=num_theta),
            матриця A не містить стовпця одиниць. Це точна відповідність
            формулі без theta_0 з Приклад 2 дисертації (сума від j=1 до r,
            без окремого доданка theta_0) -- на відміну від простого
            theta_0_value=0, де theta_0 і надалі ОЦІНЮЄТЬСЯ методом
            (лише з істинним значенням 0), а не відсутній як параметр.

        Викидає:
        ValueError -- якщо positive_only=True, але
            theta_interval_235_polosa_steps має від'ємну нижню межу,
            або якщо передано від'ємне theta_0_value, або якщо
            include_intercept=False, але передано theta_0_value (вільного
            члена немає -- нема що фіксувати).
        """
        if not include_intercept and theta_0_value is not None:
            raise ValueError(
                f"include_intercept=False, але передано theta_0_value="
                f"{theta_0_value}. Без вільного члена в моделі немає "
                f"theta_0, який можна було б зафіксувати -- приберіть "
                f"theta_0_value або встановіть include_intercept=True."
            )

        num_variables = (num_theta - 1) if include_intercept else num_theta

        if positive_only:
            theta_values = self.generate_theta_coefficients_positive_fixed_range(
                num_theta, self.theta_interval_235_polosa_steps
            )
        else:
            theta_values = self.generate_theta_coefficients_random_sign_fixed_range(
                num_theta, self.theta_interval_235_polosa_steps
            )

        if theta_0_value is not None:
            if positive_only and theta_0_value < 0:
                raise ValueError(
                    f"positive_only=True, але передано від'ємне "
                    f"theta_0_value={theta_0_value}. Для методу з "
                    f"обмеженнями на порядок коефіцієнтів усі значення "
                    f"theta, включно з theta_0, мають бути невід'ємними."
                )
            theta_values[0] = theta_0_value

        error_values = generate_noise(
            distribution=distribution,
            n=num_experiments,
            sigma=std_dev_error,
            c=c_uniform,
            rng=rng
        )

        A = np.zeros((num_experiments, num_theta))
        y = np.zeros(num_experiments)

        for experiment in range(num_experiments):
            x_values = self.generate_input_variables(num_variables, self.x_interval_2)

            for j in range(num_theta):
                A[experiment, j] = self.psi_function(x_values, j, include_intercept=include_intercept)

            y[experiment] = np.sum(theta_values * A[experiment, :]) + error_values[experiment]

        return A, y, theta_values, error_values