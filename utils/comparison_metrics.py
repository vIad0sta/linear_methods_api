import numpy as np


class VectorComparisonMetric:
    def __init__(self, theta_ideal: list | np.ndarray, theta_found: list | np.ndarray):
        """
        Реалізує інтегральну міру порівнянь (МП) компонент двох векторів θ і θ̂,
        розраховує відсоток співпадінь знаків та відсоткове відхилення коефіцієнтів.

        Параметри:
        theta_ideal (array-like): Вектор ідеальних (еталонних) коефіцієнтів θ.
        theta_found (array-like): Вектор знайдених (розрахованих) коефіцієнтів θ̂.
        """
        self.theta_ideal = np.array(theta_ideal, dtype=float)
        self.theta_found = np.array(theta_found, dtype=float)

        if self.theta_ideal.shape != self.theta_found.shape:
            raise ValueError(
                f"Вектори мають різну довжину: "
                f"theta_ideal={self.theta_ideal.shape}, theta_found={self.theta_found.shape}"
            )

        self.r = len(self.theta_ideal) - 1

    def _norm(self, v: np.ndarray) -> float:
        """
        Обчислює евклідову норму вектора: ||v|| = √(∑ v_j²), j = 0..r.

        Параметри:
        v (np.ndarray): Вектор коефіцієнтів.

        Повертає:
        float: Значення норми.
        """
        return float(np.sqrt(np.sum(v ** 2)))

    def normalized_distance(self) -> float:
        """
        Обчислює інтегральну міру порівнянь (формула 14):

            ||θ - θ̂|| = || θ/||θ|| - θ̂/||θ̂|| ||

        де ||θ|| = √(∑_{j=0}^{r} θ_j²).

        Повертає:
        float: Значення нормованої відстані ∈ [0, 2].
                0 — вектори напрямлені однаково,
                2 — протилежно напрямлені.
        """
        norm_ideal = self._norm(self.theta_ideal)
        norm_found = self._norm(self.theta_found)

        if norm_ideal == 0.0:
            raise ValueError("||θ_ideal|| = 0: нормування неможливе.")
        if norm_found == 0.0:
            raise ValueError("||θ_found|| = 0: нормування неможливе.")

        unit_ideal = self.theta_ideal / norm_ideal
        unit_found = self.theta_found / norm_found

        return float(self._norm(unit_ideal - unit_found))

    def sign_match_percent(self) -> dict:
        """
        Визначає відсоток співпадінь знаків між компонентами θ і θ̂.
        Нульові компоненти вважаються знаком 0 і порівнюються окремо.

        Повертає:
        dict із ключами:
            'match_count'   — кількість компонент зі збіжним знаком,
            'total'         — загальна кількість компонент,
            'match_percent' — відсоток збігів (0..100),
            'matches'       — список bool по кожній компоненті.
        """
        signs_ideal = np.sign(self.theta_ideal)
        # theta_found = 0 задовольняє будь-яке знакове обмеження (0 >= 0 і
        # 0 <= 0 обидва виконані), тому вважається правильним знаком.
        # Умова: theta_found * sign(theta_ideal) >= 0 -- тобто знаки
        # однакові АБО theta_found == 0 (на межі обмеження).
        # Окремо обробляємо theta_ideal == 0: якщо ідеальний коефіцієнт
        # нульовий -- порівнюємо знаки напряму (стара логіка).
        ideal_zero = signs_ideal == 0
        matches_nonzero = (self.theta_found * signs_ideal) >= 0
        matches_zero = signs_ideal == np.sign(self.theta_found)
        matches = np.where(ideal_zero, matches_zero, matches_nonzero)
        match_count = int(np.sum(matches))
        total = len(matches)

        return {
            'match_count': match_count,
            'total': total,
            'match_percent': round(100.0 * match_count / total, 4),
            'matches': matches.tolist(),
        }

    def deviation_percent(self) -> dict:
        """
        Розраховує відсоткове відхилення знайдених коефіцієнтів від ідеальних:

            δ_j = |θ_j - θ̂_j| / |θ_j| × 100%,  якщо θ_j ≠ 0
            δ_j = |θ̂_j| × 100%,                  якщо θ_j = 0 (абсолютне відхилення)

        Також обчислює середнє та максимальне відхилення по всіх компонентах.

        Повертає:
        dict із ключами:
            'per_component'  — список δ_j для кожної компоненти,
            'mean_percent'   — середнє відхилення (%) по всіх компонентах,
            'max_percent'    — максимальне відхилення (%),
            'max_index'      — індекс компоненти з максимальним відхиленням.
        """
        deviations = []
        for j in range(len(self.theta_ideal)):
            ideal_j = self.theta_ideal[j]
            found_j = self.theta_found[j]
            if ideal_j != 0.0:
                d = abs(ideal_j - found_j) / abs(ideal_j) * 100.0
            else:
                d = abs(found_j) * 100.0
            deviations.append(round(float(d), 4))

        max_idx = int(np.argmax(deviations))
        return {
            'per_component': deviations,
            'mean_percent': round(float(np.mean(deviations)), 4),
            'max_percent': round(float(np.max(deviations)), 4),
            'max_index': max_idx,
        }

    def mean_absolute_deviation(self) -> float:
        """
        Середнє абсолютне відхилення коефіцієнтів від ідеальних:

            MAD = mean(|θ_j - θ̂_j|), j = 0..r

        На відміну від deviation_percent() -- НЕ нормується на |θ_j| і НЕ
        виражається у відсотках. Має ту саму розмірність що й θ, тому
        показує "на скільки одиниць у середньому помиляється метод",
        а не "на скільки відсотків".

        Повертає:
        float: Середнє абсолютне відхилення по всіх компонентах θ.
        """
        return float(np.mean(np.abs(self.theta_ideal - self.theta_found)))

    def regression_error(self, A: np.ndarray) -> dict:
        """
        Похибки прогнозу регресії між Aθ (ідеальний) та Aθ̂ (знайдений).

        Метрики:
            regression_error  = ||Aθ - Aθ̂|| / ||Aθ||
                Нормована відносна похибка. Безрозмірна, ∈ [0, +∞).
                0 -- ідеальний збіг прогнозів.

            mean_absolute_error = mean(|Aθᵢ - Aθ̂ᵢ|), i = 1..n
                Середнє абсолютне відхилення прогнозу від ідеального
                по всіх n спостереженнях. Має розмірність y.

        Параметри:
        A (np.ndarray): Матриця спостережень [1|X], розмір n x (r+1).

        Повертає:
        dict із ключами:
            "norm_y_ideal"       -- ||Aθ||,
            "norm_diff"          -- ||Aθ - Aθ̂|| (скаляр),
            "regression_error"   -- ||Aθ - Aθ̂|| / ||Aθ||,
            "mean_absolute_error"-- mean(|Aθᵢ - Aθ̂ᵢ|).
        """
        y_ideal = A @ self.theta_ideal
        y_found = A @ self.theta_found
        diff    = y_ideal - y_found          # вектор довжиною n

        norm_y_ideal = self._norm(y_ideal)
        if norm_y_ideal == 0.0:
            raise ValueError("||Aθ_ideal|| = 0: нормування неможливе.")

        norm_diff = self._norm(diff)         # скаляр: ||Aθ - Aθ̂||

        return {
            "norm_y_ideal":        round(float(norm_y_ideal), 6),
            "norm_diff":           round(float(norm_diff), 6),
            "regression_error":    round(float(norm_diff / norm_y_ideal), 6),
            "mean_absolute_error": round(float(np.mean(np.abs(diff))), 6),
        }

    def report(self, include_sign_match: bool = True) -> dict:
        """
        Повертає повний зведений звіт метрик.

        Параметри:
        include_sign_match (bool): Якщо False -- НЕ обчислює sign_match_percent
            взагалі (пропускає виклик), і ключ 'sign_match' відсутній у
            результаті. Призначено для методів, де від'ємні коефіцієнти
            методологічно неможливі (наприклад, ЗЛП з обмеженнями на порядок
            коефіцієнтів (ММПП) -- парні порівняння за важливістю мають сенс
            лише для додатних вагових коефіцієнтів, тому визначення "знаку"
            там позбавлене змісту, а не просто тривіальне).

        Повертає:
        dict із ключами:
            'norm_ideal'          — ||θ||,
            'norm_found'          — ||θ̂||,
            'normalized_distance' — значення МП (формула 14),
            'sign_match'          — результати порівняння знаків (ВІДСУТНІЙ,
                                     якщо include_sign_match=False),
            'deviation'           — результати відсоткового відхилення.
        """
        result = {
            'norm_ideal': round(self._norm(self.theta_ideal), 6),
            'norm_found': round(self._norm(self.theta_found), 6),
            'normalized_distance': round(self.normalized_distance(), 6),
            'deviation': self.deviation_percent(),
        }
        if include_sign_match:
            result['sign_match'] = self.sign_match_percent()
        return result