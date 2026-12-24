"""
Виконання експерименту: генерація даних кожного повторення, запуск плагінів, статистика серії.

Дані генеруються класом DataGenerator (utils/datagenerator_v2.py), методи --
класами з models/ (через плагіни engine/methods.py).

Відтворюваність, як у study.py: для повторення k з SeedSequence([seed, k]) береться
генератор rng (шум E) і зерно глобального np.random (θ, x, синтез переваг експертів).
Однаковий seed дає однакові дані й результати незалежно від кількості повторень.

ММПП вимагає невід'ємних коефіцієнтів. Якщо positive_only вимкнено, ММПП отримує ті самі A
і шум, але θ за модулем (y перераховується); якщо обрано й інші методи, вони працюють
на даних з випадковими знаками -- окремі дані для ММПП (validation.separate_mmpp_data).
DataGenerator працює з глобальним np.random, тому генерація виконується під
блокуванням -- паралельні запити не змішують стан генератора.
"""
import secrets
import threading
from dataclasses import dataclass
from statistics import mean
from time import perf_counter

import numpy as np

from engine.methods import PLUGINS, Context, Outcome
from engine.preferences import analyze, preference_matrix
from engine.validation import (
    cell_config,
    coefficients_count,
    has_intercept,
    mmpp_settings,
    noise_grid,
    observations,
    preferences_compare_intercept,
    separate_mmpp_data,
)
from utils.comparison_metrics import VectorComparisonMetric
from utils.datagenerator_v2 import DataGenerator
from utils.noise import NoiseDistribution, generate_noise

MAX_SEED = 2**31 - 1

_GLOBAL_RANDOM_LOCK = threading.Lock()


@dataclass
class Repetition:
    A: np.ndarray
    y: np.ndarray
    theta: np.ndarray | None
    delta: np.ndarray | None
    signs: list[str | None] | None = None
    preference_matrix: np.ndarray | None = None
    graph: dict | None = None
    mmpp: 'Repetition | None' = None  # окремі дані для lad_mmpp (separate_mmpp_data)
    intercept: bool = True  # чи є вільний член (перший стовпець A -- одиниці)


# Ключ прихованого запуску МНК на даних ММПП: частка перемог ММПП над МНК -- на тих самих даних.
OLS_ON_MMPP_DATA = 'ols@mmpp'


@dataclass
class MethodRun:
    outcome: Outcome
    measure: float | None
    time_ms: float
    signs_correct: bool | None = None  # None -- не оцінюється (θ невідоме або метод без міри знаків)


@dataclass
class RunOutput:
    cells: list[dict]  # [{'distribution', 'sigma', 'results'}] у порядку distributions × sigmas
    first: Repetition  # перше повторення першої комірки

    @property
    def results(self) -> dict[str, dict]:
        """Результати першої комірки (поле results у RunResult для сумісності)."""
        return self.cells[0]['results']


def new_seed() -> int:
    return secrets.randbelow(MAX_SEED)


def _repetition_seeds(seed: int, repetition: int) -> tuple[np.random.Generator, int]:
    """Генератор rng і зерно глобального np.random для повторення (як у study.py)."""
    seed_seq = np.random.SeedSequence([seed, repetition])
    return np.random.default_rng(seed_seq), int(seed_seq.generate_state(1)[0])


def _noise(noise: dict, n: int, rng: np.random.Generator) -> np.ndarray:
    return generate_noise(
        distribution=NoiseDistribution(noise['distribution']),
        n=n, sigma=noise['sigma'], c=noise.get('c'), rng=rng,
    )


def _signs_of(theta: np.ndarray) -> list[str | None]:
    return ['+' if t > 0 else '-' if t < 0 else None for t in theta]


# Окремий потік випадкових чисел для вибору коефіцієнтів із відомим знаком: не зсуває
# генерацію θ, x, шуму та переваг експертів.
_KNOWN_SIGNS_STREAM = 1


def _generated_signs(theta: np.ndarray, config: dict, seed: int, repetition: int,
                     intercept: bool = True) -> list[str | None]:
    """
    Обмеження на знаки для lad_signs за істинними коефіцієнтами (приклад 1): знак відомий
    для частки known_signs_share коефіцієнтів при вхідних змінних (вибір випадковий у кожному
    повторенні), знак вільного члена -- лише якщо intercept_sign_known.
    """
    signs = _signs_of(theta)
    first = 1 if intercept else 0  # номер першого коефіцієнта при вхідній змінній
    if intercept and not config.get('intercept_sign_known', False):
        signs[0] = None
    r = len(theta) - first
    known = int(np.floor(config.get('known_signs_share', 1.0) * r + 0.5))
    if known < r:
        rng = np.random.default_rng(np.random.SeedSequence([seed, repetition, _KNOWN_SIGNS_STREAM]))
        for j in rng.choice(np.arange(first, first + r), size=r - known, replace=False):
            signs[j] = None
    return signs


def _data_generator(gen: dict) -> DataGenerator:
    """DataGenerator з інтервалами θ та x із конфігурації запуску."""
    generator = DataGenerator()
    generator.theta_interval_235_polosa_steps = tuple(gen['theta_interval'])
    generator.x_interval_2 = tuple(gen['x_interval'])
    return generator


def _synthetic_preferences(theta: np.ndarray, config: dict, intercept: bool = True) -> np.ndarray:
    """
    Матриця переваг синтетичних експертів за істинними θ. Експерт порівнює фактори (множина (15)
    прикладу 2): у моделі з вільним членом його рядок і стовпець нульові, у моделі без вільного
    члена порівнюються всі коефіцієнти. compare_intercept -- лише для експериментів, збережених
    раніше, де експерти порівнювали й вільний член (як у study.py).
    """
    mmpp = mmpp_settings(config)
    generator = DataGenerator()
    if not intercept or preferences_compare_intercept(config):
        return generator.generate_synthetic_preference_matrix(
            theta, sparsity=mmpp['sparsity'], error_rate=mmpp['error_rate'])
    matrix = np.zeros((len(theta), len(theta)), dtype=int)
    matrix[1:, 1:] = generator.generate_synthetic_preference_matrix(
        theta[1:], sparsity=mmpp['sparsity'], error_rate=mmpp['error_rate'])
    return matrix


def generate(config: dict, seed: int, repetition: int) -> Repetition:
    """Дані повторення repetition (активний експеримент або дані користувача)."""
    methods = config['methods']
    rng, global_seed = _repetition_seeds(seed, repetition)

    with _GLOBAL_RANDOM_LOCK:
        np.random.seed(global_seed)

        intercept = has_intercept(config)
        if config['data_source'] == 'generated':
            gen = config['generation']
            noise = config['noise']
            A, y, theta, delta = _data_generator(gen).generate_data(
                num_experiments=observations(gen),
                num_theta=coefficients_count(gen),
                std_dev_error=noise['sigma'],
                theta_0_value=gen.get('theta0') if intercept else None,
                distribution=NoiseDistribution(noise['distribution']),
                c_uniform=noise.get('c'),
                rng=rng,
                positive_only=bool(gen.get('positive_only')),
                include_intercept=intercept,
            )
            signs = _generated_signs(theta, config, seed, repetition, intercept)
            if 'lad_mmpp' in methods and not gen.get('positive_only') and not separate_mmpp_data(config):
                # Лише ММПП: дані одразу з коефіцієнтами за модулем.
                theta = np.abs(theta)
                y = A @ theta + delta
        else:
            data = config['data']
            A = np.asarray(data['A'], dtype=float)
            # Реалізація випадкової величини, задана окремо від відгуку (поле E).
            delta = None if data.get('E') is None else np.asarray(data['E'], dtype=float)
            if data.get('y') is not None:
                theta = None
                y = np.asarray(data['y'], dtype=float)
                if delta is not None:
                    y = y + delta  # y -- відгук без похибки, похибку додає система
            else:
                theta = np.asarray(data['theta_true'], dtype=float)
                if delta is None:
                    delta = _noise(config['noise'], A.shape[0], rng)
                y = A @ theta + delta
            signs = config.get('sign_constraints')

        rep = Repetition(A=A, y=y, theta=theta, delta=delta,
                         signs=signs if 'lad_signs' in methods else None, intercept=intercept)

        if 'lad_mmpp' in methods:
            target = rep
            if separate_mmpp_data(config):
                # Ті самі A і шум, коефіцієнти за модулем: невід'ємні, як вимагає ММПП.
                theta_mmpp = np.abs(theta)
                target = rep.mmpp = Repetition(A=A, y=A @ theta_mmpp + delta, theta=theta_mmpp, delta=delta,
                                               intercept=intercept)
            if config.get('preferences') is not None:
                rep.preference_matrix = preference_matrix(config['preferences'])
            else:
                rep.preference_matrix = _synthetic_preferences(target.theta, config, intercept)
            target.preference_matrix = rep.preference_matrix
    return rep


def _measure(theta: np.ndarray | None, theta_hat: np.ndarray | None) -> float | None:
    """Міра порівнянь (2.19); None, якщо θ невідоме або розв'язку немає."""
    if theta is None or theta_hat is None:
        return None
    try:
        return VectorComparisonMetric(theta, theta_hat).normalized_distance()
    except ValueError:  # ||θ|| = 0 або ||θ̂|| = 0
        return None


def _signs_correct(theta: np.ndarray | None, theta_hat: np.ndarray | None,
                   intercept: bool = True) -> bool | None:
    """
    Чи правильно визначено знаки всіх коефіцієнтів при вхідних змінних
    (VectorComparisonMetric.sign_match_percent). Вільний член (перший стовпець A -- одиниці)
    не враховується: його знак не є предметом апріорної інформації і за замовчуванням не
    обмежується (приклад 1). Нульова оцінка вважається правильним знаком, як і в обмеженнях на знаки.
    None -- θ невідоме; невдале повторення (немає розв'язку) -- False.
    """
    if theta is None:
        return None
    if theta_hat is None:
        return False
    first = 1 if intercept else 0
    report = VectorComparisonMetric(theta[first:], theta_hat[first:]).sign_match_percent()
    return report['match_count'] == report['total']


def run_methods(methods: list[str], rep: Repetition, sigma: float,
                extra: dict | None) -> dict[str, MethodRun]:
    ctx = Context(A=rep.A, y=rep.y, sigma=sigma, signs=rep.signs,
                  preference_matrix=rep.preference_matrix, extra=extra)
    runs = {}
    for method in methods:
        started = perf_counter()
        outcome = PLUGINS[method].solve(ctx)
        elapsed = (perf_counter() - started) * 1000
        signs = (_signs_correct(rep.theta, outcome.theta_hat, rep.intercept)
                 if PLUGINS[method].reports_signs else None)
        runs[method] = MethodRun(outcome, _measure(rep.theta, outcome.theta_hat), elapsed, signs)
    return runs


def single_result(run: MethodRun) -> dict:
    theta_hat = run.outcome.theta_hat
    result = {
        'theta_hat': None if theta_hat is None else theta_hat.tolist(),
        'status': run.outcome.status,
        'objective': run.outcome.objective,
        'measure': run.measure,
        'time_ms': run.time_ms,
    }
    if run.signs_correct is not None:
        result['all_signs_correct'] = run.signs_correct
    return result


def series_result(method: str, runs: list[dict[str, MethodRun]], threshold: float,
                  compare_with_ols: bool, reference: str = 'ols') -> dict:
    measures = [r[method].measure for r in runs]
    solved = [m for m in measures if m is not None]
    result = {
        'mean_measure': mean(solved) if solved else None,
        'min_measure': min(solved) if solved else None,
        'max_measure': max(solved) if solved else None,
        'share_within_threshold': sum(m <= threshold for m in solved) / len(runs),
        'failed_runs': len(measures) - len(solved),
        'mean_time_ms': mean(r[method].time_ms for r in runs),
    }
    flags = [r[method].signs_correct for r in runs]
    if any(flag is not None for flag in flags):
        # Невдалі повторення рахуються як такі, де знаки не визначено.
        correct = sum(flag is True for flag in flags)
        result['all_signs_correct_runs'] = correct
        result['all_signs_correct_share'] = correct / len(runs)
    if compare_with_ols:
        # Як у study.py: невдача методу -- поразка; повторення з невдачею МНК не враховуються.
        # reference -- запуск МНК на тих самих даних, що й метод (для окремих даних ММПП -- прихований).
        valid = [r for r in runs if r[reference].measure is not None]
        wins = sum(r[method].measure is not None and r[method].measure < r[reference].measure for r in valid)
        result['win_rate_vs_ols'] = wins / len(valid) if valid else None
    if method == 'lad_mmpp':
        result['cycle_detected_share'] = sum(r[method].outcome.cycles_detected for r in runs) / len(runs)
    return result


def first_cell_config(config: dict) -> dict:
    """Конфігурація першої комірки сітки (для generate_only)."""
    return cell_config(config, *noise_grid(config.get('noise'))[0])


def execute(config: dict, seed: int) -> RunOutput:
    """
    Виконує експеримент для кожної комірки сітки distributions × sigmas.

    Повторення k у всіх комірках використовує той самий SeedSequence([seed, k]), тож
    θ, x і переваги експертів однакові -- комірки відрізняються лише шумом (парне порівняння).
    """
    cells = []
    first = None
    for distribution, sigma in noise_grid(config.get('noise')):
        results, rep = _execute_cell(cell_config(config, distribution, sigma), seed)
        if first is None:
            first = rep
        cells.append({'distribution': distribution, 'sigma': sigma, 'results': results})
    return RunOutput(cells=cells, first=first)


def _execute_cell(config: dict, seed: int) -> tuple[dict[str, dict], Repetition]:
    methods = config['methods']
    extra = config.get('extra_constraints')
    repetitions = config['repetitions']
    # СКВ шуму потрібне класам models/ для довірчого інтервалу; для готового y воно невідоме.
    sigma = (config.get('noise') or {}).get('sigma', 0.0)

    separate = separate_mmpp_data(config)
    shared = [m for m in methods if not (separate and m == 'lad_mmpp')]
    own = ['lad_mmpp', 'ols'] if 'ols' in methods else ['lad_mmpp']

    first = None
    runs: list[dict[str, MethodRun]] = []
    for k in range(repetitions):
        rep = generate(config, seed, k)
        if first is None:
            first = rep
        rep_runs = run_methods(shared, rep, sigma, extra)
        if separate:
            mmpp_runs = run_methods(own, rep.mmpp, sigma, extra)
            rep_runs['lad_mmpp'] = mmpp_runs['lad_mmpp']
            if 'ols' in mmpp_runs:
                rep_runs[OLS_ON_MMPP_DATA] = mmpp_runs['ols']
        runs.append(rep_runs)

    if first.preference_matrix is not None:
        first.graph = analyze(first.preference_matrix)

    if repetitions == 1:
        results = {m: single_result(runs[0][m]) for m in methods}
    else:
        threshold = config.get('accuracy_threshold', 0.12)
        results = {
            m: series_result(m, runs, threshold, compare_with_ols=(m != 'ols' and 'ols' in methods),
                             reference=OLS_ON_MMPP_DATA if separate and m == 'lad_mmpp' else 'ols')
            for m in methods
        }
    return results, first


def generated_data(rep: Repetition, seed: int) -> dict:
    """Схема GeneratedData."""
    data = {
        'A': rep.A.tolist(),
        'y': rep.y.tolist(),
        'theta': None if rep.theta is None else rep.theta.tolist(),
        'E': None if rep.delta is None else rep.delta.tolist(),  # реалізація випадкової величини
        'seed': seed,
    }
    if rep.preference_matrix is not None:
        data['preference_matrix'] = rep.preference_matrix.tolist()
    if rep.mmpp is not None:
        # A і шум -- спільні, тому окремо лише коефіцієнти за модулем і відгук.
        data['mmpp'] = {'theta': rep.mmpp.theta.tolist(), 'y': rep.mmpp.y.tolist()}
    if not rep.intercept:
        data['intercept'] = False  # модель без вільного члена: усі стовпці A -- вхідні змінні
    return data
