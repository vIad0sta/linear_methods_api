"""
Перевірка конфігурації запуску (RunConfig у вигляді dict) -> ValidationReport.

Групи перевірок (ValidationReport.checks):
    dimensions     -- узгодженість розмірів A, y, θ, обмежень і переваг;
    ranges         -- межі r, n, кількості повторень, наявність параметрів шуму;
    nonnegativity  -- невід'ємність вхідних змінних x (за постановкою задачі, для всіх методів)
                      і невід'ємність коефіцієнтів θ для lad_mmpp / positive_only;
    full_rank      -- n ≥ r+1 і повний ранг матриці плану.
"""
from dataclasses import dataclass, field

import numpy as np

from engine.errors import InputError, pydantic_message
from engine.preferences import preference_matrix

MAX_VARIABLES = 50
MAX_REPETITIONS = 200
# Обмеження на загальну кількість повторень (комірки сітки × repetitions) в одному запуску.
MAX_TOTAL_RUNS = 5000
# Синтез переваг експертів за замовчуванням: експерт без пропусків і без помилок.
DEFAULT_SPARSITY = 0.0
DEFAULT_ERROR_RATE = 0.0
CHECKS = ('dimensions', 'ranges', 'nonnegativity', 'full_rank')


@dataclass
class Report:
    errors: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    checks: dict[str, bool] = field(default_factory=lambda: dict.fromkeys(CHECKS, True))

    @property
    def valid(self) -> bool:
        return not self.errors

    def error(self, check: str, field_: str, code: str, message: str) -> None:
        self.errors.append({'field': field_, 'code': code, 'message': message})
        self.checks[check] = False

    def as_dict(self) -> dict:
        return {'valid': self.valid, 'errors': self.errors,
                'warnings': self.warnings, 'checks': self.checks}


def report_from_schema_errors(errors: list[dict]) -> dict:
    """ValidationReport для запиту, що не пройшов перевірку схеми (типи, обов'язкові поля)."""
    report = Report()
    for err in errors:
        loc = '.'.join(str(p) for p in err.get('loc', ()))
        report.error('ranges', loc, 'VALIDATION_ERROR', pydantic_message(err))
    return report.as_dict()


def has_intercept(config: dict) -> bool:
    """
    Чи містить модель вільний член. Для згенерованих даних -- за generation.include_intercept
    (модель без вільного члена -- приклад 2, примітка 2); дані користувача завжди з вільним членом.
    """
    if config.get('data_source', 'generated') != 'generated':
        return True
    return bool((config.get('generation') or {}).get('include_intercept', True))


def coefficients_count(generation: dict) -> int:
    """Кількість коефіцієнтів моделі: r вхідних змінних і вільний член, якщо він є."""
    return generation['num_variables'] + (1 if generation.get('include_intercept', True) else 0)


def observations(generation: dict) -> int:
    """n = n_multiplier · (кількість коефіцієнтів), якщо n не задано явно."""
    if generation.get('n') is not None:
        return generation['n']
    return generation['n_multiplier'] * coefficients_count(generation)


def positive_coefficients(config: dict) -> bool:
    """
    Чи потрібні невід'ємні коефіцієнти хоча б для частини методів: за перемикачем positive_only
    (МНК, МСМ, МСМ зі знаками) або для МСМ з обмеженнями ММПП -- йому вони потрібні завжди.
    """
    if config.get('data_source', 'generated') != 'generated':
        return False
    generation = config.get('generation') or {}
    return bool(generation.get('positive_only')) or 'lad_mmpp' in config.get('methods', [])


def separate_mmpp_data(config: dict) -> bool:
    """
    Чи працює ММПП на окремих даних. Так буває, коли positive_only вимкнено, а разом із ММПП обрано
    інші методи: вони отримують коефіцієнти з випадковими знаками, а ММПП -- ті самі A і шум,
    але коефіцієнти за модулем (невід'ємні). Методи тоді порівнюються на різних даних.
    """
    methods = config.get('methods', [])
    return (config.get('data_source', 'generated') == 'generated' and 'lad_mmpp' in methods
            and not (config.get('generation') or {}).get('positive_only')
            and any(m != 'lad_mmpp' for m in methods))


def preferences_compare_intercept(config: dict) -> bool:
    """
    Чи порівнюють синтетичні експерти й вільний член з коефіцієнтами при вхідних змінних.
    За замовчуванням ні: експерт порівнює фактори (множина (15) прикладу 2), а вільний член не є
    фактором. compare_intercept = true -- для експериментів, збережених раніше, де експерти
    порівнювали й вільний член (як у study.py), щоб їхній повторний запуск відтворював результати.
    """
    return bool((config.get('mmpp') or {}).get('compare_intercept', False))


def mmpp_settings(config: dict) -> dict:
    """Параметри синтезу переваг експертів (config.mmpp) із значеннями за замовчуванням."""
    mmpp = config.get('mmpp') or {}
    return {
        'sparsity': mmpp.get('sparsity', DEFAULT_SPARSITY),
        'error_rate': mmpp.get('error_rate', DEFAULT_ERROR_RATE),
    }


def noise_grid(noise: dict | None) -> list[tuple[str | None, float | None]]:
    """Комірки сітки (розподіл, σ) у порядку distributions × sigmas; без noise -- одна порожня."""
    if not noise:
        return [(None, None)]
    distributions = noise.get('distributions') or [noise['distribution']]
    sigmas = noise.get('sigmas') or [noise['sigma']]
    return [(d, s) for d in distributions for s in sigmas]


def cell_config(config: dict, distribution: str | None, sigma: float | None) -> dict:
    """Конфігурація однієї комірки сітки: noise з одним розподілом і одним σ."""
    if distribution is None:
        return config
    noise = {'distribution': distribution, 'sigma': sigma}
    if config['noise'].get('c') is not None:
        noise['c'] = config['noise']['c']
    return {**config, 'noise': noise}


def validate(config: dict) -> Report:
    report = Report()
    methods = config['methods']

    # Для нових запитів ліміт перевіряє й схема; тут -- також для збережених експериментів.
    if config['repetitions'] > MAX_REPETITIONS:
        report.error('ranges', 'config.repetitions', 'OUT_OF_RANGE',
                     f'Кількість повторень ({config["repetitions"]}) перевищує {MAX_REPETITIONS}')

    if config['data_source'] == 'generated':
        num_params = _validate_generated(config, report)
    else:
        num_params = _validate_provided(config, report)

    if num_params is not None:
        _validate_method_inputs(config, num_params, report)

    if config.get('extra_constraints') is not None and 'ols' in methods:
        report.warnings.append('МНК не враховує додаткові обмеження: їх застосовано лише до методів найменших модулів.')
    if ('lad_signs' in methods and config['data_source'] == 'generated'
            and config.get('known_signs_share', 1.0) == 0 and not config.get('intercept_sign_known')):
        report.warnings.append('Знак не відомий для жодного коефіцієнта: метод з обмеженнями на знаки '
                               'збігається з МСМ без обмежень.')
    if config.get('return_data') and config['repetitions'] > 1:
        report.warnings.append('Дані та граф повертаються лише для першого повторення серії.')

    cells = len(noise_grid(config.get('noise')))
    if cells * config['repetitions'] > MAX_TOTAL_RUNS:
        report.error('ranges', 'config.noise', 'OUT_OF_RANGE',
                     f'Сітка з {cells} комбінацій розподілу та СКВ по {config["repetitions"]} повторень '
                     f'дає {cells * config["repetitions"]} запусків; допустимо не більше {MAX_TOTAL_RUNS}')
    if cells > 1 and config.get('return_data'):
        report.warnings.append('Дані та граф повертаються для першої комбінації розподілу та СКВ.')
    return report


def _validate_generated(config: dict, report: Report) -> int:
    gen = config['generation']
    p = coefficients_count(gen)
    n = observations(gen)

    if n < p:
        report.error('full_rank', 'config.generation.n', 'RANK_DEFICIENT',
                     f'Кількість спостережень ({n}) менша за кількість коефіцієнтів ({p}): '
                     f'задача недовизначена')
    if not has_intercept(config) and gen.get('theta0') is not None:
        report.error('dimensions', 'config.generation.theta0', 'INVALID_DIMENSIONS',
                     'У моделі без вільного члена фіксований вільний член не задається')
    if config.get('noise') is None:
        report.error('ranges', 'config.noise', 'MISSING_NOISE',
                     'Для генерації даних потрібні параметри випадкового фактора')

    if positive_coefficients(config):
        # Невід'ємні коефіцієнти: перемикач або ММПП; невід'ємність вхідних змінних перевіряється нижче.
        reason = ('Метод з обмеженнями ММПП вимагає невід\'ємних коефіцієнтів: '
                  if 'lad_mmpp' in config['methods'] else 'Для невід\'ємних коефіцієнтів ')
        if gen['theta_interval'][0] < 0:
            report.error('nonnegativity', 'config.generation.theta_interval', 'NEGATIVE_NOT_ALLOWED',
                         f'{reason}нижня межа інтервалу коефіцієнтів має бути не меншою за 0')
        if gen.get('theta0') is not None and gen['theta0'] < 0:
            report.error('nonnegativity', 'config.generation.theta0', 'NEGATIVE_NOT_ALLOWED',
                         f'{reason}вільний член має бути не меншим за 0')

    if gen['x_interval'][0] < 0:
        report.error('nonnegativity', 'config.generation.x_interval', 'NEGATIVE_NOT_ALLOWED',
                     'Вхідні змінні за постановкою задачі мають бути невід\'ємними: '
                     'нижня межа інтервалу має бути не меншою за 0')

    if config.get('sign_constraints') is not None:
        report.warnings.append('Для згенерованих даних знаки беруться з істинних коефіцієнтів; '
                               'задані знаки проігноровано.')
    return p


def _validate_provided(config: dict, report: Report) -> int | None:
    data = config['data']
    methods = config['methods']
    A = data['A']

    if not A or not A[0] or any(len(row) != len(A[0]) for row in A):
        report.error('dimensions', 'config.data.A', 'INVALID_DIMENSIONS',
                     'Матриця плану має бути непорожньою прямокутною матрицею')
        return None

    n, p = len(A), len(A[0])
    r = p - 1
    if not 1 <= r <= MAX_VARIABLES:
        report.error('ranges', 'config.data.A', 'OUT_OF_RANGE',
                     f'Кількість вхідних змінних ({r}) має бути від 1 до {MAX_VARIABLES}')
    if any(row[0] != 1 for row in A):
        report.error('dimensions', 'config.data.A', 'MISSING_INTERCEPT',
                     'Перший стовпець матриці плану має складатися з одиниць')

    y, theta_true, E = data.get('y'), data.get('theta_true'), data.get('E')
    if y is not None and len(y) != n:
        report.error('dimensions', 'config.data.y', 'INVALID_DIMENSIONS',
                     f'Кількість спостережень ({len(y)}) не збігається з кількістю рядків матриці плану ({n})')
    if E is not None and len(E) != n:
        report.error('dimensions', 'config.data.E', 'INVALID_DIMENSIONS',
                     f'Кількість значень випадкової величини ({len(E)}) не збігається з кількістю рядків '
                     f'матриці плану ({n})')
    if y is not None and config['repetitions'] != 1:
        report.error('ranges', 'config.repetitions', 'REPETITIONS_WITH_Y',
                     'Для готових спостережень кількість повторень має дорівнювати 1')
    elif E is not None and config['repetitions'] != 1:
        report.error('ranges', 'config.repetitions', 'REPETITIONS_WITH_E',
                     'Для заданої реалізації випадкової величини кількість повторень має дорівнювати 1')
    if E is not None and config.get('noise') is not None:
        report.error('ranges', 'config.noise', 'NOISE_WITH_E',
                     'Реалізацію випадкової величини задано в даних (E): розподіл і СКВ не задаються')
    elif y is not None and len(noise_grid(config.get('noise'))) > 1:
        report.error('ranges', 'config.noise', 'GRID_WITH_Y',
                     'Для готових спостережень випадкова величина не імітується: сітка розподілів і СКВ не має сенсу')
    if theta_true is not None:
        if len(theta_true) != p:
            report.error('dimensions', 'config.data.theta_true', 'INVALID_DIMENSIONS',
                         f'Кількість істинних коефіцієнтів ({len(theta_true)}) має дорівнювати '
                         f'кількості стовпців матриці плану ({p})')
        if E is None and config.get('noise') is None:
            report.error('ranges', 'config.noise', 'MISSING_NOISE',
                         'Для імітації спостережень за істинними коефіцієнтами потрібні параметри '
                         'випадкового фактора')

    matrix = np.asarray(A, dtype=float)
    if n < p:
        report.error('full_rank', 'config.data.A', 'RANK_DEFICIENT',
                     f'Кількість спостережень ({n}) менша за кількість коефіцієнтів ({p}): '
                     f'задача недовизначена')
    elif np.linalg.matrix_rank(matrix) < p:
        if 'ols' in methods:
            report.error('full_rank', 'config.data.A', 'RANK_DEFICIENT',
                         'Матриця плану не має повного рангу: МНК не має єдиного розв\'язку')
        else:
            report.warnings.append('Матриця плану не має повного рангу; розв\'язок методу найменших модулів '
                                   'може бути не єдиним.')

    if (matrix[:, 1:] < 0).any():
        report.error('nonnegativity', 'config.data.A', 'NEGATIVE_NOT_ALLOWED',
                     'Вхідні змінні за постановкою задачі мають бути невід\'ємними')

    if 'lad_mmpp' in methods:
        if theta_true is not None and min(theta_true) < 0:
            report.error('nonnegativity', 'config.data.theta_true', 'NEGATIVE_NOT_ALLOWED',
                         'Метод з обмеженнями ММПП вимагає невід\'ємних коефіцієнтів')
        if config.get('preferences') is None:
            report.error('dimensions', 'config.preferences', 'MISSING_PREFERENCES',
                         'Для методу з обмеженнями ММПП на даних користувача потрібна матриця переваг експертів')
    if 'lad_signs' in methods and config.get('sign_constraints') is None:
        report.error('dimensions', 'config.sign_constraints', 'MISSING_SIGN_CONSTRAINTS',
                     'Для методу з обмеженнями на знаки на даних користувача потрібні знаки коефіцієнтів')
    return p


def _validate_method_inputs(config: dict, num_params: int, report: Report) -> None:
    signs = config.get('sign_constraints')
    if signs is not None and config['data_source'] == 'provided' and len(signs) != num_params:
        report.error('dimensions', 'config.sign_constraints', 'INVALID_DIMENSIONS',
                     f'Кількість знаків ({len(signs)}) має дорівнювати кількості коефіцієнтів ({num_params})')

    preferences = config.get('preferences')
    if preferences is not None:
        try:
            matrix = preference_matrix(preferences)
        except InputError as exc:
            report.error('dimensions', f'config.preferences.{exc.field}', exc.code, exc.message)
        else:
            if matrix.shape[0] != num_params:
                report.error('dimensions', 'config.preferences', 'INVALID_DIMENSIONS',
                             f'Кількість факторів у матриці переваг ({matrix.shape[0]}) '
                             f'має дорівнювати кількості коефіцієнтів ({num_params})')

    extra = config.get('extra_constraints')
    if extra is not None:
        B, b = extra['B'], extra['b']
        if not B or any(len(row) != num_params for row in B) or len(b) != len(B):
            report.error('dimensions', 'config.extra_constraints', 'INVALID_DIMENSIONS',
                         f'Додаткові обмеження: кожен рядок матриці має містити {num_params} значень, '
                         f'а кількість правих частин -- збігатися з кількістю рядків')
