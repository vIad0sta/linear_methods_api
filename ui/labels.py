"""
Українські назви для сторінок інтерфейсу: методи, розподіли, поля конфігурації.

API працює з ідентифікаторами (ols, normal, config.generation.num_variables), а
сторінки показують користувачу лише українські назви без грецьких літер.
"""
from engine.methods import PLUGINS
from engine.validation import (
    has_intercept,
    mmpp_settings,
    preferences_compare_intercept,
    separate_mmpp_data,
)

METHOD_NAMES = {plugin.id: plugin.name for plugin in PLUGINS.values()}

DISTRIBUTION_NAMES = {
    'normal': 'нормальний',
    'uniform': 'рівномірний',
    'mixed': 'сума розподілів',
}

MODE_NAMES = {
    'operational': 'оперативний',
    'research': 'дослідницький',
}

CRITERION_NAMES = {
    'mean_measure': 'середня міра порівнянь серії',
    'measure': 'міра порівнянь (істинні коефіцієнти відомі)',
    'residual_mae': 'середній модуль залишків моделі',
}

# Шлях до поля в API -> назва поля на сторінці (найдовший збіг префікса).
FIELD_LABELS = {
    'config': 'Конфігурація запуску',
    'config.methods': 'Методи',
    'config.data_source': 'Джерело даних',
    'config.repetitions': 'Кількість повторень',
    'config.generation': 'Генерація даних',
    'config.generation.num_variables': 'Кількість коефіцієнтів',
    'config.generation.n_multiplier': 'Кратність кількості спостережень',
    'config.generation.n': 'Кількість спостережень',
    'config.generation.theta_interval': 'Інтервал коефіцієнтів',
    'config.generation.x_interval': 'Інтервал вхідних змінних',
    'config.generation.positive_only': 'Невід\'ємні коефіцієнти',
    'config.generation.theta0': 'Вільний член',
    'config.data': 'Дані користувача',
    'config.data.A': 'Матриця плану',
    'config.data.y': 'Спостереження',
    'config.data.theta_true': 'Істинні коефіцієнти',
    'config.data.E': 'Реалізація випадкової величини',
    'config.noise': 'Випадковий фактор',
    'config.noise.distribution': 'Розподіл',
    'config.noise.distributions': 'Розподіли',
    'config.noise.sigma': 'СКВ',
    'config.noise.sigmas': 'Значення СКВ',
    'config.noise.c': 'Півширина рівномірного розподілу',
    'config.sign_constraints': 'Знаки коефіцієнтів',
    'config.known_signs_share': 'Частка коефіцієнтів із відомим знаком',
    'config.preferences': 'Матриця переваг експертів',
    'config.preferences.preference_matrix': 'Матриця переваг експертів',
    'config.preferences.expert_rankings': 'Впорядкування експертів',
    'config.mmpp': 'Параметри експертів',
    'config.mmpp.sparsity': 'Частка пропусків експерта',
    'config.mmpp.error_rate': 'Частка помилок експерта',
    'config.extra_constraints': 'Додаткові обмеження',
    'config.accuracy_threshold': 'Поріг точності',
    'config.seed': 'Початкове значення генератора',
    'config.name': 'Назва експерименту',
    'config.save': 'Збереження',
    'config.return_data': 'Показ даних',
    'num_variables': 'Кількість коефіцієнтів',
    'n_multiplier': 'Кратність кількості спостережень',
    'noise_distribution': 'Розподіл',
    'sigma': 'СКВ',
    'sparsity': 'Частка пропусків експерта',
    'error_rate': 'Частка помилок експерта',
    'preference_matrix': 'Матриця переваг',
    'expert_rankings': 'Впорядкування експертів',
    'num_factors': 'Кількість факторів',
    'id': 'Експеримент',
}


def method_name(method: str | None) -> str:
    return METHOD_NAMES.get(method, method) if method else '—'


def distribution_name(distribution: str | None) -> str:
    return DISTRIBUTION_NAMES.get(distribution, distribution) if distribution else '—'


def field_label(path: str | None) -> str:
    """'config.data.A.1.2' -> 'Матриця плану (позиція 2, 3)'; невідомий шлях повертається як є."""
    if not path:
        return ''
    parts = path.split('.')
    for cut in range(len(parts), 0, -1):
        label = FIELD_LABELS.get('.'.join(parts[:cut]))
        if label is not None:
            positions = [str(int(p) + 1) for p in parts[cut:] if p.isdigit()]
            return f'{label} (позиція {", ".join(positions)})' if positions else label
    return path


def _join(values) -> str:
    return ', '.join(str(v) for v in values)


def _interval(values) -> str:
    return f'від {values[0]} до {values[1]}'


def config_summary(config: dict) -> list[tuple[str, str]]:
    """Конфігурація експерименту як список пар «назва — значення» українською."""
    rows = [('Методи', _join(method_name(m) for m in config.get('methods', [])))]
    if config.get('data_source') == 'generated':
        gen = config.get('generation') or {}
        rows.append(('Джерело даних', 'генерація (активний експеримент)'))
        variables = gen.get('num_variables')
        rows.append(('Кількість коефіцієнтів (без вільного члена)', variables))
        if not has_intercept(config):
            rows.append(('Модель', 'без вільного члена'))
        if gen.get('n') is not None:
            rows.append(('Кількість спостережень', gen['n']))
        else:
            rows.append(('Кратність кількості спостережень', gen.get('n_multiplier')))
        rows.append(('Інтервал коефіцієнтів (за модулем)' if not gen.get('positive_only') else 'Інтервал коефіцієнтів',
                     _interval(gen['theta_interval'])))
        rows.append(('Інтервал вхідних змінних', _interval(gen['x_interval'])))
        rows.append(('Невід\'ємні коефіцієнти', 'так' if gen.get('positive_only') else 'ні'))
        if separate_mmpp_data(config):
            rows.append(('Дані методу з обмеженнями ММПП', 'окремі: ті самі вхідні змінні й значення випадкової величини, коефіцієнти за модулем'))
        if gen.get('theta0') is not None:
            rows.append(('Вільний член', gen['theta0']))
        if 'lad_signs' in config.get('methods', []):
            rows.append(('Частка коефіцієнтів із відомим знаком', config.get('known_signs_share', 1.0)))
            if has_intercept(config):
                rows.append(('Знак вільного члена',
                             'обмежується' if config.get('intercept_sign_known') else 'не обмежується'))
    else:
        data = config.get('data') or {}
        A = data.get('A') or []
        rows.append(('Джерело даних', 'дані користувача'))
        rows.append(('Матриця плану', f'{len(A)} спостережень × {len(A[0]) if A else 0} стовпців'))
        if data.get('E') is not None:
            target = ('відгук без похибки + задана реалізація випадкової величини' if data.get('y') is not None
                      else 'імітація за істинними коефіцієнтами із заданою реалізацією випадкової величини')
        else:
            target = ('готові спостереження' if data.get('y') is not None
                      else 'імітація за істинними коефіцієнтами')
        rows.append(('Цільові значення', target))
    noise = config.get('noise')
    if noise:
        distributions = noise.get('distributions') or [noise.get('distribution')]
        sigmas = noise.get('sigmas') or [noise.get('sigma')]
        rows.append(('Розподіли випадкового фактора', _join(distribution_name(d) for d in distributions)))
        rows.append(('Значення СКВ', _join(sigmas)))
        if noise.get('c') is not None:
            rows.append(('Півширина рівномірного розподілу', noise['c']))
    rows.append(('Кількість повторень', config.get('repetitions')))
    if config.get('accuracy_threshold') is not None:
        rows.append(('Поріг точності', config['accuracy_threshold']))
    if 'lad_mmpp' in config.get('methods', []) and not config.get('preferences'):
        mmpp = mmpp_settings(config)
        rows.append(('Частка пропусків експерта', mmpp['sparsity']))
        rows.append(('Частка помилок експерта', mmpp['error_rate']))
        if has_intercept(config) and preferences_compare_intercept(config):
            rows.append(('Експерти порівнюють і вільний член', 'так (як в експериментах, збережених раніше)'))
    if config.get('preferences'):
        rows.append(('Матриця переваг експертів', 'задана користувачем'))
    if config.get('extra_constraints'):
        rows.append(('Додаткові обмеження', f'{len(config["extra_constraints"]["B"])} шт.'))
    if config.get('seed') is not None:
        rows.append(('Початкове значення генератора', config['seed']))
    return [(label, '—' if value is None else str(value)) for label, value in rows]
