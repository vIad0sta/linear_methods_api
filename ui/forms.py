"""
Перетворення HTML-форм у тіла запитів API.

Тут лише структура: текстові поля розбиваються на вектори й матриці, порожні поля
пропускаються. Типи й діапазони перевіряє та сама pydantic-валідація, що й в API
(рядок "5" стає числом 5, а "abc" -- помилкою з повним шляхом до поля).

Дані користувача передаються JSON-структурою (поле data_json) або JSON-файлом (data_file)
з тими самими ключами, що й config.data в API; приклад -- ui/static/example_data.json.
"""
import json
import re

from starlette.datastructures import FormData, UploadFile

from engine.errors import InputError

_SPLIT = re.compile(r'[\s,;]+')

# Ключі JSON-структури даних користувача (як у config.data та RunConfig API).
DATA_KEYS = ('A', 'y', 'theta_true', 'E', 'sign_constraints', 'preference_matrix')

# Інтерфейс задає кількість коефіцієнтів без вільного члена -- це кількість вхідних змінних
# (num_variables в API). Вільний член у моделі присутній завжди: 5 коефіцієнтів -> модель із 6.
MIN_COEFFICIENTS, MAX_COEFFICIENTS = 1, 50


def variables_from_coefficients(text: str, field: str) -> int:
    """Кількість коефіцієнтів без вільного члена -> num_variables для API."""
    if not text:
        raise InputError('VALIDATION_ERROR', "Обов'язкове поле", field=field)
    try:
        count = int(text)
    except ValueError as exc:
        raise InputError('VALIDATION_ERROR', 'Потрібне ціле число', field=field) from exc
    if not MIN_COEFFICIENTS <= count <= MAX_COEFFICIENTS:
        raise InputError('OUT_OF_RANGE',
                         f'Кількість коефіцієнтів має бути від {MIN_COEFFICIENTS} до {MAX_COEFFICIENTS} '
                         f'(без вільного члена, який додається автоматично)',
                         field=field)
    return count


def _text(form: FormData, key: str) -> str:
    return str(form.get(key) or '').strip()


def _flag(form: FormData, key: str) -> bool:
    return form.get(key) in ('on', 'true', '1')


def _vector(text: str) -> list[str] | None:
    """'1 2,3; 4' -> ['1', '2', '3', '4']; порожній рядок -> None."""
    tokens = [t for t in _SPLIT.split(text.strip()) if t]
    return tokens or None


def _matrix(text: str) -> list[list[str]] | None:
    """Рядок матриці -- рядок тексту; елементи розділяються пробілами, комами або ';'."""
    rows = [_vector(line) for line in text.splitlines() if line.strip()]
    return rows or None


def _put(target: dict, key: str, value) -> None:
    if value not in (None, '', []):
        target[key] = value


def _data_error(message: str) -> InputError:
    return InputError('INVALID_USER_DATA', message, field='config.data')


def user_data(form: FormData) -> dict | None:
    """
    Дані користувача з поля JSON-структури або, якщо воно порожнє, із завантаженого файлу.
    Перевіряється лише форма структури; типи й розміри -- спільною валідацією.
    """
    text = _text(form, 'data_json')
    upload = form.get('data_file')
    if not text and isinstance(upload, UploadFile) and upload.filename:
        try:
            text = upload.file.read().decode('utf-8-sig').strip()
        except UnicodeDecodeError as exc:
            raise _data_error('Файл даних має бути текстовим файлом у кодуванні UTF-8') from exc
    if not text:
        return None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _data_error(f'Некоректний JSON: рядок {exc.lineno}, позиція {exc.colno}') from exc
    if not isinstance(data, dict):
        raise _data_error('Дані мають бути об\'єктом JSON у фігурних дужках — див. приклад')
    unknown = [key for key in data if key not in DATA_KEYS]
    if unknown:
        raise _data_error(f'Невідомі поля: {", ".join(unknown)}. Допустимі поля наведено в описі структури')
    if 'A' not in data:
        raise _data_error('У даних немає матриці плану (поле «A»)')
    return data


def form_to_config(form: FormData) -> dict:
    """Форма запуску -> RunConfig (dict)."""
    methods = form.getlist('methods')
    source = _text(form, 'data_source') or 'generated'
    config: dict = {'methods': methods, 'data_source': source}
    _put(config, 'repetitions', _text(form, 'repetitions'))
    user: dict | None = None

    if source == 'generated':
        generation: dict = {
            'theta_interval': [_text(form, 'theta_min'), _text(form, 'theta_max')],
            'x_interval': [_text(form, 'x_min'), _text(form, 'x_max')],
            # Перемикач -- для МНК, МСМ і МСМ зі знаками; ММПП невід'ємні коефіцієнти
            # завжди забезпечує сервер, за потреби на окремих даних (engine.runner).
            'positive_only': _flag(form, 'positive_only'),
        }
        generation['num_variables'] = variables_from_coefficients(
            _text(form, 'num_coefficients'), 'config.generation.num_variables')
        _put(generation, 'n_multiplier', _text(form, 'n_multiplier'))
        _put(generation, 'n', _text(form, 'n'))
        _put(generation, 'theta0', _text(form, 'theta0'))
        if _flag(form, 'no_intercept'):
            generation['include_intercept'] = False  # приклад 2: модель без вільного члена
        config['generation'] = generation
        config['known_signs_share'] = _text(form, 'known_signs_share') or '1'
    else:
        user = user_data(form)
        if user is None:
            raise _data_error('Завантажте файл JSON з даними або вставте структуру даних')
        config['data'] = {key: user[key] for key in ('A', 'y', 'theta_true', 'E') if key in user}
        if user.get('sign_constraints') is not None:
            config['sign_constraints'] = user['sign_constraints']

    # Шум: розподіли (кілька чекбоксів) × СКВ (одне або кілька значень) -- сітка комбінацій.
    # Півширина рівномірного розподілу не задається: генератор обчислює її як СКВ × √3.
    # Якщо реалізацію випадкової величини задано в даних (E), розподіли й СКВ не використовуються.
    distributions, sigmas = form.getlist('distributions'), _vector(_text(form, 'sigmas'))
    if (distributions or sigmas) and (user or {}).get('E') is None:
        config['noise'] = {'distributions': distributions, 'sigmas': sigmas or []}

    if 'lad_mmpp' in methods:
        # Матриця переваг -- лише з даних користувача; для генерації її синтезує ядро.
        from_data = (user or {}).get('preference_matrix')
        if from_data is not None:
            config['preferences'] = {'preference_matrix': from_data}
        mmpp: dict = {}
        # Порожнє поле -- 0, як і значення за замовчуванням у формі та в API.
        mmpp['sparsity'] = _text(form, 'sparsity') or '0'
        mmpp['error_rate'] = _text(form, 'error_rate') or '0'
        _put(config, 'mmpp', mmpp)

    _put(config, 'accuracy_threshold', _text(form, 'accuracy_threshold'))
    _put(config, 'seed', _text(form, 'seed'))
    _put(config, 'name', _text(form, 'name'))
    config['save'] = _flag(form, 'save')
    config['return_data'] = _flag(form, 'return_data')
    return config


def form_to_preferences(form: FormData) -> dict:
    """Форма графа ММПП -> GraphRequest (dict)."""
    body: dict = {}
    _put(body, 'preference_matrix', _matrix(_text(form, 'preference_matrix')))
    _put(body, 'expert_rankings', _matrix(_text(form, 'expert_rankings')))
    _put(body, 'num_factors', _text(form, 'num_factors'))
    return body
