class InputError(ValueError):
    """Некоректні вхідні дані з машинним кодом і шляхом до поля (для схеми Error)."""

    def __init__(self, code: str, message: str, field: str | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.field = field


def _number(value) -> str:
    return f'{value:g}' if isinstance(value, float) else str(value)


# Повідомлення pydantic українською за типом помилки (поле передається окремо).
_PYDANTIC_MESSAGES = {
    'missing': lambda ctx: "Обов'язкове поле",
    'int_parsing': lambda ctx: 'Потрібне ціле число',
    'int_type': lambda ctx: 'Потрібне ціле число',
    'int_from_float': lambda ctx: 'Потрібне ціле число',
    'float_parsing': lambda ctx: 'Потрібне число',
    'float_type': lambda ctx: 'Потрібне число',
    'bool_parsing': lambda ctx: 'Потрібне логічне значення (так/ні)',
    'bool_type': lambda ctx: 'Потрібне логічне значення (так/ні)',
    'string_type': lambda ctx: 'Потрібен текст',
    'string_too_short': lambda ctx: 'Значення не може бути порожнім',
    'string_too_long': lambda ctx: f'Текст задовгий: не більше {ctx["max_length"]} символів',
    'greater_than_equal': lambda ctx: f'Значення має бути не менше {_number(ctx["ge"])}',
    'greater_than': lambda ctx: f'Значення має бути більше {_number(ctx["gt"])}',
    'less_than_equal': lambda ctx: f'Значення має бути не більше {_number(ctx["le"])}',
    'less_than': lambda ctx: f'Значення має бути менше {_number(ctx["lt"])}',
    'too_short': lambda ctx: f'Потрібно щонайменше {ctx["min_length"]} значень',
    'too_long': lambda ctx: f'Допустимо не більше {ctx["max_length"]} значень',
    'list_type': lambda ctx: 'Потрібен список значень',
    'tuple_type': lambda ctx: 'Потрібен список значень',
    'dict_type': lambda ctx: "Потрібен об'єкт",
    'model_type': lambda ctx: "Потрібен об'єкт",
    'model_attributes_type': lambda ctx: "Потрібен об'єкт",
    'enum': lambda ctx: 'Недопустиме значення',
    'literal_error': lambda ctx: 'Недопустиме значення',
    'union_tag_not_found': lambda ctx: 'Неможливо визначити тип результату',
    'union_tag_invalid': lambda ctx: 'Неможливо визначити тип результату',
    'json_invalid': lambda ctx: 'Некоректний JSON',
    'date_parsing': lambda ctx: 'Потрібна дата у форматі РРРР-ММ-ДД',
    'date_from_datetime_parsing': lambda ctx: 'Потрібна дата у форматі РРРР-ММ-ДД',
    'value_error': lambda ctx: str(ctx['error']),
}


def pydantic_message(error: dict) -> str:
    """Повідомлення помилки валідації pydantic українською (невідомі типи -- як є)."""
    translate = _PYDANTIC_MESSAGES.get(error.get('type'))
    if translate is None:
        return error.get('msg', 'Некоректне значення')
    try:
        return translate(error.get('ctx') or {})
    except (KeyError, TypeError):
        return error.get('msg', 'Некоректне значення')
