"""
Оновлення схеми наявних баз під час старту (create_all створює лише відсутні таблиці).

1. Сітка розподіл × σ: результати зберігаються окремо для кожної комірки, тому
   experiment_results отримує стовпці distribution і sigma, а обмеження
   UNIQUE(experiment_id, method) знімається. Для старих рядків distribution і sigma
   беруться з параметрів шуму експерименту (у старих експериментів одна комірка).
2. Повторні запуски: experiments отримує стовпець parent_id -- посилання на оригінал.
3. Довідник methods: рядки відповідають реєстру плагінів PLUGINS -- нові методи
   додаються, назви й описи наявних оновлюються (видалені з реєстру лишаються,
   бо на них можуть посилатися збережені експерименти).
4. Нормалізація experiment_methods і best_models: стовпець method стає method_id
   із зовнішнім ключем на methods.id. Первинним ключем лишається experiment_id
   (для experiment_methods -- пара experiment_id, method_id); власний ключ id
   з обмеженням унікальності, якщо база вже встигла його отримати, прибирається.
"""
from sqlalchemy import Engine, Table, inspect, select, text, update
from sqlalchemy.engine import Connection

from engine.methods import PLUGINS
from storage.tables import BestModel, ExperimentMethod, ExperimentResult, Method

TABLE = 'experiment_results'
_LEGACY_COLUMNS = ('id', 'experiment_id', 'method', 'kind', 'payload', 'mean_measure', 'win_rate_vs_ols')


def upgrade_schema(engine: Engine) -> None:
    _upgrade_results(engine)
    _upgrade_parent(engine)
    _sync_methods(engine)
    for model in (ExperimentMethod, BestModel):
        _reference_methods(engine, model.__table__)


def _sync_methods(engine: Engine) -> None:
    methods = Method.__table__
    with engine.begin() as conn:
        methods.create(conn, checkfirst=True)
        existing = set(conn.scalars(select(methods.c.id)))
        for plugin in PLUGINS.values():
            values = {'name': plugin.name, 'section': plugin.section, 'description': plugin.description}
            if plugin.id in existing:
                conn.execute(update(methods).where(methods.c.id == plugin.id).values(**values))
            else:
                conn.execute(methods.insert().values(id=plugin.id, **values))


def _reference_methods(engine: Engine, table: Table) -> None:
    """
    Замінює стовпець method таблиці на method_id із зовнішнім ключем на methods.id.
    Якщо таблиця вже мала власний первинний ключ id з обмеженням унікальності,
    повертає первинний ключ таблиці (experiment_id[, method_id]).
    """
    name = table.name
    inspector = inspect(engine)
    if name not in inspector.get_table_names():
        return
    columns = {c['name'] for c in inspector.get_columns(name)}
    if 'method_id' in columns and 'id' not in columns:
        return
    method = 'method_id' if 'method_id' in columns else 'method'
    with engine.begin() as conn:
        if engine.dialect.name == 'sqlite':
            # SQLite не вміє змінювати ключі наявної таблиці -- перебудовуємо її.
            for index in inspector.get_indexes(name):
                conn.execute(text(f'DROP INDEX IF EXISTS {index["name"]}'))
            target = [c.name for c in table.columns]
            source = [method if c == 'method_id' else c for c in target]
            conn.execute(text(f'ALTER TABLE {name} RENAME TO {name}_legacy'))
            table.create(conn)
            conn.execute(text(f'INSERT INTO {name} ({", ".join(target)}) '
                              f'SELECT {", ".join(source)} FROM {name}_legacy'))
            conn.execute(text(f'DROP TABLE {name}_legacy'))
            return

        if method == 'method':
            conn.execute(text(f'ALTER TABLE {name} RENAME COLUMN method TO method_id'))
            conn.execute(text(f'ALTER INDEX IF EXISTS ix_{name}_method RENAME TO ix_{name}_method_id'))
        if not any(fk['referred_table'] == 'methods' for fk in inspector.get_foreign_keys(name)):
            conn.execute(text(f'ALTER TABLE {name} ADD CONSTRAINT {name}_method_id_fkey '
                              'FOREIGN KEY (method_id) REFERENCES methods (id)'))
        if 'id' in columns:
            for constraint in inspector.get_unique_constraints(name):
                conn.execute(text(f'ALTER TABLE {name} DROP CONSTRAINT {constraint["name"]}'))
            conn.execute(text(f'ALTER TABLE {name} DROP COLUMN id'))  # разом з первинним ключем
            conn.execute(text(f'ALTER TABLE {name} ADD CONSTRAINT {name}_pkey '
                              f'PRIMARY KEY ({", ".join(c.name for c in table.primary_key.columns)})'))


def _upgrade_parent(engine: Engine) -> None:
    inspector = inspect(engine)
    if 'experiments' not in inspector.get_table_names():
        return
    if 'parent_id' in {c['name'] for c in inspector.get_columns('experiments')}:
        return
    with engine.begin() as conn:
        conn.execute(text('ALTER TABLE experiments ADD COLUMN parent_id VARCHAR(36) '
                          'REFERENCES experiments (id) ON DELETE SET NULL'))
        conn.execute(text('CREATE INDEX IF NOT EXISTS ix_experiments_parent_id ON experiments (parent_id)'))


def _upgrade_results(engine: Engine) -> None:
    inspector = inspect(engine)
    if TABLE not in inspector.get_table_names():
        return
    columns = {c['name'] for c in inspector.get_columns(TABLE)}
    legacy_unique = [uc for uc in inspector.get_unique_constraints(TABLE)
                     if set(uc['column_names']) == {'experiment_id', 'method'}]
    if {'distribution', 'sigma'} <= columns and not legacy_unique:
        return

    with engine.begin() as conn:
        if engine.dialect.name == 'sqlite':
            _rebuild_sqlite(conn, columns)
        else:
            _alter(conn, columns, legacy_unique)
        _backfill(conn)


def _alter(conn: Connection, columns: set[str], legacy_unique: list[dict]) -> None:
    if 'distribution' not in columns:
        conn.execute(text(f'ALTER TABLE {TABLE} ADD COLUMN distribution VARCHAR(16)'))
    if 'sigma' not in columns:
        conn.execute(text(f'ALTER TABLE {TABLE} ADD COLUMN sigma FLOAT'))
    for constraint in legacy_unique:
        conn.execute(text(f'ALTER TABLE {TABLE} DROP CONSTRAINT "{constraint["name"]}"'))


def _rebuild_sqlite(conn: Connection, columns: set[str]) -> None:
    # SQLite не вміє знімати обмеження з наявної таблиці -- перебудовуємо її.
    copied = ', '.join(c for c in (*_LEGACY_COLUMNS, 'distribution', 'sigma') if c in columns)
    conn.execute(text(f'DROP INDEX IF EXISTS ix_{TABLE}_experiment_id'))
    conn.execute(text(f'ALTER TABLE {TABLE} RENAME TO {TABLE}_legacy'))
    ExperimentResult.__table__.create(conn)
    conn.execute(text(f'INSERT INTO {TABLE} ({copied}) SELECT {copied} FROM {TABLE}_legacy'))
    conn.execute(text(f'DROP TABLE {TABLE}_legacy'))


def _backfill(conn: Connection) -> None:
    conn.execute(text(f"""
        UPDATE {TABLE}
        SET distribution = (SELECT e.noise_distribution FROM experiments e WHERE e.id = {TABLE}.experiment_id),
            sigma = (SELECT e.sigma FROM experiments e WHERE e.id = {TABLE}.experiment_id)
        WHERE distribution IS NULL
    """))
