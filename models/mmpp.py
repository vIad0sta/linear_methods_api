import networkx as nx
import numpy as np


class TransitivityViolationError(Exception):
    """
    Виникає коли матриця переваг містить цикл, що порушує умову
    транзитивності.

    Атрибути:
        cycles (list[list[int]]): знайдені прості цикли у графі переваг.
        removed_pairs (list): завжди порожній -- ММПП більше не виправляє
            граф автоматично, тому жодна пара не видаляється.
    """
    def __init__(self, message, *, cycles, removed_pairs):
        super().__init__(message)
        self.cycles = cycles
        self.removed_pairs = removed_pairs


class ModifiedPairwiseComparison:
    def __init__(self, preference_matrix, variable_names=None):
        """
        Реалізує модифікований метод парних порівнянь (ММПП) для отримання
        лінійних обмежень виду {theta_i >= theta_j} з множини парних
        переваг {x_i >_p x_j}.

        Параметри:
        preference_matrix (np.ndarray): Квадратна матриця колективних переваг,
            де preference_matrix[i][j] = 1 означає x_i >_p x_j (одноголосно),
            0 -- відсутність переваги або неодноголосне рішення.
        variable_names (list | None): Імена вхідних змінних x_0, x_1, ...
            Якщо None -- генеруються автоматично як 'x_0', 'x_1', ...
        """
        self.preference_matrix = np.array(preference_matrix)
        self.n = self.preference_matrix.shape[0]
        self.variable_names = (
            variable_names if variable_names is not None
            else [f'x_{i}' for i in range(self.n)]
        )
        self.graph = None
        self.unanimous_pairs = []    
        self.valid_constraints = [] 


    def _build_graph(self):
        """
        Перший крок алгоритму.
        По множині переваг будуємо орієнтований граф, де вершини -- вхідні
        змінні, а кожній парі (x_i >_p x_j) відповідає ребро x_i -> x_j.
        """
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(range(self.n))
        self.unanimous_pairs = []

        for i in range(self.n):
            for j in range(self.n):
                if self.preference_matrix[i, j] == 1:
                    self.graph.add_edge(i, j)
                    self.unanimous_pairs.append((i, j))

    def _check_transitivity(self):
        """
        Другий крок алгоритму.
        Використовуємо networkx.simple_cycles для пошуку всіх простих циклів
        у графі. Наявність циклу означає порушення умови транзитивності:
        наприклад, x_i >_p x_j >_p x_k >_p x_i суперечить лінійному порядку.

        Повертає:
        list[list[int]]: Список знайдених простих циклів.
        """
        return list(nx.simple_cycles(self.graph))

    def _raise_if_cyclic(self, cycles):
        """
        Третій крок алгоритму.
        Якщо граф переваг містить хоча б один цикл -- кидає
        TransitivityViolationError з детальним описом знайдених циклів.

        Існування циклу означає, що дані експерта логічно суперечливі
        (наприклад, x_i >_p x_j >_p x_k >_p x_i). Це може виникнути через:
          - ненульову preference_error_rate у generate_synthetic_preference_matrix
            (частка ПОМИЛКОВИХ пар),
          - або через ненульову preference_sparsity (частка пропущених пар),
            якщо разом з рештою вони утворили цикл.

        Виправляти ці суперечності автоматично (видаленням ребер) не
        допускається -- джерело помилки потрібно усунути на рівні вхідних
        даних. Лише ациклічна матриця переваг є коректним входом для ММПП.

        Параметри:
        cycles (list[list[int]]): Список простих циклів.

        Викидає:
        TransitivityViolationError -- якщо cycles непорожній.
        """
        if not cycles:
            return

        cycles_str = [
            " -> ".join(self.variable_names[v] for v in cycle)
            + f" -> {self.variable_names[cycle[0]]}"
            for cycle in cycles
        ]
        raise TransitivityViolationError(
            f"Матриця переваг порушує умову транзитивності: "
            f"знайдено {len(cycles)} цикл(ів).\n"
            f"Цикли:\n" + "\n".join(f"  {c}" for c in cycles_str),
            cycles=cycles,
            removed_pairs=[],
        )

    def _generate_constraints(self):
        """
        Четвертий крок алгоритму.
        З ациклічного орієнтованого графу отримуємо множину нерівностей:
        для кожного ребра x_i -> x_j формуємо обмеження theta_i >= theta_j.

        Повертає:
        list[tuple[int, int]]: Список пар індексів (i, j) з theta_i >= theta_j.
        """
        self.valid_constraints = list(self.graph.edges())
        return self.valid_constraints

    def solve(self):
        """
        Виконує повний алгоритм ММПП:
          1. Будує орієнтований граф за множиною переваг.
          2. Перевіряє умову транзитивності через пошук простих циклів.
          3. Перериває виконання з TransitivityViolationError, якщо граф
             містить цикл -- жодного автоматичного виправлення не виконується.
          4. Генерує лінійні обмеження: {theta_i >= theta_j}.

        Повертає:
        dict із ключами:
            'constraints'     -- список (i, j): theta_i >= theta_j,
            'constraints_str' -- рядкове представлення обмежень,
            'is_transitive'   -- True (завжди, бо якщо False -- вже кинуто
                                 виняток до цього моменту),
            'removed_pairs'   -- завжди порожній список,
            'cycles_found'    -- порожній список (цикли не знайдено).

        Викидає:
        TransitivityViolationError -- якщо матриця переваг містить цикл.
        """
        self._build_graph()

        cycles = self._check_transitivity()

        self._raise_if_cyclic(cycles)

        constraints = self._generate_constraints()

        constraints_str = [
            f'theta_{i} >= theta_{j}  '
            f'({self.variable_names[i]} >_p {self.variable_names[j]})'
            for i, j in constraints
        ]

        return {
            'constraints': constraints,
            'constraints_str': constraints_str,
            'is_transitive': True,
            'removed_pairs': [],
            'removed_pairs_str': [],
            'cycles_found': [],
        }