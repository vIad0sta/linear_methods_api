// Графіки результатів (Chart.js). Викликається вбудованими скриптами фрагментів.
const charts = {};

function renderChart(id, spec) {
  const canvas = document.getElementById(id);
  if (!canvas || typeof Chart === 'undefined') return;
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(canvas, {
    type: spec.type || 'bar',
    data: { labels: spec.labels, datasets: spec.datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { title: { display: true, text: spec.title } },
      scales: { y: { beginAtZero: true } },
    },
  });
}

// Показує поля обраного джерела даних (генерація / дані користувача).
function syncDataSource(form) {
  const selected = form.querySelector('input[name="data_source"]:checked');
  if (!selected) return;
  form.querySelectorAll('[data-source]').forEach((el) => {
    el.hidden = el.dataset.source !== selected.value;
  });
}

// Застереження: ММПП разом з іншими методами без «Невід'ємних коефіцієнтів» -- методи працюють
// на різних даних (engine.validation.separate_mmpp_data).
function syncSeparateDataWarning(form) {
  const warning = document.getElementById('separate-data-warning');
  if (!warning) return;
  const methods = [...form.querySelectorAll('input[name="methods"]:checked')].map((el) => el.value);
  const source = form.querySelector('input[name="data_source"]:checked');
  const positive = form.querySelector('input[name="positive_only"]');
  warning.hidden = !(methods.includes('lad_mmpp') && methods.some((m) => m !== 'lad_mmpp')
                     && (!source || source.value === 'generated') && !(positive && positive.checked));
}

// Модель без вільного члена: фіксований вільний член не задається (поле вимкнене й не надсилається).
function syncIntercept(form) {
  const toggle = form.querySelector('input[name="no_intercept"]');
  const theta0 = document.getElementById('theta0');
  if (toggle && theta0) theta0.disabled = toggle.checked;
}

// Вміст JSON-файлу або приклад -> поле структури даних; подія change запускає перевірку форми.
function fillDataJson(textarea, text) {
  textarea.value = text;
  textarea.dispatchEvent(new Event('change', { bubbles: true }));
}

document.addEventListener('DOMContentLoaded', () => {
  const form = document.getElementById('run-form');
  if (!form) return;
  syncDataSource(form);
  syncSeparateDataWarning(form);
  syncIntercept(form);
  form.addEventListener('change', (event) => {
    if (event.target.name === 'data_source') syncDataSource(form);
    if (event.target.name === 'no_intercept') syncIntercept(form);
    if (['methods', 'data_source', 'positive_only'].includes(event.target.name)) syncSeparateDataWarning(form);
  });

  const textarea = document.getElementById('data-json');
  const fileInput = document.getElementById('data-file');
  const examples = document.querySelectorAll('.insert-example');
  const fileName = document.getElementById('data-file-name');
  if (textarea && fileInput) {
    fileInput.addEventListener('change', async () => {
      const file = fileInput.files[0];
      if (fileName) fileName.textContent = file ? file.name : 'Файл не вибрано';
      if (file) fillDataJson(textarea, await file.text());
    });
  }
  if (textarea) {
    examples.forEach((example) => {
      example.addEventListener('click', async () => {
        const response = await fetch(example.dataset.src);
        fillDataJson(textarea, await response.text());
      });
    });
  }
});
