import { escapeHtml } from '../utils.js';

// The comparison view and JSON reader must accept the same inputs, including zero.
export function predictionField(id, name, categories) {
    const control = categories?.length
        ? `<select id="${id}" class="form-select" required>
            <option value="">選択してください</option>
            ${categories.map(value => `<option value="${escapeHtml(String(value))}" data-i18n-ignore>${escapeHtml(String(value))}</option>`).join('')}
        </select>`
        : `<input type="number" id="${id}" class="form-select" step="any" placeholder="値を入力" required>`;
    return `<div class="prediction-field">
        <label for="${id}" data-i18n-ignore>${escapeHtml(name)}</label>
        ${control}
        <small id="error-${id}" hidden></small>
    </div>`;
}

function validate(input) {
    const hint = input.parentElement.querySelector('small');
    if (input.validity.valid) {
        input.removeAttribute('aria-invalid');
        input.removeAttribute('aria-describedby');
        hint.hidden = true;
        return true;
    }
    const [ja, en] = input.tagName === 'SELECT' ? ['値を選択してください', 'Choose a value']
        : input.validity.badInput ? ['数値を確認してください', 'Check the number']
        : ['数値を入力してください', 'Enter a number'];
    const message = document.createElement('span');
    message.dataset.i18nEn = en;
    message.textContent = ja;
    hint.replaceChildren(message);
    hint.hidden = false;
    input.setAttribute('aria-invalid', 'true');
    input.setAttribute('aria-describedby', hint.id);
    return false;
}

export function bindPredictionInputs(form, onEdit) {
    form.oninput = form.onchange = event => {
        onEdit(event.target);
        if (event.target.hasAttribute('aria-invalid')) validate(event.target);
    };
}

export function readPredictionInputs(form) {
    const fields = [...form.querySelectorAll('.prediction-field :is(input, select)')];
    const invalid = fields.filter(field => !validate(field));
    if (invalid.length) {
        const first = invalid[0];
        first.focus({ preventScroll: true });
        first.parentElement.scrollIntoView({ block: 'nearest', behavior: 'instant' });
        return null;
    }
    return fields.map(field => field.tagName === 'SELECT' ? field.value : field.valueAsNumber);
}

export function revealPrediction(output) {
    const block = output.offsetHeight > window.innerHeight ? 'start' : 'nearest';
    output.scrollIntoView({ block, behavior: 'instant' });
}
