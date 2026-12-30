import { accuracyPercent, displayedResidual, escapeHtml, formatNumber } from '../utils.js';

const bilingual = (ja, en) =>
    `<span data-i18n-en="${escapeHtml(en)}">${escapeHtml(ja)}</span>`;

function classificationComparison(state, result, labels) {
    const { classes, yTest, positiveClass } = state;
    const { cm, baseline } = result;
    const correct = cm.reduce((sum, row, i) => sum + row[i], 0);
    const baseCorrect = yTest.filter(y => y === baseline.majorityClass).length;
    const majority = labels.get(baseline.majorityClass);
    const p = classes.indexOf(positiveClass);
    const binary = classes.length === 2 && p >= 0;
    const n = 1 - p;
    const positives = binary ? cm[p][p] + cm[p][n] : 0;
    const alwaysPositive = baseline.majorityClass === positiveClass;
    const baseRate = accuracyPercent(baseCorrect, yTest.length);
    const modelRate = accuracyPercent(correct, yTest.length);
    const errorCell = (key, count) => count
        ? `<td><button type="button" id="count-${key}" aria-labelledby="label-${key} count-${key}" data-error="${key}">${count}</button></td>`
        : '<td>0</td>';
    return `
        <p>${binary ? bilingual(`「${labels.get(positiveClass)}」を見つけます（実際は${positives}件）。`,
            `Target class “${labels.get(positiveClass)}”: ${positives} actual cases. `) : ''}${bilingual(
            `基準は全件を訓練で最も多い「${majority}」と予測します。`,
            `Baseline predicts “${majority}” for all (most common in training).`)}</p>
        <table${binary ? ' class="binary-results"' : ''}>
            <thead><tr><th scope="col">${bilingual('予測方法', 'Method')}</th><th scope="col">${bilingual('正解', 'Correct')}</th>
            ${binary ? `<th scope="col" id="label-miss">${bilingual('見逃し', 'Misses')}<small data-i18n-ignore>${escapeHtml(labels.get(classes[p]))} → ${escapeHtml(labels.get(classes[n]))}</small></th>
                <th scope="col" id="label-false">${bilingual('誤警報', 'False alarms')}<small data-i18n-ignore>${escapeHtml(labels.get(classes[n]))} → ${escapeHtml(labels.get(classes[p]))}</small></th>`
                : `<th scope="col">${bilingual('誤判定', 'Incorrect')}</th>`}</tr></thead>
            <tbody>
                <tr><th scope="row">${bilingual('基準', 'Baseline')}</th><td>${baseCorrect}</td>
                    ${binary ? `<td>${alwaysPositive ? 0 : positives}</td><td>${alwaysPositive ? yTest.length - positives : 0}</td>`
                        : `<td>${yTest.length - baseCorrect}</td>`}</tr>
                <tr><th scope="row">${result.badge === 'KNN' ? bilingual(result.name, 'KNN') : escapeHtml(result.name)}</th><td>${correct}</td>
                    ${binary ? errorCell('miss', cm[p][n]) + errorCell('false', cm[n][p]) : `<td>${yTest.length - correct}</td>`}</tr>
            </tbody>
        </table>
        <p><strong>${bilingual(`正解率　基準${baseRate} → モデル${modelRate}`, `Accuracy: baseline ${baseRate} → model ${modelRate}`)}</strong><br>${binary
            ? bilingual('見逃しと誤警報、どちらの影響が大きいですか。',
                'Which matters more here, misses or false alarms?')
            : bilingual('どのクラス同士を取り違えましたか。', 'Which classes were confused?')}</p>`;
}

// Only explicit units, never infer a currency or treat e.g. "(tax included)" as a unit.
export function targetUnit(target) {
    return String(target).match(/[（(]\s*(万円|千円|億円|円|点|分|秒|時間|日|回|歳|人|個|件|年|㎡|m²|cm|mm|km|m|kg|g|℃|%|％)\s*[）)]\s*$/u)?.[1] ?? '';
}

function regressionComparison(state, result) {
    const { baseline, mae, rmse } = result;
    const unit = targetUnit(state.targetCol);
    const changes = ['mae', 'rmse'].map(key => {
        const delta = result[key] - baseline[key];
        const label = key.toUpperCase();
        const amount = formatNumber(Math.abs(delta)) + unit;
        return delta === 0 ? bilingual(label + 'は同じ', label + ' unchanged')
            : bilingual(`${label}は${amount}${delta < 0 ? '減少' : '増加'}`,
                `${label} ${delta < 0 ? 'decreased' : 'increased'} by ${amount}`);
    });
    const opposite = (mae - baseline.mae) * (rmse - baseline.rmse) < 0;
    return `
        <p>${bilingual(`基準はどの行にも訓練データの平均（${formatNumber(baseline.prediction)}${unit}）を使います。`,
            `The baseline predicts the training mean (${formatNumber(baseline.prediction)}${unit}) for every row.`)}</p>
        <table>
            <thead><tr><th scope="col">${bilingual('予測方法', 'Method')}</th>
                <th scope="col">MAE${unit ? ` (${unit})` : ''}</th><th scope="col">RMSE${unit ? ` (${unit})` : ''}</th></tr></thead>
            <tbody>
                <tr><th scope="row">${bilingual('基準', 'Baseline')}</th><td>${formatNumber(baseline.mae)}</td><td>${formatNumber(baseline.rmse)}</td></tr>
                <tr><th scope="row">${result.badge === 'KNN' ? bilingual(result.name, 'KNN') : escapeHtml(result.name)}</th><td>${formatNumber(mae)}</td><td>${formatNumber(rmse)}</td></tr>
            </tbody>
        </table>
        <p class="regression-changes"><strong>${changes.join('</strong><strong>')}</strong></p>
        <p>${!unit ? bilingual('誤差は目的変数と同じ単位です。', 'Errors use the target’s unit. ') : ''}
        ${opposite ? bilingual('大きな外れを重く見るRMSEでは、基準との優劣が逆になります。', 'RMSE gives large errors more weight, reversing the comparison. ') : ''}
        ${bilingual('一番外れたのはどんな条件のときですか。', 'Under what conditions was the largest error made?')}</p>`;
}

function unknownCategories({ preprocessInfo }) {
    const unknowns = preprocessInfo.unknownCategories.map(({name, count}) =>
        bilingual(`「${name}」${count}件`, `“${name}” (${count})`));
    if (!unknowns.length) return '';
    return `<p class="unknown-cases"><strong>${bilingual('訓練になかったカテゴリ', 'Categories unseen in training')}</strong>　${unknowns.join(' / ')}<br>
        ${bilingual('該当する列の One-Hot 表現は標準化前にすべて0です。「一緒に見る入力列」で値と誤りを確かめましょう。',
            'The corresponding one-hot columns were all zero before scaling. Compare the original input with the errors below.')}</p>`;
}

function scoreCheck(result, classification) {
    const metric = classification ? 'Macro F1' : 'R²';
    const train = formatNumber(result.trainScore);
    const cv = formatNumber(result.cvMean);
    const test = formatNumber(classification ? result.f1 : result.r2);
    return `<div class="score-check">
        <strong>${bilingual(`${metric}　訓練 ${train} ／ CV ${cv} ／ 最終テスト ${test}`,
            `${metric}　Training ${train} / CV ${cv} / Final test ${test}`)}</strong>
        ${bilingual('訓練だけで高いときは過学習を疑います。最終テストで下がったときは、時期やグループの違いも確かめましょう。',
            'A high score only on training data can signal overfitting. If the final score drops, also check for differences across times or groups.')}
    </div>`;
}

function mountComparison(host, state, result, labels) {
    const region = document.createElement('section');
    region.className = 'holdout-comparison';
    const count = state.yTest.length;
    region.innerHTML = `
        <h4><span data-i18n-ignore>${escapeHtml(state.targetCol)}</span>　${bilingual(
            `${count}件で基準と比べる${state.previousReveal ? '（参考値）' : ''}`,
            `Baseline vs model · ${count} cases${state.previousReveal ? ' (previously revealed)' : ''}`)}</h4>
        ${labels ? classificationComparison(state, result, labels) : regressionComparison(state, result)}
        ${unknownCategories(state)}`;
    host.prepend(region);
}

// Read-only drill-down on predictions already computed by the selected holdout model.
// No model fitting, threshold optimization, uploads or persistence here.
export function mountTestCases(host, state, result) {
    if (!host || result !== state.holdoutResult) return;
    const { yTest, testRows, testRowNumbers, classes, classLabels, preprocessor } = state;
    const classification = Boolean(classes);
    const names = preprocessor.inputFeatureNames;
    const labels = classification && new Map(classes.map((c,i) => [c, String(classLabels[i])]));
    const rows = yTest.map((actual, i) => {
        const predicted = result.yPred[i];
        return { i, actual, predicted, residual: classification ? null : displayedResidual(actual, predicted) };
    });
    if (!classification) rows.sort((a,b) => Math.abs(b.residual) - Math.abs(a.residual));

    mountComparison(host, state, result, labels);
    const unit = !classification && targetUnit(state.targetCol);
    const unitHint = unit ? '（' + unit + '）' : '';
    const panel = document.createElement('details');
    panel.className = 'test-cases ' + (classification ? 'case-classification' : 'case-regression');
    panel.innerHTML = `
        <summary data-i18n-en="Check individual predictions on the final test set">最終テストの予測を1件ずつ確かめる</summary>
        <p><strong data-i18n-ignore class="case-target"></strong>　${classification
            ? '<span data-i18n-en="An arrow goes from the actual class to the predicted class. Compare the mistakes with the correct cases.">矢印の左が実際の分類、右が予測です。誤判定した例と正解した例で、入力値に違いがあるか比べましょう。</span>'
            : '<span data-i18n-en="Largest absolute errors first. Residual = actual minus predicted. A positive residual means the prediction was too low.">誤差の絶対値が大きい順です。残差は実測値から予測値を引いた値です。正なら実際より低く、負なら高く予測しました。</span>'}
        </p>
        <div class="case-filters">
            ${classification
                ? '<label><span data-i18n-en="Actual → predicted">実際 → 予測</span><select class="case-filter"><option value="errors" data-i18n-en="All mistakes">誤判定のみ</option><option value="all" data-i18n-en="All test cases">正解も含める</option></select></label>'
                : `<label>${bilingual('誤差の絶対値が次の値を超える行' + unitHint, 'Show absolute errors greater than' + unitHint)}<input class="case-filter" type="number" min="0" step="any"><small data-i18n-en="Blank shows all. Only floating-point noise is treated as zero.">空欄で全件。計算上の微小なずれだけは0として判定します。</small></label>`}
            <label><span data-i18n-en="Compare an input column">一緒に見る入力列</span><select class="case-column"><option value="" data-i18n-en="None">表示しない</option></select></label>
        </div>
        <p role="status"></p>
        <div class="case-scroll" tabindex="0"><table>
            <thead><tr><th data-i18n-en="Row">番号</th><th data-i18n-en="Actual">${classification ? '実際' : '実測値'}</th>
            <th data-i18n-en="Predicted">予測値</th>${classification ? '' : '<th data-i18n-en="Residual">残差</th>'}
            <th class="case-feature" data-i18n-ignore hidden></th></tr></thead>
            <tbody data-i18n-ignore></tbody>
        </table></div>
        <nav><button type="button" data-i18n-en="Previous">前の10件</button><span></span><button type="button" data-i18n-en="Next">次の10件</button></nav>
        <small data-i18n-en="Rows are numbered from 1 in the imported data, excluding the header. Input values are shown before preprocessing. Do not use test errors to retune this model.">番号は読み込んだ表の見出しを除いて1から数えます。入力列は前処理前の値です。この結果を見て同じテストに合わせてモデルを調整しないでください。</small>`;
    const find = selector => panel.querySelector(selector);
    find('.case-target').textContent = state.targetCol;
    const column = find('.case-column');
    const filter = find('.case-filter');
    const [prev, next] = panel.querySelectorAll('nav button');
    const status = find('[role=status]');
    function option(select, text, value) {
        const item = new Option(text, value);
        item.setAttribute('data-i18n-ignore', '');
        select.append(item);
    }
    names.forEach((name,i) => option(column,name,i));
    if (classification) {
        const directions = new Map();
        for (const {actual, predicted} of rows) {
            directions.set(JSON.stringify([actual,predicted]),
                labels.get(actual)+' → '+labels.get(predicted));
        }
        for (const [key, text] of directions) option(filter,text,key);
    }

    let visible = [], start = 0;
    const size = 10;
    // Compare counts to all cases for that value, including rows on other pages.
    function showRates() {
        find('.case-rates')?.remove();
        if (classification || !filter.value || !filter.validity.valid || column.value === '') return;
        const name = names[Number(column.value)];
        const groups = new Map();
        for (const row of rows) {
            const value = testRows[row.i][name] ?? '—';
            if (!groups.has(value)) groups.set(value, { hits: 0, total: 0 });
            if (groups.size > 6) return;
            const group = groups.get(value);
            group.total++;
            if (Math.abs(row.residual) > Number(filter.value)) group.hits++;
        }
        if (groups.size < 2) return;
        const rates = document.createElement('div');
        rates.className = 'case-rates';
        rates.innerHTML = bilingual('値ごとの該当数 / 全件数', 'Matches / total for each value');
        for (const [name, {hits, total}] of groups) {
            const item = document.createElement('span');
            item.setAttribute('data-i18n-ignore', '');
            item.textContent = `${name}　${hits} / ${total}`;
            rates.append(item);
        }
        status.after(rates);
    }
    const display = value => classification ? labels.get(value) : Number(value.toPrecision(8));
    function paint() {
        const key = column.value === '' ? null : names[Number(column.value)];
        find('.case-feature').hidden = key === null;
        find('.case-feature').textContent = key ?? '';
        const body = find('tbody');
        body.replaceChildren();
        const end = Math.min(start + size, visible.length);
        for (const {i, actual, predicted, residual} of visible.slice(start, end)) {
            const cells = [testRowNumbers[i], display(actual), display(predicted)];
            if (!classification) cells.push(display(residual));
            if (key !== null) cells.push(testRows[i][key] ?? '—');
            const tr = body.insertRow();
            for (const value of cells) tr.insertCell().textContent = value;
            if (key !== null) tr.lastElementChild.dataset.feature = key;
            if (classification && actual !== predicted) tr.classList.add('case-miss');
        }
        prev.disabled = !start;
        next.disabled = end >= visible.length;
        find('nav').hidden = visible.length <= size;
        find('nav span').textContent = (start+1)+'–'+end+' / '+visible.length;
    }

    function refresh() {
        const v = filter.value;
        const invalid = !classification && !filter.validity.valid;
        const pair = classification && v.startsWith('[') && JSON.parse(v);
        if (classification) {
            visible = rows.filter(r => pair ? r.actual === pair[0] && r.predicted === pair[1]
                : v === 'all' || r.actual !== r.predicted);
        } else {
            visible = invalid ? [] : rows.filter(r => !v || Math.abs(r.residual) > Number(v));
        }
        status.innerHTML = invalid
            ? '<span data-i18n-en="Enter zero or a positive number.">0以上の数値を入力してください。</span>'
            : '<span data-i18n-en="Matches">該当</span> '+visible.length+' / '+rows.length+' <span data-i18n-en="test cases">件（最終テスト）</span>';
        if (pair) {
            const total = rows.filter(r => r.actual === pair[0]).length;
            const note = document.createElement('strong');
            note.textContent = `実際に「${labels.get(pair[0])}」だった${total}件のうち、${visible.length}件を「${labels.get(pair[1])}」と予測しました。`;
            note.dataset.i18nEn = `Of ${total} cases actually in “${labels.get(pair[0])}”, ${visible.length} were predicted as “${labels.get(pair[1])}”.`;
            status.prepend(note);
        } else if (!invalid && !visible.length) {
            status.insertAdjacentHTML('beforeend', classification
                ? '<strong data-i18n-en="There are no mistakes in this test set. Choose All test cases to inspect the predictions.">このテストでは誤判定がありません。「正解も含める」で各行を確認できます。</strong>'
                : '<strong data-i18n-en="No errors exceed this value. Clear the threshold to show all.">この値を超える行はありません。空欄にすると全件に戻ります。</strong>');
        }
        start = 0;
        showRates();
        paint();
    }
    filter.addEventListener(classification ? 'change' : 'input', refresh);
    column.onchange = () => { showRates(); paint(); };
    prev.onclick = () => { start -= size; paint(); };
    next.onclick = () => { start += size; paint(); };
    panel.addEventListener('toggle', () => { if (panel.open && !status.textContent) refresh(); });
    if (!classification && rows.length && rows[0].residual !== 0) {
        const { i, actual, predicted, residual } = rows[0];
        const mark = document.createElement('button');
        mark.type = 'button';
        mark.className = 'largest-error';
        mark.innerHTML = `<strong>${bilingual('最大のずれ　' + testRowNumbers[i] + '番', 'Largest error · Row ' + testRowNumbers[i])}</strong>
            <span>${bilingual('実測', 'Actual')} <b>${display(actual)}${unit}</b></span>
            <span>${bilingual('予測', 'Predicted')} <b>${display(predicted)}${unit}</b></span>
            <span>${bilingual('残差', 'Residual')} <b>${residual > 0 ? '+' : ''}${display(residual)}${unit}</b></span>`;
        mark.onclick = () => selectRow(i);
        host.append(mark);
    }
    host.append(panel);
    host.insertAdjacentHTML('beforeend', scoreCheck(result, classification));
    if (!classification) {
        // Plot indices follow the original test order. The table is sorted by |residual|.
        return { select: selectRow, highlight: rows[0]?.residual ? rows[0].i : -1 };
    }

    function selectRow(index) {
        const pos = rows.findIndex(row => row.i === index);
        if (pos === -1) return;
        filter.value = '';
        panel.open = true;
        refresh();
        start = Math.floor(pos / size) * size;
        paint();
        const row = find('tbody').rows[pos % size];
        row.tabIndex = -1;
        row.focus({ preventScroll: true });
        row.scrollIntoView({ block: 'center' });
    }

    // The matrix and the keyboard-accessible table use the same class order.
    const showPair = (i, j) => {
        const actual = classes[i], predicted = classes[j];
        if (!labels.has(actual) || !labels.has(predicted)) return;
        const key = JSON.stringify([actual, predicted]);
        if (![...filter.options].some(item => item.value === key)) {
            option(filter, labels.get(actual) + ' → ' + labels.get(predicted), key);
        }
        filter.value = key;
        panel.open = true;
        refresh();
        filter.focus({ preventScroll: true });
        panel.scrollIntoView({ block: 'start' });
    };
    const positive = classes.indexOf(state.positiveClass);
    host.querySelectorAll('[data-error]').forEach(button => {
        button.onclick = () => button.dataset.error === 'miss'
            ? showPair(positive, 1 - positive) : showPair(1 - positive, positive);
    });
    return { showPair };
}
