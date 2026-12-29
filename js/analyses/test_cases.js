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
        return { i, actual, predicted, residual: classification ? null : actual - predicted };
    });
    if (!classification) rows.sort((a,b) => Math.abs(b.residual) - Math.abs(a.residual));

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
                : '<label><span data-i18n-en="Show absolute errors greater than">誤差の絶対値が次の値を超える行</span><input class="case-filter" type="number" min="0" step="any"><small data-i18n-en="Leave blank to show all. Filter uses unrounded values.">空欄で全件。丸める前の値で判定します。</small></label>'}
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
            if (actual !== predicted) directions.set(JSON.stringify([actual,predicted]),
                labels.get(actual)+' → '+labels.get(predicted));
        }
        for (const [key, text] of directions) option(filter,text,key);
    }

    let visible = [], start = 0;
    const size = 10;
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
        paint();
    }
    filter.addEventListener(classification ? 'change' : 'input', refresh);
    column.onchange = paint;
    prev.onclick = () => { start -= size; paint(); };
    next.onclick = () => { start += size; paint(); };
    panel.addEventListener('toggle', () => { if (panel.open) refresh(); });
    host.append(panel);
}
