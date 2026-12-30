// Run npm start, then npm run test:browser in a second shell (Chromium).
const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const { readFile } = require('node:fs/promises');
const path = require('node:path');

const base = process.env.APP_URL || 'http://127.0.0.1:8766/';
let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

async function setup(t, task, width = 1280, csv = null, target = null) {
    const page = await browser.newPage({ viewport: { width, height: 980 } });
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    t.after(async () => {
        await page.close();
        assert.deepEqual(errors, []);
    });
    await page.goto(base);
    if (csv) {
        await page.setInputFiles('#main-data-file', {
            name: 'labels.csv', mimeType: 'text/csv', buffer: Buffer.from(csv)
        });
    } else {
        await page.click('#load-demo-btn');
        await page.click(`[data-demo="${task}_demo.csv"]`);
    }
    await page.waitForSelector('#dataframe-container table', { state: 'attached' });
    await page.click(`[data-analysis="${task}"]`);
    await page.selectOption('#target-select', { label: target ?? (task === 'classification' ? '解約' : '価格（万円）') });
    return page;
}

async function compare(page) {
    await page.click('#btn-compare');
    await page.waitForSelector('#btn-reveal-holdout');
}
function detail(page, name) {
    return page.locator('#comparison-results tbody tr').filter({ hasText: name }).locator('.btn-detail').click();
}

test('狭い画面ではAIパネルを折り畳み、閉じた後は詳細やテストで復活しない', async t => {
    const p = await setup(t, 'regression', 795);
    const panel = p.locator('#ai-assist-floating-panel');
    assert.equal(await panel.locator('[data-action="collapse"]').getAttribute('aria-expanded'), 'false');
    const toggle = panel.locator('[data-action="collapse"]');
    const close = panel.locator('[data-action="close"]');
    assert.equal(await close.isVisible(), false);
    await toggle.click();
    await close.click();
    assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
    await toggle.click();
    await panel.locator('.ai-context-settings summary').click();
    await panel.locator('#ai-assist-dismiss').click();
    await compare(p);
    await detail(p, '線形回帰');
    assert.equal(await panel.count(), 0);
    await p.click('#btn-reveal-holdout');
    assert.match(await p.locator('#evaluation-content').innerText(), /107\.3566/);
    assert.equal(await panel.count(), 0);
});

test('チューニングの採用時は比較表・詳細のCV平均とSDを同時に更新する', async t => {
    const p = await setup(t, 'classification');
    await compare(p);
    await detail(p, 'K近傍法');
    const row = p.locator('#comparison-results tbody tr').filter({ hasText: 'K近傍法' });
    assert.match(await row.innerText(), /0\.6041\s+0\.0452/);
    await p.click('#btn-tune');
    await p.locator('#tune-results').getByText('GridSearch 結果').waitFor();
    assert.match(await row.innerText(), /0\.6148\s+0\.0709/);
    const details = await p.locator('#evaluation-content').innerText();
    assert.match(details, /0\.0709/);
    assert.doesNotMatch(details, /0\.0452/);
    assert.equal(await p.locator('#btn-reveal-holdout').count(), 1);
});

for (const [task, first, second, input, expected] of [
    ['classification', '決定木', 'K近傍法', [68, 54, 7568, 8, 9, 1], /K近傍法\)\s+1\b/],
    ['regression', '決定木', '線形回帰', [82, 20, 10, 3, 5, 3], /線形回帰\)\s+3410\.3208/]
]) {
    test(task + ' では開示と確定がそのモデルだけに適用される', async t => {
        const p = await setup(t, task);
        await compare(p);
        await detail(p, first);
        await p.click('#btn-reveal-holdout');
        const details = p.locator('#evaluation-content');
        assert.match(await details.innerText(), /最終テスト評価/);
        await p.click('#btn-finalize');
        await p.waitForSelector('#dl-model-json');
        await detail(p, second);
        for (const [index, value] of input.entries()) await p.fill('#pred-' + index, String(value));
        await p.click('#btn-predict');
        assert.match(await p.innerText('#predict-result'), expected);
        assert.doesNotMatch(await details.innerText(), /最終テスト評価|未開封|確定済み/);
        assert.match(await details.innerText(), /決定木.*開示済み/);
        assert.equal(await p.locator('#btn-reveal-holdout').count(), 0);
        assert.equal(await p.isDisabled('#btn-finalize'), true);
        await detail(p, first);
        assert.match(await details.innerText(), /最終テスト評価/);
        assert.doesNotMatch(await p.innerText('#comparison-results'), /未開封/);
        await p.click('[data-language-option="en"]');
        await p.waitForFunction(() => document.querySelector('[data-test-status]').textContent.includes('already revealed'));
        assert.doesNotMatch(await p.innerText('#comparison-results'), /test data unseen|still unseen/);
    });
}

test('時系列のgapは整数で受け付け、時点が不足したら設定画面でやり直せる', async t => {
    const p = await setup(t, 'regression', 1070);
    await p.selectOption('#split-strategy-select', 'time');
    await p.selectOption('#split-column-select', { label: '日当たり' });
    const gap = p.locator('#split-gap-input');
    await gap.fill('1.5');
    await p.click('#btn-compare');
    assert.equal(await p.isVisible('#setup-section'), true);
    assert.match(await p.innerText('#setup-section'), /整数/);
    await gap.fill('0');
    await p.click('#btn-compare');
    await p.waitForSelector('#setup-section [role="alert"]');
    assert.match(await p.innerText('#setup-section'), /異なる時刻/);
    assert.equal(await p.isVisible('#comparison-results table'), false);
});

test('同じデータで分析をやり直しても開示済みテストを未使用とは表示しない', async t => {
    const p = await setup(t, 'classification', 900);
    await compare(p);
    await p.click('#btn-reveal-holdout');
    await p.click('.btn-back');
    await p.click('[data-analysis="classification"]');
    await p.selectOption('#target-select', { label: '解約' });
    await compare(p);
    const result = p.locator('#evaluation-content');
    assert.doesNotMatch(await p.innerText('#comparison-results'), /未開封/);
    assert.match(await result.innerText(), /K近傍法.*開示済み/);
    assert.match(await p.innerText('#btn-reveal-holdout'), /参考/);
    await p.click('#btn-reveal-holdout');
    assert.doesNotMatch(await result.innerText(), /未使用テスト|未開封/);
    assert.match(await result.innerText(), /参考値/);
});

test('狭い画面でも混同行列・ROC・PR曲線の表題と描画領域を確保する', async t => {
    const p = await setup(t, 'classification', 795);
    await compare(p);
    await p.click('#btn-reveal-holdout');
    for (const id of ['#confusion-matrix-plot', '#pr-curve-plot', '#roc-curve-plot']) {
        const plot = p.locator(id);
        const title = await plot.locator('.gtitle').boundingBox();
        const toolbar = await plot.locator('.modebar').boundingBox();
        assert.ok(title.y >= toolbar.y + toolbar.height, id);
        if (id !== '#confusion-matrix-plot') {
            const chart = await plot.locator('.nsewdrag').boundingBox();
            const box = await plot.boundingBox();
            assert.ok(chart.width >= box.width * 0.6, id);
        }
    }
});

test('再読み込みして同じデモを開いても開示履歴を保ち、元データは保存しない', async t => {
    const p = await setup(t, 'classification', 795);
    await compare(p);
    await p.click('#btn-reveal-holdout');
    await p.reload();
    await p.click('#load-demo-btn');
    await p.click('[data-demo="classification_demo.csv"]');
    await p.waitForSelector('#dataframe-container table', { state: 'attached' });
    await p.click('[data-analysis="classification"]');
    await p.selectOption('#target-select', { label: '解約' });
    await compare(p);
    assert.match(await p.innerText('#btn-reveal-holdout'), /参考/);
    const history = await p.evaluate(() => Object.entries(sessionStorage)
        .filter(([key]) => key.startsWith('easyDS.reveal.')));
    assert.equal(history.length, 1);
    assert.match(history[0][0], /^easyDS\.reveal\.[0-9a-f]{64}$/);
    assert.equal(history[0][1], 'K近傍法');
});

test('ラベルが2と10のとき、再現率とテスト件数が混同行列の対応する行と一致する', async t => {
    const original = await readFile(path.join(__dirname, '../../datasets/classification_demo.csv'), 'utf8');
    const csv = original.replace(/,([01])(?=\r?$)/gm, (_, label) => label === '1' ? ',10' : ',2');
    const p = await setup(t, 'classification', 795, csv);
    await compare(p);
    await p.click('#btn-reveal-holdout');
    await p.waitForSelector('#confusion-matrix-plot svg');
    const { labels, counts } = await p.locator('#confusion-matrix-plot')
        .evaluate(el => ({ labels: el.data[0].y, counts: el.data[0].z }));
    assert.deepEqual(labels, ['2', '10']);
    const rows = await p.locator('#evaluation-content table').filter({ hasText: 'Test件数' })
        .locator('tbody tr').evaluateAll(items => items.map(tr => Array.from(tr.cells, td => td.innerText)));
    assert.equal(rows.length, 2);
    rows.forEach(([label, count, , recall], i) => {
        assert.equal(label, labels[i]);
        const total = counts[i].reduce((sum, n) => sum + n, 0);
        assert.equal(Number(count), total);
        assert.ok(Math.abs(Number(recall) - counts[i][i] / total) < 0.0001);
    });
});

test('PCもAI補助は小さなボタンから開き、開閉しても分析欄の幅を維持する', async t => {
    const p = await setup(t, 'classification', 1320);
    await compare(p);
    const toggle = p.locator('#ai-assist-floating-panel [data-action="collapse"]');
    await toggle.waitFor();
    const width = () => p.locator('#main-app').evaluate(el => el.clientWidth);
    assert.equal(await toggle.getAttribute('aria-expanded'), 'false');
    assert.equal((await toggle.boundingBox()).width, 48);
    const initialWidth = await width();
    assert.ok(initialWidth >= 1100);
    await toggle.click();
    assert.equal(await toggle.getAttribute('aria-expanded'), 'true');
    assert.equal(await width(), initialWidth);
    await toggle.click();
    assert.equal(await width(), initialWidth);
    await p.setViewportSize({ width: 375, height: 812 });
    assert.ok((await p.locator('#ai-assist-floating-panel').boundingBox()).width < 112);
});

test('開示した回帰モデルだけで、絶対誤差順・許容差超過・元の値を確認できる', async t => {
    const p = await setup(t, 'regression', 390);
    await compare(p);
    await detail(p, '線形回帰');
    const panel = p.locator('.test-cases');
    assert.equal(await panel.count(), 0);
    await p.click('#btn-reveal-holdout');
    assert.equal(await panel.count(), 1);
    const evidence = p.locator('.holdout-comparison');
    assert.equal(await evidence.count(), 1);
    assert.match(await evidence.innerText(), /3273\.2952万円/);
    assert.match(await evidence.innerText(), /811\.9843/);
    assert.match(await evidence.innerText(), /107\.3566/);
    assert.match(await evidence.innerText(), /704\.6277万円/);
    await panel.locator('summary').click();
    assert.match(await panel.locator('.case-filter').locator('..').innerText(), /万円/);
    await panel.locator('tbody tr').first().waitFor();
    const first = await panel.locator('tbody tr').first().locator('td').allTextContents();
    const dataset = (await readFile(path.join(__dirname, '../../datasets/regression_demo.csv'), 'utf8')).trim().split(/\r?\n/);
    const values = dataset[Number(first[0])].split(',');
    assert.equal(Number(first[1]), Number(values.at(-1)));
    assert.ok(Math.abs(Number(first[1]) - Number(first[2]) - Number(first[3])) < 0.001);
    const errors = (await panel.locator('tbody td:nth-child(4)').allTextContents()).map(n => Math.abs(Number(n)));
    assert.deepEqual(errors, errors.slice().sort((a, b) => b - a));
    await panel.locator('select').selectOption({ index: 1 });
    assert.equal(Number(await panel.locator('tbody tr').first().locator('td').last().innerText()), Number(values[0]));
    assert.equal(await panel.locator('.case-scroll').evaluate(el => el.scrollWidth - el.clientWidth), 0);
    await p.setViewportSize({width:320,height:884});
    const wrapped = await panel.locator('tbody td:not([data-feature])').evaluateAll(cells =>
        cells.filter(cell => {
            const range = document.createRange();
            range.selectNodeContents(cell);
            return range.getClientRects().length > 1 || cell.scrollWidth > cell.clientWidth;
        }).map(cell => cell.textContent));
    assert.deepEqual(wrapped,[]);
    assert.equal(await panel.locator('.case-scroll').evaluate(el=>el.scrollWidth-el.clientWidth),0);
    await panel.locator('input').fill('-1');
    assert.match(await panel.locator('[role=status]').innerText(), /0以上/);
    await panel.locator('input').fill('10000');
    assert.equal(await panel.locator('tbody tr').count(), 0);
    await panel.locator('input').fill('0');
    assert.equal(await panel.locator('tbody tr').count(), 10);
    await panel.locator('button').last().click();
    assert.notEqual(await panel.locator('tbody tr').first().locator('td').first().innerText(), first[0]);
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    await p.click('#btn-finalize');
    await p.waitForSelector('#dl-model-json');
    await p.setViewportSize({width: 320, height: 884});
    for (const [index, value] of [82, 20, 10, 3, 5, 3].entries()) await p.fill('#pred-' + index, String(value));
    await p.click('#btn-predict');
    const estimate = p.locator('#predict-result p').filter({hasText: '3416.6288万円'});
    await estimate.waitFor();
    assert.ok(await estimate.evaluate(el => {
        const range = document.createRange();
        range.selectNodeContents(el);
        const fragments = [...range.getClientRects()].filter(r => r.width);
        const mid = el.getBoundingClientRect().y + el.clientHeight / 2;
        return fragments.every(r => r.top <= mid && mid <= r.bottom) && el.scrollWidth <= el.clientWidth;
    }), '確定後の予測値と単位を1行で読む');
    await p.setViewportSize({width: 390, height: 980});
    await detail(p, '決定木');
    assert.equal(await panel.count(), 0);
});

test('分類の誤判定はラベルの向き別に確認し、元データは翻訳しない', async t => {
    const p = await setup(t, 'classification');
    await compare(p);
    await p.click('#btn-reveal-holdout');
    const panel = p.locator('.test-cases');
    assert.equal(await panel.count(), 1);
    await panel.locator('summary').click();
    await panel.locator('tbody tr').first().waitFor();
    const filter = panel.locator('select').first();
    await filter.selectOption({ index: 2 });
    await filter.selectOption({label:'1 → 0'});
    assert.match(await panel.locator('[role=status]').innerText(), /18件のうち、13件/);
    const selected = await filter.locator('option:checked').textContent();
    const rows = await panel.locator('tbody tr').evaluateAll(rr=>rr.map(r=>[...r.cells].map(c=>c.textContent)));
    assert.ok(rows.length > 0);
    for (const [,truth,pred] of rows) {
        assert.notEqual(truth,pred);
        assert.equal(selected, truth+' → '+pred);
    }
    await p.click('[data-language-option="en"]');
    assert.match(await panel.locator('summary').innerText(),/prediction/i);
    assert.equal(await filter.locator('option:checked').textContent(),selected);
});

test('分割を切り替えても、予測時に使えない列と注目クラスの選択を保つ', async t => {
    const p = await setup(t, 'classification');
    await p.selectOption('#positive-class-select', '0');
    const excluded = p.locator('#feature-chips input[value="満足度"]');
    await p.locator('#feature-chips label[data-value="満足度"]').click();
    await p.selectOption('#split-strategy-select', 'group');
    assert.equal(await excluded.isChecked(), false);
    assert.equal(await p.inputValue('#positive-class-select'), '0');
    await p.selectOption('#split-column-select', '満足度');
    assert.equal(await excluded.count(), 0);
    await p.selectOption('#split-strategy-select', 'random');
    assert.equal(await excluded.isChecked(), false);
    assert.equal(await p.inputValue('#positive-class-select'), '0');
});

test('回帰の分割で除外列を戻さず、AIの要約にカテゴリの生の値を含めない', async t => {
    const csv = '日,地域,面積,価格（万円）\n' + Array.from({length: 100}, (_, i) =>
        [i + 1, i >= 70 ? '未登録' : i % 2 ? '架空地区A' : '架空地区B', 20 + i % 24, 1100 + i % 24 * 40 + i % 11].join(',')).join('\n');
    const p = await setup(t, 'regression', 390, csv);
    const area = p.locator('#feature-chips label[data-value="面積"]');
    await area.click();
    await p.selectOption('#split-strategy-select', 'time');
    assert.equal(await area.locator('input').isChecked(), false);
    await area.click();
    await compare(p);
    await p.click('#ai-assist-toggle');
    await p.click('.ai-context-settings summary');
    await p.click('#ai-preview-context-btn');
    const payload = await p.innerText('#ai-context-preview-json');
    assert.doesNotMatch(payload, /架空地区|未登録/);
    assert.deepEqual(JSON.parse(payload).resultSummary.features, ['地域', '面積']);
    await p.click('#ai-assist-close');
    assert.equal(await p.locator('.unknown-cases').count(), 0);
    await p.click('#btn-reveal-holdout');
    assert.equal(await p.locator('.unknown-cases').count(), 1);
    assert.match(await p.innerText('.unknown-cases'), /地域.*30件/);
    assert.doesNotMatch(await p.innerText('#predict-inputs'), /未登録/);
    await p.selectOption('#pred-0', '架空地区A');
    await p.fill('#pred-1', '35');
    await p.click('#btn-predict');
    assert.match(await p.innerText('#predict-result'), /予測結果/);
    await p.click('#btn-finalize');
    await p.waitForSelector('#dl-model-json');
    assert.equal(await p.inputValue('#pred-1'), '35');
    assert.equal(await p.inputValue('#pred-0'), '架空地区A');
    assert.equal(await p.innerText('#predict-result'), '');
    await p.selectOption('#pred-0', '未登録');
    await p.click('#btn-predict');
    assert.match(await p.innerText('#predict-result'), /確定済み/);
    assert.match(await p.innerText('#predict-result'), /万円/);
});

test('多数派より正解が減っても見逃しが減ったことを、件数から行に戻って検証できる', async t => {
    const p = await setup(t, 'classification', 390);
    await compare(p);
    const comparison = p.locator('.holdout-comparison');
    assert.equal(await comparison.count(), 0);
    await p.click('#btn-reveal-holdout');
    assert.equal(await comparison.count(), 1);
    const counts = await comparison.locator('tbody tr').evaluateAll(rows =>
        rows.map(row => [...row.querySelectorAll('td')].map(cell => Number(cell.innerText))));
    assert.deepEqual(counts, [[42, 18, 0], [36, 13, 11]]);
    const button = comparison.getByRole('button', {name: /見逃し/});
    await button.focus();
    await p.keyboard.press('Enter');
    const cases = p.locator('.test-cases');
    assert.equal(await cases.locator('.case-filter option:checked').innerText(), '1 → 0');
    assert.match(await cases.locator('[role=status]').innerText(), /18件のうち、13件/);
    await comparison.getByRole('button', {name: /誤警報/}).click();
    assert.match(await cases.locator('[role=status]').innerText(), /42件のうち、11件/);
    await p.click('[data-language-option="en"]');
    assert.match(await comparison.innerText(), /False alarms/i);
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
});

test('発生率10%の分類で、訓練と最終テストの差を確かめ、陽性の変更に合わせて見逃しの向きを入れ替える', async t => {
    // The signal changes after day 70. A tree can fit the training data perfectly.
    const csv = '日,信号,解約\n' + Array.from({ length: 100 }, (_, i) =>
        [i + 1, Number(i % 10 === (i < 70 ? 0 : 1)), Number(i % 10 === 0)].join(',')).join('\n');
    const p = await setup(t, 'classification', 1280, csv);
    await p.selectOption('#split-strategy-select', 'time');
    await p.selectOption('#positive-class-select', '0');
    await compare(p);
    await detail(p, '決定木');
    assert.equal(await p.locator('.score-check').count(), 0);
    await p.click('#btn-reveal-holdout');
    const scores = p.locator('.score-check');
    assert.equal(await scores.count(), 1);
    assert.match(await scores.innerText(), /訓練 1\.0000.*CV 1\.0000.*最終テスト 0\.4444/);
    assert.match(await scores.innerText(), /過学習/);
    const counts = await p.locator('.holdout-comparison tbody tr').evaluateAll(rows =>
        rows.map(row => [...row.querySelectorAll('td')].map(cell => Number(cell.innerText))));
    assert.deepEqual(counts, [[27, 0, 3], [24, 3, 3]]);
    await p.click('[data-error="miss"]');
    assert.equal(await p.locator('.case-filter option:checked').innerText(), '0 → 1');
    assert.deepEqual(await p.locator('.test-cases tbody td:first-child').allTextContents(), ['72','82','92']);
});

// An inspection signal is reliable in the first 180 lots. In the final 60,
// it misses two lots and flags four others. The majority always predicts pass.
function inspectionCsv(rare, common) {
    return '番号,センサー,検品\n' + Array.from({length: 240}, (_, i) => {
        const k = i - 180;
        const defect = k < 0 ? i % 8 === 0 : [0,3,7,9,20,44,58].includes(k);
        const flag = k < 0 ? defect : [0,3,7,9,20,24,28,30,34].includes(k);
        return [i + 1, Number(flag), defect ? rare : common].join(',');
    }).join('\n');
}

test('陽性を反転しても正解率は同じで、改名や再選択では別の候補を採点できない', async t => {
    const p = await setup(t, 'classification', 320, inspectionCsv('要点検', '通過'), '検品');
    async function inspect(positive) {
        await p.selectOption('#test-size-select','0.25');
        await p.selectOption('#split-strategy-select','time');
        await p.selectOption('#positive-class-select', positive);
        await compare(p);
        await detail(p,'決定木');
    }
    const rows = () => p.locator('.holdout-comparison tbody tr').evaluateAll(list =>
        list.map(tr => Array.from(tr.querySelectorAll('td'), cell => Number(cell.innerText))));
    await inspect('要点検');
    await p.click('#btn-reveal-holdout');
    assert.deepEqual(await rows(), [[53,7,0],[54,2,4]]);
    await p.locator('[data-error="miss"]').press('Enter');
    assert.deepEqual(await p.locator('.test-cases tbody td:first-child').allTextContents(), ['225','239']);
    await p.click('.btn-back');
    await p.click('[data-analysis="classification"]');
    await p.selectOption('#target-select','検品');
    await inspect('通過');
    assert.match(await p.innerText('#btn-reveal-holdout'), /参考/);
    await p.click('#btn-reveal-holdout');
    assert.deepEqual(await rows(), [[53,0,7],[54,4,2]]);
    await p.click('[data-error="miss"]');
    assert.deepEqual(await p.locator('.test-cases tbody td:first-child').allTextContents(), ['205','209','211','215']);
    await p.reload();
    await p.setInputFiles('#main-data-file', {
        name:'renamed.csv', mimeType:'text/csv', buffer:Buffer.from(inspectionCsv('02','01'))
    });
    await p.waitForSelector('#dataframe-container table', {state:'attached'});
    await p.click('[data-analysis="classification"]');
    await p.selectOption('#target-select','検品');
    await inspect('02');
    assert.match(await p.innerText('#btn-reveal-holdout'), /参考/);
    await detail(p,'K近傍法');
    assert.equal(await p.locator('#btn-reveal-holdout').count(),0);
    assert.match(await p.innerText('#evaluation-content'),/新しいデータ/);
    await detail(p,'決定木');
    await p.click('#btn-reveal-holdout');
    assert.deepEqual(await rows(), [[53,7,0],[54,2,4]]);
    assert.match(await p.innerText('.holdout-comparison'), /88\.3%.*90(\.0)?%/);
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
});

test('分類のブレンドとスタッキングの練習には最終テストを使わない', async t => {
    const p = await setup(t, 'classification');
    await compare(p);
    await p.locator('#btn-reveal-holdout').press('Enter');
    const counts = await p.innerText('.holdout-comparison');
    await p.setViewportSize({ width: 320, height: 900 });
    for (const id of ['blend', 'stack']) {
        await p.click('#btn-' + id);
        await p.waitForSelector('#' + id + '-cm-plot');
        const text = await p.innerText('#' + id + '-results');
        assert.match(text, /訓練データ.*検証.*27件/);
        assert.doesNotMatch(text, /Test F1|上回り|ベストモデル/);
        const table = p.locator('#' + id + '-results .table-container');
        assert.equal(await table.evaluate(el => el.scrollWidth - el.clientWidth), 0);
        assert.equal(await p.locator('#' + id + '-cm-plot').evaluate(el =>
            el.data[0].z.flat().reduce((total, n) => total + n, 0)), 27);
        assert.equal(await p.isVisible('#btn-finalize'), false);
        await p.locator('#restore-candidate').press('Enter');
        assert.equal(await p.isVisible('#btn-finalize'), true);
        assert.equal(await p.innerText('.holdout-comparison'), counts);
    }
});

// The last test row is deliberately expensive. The blank target shifts its
// imported row number, and the unseen district must not enter training.
const housing = ['日,受付ID,面積,地域,完了後の集計,価格（万円）', ...Array.from({length:120}, (_, i) => {
    const area = (i % 5 + 1) * 10;
    const price = 2000 + 10 * area - (i === 119 ? 2100 : 0);
    return [i+1,8000+i,area,i === 3 ? '' : i >= 99 ? '新地区' : i%2 ? '甲' : '乙',price+3,price].join(',');
})];
housing.splice(14, 0, '13,0,30,甲,0,');

test('予測時に未知の列とIDは初期選択から外し、明示的な変更は分割後も残す', async t => {
    const p = await setup(t, 'regression', 390, housing.join('\n'));
    const selected = () => p.locator('#feature-chips input:checked').evaluateAll(es => es.map(e => e.value));
    assert.deepEqual(await selected(), ['日','面積','地域']);
    const id = p.locator('input[value="受付ID"]');
    await id.press('Space');
    await p.selectOption('#split-strategy-select','group');
    await p.selectOption('#split-column-select','受付ID');
    await p.selectOption('#split-strategy-select','time');
    await p.selectOption('#split-column-select','日');
    assert.deepEqual(await selected(), ['受付ID','面積','地域']);
});

test('回帰の時系列でMAEとRMSEの逆転、元の番号、残差とAIの訓練範囲を照合する', async t => {
    const p = await setup(t,'regression',390,housing.join('\n'));
    await p.selectOption('#split-strategy-select','time');
    await p.selectOption('#test-size-select','0.25');
    for (const name of ['受付ID','完了後の集計']) {
        const label = p.locator('label[data-value="'+name+'"]');
        if (await label.locator('input').isChecked()) await label.click();
    }
    await compare(p);
    await detail(p,'線形回帰');
    await p.click('#btn-reveal-holdout');
    const summary = await p.innerText('.holdout-comparison');
    for (const value of ['176.6667','372.8270','70.0000','383.4058','106.6667万円','10.5788万円','21件']) assert.ok(summary.includes(value), summary);
    await p.locator('.test-cases summary').press('Enter');
    await p.selectOption('.case-column',{label:'地域'});
    await p.waitForSelector('.test-cases tbody tr');
    assert.deepEqual(await p.locator('.test-cases tr').nth(1).locator('td').allTextContents(),['121','400','2500','-2100','新地区']);
    const detailText = await p.innerText('#evaluation-content');
    assert.match(detailText,/テスト側の平均を全件に当てるとR²は0/);
    assert.doesNotMatch(detailText,/0は訓練データ平均/);
    await p.fill('.case-filter','0');
    assert.equal(await p.locator('.test-cases tbody tr').count(),1);
    await p.fill('.case-filter','500');
    assert.match(await p.innerText('.case-rates'), /新地区.*1 \/ 21/);
    const plot = await p.locator('#residual-plot').evaluate(el=>el.data[0]);
    assert.equal(plot.customdata.at(-1),121);
    assert.ok(Math.abs(plot.y.at(-1)+2100)<1e-8);
    assert.match(plot.hovertemplate,/万円/);
    await p.click('#ai-assist-toggle');
    await p.click('.ai-context-settings summary');
    await p.click('#ai-preview-context-btn');
    const ctx = JSON.parse(await p.innerText('#ai-context-preview-json'));
    assert.equal(ctx.dataStructure.rowCount,90);
    assert.equal(ctx.resultSummary.baseline.prediction,2300);
    assert.equal(ctx.summaryStatistics.find(s => s.column === '価格（万円）').min,2100);
    assert.doesNotMatch(JSON.stringify(ctx),/新地区/);
});

test('回帰を開き直しても別候補と変更した分割を同じテストで採点できない', async t => {
    const p = await setup(t,'regression');
    await compare(p);
    await detail(p,'線形回帰');
    await p.click('#btn-reveal-holdout');
    for (const split of ['0.3','0.25']) {
        await p.click('.btn-back');
        await p.click('[data-analysis="regression"]');
        await p.selectOption('#target-select','価格（万円）');
        await p.selectOption('#test-size-select',split);
        await p.click('#btn-compare');
        await p.waitForSelector('.btn-detail');
        await detail(p,'決定木');
        assert.equal(await p.locator('#btn-reveal-holdout').count(),0);
        assert.equal(await p.locator('#btn-tune').count(),0);
        await detail(p,'線形回帰');
        assert.equal(await p.locator('#btn-reveal-holdout').count(),split === '0.3' ? 1 : 0);
    }
});

test('回帰の組み合わせ練習は訓練側の検証回を使い、元のテスト値を更新しない', async t => {
    const p = await setup(t,'regression',390);
    await compare(p);
    await p.click('#btn-reveal-holdout');
    const before = await p.innerText('.holdout-comparison');
    for (const kind of ['blend','stack']) {
        await p.click('#btn-'+kind);
        const output = p.locator('#'+kind+'-results');
        await output.locator('table').first().waitFor();
        assert.match(await output.innerText(),/訓練データ.*検証.*21件/);
        assert.doesNotMatch(await output.innerText(),/上回り|Test R²/);
        assert.equal(await p.locator('#'+kind+'-avp-plot').evaluate(el=>el.data[0].x.length),21);
        assert.equal(await p.innerText('.holdout-comparison'),before);
    }
});

test('保存したモデルで入力やファイルを替えた後に旧予測を残さない', async t => {
    const p = await setup(t,'regression',320);
    await compare(p);
    await detail(p,'線形回帰');
    await p.click('#btn-reveal-holdout');
    await p.click('#btn-finalize');
    const [dl] = await Promise.all([p.waitForEvent('download'),p.click('#dl-model-json')]);
    const buffer = await readFile(await dl.path());
    await p.click('.btn-back');
    await p.click('[data-analysis="prediction_mode"]');
    const load = name=>p.setInputFiles('#pm-file-input',{name,mimeType:'application/json',buffer});
    await load('first.json');
    for (const [i,v] of [82,20,10,3,5,3].entries()) await p.fill('#pm-feat-'+i,String(v));
    await p.click('#pm-predict-btn');
    assert.match(await p.innerText('#pm-result'),/3416\.6288/);
    await p.fill('#pm-feat-0','90');
    assert.equal(await p.isVisible('#pm-result'),false);
    await p.click('#pm-predict-btn');
    assert.match(await p.innerText('#pm-result'),/万円/);
    await load('second.json');
    await p.waitForFunction(()=>document.querySelector('#pm-feat-0')?.value === '');
    assert.equal(await p.innerText('#pm-result'),'');
});

test('比較完了後は候補表から読み、開示後は同じ画面内の図と最大誤差から元の行に戻れる', async t => {
    const p = await setup(t, 'regression');
    await p.emulateMedia({ reducedMotion: 'reduce' });
    await compare(p);
    const table = p.locator('#comparison-results');
    assert.ok(await table.evaluate(el => el.contains(document.activeElement)));
    assert.equal(await table.locator('tbody tr').first().locator('.fold-strip circle').count(), 5);
    assert.equal(await p.locator('#actual-vs-pred-plot').count(), 0);
    await detail(p, '線形回帰');
    await p.locator('#btn-reveal-holdout').press('Enter');
    const plot = p.locator('#residual-plot');
    const evidence = p.locator('.holdout-comparison');
    assert.ok((await plot.boundingBox()).y - (await evidence.boundingBox()).y < 410);
    await p.locator('.largest-error').press('Enter');
    assert.equal(await p.locator('.test-cases tbody tr:focus td').first().innerText(), '12');
    await p.click('[data-language-option=en]');
    await p.waitForFunction(() => document.getElementById('residual-plot').layout.title.text.startsWith('Residual'));
    assert.match(await plot.locator('.ytitle').textContent(), /Residual.*万円/);
});

test('確定後に別候補を見て戻ると、同じ保存モデルと入力に戻り、古い予測は残さない', async t => {
    for (const task of ['classification', 'regression']) {
        const p = await setup(t, task, 390);
        if (task === 'classification') {
            await p.click('[data-language-option=en]');
            await p.getByText(/^Classes: 2 /).waitFor();
            await p.selectOption('#target-select', '');
            assert.equal(await p.innerText('#target-info'), '');
            await p.selectOption('#target-select', '解約');
            await p.click('[data-language-option=ja]');
            await p.getByText(/^クラス数: 2 /).waitFor();
        }
        await compare(p);
        await detail(p, '決定木');
        await p.click('#btn-reveal-holdout');
        await p.click('#btn-finalize');
        const save = p.locator('#dl-model-json');
        const readSaved = async () => {
            const [download] = await Promise.all([p.waitForEvent('download'), save.click()]);
            const { exportDate, ...model } = JSON.parse(await readFile(await download.path(), 'utf8'));
            return model;
        };
        const original = await readSaved();
        assert.equal(original.taskType, task);
        assert.equal(original.modelInfo.badge, 'Tree');
        await p.fill('#pred-0', '58');
        await detail(p, 'K近傍法');
        assert.equal(await p.locator('#btn-reveal-holdout').count(), 0);
        assert.equal(await save.count(), 0);
        assert.equal(await p.inputValue('#pred-0'), '');
        await detail(p, '決定木');
        assert.equal(await save.count(), 1);
        assert.deepEqual(await readSaved(), original);
        assert.equal(await p.inputValue('#pred-0'), '58');
        assert.equal(await p.innerText('#predict-result'), '');
        assert.match(await p.innerText('#predict-inputs-title'), /決定木.*確定済み/);
        if (task === 'classification') {
            const values = ['58', '20', '5300', '0', '16', '3'];
            const predict = async (prefix, button) => {
                for (const [i, value] of values.entries()) await p.fill(prefix + i, value);
                await p.click(button);
            };
            await predict('#pred-', '#btn-predict');
            const label = (await p.innerText('#predict-result p[data-i18n-ignore]')).trim();
            const probabilities = await p.locator('#predict-result .probability-value').allTextContents();
            assert.equal(probabilities.length, 2);
            const [download] = await Promise.all([p.waitForEvent('download'), save.click()]);
            await p.click('.btn-back');
            await p.click('[data-analysis="prediction_mode"]');
            await p.setInputFiles('#pm-file-input', {
                name: '分類.json', mimeType: 'application/json', buffer: await readFile(await download.path())
            });
            await predict('#pm-feat-', '#pm-predict-btn');
            assert.equal((await p.innerText('#pm-result .estimate')).trim(), label);
            assert.deepEqual(await p.locator('#pm-result .probability-value').allTextContents(), probabilities);
            assert.match(await p.innerText('#pm-result'), /分類\.json/);
        }
        await p.close();
    }
});

test('練習の予測からは別のモデルを開示・確定・保存せず、確定モデルに入力を保って戻れる', async t => {
    const p = await setup(t, 'regression', 390);
    await compare(p);
    await detail(p, '線形回帰');
    const practice = async () => {
        await p.selectOption('#create-model-select', { label: '決定木 (Tree)' });
        await p.click('#btn-create-model');
        await p.getByText('決定木 を作成しました').waitFor();
        assert.equal(await p.isVisible('#btn-reveal-holdout'), false);
        assert.equal(await p.isVisible('#btn-finalize'), false);
        assert.equal(await p.isVisible('#dl-model-json'), false);
        assert.match(await p.innerText('.prediction-area'), /練習/);
        await p.locator('#create-model-results a[href="#predict-inputs-title"]').press('Enter');
        assert.equal(await p.evaluate(() => document.activeElement.id), 'predict-inputs-title');
    };
    await practice();
    await p.locator('#restore-candidate').press('Enter');
    await p.click('#btn-reveal-holdout');
    const testResult = await p.innerText('.holdout-comparison');
    await p.click('#btn-finalize');
    await p.waitForSelector('#dl-model-json');
    for (const [i, value] of [82, 20, 10, 3, 5, 3].entries()) await p.fill('#pred-' + i, String(value));
    await practice();
    await p.click('#btn-predict');
    assert.match(await p.innerText('#predict-result'), /決定木.*\s+2978\.2500万円/);
    await p.locator('#restore-candidate').press('Enter');
    assert.equal(await p.innerText('#predict-result'), '');
    assert.match(await p.innerText('#predict-inputs-title'), /線形回帰.*確定済み/);
    await p.click('#btn-predict');
    assert.match(await p.innerText('#predict-result'), /3416\.6288万円/);
    const [file] = await Promise.all([p.waitForEvent('download'), p.click('#dl-model-json')]);
    assert.equal(JSON.parse(await readFile(await file.path())).modelInfo.badge, 'Linear');
    assert.equal(await p.innerText('.holdout-comparison'), testResult);
    assert.equal(await p.locator('#btn-reveal-holdout').count(), 0);
});

test('住宅の入力漏れは比較中も保存ファイルの読込後も該当欄で直せる', async t => {
    const p = await setup(t, 'regression', 390);
    await compare(p);
    await detail(p, '線形回帰');
    const correct = async (prefix, button, result) => {
        for (const [i, value] of ['', 20, 10, 3, 5, 3].entries()) await p.fill(prefix + i, String(value));
        await p.locator(button).evaluate(b => b.scrollIntoView({ block: 'end', behavior: 'instant' }));
        await p.locator(button).press('Enter');
        const area = p.locator(prefix + '0');
        assert.ok(await area.evaluate(el => el === document.activeElement));
        assert.equal(await area.getAttribute('aria-invalid'), 'true');
        const hint = p.locator('#' + await area.getAttribute('aria-describedby'));
        assert.match(await hint.innerText(), /入力/);
        const rect = await hint.boundingBox();
        assert.ok(rect.y >= 0 && rect.y + rect.height <= p.viewportSize().height);
        await area.press('-');
        await p.locator(button).press('Enter');
        assert.match(await hint.innerText(), /数値を確認/);
        await area.fill('82');
        assert.equal(await area.getAttribute('aria-invalid'), null);
        assert.equal(await p.inputValue(prefix + '1'), '20');
        await p.locator(button).press('Enter');
        assert.match(await p.innerText(result), /3416\.6288万円/);
        const bounds = await p.locator(result).boundingBox();
        assert.ok(bounds.y + bounds.height <= p.viewportSize().height);
    };
    await p.click('#btn-reveal-holdout');
    await p.click('#btn-finalize');
    await p.waitForSelector('#dl-model-json');
    await correct('#pred-', '#btn-predict', '#predict-result');
    const [file] = await Promise.all([p.waitForEvent('download'), p.click('#dl-model-json')]);
    await p.click('.btn-back');
    await p.click('[data-analysis="prediction_mode"]');
    const buffer = await readFile(await file.path());
    for (const name of ['住宅A.json', '住宅B.json']) {
        await p.setInputFiles('#pm-file-input', { name, mimeType: 'application/json', buffer });
        await p.waitForSelector('#pm-feat-0');
        assert.equal(await p.inputValue('#pm-feat-0'), '');
        assert.equal(await p.innerText('#pm-result'), '');
        assert.ok((await p.innerText('.prediction-workspace')).includes(name));
        await correct('#pm-feat-', '#pm-predict-btn', '#pm-result');
        assert.ok((await p.innerText('#pm-result')).includes(name));
        await p.click('[data-language-option=en]');
        assert.match(await p.innerText('#pm-result'), /Linear regression/);
        await p.fill('#pm-feat-0', '');
        await p.locator('#pm-predict-btn').press('Enter');
        assert.equal(await p.innerText('#error-pm-feat-0'), 'Enter a number');
        await p.click('[data-language-option=ja]');
        assert.match(await p.innerText('#error-pm-feat-0'), /数値を入力/);
        await p.setInputFiles('#pm-file-input', {
            name: '破損.json', mimeType: 'application/json', buffer: Buffer.from('{}')
        });
        await p.waitForSelector('#pm-model-info [role=alert]');
        assert.equal(await p.isVisible('#pm-predict-form'), false);
        assert.equal(await p.innerText('#pm-result'), '');
    }
});
