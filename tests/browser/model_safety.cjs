// Run npm start, then npm run test:browser in a second shell (Chromium).
const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const base = process.env.APP_URL || 'http://127.0.0.1:8766/';
let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

function random(seed = 7) {
    return () => (seed = seed * 16807 % 2147483647) / 2147483647;
}

async function open(t, task, target, csv = null) {
    const page = await browser.newPage({ viewport: { width: 1280, height: 950 } });
    page.setDefaultTimeout(20000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    t.after(async () => {
        await page.close();
        assert.deepEqual(errors, []);
    });
    await page.goto(base);
    if (csv) {
        await page.setInputFiles('#main-data-file', { name: 'test.csv', mimeType: 'text/csv', buffer: Buffer.from(csv) });
    } else {
        await page.click('#load-demo-btn');
        await page.click(`[data-demo="${task}_demo.csv"]`);
    }
    await page.waitForSelector('#dataframe-container table', { state: 'attached' });
    await page.click(`[data-analysis="${task}"]`);
    await page.selectOption('#target-select', { label: target });
    return page;
}

for (const [labels, count] of [[['正常', '注意'], 3], [['正常', '正常'], 2]]) {
    test(`値が離れた少数クラスがあっても${count}クラスで学習・開示できる`, async t => {
        const next = random();
        let csv = '温度,湿度,状態\n';
        for (let i = 0; i < 60; i++) csv += `${20 + i % 11 + next()},${50 + next() * 10},${labels[i % 2]}\n`;
        for (let i = 0; i < 8; i++) csv += `${80 + next() * 5},${50 + next() * 10},異常\n`;
        const p = await open(t, 'classification', '状態', csv);
        await p.click('#btn-compare');
        await p.waitForSelector('#btn-reveal-holdout');
        const summary = await p.innerText('#preprocess-summary');
        assert.match(summary, new RegExp(`${count}クラス\\)`));
        assert.match(summary, /「異常」.*除去せず/);
        assert.equal(await p.locator('#comparison-results .btn-detail').count(), 7);
        await p.click('#btn-reveal-holdout');
        assert.match(await p.innerText('#evaluation-content'), /Test Macro F1/i);
        assert.equal(await p.isDisabled('#btn-finalize'), false);
    });
}

for (const labels of [['なし', 'あり'], [0, 1]]) {
    test(`時系列の訓練区間にクラスが足りなければ設定画面で理由を示す: ${labels}`, async t => {
        const next = random();
        let csv = '日,気温,発生\n';
        for (let i = 0; i < 100; i++) csv += `${i + 1},${15 + next() * 6},${labels[i >= 40 && i % 3 === 0 ? 1 : 0]}\n`;
        const p = await open(t, 'classification', '発生', csv);
        await p.selectOption('#split-strategy-select', 'time');
        await p.selectOption('#split-column-select', '日');
        await p.click('#btn-compare');
        await p.waitForSelector('#setup-section [data-setup-error]:not(:empty)');
        assert.match(await p.innerText('[data-setup-error]'), new RegExp(`「${labels[1]}」`));
        assert.equal(await p.isVisible('#compare-section'), false);
        await p.click('[data-language-option="en"]');
        assert.match(await p.innerText('[data-setup-error]'), /class "(?:あり|1)"/);
        await p.click('[data-language-option="ja"]');
        // The same screen can be corrected and run without reloading.
        await p.selectOption('#split-strategy-select', 'random');
        await p.click('#btn-compare');
        await p.waitForSelector('#btn-reveal-holdout');
        assert.equal(await p.innerText('[data-setup-error]'), '');
    });
}

/** Find deterministic data where preprocessing differs between training and all rows. */
async function preparedRows(make, differs) {
    const { prepareTrainTestFeatures } = await import('../../js/ml/preprocessing.js');
    for (let k = 1; k <= 400; k++) {
        const rows = make(k);
        const options = { task: 'regression', randomState: 42 };
        const train = prepareTrainTestFeatures(rows, 'y', { ...options, testSize: 0.3 });
        const full = prepareTrainTestFeatures(rows, 'y', { ...options, testSize: 0 });
        if (differs(train, full)) return rows;
    }
    throw new Error('fixture not found');
}
const toCsv = rows => [Object.keys(rows[0]).join(), ...rows.map(row => Object.values(row).join())].join('\n');

test('確定後は確定モデルが使う列をすべて入力でき、入力済みの値を保つ', async t => {
    const rows = await preparedRows(k => {
        const next = random(k * 97);
        return Array.from({ length: 40 }, () => {
            const a = +(next() * 100).toFixed(1);
            const b = +(a * 2 + (next() - 0.5) * (55 + k % 20)).toFixed(1);
            return { a, b, y: +(3 * a - 4 * b).toFixed(1) };
        });
    }, (train, full) => train.preprocessor.inputFeatureNames.length === 1 && full.preprocessor.inputFeatureNames.length === 2);
    const p = await open(t, 'regression', 'y', toCsv(rows));
    await p.click('#btn-compare');
    await p.waitForSelector('#btn-reveal-holdout');
    await p.locator('#comparison-results tbody tr').filter({ hasText: '線形回帰' }).locator('.btn-detail').click();
    await p.click('#btn-reveal-holdout');
    assert.deepEqual(await p.locator('#predict-inputs label').allTextContents(), ['a']);
    await p.fill('#pred-0', '90');
    await p.click('#btn-finalize');
    await p.waitForSelector('#dl-model-json');
    assert.deepEqual(await p.locator('#predict-inputs label').allTextContents(), ['a', 'b']);
    assert.equal(await p.inputValue('#pred-0'), '90');
    await p.click('#btn-predict');
    assert.equal(await p.getAttribute('#pred-1', 'aria-invalid'), 'true');
    assert.equal(await p.getAttribute('#pred-0', 'aria-invalid'), null);
    assert.match(await p.innerText('#error-pred-1'), /数値を入力/);
    assert.equal(await p.innerText('#predict-result'), '');
    await p.fill('#pred-1', '180');
    await p.click('#btn-predict');
    const value = Number((await p.innerText('#predict-result')).match(/-?\d+\.\d+/)[0]);
    assert.ok(Math.abs(value + 450) < 1, String(value));
    // A model fitted before finalization returns to its own inputs.
    await p.click('#btn-create-model');
    await p.getByText('を作成しました').waitFor();
    assert.deepEqual(await p.locator('#predict-inputs label').allTextContents(), ['a']);
    await p.fill('#pred-0', '95');
    await p.click('#restore-candidate');
    assert.equal(await p.inputValue('#pred-0'), '95');
    assert.equal(await p.inputValue('#pred-1'), '180');
});

test('確定後はテスト側だけにあったカテゴリも選んで予測できる', async t => {
    const rows = await preparedRows(k => Array.from({ length: 40 }, (_, i) => ({
        size: 50 + i, area: i === k % 40 ? '北' : ['東', '西', '南'][i % 3], y: 1000 + 10 * i + i % 4
    })), train => !train.trainRows.some(row => row.area === '北'));
    const p = await open(t, 'regression', 'y', toCsv(rows));
    await p.click('#btn-compare');
    await p.click('#btn-reveal-holdout');
    assert.equal(await p.locator('#predict-inputs option[value="北"]').count(), 0);
    await p.click('#btn-finalize');
    await p.waitForSelector('#dl-model-json');
    await p.fill('#pred-0', '0');
    await p.click('#btn-predict');
    assert.equal(await p.getAttribute('#pred-0', 'aria-invalid'), null);
    assert.equal(await p.getAttribute('#pred-1', 'aria-invalid'), 'true');
    assert.match(await p.innerText('#error-pred-1'), /選択/);
    await p.fill('#pred-0', '60');
    await p.selectOption('#pred-1', '北');
    assert.equal(await p.getAttribute('#pred-1', 'aria-invalid'), null);
    await p.click('#btn-predict');
    assert.match(await p.innerText('#predict-result'), /確定済み/);
    await p.click('#btn-create-model');
    await p.getByText('を作成しました').waitFor();
    assert.equal(await p.locator('#pred-1 option[value="北"]').count(), 0);
    await p.click('#restore-candidate');
    assert.equal(await p.inputValue('#pred-1'), '北');
    await p.click('#btn-predict');
    await p.selectOption('#pred-1', '南');
    assert.equal(await p.locator('#dl-predict-csv').count(), 0);
    assert.equal(await p.innerText('#predict-result'), '');
    await p.click('#btn-predict');
    assert.match(await p.innerText('#predict-result'), /確定済み/);
    await p.fill('#pred-0', '80');
    assert.equal(await p.innerText('#predict-result'), '');
});

test('ブレンドの予測クラスと表示確率が一致する', async t => {
    const p = await open(t, 'classification', '解約');
    await p.click('#btn-compare');
    await p.click('#btn-reveal-holdout');
    await p.click('#btn-blend');
    await p.waitForSelector('#blend-cm-plot');
    assert.doesNotMatch(await p.innerText('#blend-results'), /多数決/);
    const next = random();
    const inputs = [[41, 2, 8928, 8, 2, 2]];
    for (let i = 0; i < 100; i++) inputs.push([20, 1, 2000, 0, 1, 1].map((min, j) => min + Math.floor(next() * [55, 70, 10000, 10, 10, 5][j])));
    for (const values of inputs) {
        for (const [i, value] of values.entries()) await p.fill('#pred-' + i, String(value));
        if (values === inputs[1]) assert.equal(await p.innerText('#predict-result'), '');
        await p.click('#btn-predict');
        const text = (await p.innerText('#predict-result')).replace(/\s+/g, ' ');
        const [, label, no, yes] = text.match(/モデル\) (\d) .*?確率: 0 ([\d.]+)% 1 ([\d.]+)%/);
        if (no !== yes) assert.equal(label, Number(yes) > Number(no) ? '1' : '0', text);
    }
});

test('英語の比較ガイドはモデル名も英語にする', async t => {
    for (const [task, target] of [['classification', '解約'], ['regression', '価格（万円）']]) {
        const p = await open(t, task, target);
        await p.click('#btn-compare');
        await p.waitForSelector('#btn-reveal-holdout');
        await p.click('[data-language-option="en"]');
        const sentence = (await p.innerText('#comparison-results')).split('\n').find(line => line.includes('currently ranks first'));
        assert.ok(sentence);
        assert.doesNotMatch(sentence, /[ぁ-んァ-ン一-龯]/);
    }
});

test('グループ分割では最終テストに全クラスがあっても訓練foldの不足を検出する', async t => {
    // seed=42 でグループ0はテスト側、グループ5は訓練側。異常例はこの2群内だけにある。
    const rows = Array.from({ length: 100 }, (_, i) => {
        const group = Math.floor(i / 10);
        const rare = (group === 0 || group === 5) && i % 2 === 0;
        return [group, i % 10, rare ? '異常' : '正常'].join(',');
    });
    const p = await open(t, 'classification', '結果', ['組,値,結果', ...rows].join('\n'));
    await p.selectOption('#split-strategy-select', 'group');
    await p.selectOption('#split-column-select', '組');
    await p.click('#btn-compare');
    await p.waitForSelector('#setup-section [data-setup-error]:not(:empty)');
    assert.match(await p.innerText('[data-setup-error]'), /グループCV.*「異常」/);
    assert.equal(await p.isEnabled('#btn-compare'), true);
});

test('最終テスト計算で例外が出ても開示済みにせず、画面で理由を読んで再試行できる', async t => {
    const p = await open(t, 'classification', '解約');
    await p.click('#btn-compare');
    await p.waitForSelector('#btn-reveal-holdout');
    const status = await p.innerText('[data-test-status]');
    const result = await p.evaluate(async () => {
        const { revealHoldout } = await import('/js/analyses/model_workflow.js');
        const state = { rawData: [], targetCol: '解約' };
        const ok = revealHoldout(state, { name: 'KNN' }, document.querySelector('#analysis-content'), () => {
            throw new Error('計算エラーの再現');
        });
        return { ok, revealed: Boolean(state.holdoutResult) };
    });
    assert.deepEqual(result, { ok: false, revealed: false });
    assert.equal(await p.innerText('[data-test-status]'), status);
    assert.equal(await p.isVisible('[data-reveal-error]'), true);
    assert.match(await p.innerText('[data-reveal-error]'), /計算エラーの再現/);
    assert.equal(await p.isEnabled('#btn-finalize'), false);
    await p.click('#btn-reveal-holdout');
    assert.equal(await p.isEnabled('#btn-finalize'), true);
    assert.notEqual(await p.innerText('[data-test-status]'), status);
});
