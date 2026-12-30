const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

const base = process.env.APP_URL || 'http://127.0.0.1:8766/';
let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

async function openCsv(t, csv) {
    const page = await browser.newPage();
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    t.after(async () => {
        await page.close();
        assert.deepEqual(errors, []);
    });
    await page.goto(base);
    await upload(page, 'test.csv', Buffer.from(csv));
    return page;
}

async function upload(page, name, buffer) {
    const mimeType = name.endsWith('.csv')
        ? 'text/csv' : 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet';
    await page.locator('#main-data-file').setInputFiles({ name, mimeType, buffer });
    await page.waitForSelector('#summary-stats-container tbody tr', { state: 'attached' });
}

async function checkImportedRows(page) {
    const headers = await page.locator('#dataframe-container th').allTextContents();
    assert.deepEqual(headers, ['#', 'grp', 'x', 'y', 'code']);
    assert.deepEqual(await page.locator('#dataframe-container tbody td:last-child').allTextContents(),
        ['01', '1', '01', '1']);
    const summary = page.locator('#summary-stats-container tbody tr');
    assert.equal(await summary.count(), 2);
    assert.equal(await summary.nth(0).locator('td').nth(6).textContent(), '2.500');
    assert.deepEqual(await summary.nth(1).locator('td').allTextContents(),
        ['y', '3', '30.000', '10.000', '20.000', '25.000', '30.000', '35.000', '40.000', '1']);
}

test('CSVとExcelの先頭欠損、先頭ゼロ、中央値を保ち、相関は有効な組で計算する', async t => {
    const page = await openCsv(t, 'grp,x,y,code\nA,1,,01\nB,2,20,1\nA,3,30,01\nB,4,40,1\n');
    await checkImportedRows(page);
    await page.click('[data-analysis=eda]');
    assert.match(await page.locator('#overview-content').innerText(), /4行4列で、欠損率は6\.3%/);
    await page.click('#eda-tab-distribution');
    assert.match(await page.locator('#distribution-stats').innerText(), /中央値は2\.5000/);
    await page.click('#eda-tab-correlation');
    assert.match(await page.locator('#correlation-table').innerText(), /r = 1\.0000.*3件/);
    await page.click('#eda-tab-missing');
    assert.match(await page.locator('#missing-content').innerText(), /25\.0%/);

    // One identifier uses Excel's zero-padding format; the other is an actual string.
    const bytes = await page.evaluate(() => {
        const sheet = XLSX.utils.aoa_to_sheet([
            ['grp', 'x', 'y', 'code'], ['A', 1, null, 1],
            ['B', 2, 20, 1], ['A', 3, 30, '01'], ['B', 4, 40, 1]
        ]);
        sheet.D2.z = '00';
        const workbook = XLSX.utils.book_new();
        XLSX.utils.book_append_sheet(workbook, sheet, 'Test');
        return Array.from(new Uint8Array(XLSX.write(workbook, { type: 'array', bookType: 'xlsx' })));
    });
    await page.reload();
    await upload(page, 'sample.xlsx', Buffer.from(bytes));
    await checkImportedRows(page);
});

test('定数列や有効な組が１件の列は相関０や最強の組として表示しない', async t => {
    const page = await openCsv(t, 'x,y,z,empty\n1,3,9,\n2,3,,\n3,3,,\n');
    assert.equal(await page.locator('#dataframe-container th').last().textContent(), 'empty');
    await page.click('[data-analysis=eda]');
    await page.click('#eda-tab-correlation');
    const matrix = await page.locator('#correlation-plot').evaluate(e => e.data[0].z);
    assert.deepEqual(matrix, [[1, null, null], [null, null, null], [null, null, null]]);
    assert.match(await page.locator('#correlation-table').innerText(), /計算できる組はありません/);
});

test('コード列は最頻値で補完し、箱ひげ図の外れ値は四分位数の表示値と一致する', async t => {
    const page = await openCsv(t, 'x,code\n1,01\n2,1\n3,1\n30,\n');
    await page.click('[data-analysis=preprocessing]');
    assert.match(await page.locator('#tab-missing').innerText(), /code.*最頻値で補完/);
    await page.click('#pre-tab-outliers');
    const text = await page.locator('#outlier-info').innerText();
    assert.match(text, /1\.7500/);
    assert.match(text, /9\.7500/);
    assert.match(text, /外れ値の数\s+1 \(25\.0%\)/);
    assert.equal(await page.locator('#outlier-plot .boxlayer .point').count(), 1);
});

test('住宅価格・月額料金の中央値は要約と分布の両方で中央２件の平均になる', async t => {
    const page = await browser.newPage();
    t.after(() => page.close());
    for (const [dataset, column, expected] of [
        ['regression', '価格（万円）', 3207],
        ['classification', '月額料金', 9004.5]
    ]) {
        await page.goto(base);
        await page.click('#load-demo-btn');
        await page.click(`[data-demo="${dataset}_demo.csv"]`);
        const row = page.locator('#summary-stats-container tbody tr').filter({ hasText: column });
        assert.equal(Number(await row.locator('td').nth(6).textContent()), expected);
        await page.click('[data-analysis=eda]');
        await page.click('#eda-tab-distribution');
        await page.selectOption('#dist-var-select', column);
        const card = page.locator('#distribution-stats .metric-card').filter({ hasText: '中央値' });
        assert.equal(Number(await card.locator('.metric-value').textContent()), expected);
    }
});

test('CSVの16桁の識別子を丸めて同じ値にしない', async t => {
    const page = await openCsv(t, 'id,x\n9007199254740992,1\n9007199254740993,2\n');
    assert.deepEqual(await page.locator('#dataframe-container tbody td:nth-child(2)').allTextContents(),
        ['9007199254740992', '9007199254740993']);
});

test('２件だけの組は相関の最大値に選ばず、件数の注意を表示する', async t => {
    const page = await openCsv(t, 'x,y,z\n1,1,7\n2,3,5\n3,2,\n4,5,\n5,4,\n');
    await page.click('[data-analysis=eda]');
    await page.click('#eda-tab-correlation');
    const guide = await page.locator('#correlation-table').innerText();
    assert.match(guide, /「x」と「y」.*0\.8000/);
    assert.match(guide, /2件.*(除外|対象外|含めません)/);
});

test('Shift_JISで別のIDが同じ文字に変わらない', async t => {
    const page = await openCsv(t, Buffer.concat([Buffer.from('id,x\n'), Buffer.from([0x90,0xec]), Buffer.from(',1\n'),
        Buffer.from([0x8d,0x82]), Buffer.from(',2\n')]));
    assert.deepEqual(await page.locator('#dataframe-container tbody td:nth-child(2)').allTextContents(), ['川','高']);
});


test('読込後の情報は小さい画面でも一列に収まり、キーボードで分析へ移れる', async t => {
    const page = await openCsv(t, 'x,y\n1,2\n2,4\n3,9\n');
    const next = page.locator('#go-to-analysis');
    assert.equal(await next.isVisible(), true);
    assert.deepEqual(await page.locator('#main-file-info dd').allTextContents(), ['test.csv','3','2']);
    for (const width of [1024, 390, 320]) {
        await page.setViewportSize({ width, height: 840 });
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
        const rect = await page.locator('#data-preview-section .collapsible-header').first().boundingBox();
        assert.ok(rect.height >= 44 && rect.height <= 55);
    }
    await next.focus();
    await page.keyboard.press('Enter');
    assert.equal(await page.evaluate(() => document.activeElement.matches('#navigation-section h2')), true);
    await page.click('[data-language-option="en"]');
    assert.equal((await next.innerText()).trim(), 'Choose an analysis');
});

test('先に選んだデモの応答が遅れても、後から選んだファイルを上書きしない', async t => {
    const page = await browser.newPage();
    t.after(() => page.close());
    await page.goto(base);
    const delayed = new Promise(resolve => page.route('**/datasets/iris.csv', resolve));
    await page.click('#load-demo-btn');
    await page.click('[data-demo="iris.csv"]');
    const request = await delayed;
    await upload(page, 'last.csv', Buffer.from('x,y\n1,2\n3,4\n'));
    const completed = page.waitForEvent('requestfinished', req => req.url().endsWith('/iris.csv'));
    await request.fulfill({ contentType: 'text/csv', body: 'old,values\nA,B\n' });
    await completed;
    // Let the response body and any resulting DOM updates settle.
    await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
    assert.equal(await page.locator('#main-file-info dd').first().textContent(), 'last.csv');
    assert.deepEqual(await page.locator('#dataframe-container th').allTextContents(), ['#', 'x', 'y']);
});

test('空の表を選んだときに、分析対象のファイルを誤認させず、修正後に読み直せる', async t => {
    const page = await openCsv(t, 'x,y\n1,2\n3,4\n');
    await page.setViewportSize({ width: 360, height: 770 });
    const input = page.locator('#main-data-file');
    const warning = page.locator('#data-load-error');
    await input.setInputFiles({ name: 'empty.csv', mimeType: 'text/csv', buffer: Buffer.from('x,y\n') });
    await warning.waitFor({ timeout: 3000 });
    assert.match(await warning.innerText(), /2行目/);
    assert.match(await warning.innerText(), /test\.csv/);
    await page.click('[data-language-option="en"]');
    assert.match(await warning.innerText(), /test\.csv/);
    assert.doesNotMatch(await warning.innerText(), /[ぁ-ん]/u);
    await input.setInputFiles({ name: 'empty.csv', mimeType: 'text/csv', buffer: Buffer.from('x,y\n3,6\n') });
    await warning.waitFor({ state: 'hidden' });
    await page.waitForFunction(() => document.querySelector('#main-file-info dd').textContent === 'empty.csv');
    assert.equal(await input.inputValue(), '');
});

test('表の貼り付けは確認してから読み込み、失敗時は編集中の表も前のデータも保つ', async t => {
    const p = await openCsv(t, 'x,y\n1,2\n3,4');
    await p.setViewportSize({ width: 320, height: 790 });
    const toggle = p.locator('[aria-controls="paste-data"]');
    assert.equal(await toggle.count(), 1);
    await toggle.press('Enter');
    const box = p.locator('#paste-table');
    await box.fill('grp\tx\ty\tcode');
    await p.locator('[aria-controls="main-upload-area"]').press('Space');
    assert.equal(await box.isVisible(), false);
    await toggle.press('Enter');
    assert.equal(await box.inputValue(), 'grp\tx\ty\tcode');
    await p.click('#import-table');
    await p.locator('#data-load-error').waitFor();
    assert.match(await p.innerText('#data-load-error'), /test.csv/);
    assert.match(await box.inputValue(), /grp/);
    await box.fill('grp\tx\ty\tcode\nA\t1\t\t01\nB\t2\t20\t1\nA\t3\t30\t01\nB\t4\t40\t1');
    assert.match(await p.innerText('#main-file-info'), /test.csv/);
    await p.click('#import-table');
    await p.locator('#data-load-error').waitFor({state: 'hidden'});
    await checkImportedRows(p);
    assert.equal(await box.inputValue(), '');
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
    await toggle.press('Enter');
    await box.fill('x,y\n1,3\n2,4');
    await p.click('#import-table');
    await box.waitFor({state: 'hidden'});
    assert.deepEqual(await p.locator('#dataframe-container th').allTextContents(), ['#', 'x', 'y']);
});

test('ファイルと表、表示言語は左右キーで切り替え、下書きを残す', async t => {
    const p = await openCsv(t, 'x,y\n1,2\n3,4');
    for (const width of [320,390,1280]) {
        await p.setViewportSize({ width, height: 844 });
        await p.locator('#file-tab').press('ArrowRight');
        assert.equal(await p.getAttribute('#table-tab', 'aria-selected'), 'true');
        assert.equal(await p.isVisible('#main-upload-area'), false);
        await p.fill('#paste-table', 'a,b\n1,2');
        await p.locator('[data-language-option=ja]').press('ArrowRight');
        assert.equal(await p.getAttribute('[data-language-option=en]', 'aria-checked'), 'true');
        assert.equal(await p.innerText('#table-tab'), 'Enter table');
        assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), width);
        await p.locator('[data-language-option=en]').press('Home');
        await p.locator('#table-tab').press('ArrowLeft');
        assert.equal(await p.isVisible('#main-upload-area'), true);
        assert.equal(await p.inputValue('#paste-table'), 'a,b\n1,2');
    }
});
