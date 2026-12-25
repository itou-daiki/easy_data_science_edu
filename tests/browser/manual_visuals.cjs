const { test } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

async function manual(t, hash, width = 375) {
    const browser = await chromium.launch();
    const errors = [];
    t.after(async () => {
        await browser.close();
        assert.deepEqual(errors, []);
    });
    const p = await browser.newPage({ viewport: { width, height: 800 }, locale: 'ja-JP' });
    p.setDefaultTimeout(3500);
    p.on('pageerror', (e) => errors.push(e.message));
    p.on('response', (r) => {
        if (r.status() >= 400 && r.url().startsWith(p.url().split('manual.html')[0])) errors.push(r.url());
    });
    await p.goto(new URL('manual.html#' + hash, process.env.APP_URL || 'http://127.0.0.1:8766/').href);
    return p;
}

async function choose(scope, text, pattern) {
    const button = scope.getByRole('button', { name: text, exact: true });
    await button.click();
    assert.equal(await button.getAttribute('aria-pressed'), 'true');
    assert.match(await scope.getByRole('status').innerText(), pattern);
}

test('住宅150件の分け方を見比べ、選んだ段階を保ったまま英語でも読める', async (t) => {
    const p = await manual(t, 'housing', 320);
    const panel = p.locator('#housing .lab-hero figure');
    await choose(panel, '最終テスト', /150 × 30% ＝ 45/);
    await p.locator('[data-language-option=en]').click();
    assert.match(await panel.getByRole('status').innerText(), /45 homes/);
    await choose(panel, 'Compare', /105/);
    await p.locator('[data-language-option=ja]').click();
    await choose(panel, '全体', /105.*45/);
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), 320);
});

test('実習の入口、5分割、予測のずれ、見逃しと的中を図で確かめる', async (t) => {
    const p = await manual(t, 'housing');
    const lab = p.locator('#housing');
    for (const id of ['housing', 'churn']) {
        const route = p.locator('#' + id + ' .route-pictures');
        assert.equal(await route.locator('img').count(), 2);
        for (const img of await route.locator('img').all()) await img.evaluate((el) => el.decode());
    }
    await lab.locator('summary').first().click();
    await choose(lab.locator('.fold-demo'), '５回目', /E.*21件/);
    await choose(lab.locator('.error-demo'), '2,900', /100万円/);
    await choose(lab.locator('.error-demo'), '3,000', /0万円/);
    await choose(lab.locator('.error-demo'), '3,100', /100万円/);
    await choose(p.locator('#churn .lab-hero figure'), '解約', /３人/);
    const matrix = p.locator('#churn .matrix');
    await matrix.getByRole('button', { name: '13' }).click();
    assert.match(await p.locator('#churn .cell-readout').innerText(), /見逃し.*13人/);
    await matrix.getByRole('button', { name: '5', exact: true }).click();
    assert.match(await p.locator('#churn .cell-readout').innerText(), /5.*18.*28%/);
    await p.locator('[data-language-option=en]').click();
    assert.match(await p.locator('#churn .cell-readout').innerText(), /Recall/);
});

test('図からガイドへ移り、表とグラフの数字を確かめ、準備の進み具合を保存せず確認する', async (t) => {
    const p = await manual(t, 'overview', 320);
    const map = p.locator('#overview nav');
    assert.equal(await map.getByRole('link').count(), 9);
    await map.getByRole('link', { name: /価格/ }).click();
    assert.equal(new URL(p.url()).hash, '#regression');
    await p.locator('#regression').getByRole('link', { name: '図から選び直す' }).click();
    assert.equal(new URL(p.url()).hash, '#overview');
    await choose(p.locator('#eda'), '件数で見る', /52件/);
    await choose(p.locator('#eda'), '割合で見る', /34.7%/);
    await choose(p.locator('#classification'), '全員を継続と予測', /70%.*18人/s);
    await choose(p.locator('#classification'), 'K近傍法', /60%.*13人/s);
    await choose(p.locator('#workflow'), '時系列', /過去.*未来/);
    await p.locator('#trouble summary').first().click();
    assert.match(await p.innerText('#trouble'), /拡張子/);
    const boxes = p.locator('#checklist').getByRole('checkbox');
    assert.equal(await boxes.count(), 10);
    await boxes.nth(1).check();
    await p.locator('[data-language-option=en]').click();
    assert.equal(await boxes.nth(1).isChecked(), true);
    assert.match(await p.innerText('#checklist'), /1 \/ 10/);
    assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), 320);
    await p.reload();
    assert.equal(await boxes.nth(1).isChecked(), false);
});

test('実習で予測価格の図と結果の強調枠が収まり、縦横の見出しが読める', async (t) => {
    const p = await manual(t, 'housing', 1200);
    for (const width of [1200, 768, 320]) {
        await p.setViewportSize({ width, height: 820 });
        const error = p.locator('#housing .error-demo');
        assert.ok((await error.boundingBox()).width >= 255);
        assert.ok(await error.evaluate((e) => e.scrollWidth <= e.clientWidth));
        for (const id of ['housing', 'churn']) {
            await p.locator('#' + id + ' .result-hint').click();
            const view = p.locator('.shot-view');
            await view.locator('img').evaluate((img) => img.decode());
            const bounds = await view.boundingBox(),
                rect = await view.locator('i').boundingBox();
            assert.ok(rect.x > bounds.x + 4 && rect.x + rect.width < bounds.x + bounds.width - 4);
            const img = await view.locator('img').boundingBox();
            // Leftmost and rightmost digits of 107.3566, and the center of the missed cases cell.
            for (const x of id === 'housing' ? [0.178, 0.308] : [0.323]) {
                const pos = img.x + x * img.width;
                assert.ok(rect.x < pos && pos < rect.x + rect.width);
            }
            await p.keyboard.press('Escape');
        }
    }
});

test('追加の住宅を予測する６項目と実行ボタンを拡大して確かめられる', async (t) => {
    const page = await manual(t, 'housing', 320);
    const example = page.locator('#housing details').filter({ hasText: 'もう1軒' });
    await example.locator('summary').click();
    const shot = example.getByRole('button', { name: /predict_model/ });
    await shot.click();
    const dialog = page.getByRole('dialog');
    await dialog.locator('img').evaluate((el) => el.decode());
    assert.equal(await dialog.isVisible(), true);
    await page.keyboard.press('Escape');
    await page.locator('[data-language-option=en]').click();
    const photo = page.locator('#housing details[open] .lab-shot:visible img');
    assert.match(await photo.getAttribute('src'), /r-input-en/);
    assert.deepEqual(await page.locator('#housing details dd').allTextContents(), [
        '82',
        '20',
        '10',
        '3',
        '5',
        '3',
    ]);
});
