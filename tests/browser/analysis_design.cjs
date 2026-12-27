const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const path = require('node:path');

let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

async function open(t, type, width) {
    const page = await browser.newPage({ viewport: { width, height: 844 } });
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    t.after(async () => {
        if (!page.isClosed()) await page.close();
        assert.deepEqual(errors, []);
    });
    await page.goto(process.env.APP_URL || 'http://127.0.0.1:8766/');
    await page.setInputFiles('#main-data-file', path.resolve(__dirname, '../../datasets/regression_demo.csv'));
    await page.waitForSelector('#go-to-analysis');
    await page.click(`.feature-card[data-analysis="${type}"]`);
    await page.waitForSelector('#analysis-content h2');
    return page;
}

test('EDAの分布と相関が初回から親要素に収まり、タブを戻しても幅が合う', async t => {
    const page = await open(t, 'eda', 390);
    assert.ok(await page.locator('.analysis-illustration svg').isVisible());
    for (const [width, tab] of [[390, 'distribution'], [390, 'correlation'], [1280, 'distribution']]) {
        await page.setViewportSize({ width, height: 844 });
        await page.click(`#eda-tab-${tab}`);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 0);
        await page.waitForFunction(id => {
            const plot = document.getElementById(id);
            return Math.abs(plot.clientWidth - plot.querySelector('.svg-container')?.clientWidth) <= 1;
        }, tab + '-plot', { timeout: 3500 });
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    }
});

test('操作の説明と説明図をキーボードで開閉でき、設定を維持する', async t => {
    const page = await open(t, 'regression', 1280);
    await page.selectOption('#target-select', { label: '価格（万円）' });
    const guide = page.locator('.analysis-intro .beginner-guide');
    assert.equal(await guide.count(), 1);
    assert.ok(!(await guide.locator('.beginner-guide-steps').isVisible()));
    await guide.locator('summary').first().press('Enter');
    assert.ok(await guide.locator('.beginner-guide-steps').isVisible());
    const zoom = page.locator('.analysis-illustration');
    await zoom.press('Enter');
    assert.ok(await page.locator('dialog[open] svg').isVisible());
    await page.keyboard.press('Escape');
    assert.ok(await zoom.evaluate(el => document.activeElement === el));
    assert.ok(await page.isEnabled('#btn-compare'));
});

test('小画面で手順とタブの末尾まで見え、回帰のグラフが縦に並ぶ', async t => {
    for (const type of ['preprocessing', 'image_classification', 'audio_classification', 'video_analysis', 'regression']) {
        const p = await open(t, type, 320);
        const end = p.locator(type === 'preprocessing' ? '.tab-btn' : '.step-indicator .step').last();
        const bounds = await end.boundingBox();
        assert.ok(bounds && bounds.x >= 0 && bounds.x + bounds.width <= 320, type);
        assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), 320, type);
        if (type !== 'regression') {
            await p.close();
            continue;
        }
        await p.selectOption('#target-select', { label: '価格（万円）' });
        await p.click('#btn-compare');
        await p.click('#btn-reveal-holdout');
        await p.waitForSelector('#residual-plot .svg-container');
        // The result view may still be scrolling. Measure both plots in the same frame.
        const plots = await p.evaluate(() => {
            const actual = document.querySelector('#actual-vs-pred-plot').getBoundingClientRect();
            const residual = document.querySelector('#residual-plot').getBoundingClientRect();
            return { gap: residual.top - actual.bottom, width: actual.width };
        });
        assert.ok(plots.gap >= 0 && plots.width >= 240, JSON.stringify(plots));
        assert.equal(await p.evaluate(() => document.documentElement.scrollWidth), 320);
    }
});

test('回帰と分類で入力表は必要なときに開き、特徴量をキーボードでも選べる', async t => {
    for (const type of ['regression', 'classification']) {
        const p = await open(t, type, 1280);
        assert.equal(await p.locator('#data-overview-section table').first().isVisible(), false);
        await p.locator('#data-overview-section summary').first().click();
        assert.ok(await p.locator('#data-overview-section table').first().isVisible());
        await p.locator('#data-overview-section summary').first().click();
        await p.selectOption('#target-select', { label: '部屋数' });
        const checkbox = p.locator('#feature-chips input').first();
        assert.ok(await checkbox.isChecked());
        await checkbox.press('Space');
        assert.equal(await checkbox.isChecked(), false);
        await p.locator('#feature-chips label span').first().click();
        assert.ok(await checkbox.isChecked());
        assert.equal(await p.locator('.step-label').first().innerText(), '設定');
        await p.locator('[data-language-option="en"]').first().click();
        await p.waitForFunction(() => document.querySelector('.step-label').textContent === 'Setup');
        assert.ok(await checkbox.isChecked());
    }
});

test('表の分析とメディアの入口が分かれ、ファイルがなくても手法を選んでデモを開ける', async t => {
    const p = await browser.newPage({ viewport: { width: 390, height: 844 } });
    t.after(() => p.close());
    await p.goto(process.env.APP_URL || 'http://127.0.0.1:8766/');
    const nav = p.locator('#navigation-section');
    assert.match(await nav.innerText(), /デモデータ/);
    assert.match(await nav.innerText(), /CSVは不要/);
    assert.equal(await nav.locator('[data-analysis]').count(), 9);
    assert.equal(await nav.getByRole('button', { name: /回帰モデル比較/ }).count(), 1);
    assert.equal(await nav.getByRole('heading', { name: '表のデータ' }).count(), 1);
    await nav.getByRole('button', { name: /回帰モデル比較/ }).press('Enter');
    await p.waitForSelector('#demo-modal', { timeout: 2500 });
    await p.keyboard.press('Escape');
    assert.equal(await p.evaluate(() => document.activeElement.dataset.analysis), 'regression');
    await nav.getByRole('button', { name: /分類モデル比較/ }).press('Enter');
    assert.equal(await p.locator('.demo-option-btn:visible').first().getAttribute('data-demo'), 'classification_demo.csv');
    assert.equal(await p.locator('[data-demo="regression_demo.csv"]').isVisible(), false);
    await p.keyboard.press('Escape');
    await p.click('#load-demo-btn');
    assert.equal(await p.locator('.demo-option-btn:visible').count(), 6);
    await p.keyboard.press('Escape');
    await nav.getByRole('button', { name: /回帰モデル比較/ }).press('Space');
    assert.equal(await p.locator('.demo-option-btn:visible').count(), 2);
    await p.click('[data-demo="regression_demo.csv"]');
    await p.waitForSelector('#target-select');
    await p.click('.btn-back');
    await nav.getByRole('button', { name: /機械学習入門ガイド/ }).click();
    await p.waitForSelector('#analysis-content .lg-tabs');
});

test('回帰と分類の比較表は、いま詳細を開いているモデルを示す', async t => {
    for (const type of ['regression', 'classification']) {
        const p = await open(t, type, 1280);
        await p.selectOption('#target-select', { label: type === 'regression' ? '価格（万円）' : '部屋数' });
        await p.click('#btn-compare');
        const rows = p.locator('#comparison-results tbody tr');
        await rows.first().waitFor();
        assert.equal(await rows.first().locator('[aria-current="true"]').count(), 1);
        if (type === 'regression') {
            const reading = await p.locator('#comparison-results .guide-finding').innerText();
            assert.match(reading, /線形回帰とLasso回帰.*0\.0000418/);
        }
        await p.setViewportSize({ width: 320, height: 800 });
        const table = p.locator('#comparison-results .table-container');
        assert.ok(await table.evaluate(el => el.scrollWidth <= el.clientWidth));
        assert.ok(await rows.evaluateAll(items => items.every(row => {
            const button = row.querySelector('.btn-detail');
            return !button || button.getBoundingClientRect().right <= window.innerWidth;
        })));
        await rows.nth(1).locator('.btn-detail').click();
        assert.equal(await rows.first().locator('[aria-current="true"]').count(), 0);
        assert.equal(await rows.nth(1).locator('[aria-current="true"]').count(), 1);
        assert.equal(await rows.first().locator('td').first().innerText(), '1');
        await p.close();
    }
});

test('モジュール待機中に戻って別の分析を選んでも、後から前の画面に戻らない', async t => {
    const page = await browser.newPage();
    t.after(() => page.close());
    page.setDefaultTimeout(14000);
    await page.goto(process.env.APP_URL || 'http://127.0.0.1:8766/');
    await page.setInputFiles('#main-data-file', path.resolve(__dirname, '../../datasets/regression_demo.csv'));
    await page.waitForSelector('#go-to-analysis');
    const delayed = new Promise(resolve => page.route(/\/analyses\/eda\.js(\?|$)/, resolve));
    await page.click('[data-analysis="eda"]');
    const request = await delayed;
    await page.click('.btn-back');
    await page.click('[data-analysis="preprocessing"]');
    await page.waitForSelector('#pre-tab-outliers');
    const restored = page.waitForEvent('requestfinished', r => r.url().includes('/analyses/eda.js'));
    await request.continue();
    await restored;
    await page.evaluate(url => import(url).then(() => new Promise(requestAnimationFrame)), request.request().url());
    assert.ok(await page.locator('#pre-tab-outliers').isVisible());
    assert.equal(await page.locator('#eda-tab-distribution').count(), 0);
});
