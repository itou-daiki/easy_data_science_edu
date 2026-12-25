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
