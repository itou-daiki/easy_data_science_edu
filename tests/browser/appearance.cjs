const {test, before, after} = require('node:test');
const assert = require('node:assert/strict');
const {chromium} = require('playwright');
const base = process.env.APP_URL || 'http://127.0.0.1:8766/';
const toggle = '[data-dit-theme-toggle]';
let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => browser?.close());

async function open(t, storage = true) {
    const context = await browser.newContext({ colorScheme: 'dark', reducedMotion: 'reduce' });
    t.after(() => context.close());
    if (!storage) await context.addInitScript(() => Object.defineProperty(window, 'localStorage', {
        get() { throw new DOMException('Denied', 'SecurityError'); }
    }));
    const page = await context.newPage();
    page.setDefaultTimeout(12000);
    await page.goto(base);
    await page.waitForSelector('#main-upload-btn:enabled');
    return page;
}

test('本体とガイドの両方で制作リンクと明暗を配置し、言語と明暗を引き継ぐ', async t => {
    const p = await open(t);
    const json = p.locator('[data-analysis=prediction_mode] svg text');
    assert.ok(await json.evaluate(label => getComputedStyle(label).fill === getComputedStyle(document.body).backgroundColor));
    const guide = await p.context().newPage();
    await guide.goto(base + 'manual.html');
    for (const page of [p, guide]) {
        assert.equal(await page.locator('[data-dit-logo]').count(), 1);
        assert.equal(await page.locator('header [data-dit-logo] img[alt="Dit-Lab."]').count(), 1);
        assert.equal(await page.locator(toggle).count(), 1);
        assert.deepEqual(await page.locator('[data-dit-credit]').allTextContents(),
            Array(2).fill('Created by Dit-Lab,(Daiki ITO)'));
        for (const part of ['header', 'footer']) {
            assert.equal(await page.getAttribute(part + ' [data-dit-credit="'+part+'"]', 'href'), 'https://dit-lab.jp/profile/');
        }
        for (const width of [1280, 390, 320]) {
            await page.setViewportSize({width, height: 844});
            const bounds = await page.locator(toggle).boundingBox();
            assert.equal(bounds.width, 44);
            assert.equal(bounds.height, 44);
            const bar = await page.locator('.app-bar').boundingBox();
            const title = await page.locator('.hero-title').boundingBox();
            const credit = await page.locator('header [data-dit-credit]').boundingBox();
            assert.ok(bounds.y < 30 && Math.abs(bounds.x + bounds.width - (bar.x + bar.width)) < 2);
            assert.ok(credit.y >= title.y + title.height - 1 && credit.x + credit.width < bounds.x);
            assert.ok(credit.height <= 19);
            assert.ok((await page.locator('.language-option').first().boundingBox()).width >= 44);
            assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
            assert.ok(await page.locator(toggle).evaluate(btn => {
                const b = btn.getBoundingClientRect();
                return document.elementFromPoint(b.x+22, b.y+22) === btn;
            }));
        }
    }
    await p.locator('[data-language-option=ja]').press('ArrowRight');
    await guide.waitForSelector('html[lang=en]');
    await guide.waitForSelector('[data-dit-theme-toggle][aria-label="Dark mode"]');
    await p.locator(toggle).press('Space');
    await guide.waitForSelector('html[data-theme=light]');
    await p.reload();
    assert.equal(await p.getAttribute(toggle, 'aria-pressed'), 'false');
    await guide.locator(toggle).press('Enter');
    await p.waitForSelector('html[data-theme=dark]');
    for (const page of [p, guide]) {
        await page.emulateMedia({media:'print'});
        const chrome = page.locator('[data-dit-credit]:visible, [data-dit-logo]:visible, [data-dit-theme-toggle]:visible');
        assert.equal(await chrome.count(), 0);
    }
});

test('保存を拒否した環境ではOSに追従し、手動で切り替えた後はその選択を維持する', async t => {
    const p = await open(t, false);
    assert.equal(await p.getAttribute('html', 'data-theme'), 'dark');
    await p.emulateMedia({colorScheme:'light'});
    await p.waitForSelector('html[data-theme=light]');
    await p.click(toggle);
    await p.emulateMedia({colorScheme:'dark'});
    await p.emulateMedia({colorScheme:'light'});
    await p.waitForTimeout(100);
    assert.equal(await p.getAttribute(toggle, 'aria-pressed'), 'true');
    await p.reload();
    assert.equal(await p.getAttribute('html', 'data-theme'), 'light');
});

test('表示を変えても最終テストの行・残差・拡大範囲・予測入力を維持する', async t => {
    const p = await open(t);
    await p.click('#load-demo-btn');
    await p.click('[data-demo="regression_demo.csv"]');
    await p.waitForSelector('#go-to-analysis');
    await p.click('[data-analysis="regression"]');
    await p.selectOption('#target-select', '価格（万円）');
    await p.click('#btn-compare');
    await p.click('#btn-reveal-holdout');
    const plot = p.locator('#actual-vs-pred-plot');
    await plot.locator('.main-svg').first().waitFor();
    await p.fill('#pred-0', '58');
    await plot.evaluate(async el => { await Plotly.relayout(el, {'xaxis.range': [2000, 4000]}); });
    const readPlot = () => plot.evaluate(el => ({
        range: el.layout.xaxis.range, rows: el.data[0].customdata, x: el.data[0].x, y: el.data[0].y,
        markers: el.data[0].marker.symbol, background: el.layout.plot_bgcolor,
        ink: el.layout.font.color, dots: el.data[0].marker.color
    }));
    const {background, ink, dots, ...original} = await readPlot();
    const results = await p.innerText('.case-host');
    await p.locator(toggle).press('Space');
    const {background: light, ink: text, dots: points, ...updated} = await readPlot();
    assert.notEqual(background, light);
    assert.notEqual(ink, text);
    assert.notDeepEqual(dots, points);
    assert.deepEqual(updated, original);
    await p.locator(toggle).press('Enter');
    assert.deepEqual(await readPlot(), {...original, background, ink, dots});
    assert.equal(await p.innerText('.case-host'), results);
    assert.equal(await p.inputValue('#pred-0'), '58');
    assert.equal(await p.locator('#btn-reveal-holdout:visible').count(), 0);
});
