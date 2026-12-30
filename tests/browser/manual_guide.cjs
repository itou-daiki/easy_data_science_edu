const { test } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

test('住宅と解約の実習を狭い画面でも切り替え、日英で答えを確認できる', async t => {
    const browser = await chromium.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ viewport: { width: 320, height: 750 } });
    const errors = [];
    page.on('pageerror', error => errors.push(error.message));
    await page.goto(new URL('manual.html', process.env.APP_URL || 'http://127.0.0.1:8766/').href);
    for (const language of ['ja', 'en', 'ja']) {
        await page.click('[data-language-option="' + language + '"]');
        await page.waitForSelector('html[lang="' + language + '"]');
        assert.match(await page.innerText('#housing h2'), language === 'ja' ? /住宅価格/ : /house prices/);
        for (const section of ['#housing', '#churn']) {
            const route = await page.innerText(section);
            assert.match(route, language === 'ja' ? /分析を選ぶ/ : /Choose an analysis/);
            assert.match(route, /Step 1/);
            assert.match(route, language === 'ja' ? /自動|すでに/ : /automatically|already/);
            assert.match(route, language === 'ja' ? /右端/ : /far right/);
        }
        assert.equal(await page.locator('#housing .lab-hero figure').isVisible(), true);
        assert.equal(await page.locator('.lab-shot:visible').count(), 4);
        await page.locator('.lab-shot:visible').first().click();
        const zoom = page.getByRole('dialog');
        assert.equal(await zoom.isVisible(), true);
        const width = await zoom.locator('img').evaluate(async img => {
            await img.decode();
            return img.naturalWidth;
        });
        assert.ok(width > 450);
        await page.keyboard.press('Escape');
        assert.equal(await zoom.isVisible(), false);
        assert.match(await page.textContent('#housing'), /107\.3566/);
        assert.deepEqual(await page.locator('#housing details dd').allTextContents(), ['82', '20', '10', '3', '5', '3']);
        assert.match(await page.textContent('#housing'), /3410\.3208/);
        assert.match(await page.textContent('#housing'), /3416\.6288/);
        assert.match(await page.textContent('#housing'), language === 'ja' ? /テスト結果は確定前/ : /test scores describe the earlier model/);
        assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
        assert.deepEqual(await page.evaluate(() =>
            [...document.querySelectorAll('a[href^="#"]')].filter(a => !document.querySelector(a.hash)).map(a => a.hash)
        ), []);
        await page.click('.contents > summary');
        await page.click('.contents a[href="#churn"]');
        assert.equal(await page.locator('.contents').evaluate(el => el.open), false);
        assert.deepEqual(await page.locator('#churn tbody td').allTextContents(), ['31', '11', '13', '5']);
        assert.match(await page.textContent('#churn details'), /28[%％]/);
    }
    assert.deepEqual(errors, []);
});
