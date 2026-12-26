const { test } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');

// Synthetic mono PCM test signal. No microphone, recordings, or external data.
function sample(hz) {
    const rate = 16000;
    const buffer = Buffer.alloc(44 + 2 * rate);
    buffer.write('RIFF');
    buffer.writeUInt32LE(buffer.length - 8, 4);
    buffer.write('WAVEfmt ', 8);
    buffer.writeUInt32LE(16, 16);
    buffer.writeUInt16LE(1, 20);
    buffer.writeUInt16LE(1, 22);
    buffer.writeUInt32LE(rate, 24);
    buffer.writeUInt32LE(2 * rate, 28);
    buffer.writeUInt16LE(2, 32);
    buffer.writeUInt16LE(16, 34);
    buffer.write('data', 36);
    buffer.writeUInt32LE(buffer.length - 44, 40);
    for (let i = 0; i < rate; i++) {
        buffer.writeInt16LE(Math.round(2400 * Math.sin(2 * Math.PI * hz * i / rate)), 44 + 2 * i);
    }
    return { name: hz + '.wav', mimeType: 'audio/wav', buffer };
}

test('音声分類で2クラスを学習し、検証結果と新しい音の予測スコアを表示できる', async t => {
    const browser = await chromium.launch();
    t.after(() => browser.close());
    const page = await browser.newPage({ locale: 'ja-JP' });
    page.setDefaultTimeout(30000);
    await page.goto(process.env.APP_URL || 'http://127.0.0.1:8766/');
    await page.click('[data-analysis="audio_classification"]');
    const failure = new Promise((resolve, reject) => {
        page.on('pageerror', reject);
        page.on('dialog', async dialog => {
            reject(new Error(dialog.message()));
            await dialog.dismiss();
        });
    });
    await Promise.race([failure, (async () => {
        for (const [i, name] of ['低い音', '高い音'].entries()) {
            await page.fill('#ac-class-name', name);
            await page.click('#ac-add-class');
            const frequencies = i ? [900, 920, 940, 960, 980] : [200, 220, 240, 260, 280];
            await page.setInputFiles(`.ac-upload-input[data-ci="${i}"]`, frequencies.map(sample));
            await page.locator(`.ac-play-btn[data-ci="${i}"]`).nth(4).waitFor();
        }
        await page.click('#ac-btn-train');
        await page.waitForSelector('#ac-btn-predict');
        const evaluation = await page.innerText('#ac-step3');
        assert.match(evaluation, /検証正解率\s*\d+(\.\d+)?%/);
        assert.match(evaluation, /検証サンプル数\s*2\b/);
        await page.click('#ac-btn-predict');
        await page.setInputFiles('#ac-pred-upload', sample(250));
        await page.waitForSelector('#ac-pred-result canvas');
        assert.match(await page.innerText('#ac-pred-result'), /予測スコア:\s*\d+(\.\d+)?%/);
    })()]);
});
