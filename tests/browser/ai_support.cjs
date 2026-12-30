const { test, before, after } = require('node:test');
const assert = require('node:assert/strict');
const { chromium } = require('playwright');
const { readFile } = require('node:fs/promises');
const base = process.env.APP_URL || 'http://127.0.0.1:8766/';
let browser;
before(async () => { browser = await chromium.launch(); });
after(async () => { await browser?.close(); });

async function openApp(t, { width = 1280, hosted = false } = {}) {
    const page = await browser.newPage({ viewport: { width, height: 880 } });
    page.setDefaultTimeout(12000);
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    t.after(async () => { await page.close(); assert.deepEqual(errors, []); });
    // 模擬ホストでも、リポジトリのファイルだけをローカルサーバーから返す。
    if (hosted) await page.route('https://demo.invalid/**', async route => {
        const url = new URL(route.request().url());
        await route.fulfill({ response: await page.request.get(new URL(url.pathname + url.search, base).href) });
    });
    await page.route('https://chatgpt.com/**', route => route.abort());
    await page.route('https://generativelanguage.googleapis.com/**', route => route.abort());
    await page.addInitScript(() => {
        window.open = url => { window.openedURL = url; return {}; };
        Object.defineProperty(navigator, 'clipboard', { value: { writeText: async text => { window.copied = text; } } });
    });
    await page.goto(hosted ? 'https://demo.invalid/' : base);
    await page.waitForSelector('#main-upload-btn:enabled');
    return page;
}

async function data(p, task = 'eda') {
    const rows = Array.from({ length: 16 }, (_, i) => ['S' + (100 + i), '架空' + i, 20 + i, 70 - i].join(','));
    await p.setInputFiles('#main-data-file', {
        name: 'demo.csv', mimeType: 'text/csv', buffer: Buffer.from(['生徒ID,氏名,x,y', ...rows].join('\n'))
    });
    await p.waitForSelector('#dataframe-container table', {state: 'attached'});
    await p.click('.feature-card[data-analysis="' + task + '"]');
    await p.click('#ai-assist-toggle');
}

test('ロゴを設定し、授業用ページにはキー入力を出さず、AI用の依頼をコピー・引継ぎできる', async t => {
    const p = await openApp(t, { hosted: true });
    assert.match(await p.locator('.app-brand').evaluate(el => getComputedStyle(el, '::before').backgroundImage), /favicon\.svg/);
    assert.equal(await p.locator('#ai-config-section').isVisible(), false);
    // 公開版では設定行が非表示でも、ヘッダーと最初の操作の間に余白を残す。
    const gap = await p.evaluate(() =>
        document.querySelector('.suite-step-row').getBoundingClientRect().top -
        document.querySelector('.app-bar').getBoundingClientRect().bottom);
    assert.ok(gap >= 12);
    await data(p);
    assert.equal(await p.isVisible('#ai-generate-interpretation-btn'), false);
    await p.click('.ai-context-settings summary');
    await p.selectOption('#ai-explanation-level', 'simple');
    await p.click('#ai-preview-context-btn');
    const context = JSON.parse(await p.innerText('#ai-context-preview-json'));
    assert.equal(context.preview, undefined);
    assert.equal(context.explanationLevel, 'simple');
    assert.deepEqual(context.resultSummary.strongestCorrelation, {first:'x',second:'y',value:-1,n:16,method:'Pearson'});
    await p.click('#ai-copy-context-btn');
    const text = await p.evaluate(() => window.copied);
    assert.deepEqual(JSON.parse(text.slice(text.lastIndexOf('\n{'))).analysisContext, context);
    assert.ok(!await p.evaluate(() => window.openedURL));
    await p.click('#ai-open-chatgpt-btn');
    const link = new URL(await p.evaluate(() => window.openedURL));
    assert.equal(link.origin, 'https://chatgpt.com');
    assert.match(link.searchParams.get('q'), /高校生/);
    assert.doesNotMatch(link.searchParams.get('q'), /S10\d|架空/);
});

test('マスク済み先頭行・CSVと英語表示、狭い画面でもすべてのボタンを操作できる', async t => {
    const p = await openApp(t, { width: 375 });
    await data(p);
    await p.click('.ai-context-settings summary');
    await p.check('#ai-include-raw-preview');
    await p.click('#ai-preview-context-btn');
    const context = JSON.parse(await p.innerText('#ai-context-preview-json'));
    assert.equal(context.preview.length, 10);
    assert.doesNotMatch(JSON.stringify(context), /S10\d|架空/);
    assert.equal(context.preview[0].x, 20);
    assert.equal(await p.isEnabled('#ai-open-chatgpt-btn'), false);
    await p.check('.ai-assist-send-confirm');
    await p.click('#ai-open-chatgpt-btn');
    const prompt = new URL(await p.evaluate(() => window.openedURL)).searchParams.get('q');
    const handoff = JSON.parse(prompt.slice(prompt.lastIndexOf('\n{'))).analysisContext;
    assert.equal(handoff.preview.length, 5);
    await p.selectOption('#ai-preview-target','chatgpt');
    assert.deepEqual(JSON.parse(await p.innerText('#ai-context-preview-json')), handoff);
    const [download] = await Promise.all([p.waitForEvent('download'), p.click('#ai-download-masked-csv-btn')]);
    const csv = await readFile(await download.path(), 'utf8');
    assert.equal(csv.trim().split(/\r?\n/).length, 17);
    assert.doesNotMatch(csv, /S10\d|架空/);
    assert.match(csv, /35,55/);
    await p.keyboard.press('Escape');
    await p.click('[data-language-option="en"]');
    await p.click('#ai-assist-toggle');
    assert.match(await p.innerText('#ai-open-chatgpt-btn'), /ChatGPT/);
    assert.match(await p.innerText('#ai-copy-context-btn'), /Copy/);
    assert.ok(await p.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
});

test('接続設定は成人の確認後だけ有効。模擬リクエストを中止でき、再読込でキーを破棄する', async t => {
    const p = await openApp(t);
    assert.equal(await p.isVisible('#ai-config-toggle'), true);
    await p.click('#ai-config-toggle');
    assert.equal(await p.isEnabled('#gemini-api-key-input'), false);
    await p.check('#gemini-eligibility-confirm');
    await p.fill('#gemini-api-key-input', 'not-a-real-key');
    await p.click('#save-gemini-key-btn');
    assert.equal(await p.inputValue('#gemini-api-key-input'), '');
    assert.equal(await p.evaluate(() => JSON.stringify([localStorage, sessionStorage]).includes('not-a-real-key')), false);
    await p.click('#ai-config-toggle');
    await data(p);
    assert.equal(await p.isEnabled('#ai-generate-interpretation-btn'), false);
    await p.check('.ai-assist-send-confirm');
    await p.evaluate(() => {
        window.fetch = (_, opts) => new Promise((resolve, reject) => {
            window.body = JSON.parse(opts.body);
            opts.signal.addEventListener('abort', () => reject(new DOMException('Stopped','AbortError')));
        });
    });
    await p.click('#ai-generate-interpretation-btn');
    await p.waitForFunction(() => window.body);
    assert.equal(await p.evaluate(() => window.body.store), false);
    assert.doesNotMatch(await p.evaluate(() => JSON.stringify(window.body)), /S10\d|架空/);
    await p.click('#ai-cancel-request-btn');
    assert.match(await p.innerText('#ai-assist-output'), /中止/);
    assert.equal(await p.isEnabled('#ai-generate-interpretation-btn'), true);
    await p.reload();
    await p.waitForSelector('#ai-config-toggle');
    assert.match(await p.innerText('#ai-status-badge'), /未設定/);
});

for (const task of ['classification', 'regression']) {
    test(task + ' のAI用データは比較表を含み、最終テストの結果は開示後だけ含む', async t => {
        const p = await openApp(t, { width: 1380, hosted: true });
        await p.click('#load-demo-btn');
        await p.click(`[data-demo="${task}_demo.csv"]`);
        await p.waitForSelector('#dataframe-container table', {state:'attached'});
        await p.click(`[data-analysis="${task}"]`);
        await p.selectOption('#target-select', {label: task === 'classification' ? '解約' : '価格（万円）'});
        await p.click('#btn-compare');
        await p.waitForSelector('#btn-reveal-holdout');
        const context = async () => {
            if (await p.getAttribute('#ai-assist-toggle', 'aria-expanded') === 'false') await p.click('#ai-assist-toggle');
            await p.click('#ai-copy-context-btn');
            const text = await p.evaluate(() => window.copied);
            return JSON.parse(text.slice(text.lastIndexOf('\n{'))).analysisContext;
        };
        const before = await context();
        assert.equal(before.resultSummary.holdoutStatus, '未開封');
        assert.match(await p.innerText('#ai-result-summary'), /未開封/);
        assert.equal(before.resultSummary.splitStrategy, 'random');
        assert.equal(before.dataStructure.rowCount, before.resultSummary.trainingPartitionRows);
        assert.equal(before.resultSummary.baseline, undefined);
        assert.ok(before.dataStructure.rowCount < (task === 'classification' ? 200 : 150));
        assert.equal(before.resultSummary.comparison.length, await p.locator('#comparison-results .btn-detail').count());
        assert.equal(before.resultSummary.comparison[0].mean,
            +(before.resultSummary.cvF1Mean ?? before.resultSummary.cvR2Mean).toFixed(4));
        assert.doesNotMatch(JSON.stringify(before), /"(confusionMatrix|accuracy|macroF1|mae|rmse|testR2)":/);
        await p.click('.ai-context-settings summary');
        await p.check('#ai-include-raw-preview');
        await p.click('#btn-reveal-holdout');
        assert.match(await p.innerText('#ai-result-summary'), task === 'classification'
            ? /70% → 60%/ : /811\.9843 → 107\.3566万円/);
        const after = await context();
        assert.equal(after.preview, undefined);
        assert.equal(after.resultSummary.holdoutStatus, '開示済み');
        assert.match(await p.innerText('#ai-result-summary'), /最終テスト\s+(Macro F1|R²) = /);
        if (task === 'classification') {
            const { confusionMatrix, testRows, accuracy } = after.resultSummary;
            assert.equal(String(after.resultSummary.positiveClass), await p.inputValue('#positive-class-select'));
            assert.ok(after.resultSummary.baseline.accuracy >= 0);
            assert.equal(confusionMatrix.flat().reduce((a,b) => a + b, 0), testRows);
            assert.equal(confusionMatrix.reduce((a,row,i) => a + row[i],0) / testRows, accuracy);
        } else assert.ok(after.resultSummary.mae > 0 && after.resultSummary.rmse > 0);
    });
}

test('Geminiの模擬応答、追加質問、コピー、会話消去が機能する', async t => {
    const p = await openApp(t);
    await p.click('#ai-config-toggle');
    await p.check('#gemini-eligibility-confirm');
    await p.fill('#gemini-api-key-input', 'not-a-real-key');
    await p.click('#save-gemini-key-btn');
    await p.click('#ai-config-toggle');
    await data(p);
    await p.check('.ai-assist-send-confirm');
    await p.evaluate(() => {
        window.sent = [];
        window.fetch = (_, opts) => {
            window.sent.push(JSON.parse(JSON.parse(opts.body).input));
            return Promise.resolve(Response.json({
                status: 'completed', output_text: JSON.stringify({
                    answer: '模擬回答', evidence: ['架空の根拠'], caveats: ['架空の注意点'], next_action: '結果表を確認'
                })
            }));
        };
    });
    for (const title of ['高校生向け','次の分析']) {
        await p.getByRole('button', {name: title, exact:true}).click();
        await p.click('#ai-chat-send-btn');
        await p.waitForFunction(() => !document.querySelector('#ai-copy-interpretation-btn').disabled);
    }
    assert.equal(await p.evaluate(() => window.sent[1].conversationHistory.length), 2);
    assert.match(await p.innerText('#ai-assist-output'), /模擬回答/);
    await p.click('#ai-copy-interpretation-btn');
    assert.match(await p.evaluate(() => window.copied), /模擬回答/);
    await p.click('#ai-clear-conversation-btn');
    assert.doesNotMatch(await p.innerText('#ai-assist-output'), /模擬回答/);
    assert.equal(await p.isEnabled('#ai-chat-send-btn'), false);
});

test('長い依頼はChatGPTのURLに入れずコピーし、タブを開けない場合にも案内する', async t => {
    const p = await openApp(t, {hosted: true});
    // Even the five-row handoff exceeds the 48,000-character URL limit after encoding.
    const names = Array.from({length:32}, (_,i) => '測定値' + i);
    const rows = Array.from({length:13}, (_,i) => names.map((_,j)=>(i+j)%5 ? '記入例'.repeat(18) : '回答'.repeat(20)));
    await p.setInputFiles('#main-data-file', {name:'text.csv', mimeType:'text/csv',
        buffer:Buffer.from([['x','y',...names], ...rows.map((r,i)=>[i,i+1,...r])].map(r=>r.join(',')).join('\n'))});
    await p.waitForSelector('#dataframe-container table',{state:'attached'});
    await p.click('[data-analysis="eda"]');
    await p.click('#ai-assist-toggle');
    await p.click('.ai-context-settings summary');
    await p.check('#ai-include-raw-preview');
    await p.check('.ai-assist-send-confirm');
    await p.evaluate(() => { window.open = url => { window.openedURL = url; return null; }; });
    await p.click('#ai-open-chatgpt-btn');
    assert.equal(await p.evaluate(() => window.openedURL), 'https://chatgpt.com/');
    assert.match(await p.innerText('#ai-action-status'), /開けません.*コピーしました/);
    const copied = await p.evaluate(() => window.copied);
    assert.equal(JSON.parse(copied.slice(copied.lastIndexOf('\n{'))).analysisContext.preview.length,5);
});

test('未開示の正解率を断定した模擬回答は表示・コピー・会話履歴に残さない', async t => {
    const p = await openApp(t);
    await p.click('#ai-config-toggle');
    await p.check('#gemini-eligibility-confirm');
    await p.fill('#gemini-api-key-input', 'not-a-real-key');
    await p.click('#save-gemini-key-btn');
    await p.click('#ai-config-toggle');
    await p.click('#load-demo-btn');
    await p.click('[data-demo="classification_demo.csv"]');
    await p.waitForSelector('#dataframe-container table',{state:'attached'});
    await p.click('[data-analysis="classification"]');
    await p.selectOption('#target-select',{label:'解約'});
    await p.click('#btn-compare');
    await p.waitForSelector('#btn-reveal-holdout');
    await p.click('#ai-assist-toggle');
    await p.check('.ai-assist-send-confirm');
    await p.evaluate(() => {
        window.fetch = () => Promise.resolve(Response.json({
            status:'completed', output_text:JSON.stringify({
                answer:'正解率は99.8%です。', evidence:['未開封のテスト'], caveats:['なし'], next_action:'確認'
            })
        }));
    });
    await p.fill('#ai-chat-input','テストの結果は？');
    await p.click('#ai-chat-send-btn');
    await p.locator('#ai-assist-output').filter({hasText:'回答を表示しませんでした'}).waitFor();
    assert.doesNotMatch(await p.innerText('#ai-assist-output'), /99\.8/);
    assert.equal(await p.isEnabled('#ai-copy-interpretation-btn'),false);
    assert.equal(await p.isEnabled('#ai-clear-conversation-btn'),false);
});

test('原データの件数が見え、閉じた後には送信確認も原データも引き継がない', async t => {
    const p = await openApp(t, { width: 390 });
    await data(p);
    await p.click('.ai-context-settings summary');
    await p.check('#ai-include-raw-preview');
    await p.check('.ai-assist-send-confirm');
    await p.click('#ai-assist-close');
    await p.click('#ai-assist-toggle');
    assert.equal(await p.isChecked('#ai-include-raw-preview'), false);
    assert.equal(await p.isChecked('.ai-assist-send-confirm'), false);
    assert.match(await p.innerText('#ai-row-count'), /原データ.*0行/);
    await p.check('#ai-include-raw-preview');
    assert.match(await p.innerText('#ai-row-count'), /ChatGPT.*5行.*コピー.*10行/);
    assert.equal(await p.isDisabled('#ai-open-chatgpt-btn'), true);
    assert.equal(await p.isDisabled('#ai-copy-context-btn'), true);
    assert.equal(await p.evaluate(() => window.openedURL), undefined);
    // WebKit can leave keyboard focus on the page after a pointer click.
    await p.evaluate(() => document.activeElement.blur());
    await p.keyboard.press('Escape');
    assert.equal(await p.isVisible('#ai-assist-panel-body'), false);
    assert.equal(await p.isChecked('#ai-include-raw-preview'), false);
    assert.equal(await p.evaluate(() => document.activeElement.id), 'ai-assist-toggle');
});
