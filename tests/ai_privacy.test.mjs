import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { __aiTestUtils } from '../js/ai_assistant.js';
import { buildMaskedCsv, MASK_LABEL, preparePrivateContext } from '../js/ai_privacy.js';

// 氏名・連絡先はすべて架空。
const NAMES = ['架空太郎', '見本花子', '試験次郎', '仮名三郎', '例示四葉', '模擬五月', '練習六花', '想定七海', '便宜八雲', '空想九重', '虚構十和', '創作一二'];
const students = NAMES.map((name, i) => ({
    氏名: name, 学籍番号: 1001 + i, メール: `user${i}@example.com`, 電話: `090-0000-${String(1000 + i)}`,
    点数: 60 + i, 組: i % 2 ? 'A組' : 'B組', 感想: i === 11 ? '創作一二さんと勉強した。' : '楽しかった。'
}));
const characteristics = {
    allColumns: Object.keys(students[0]), numericColumns: ['学籍番号', '点数'],
    categoricalColumns: ['氏名', '組'], textColumns: ['メール', '電話', '感想']
};
const make = (data, chars, resultSummary = {}, notes = []) =>
    ({...__aiTestUtils.createSourceContext({ data, characteristics: chars, method: '分類モデル比較 (AutoML) - 決定木', resultSummary, notes }), preview: data.slice(0, 10) });
const columnsOf = rows => Object.fromEntries(['numericColumns', 'categoricalColumns', 'textColumns'].map(key => [key, key === 'categoricalColumns' ? Object.keys(rows[0]) : []]));
const maskedOf = rows => preparePrivateContext(make(rows, columnsOf(rows)), rows).maskedColumns;
const column = (name, values) => values.map(value => ({ [name]: value }));

test('構造を保ち、入力を変えず、全行の生の値を残さない', () => {
    const context = make(students, characteristics, { target: '組', accuracy: 0.8123, trainRows: 1001 });
    const before = JSON.stringify([context, students]);
    const safe = preparePrivateContext(context, students);
    const output = JSON.stringify(safe);

    assert.equal(JSON.stringify([context, students]), before);
    assert.deepEqual(Object.keys(safe).sort(), [...Object.keys(context), 'maskedColumns'].sort());
    assert.deepEqual(safe.maskedColumns.sort(), ['メール', '学籍番号', '氏名', '電話'].sort());
    assert.equal(safe.preview.length, 10);
    assert.equal(safe.preview[0].氏名, MASK_LABEL);
    assert.equal(safe.preview[0].点数, 60);
    for (const name of NAMES) assert.ok(!output.includes(name), name);
    assert.doesNotMatch(output, /@example|090-0000/);
    assert.deepEqual(safe.dataStructure, context.dataStructure);
    assert.deepEqual(safe.resultSummary, { target: '組', accuracy: 0.8123, trainRows: 1001 });
});

test('伏せた列の統計値だけを除き、通常列の統計は保つ', () => {
    const context = make(students, characteristics);
    const safe = preparePrivateContext(context, students);
    assert.deepEqual(safe.summaryStatistics[0], { column: '学籍番号', count: 12, missing: 0 });
    assert.deepEqual(safe.summaryStatistics[1], context.summaryStatistics[1]);
});

test('氏名が分類ラベルでも、結果・注意文・特徴量名で同じ仮名になり指標は変わらない', () => {
    const rows = Array.from({ length: 30 }, (_, i) => ({ 生徒氏名: ['林', '架空太郎', '見本花子'][i % 3], 点数: i }));
    const metrics = { accuracy: 0.9, macroF1: 0.85, auc: null, logLoss: 0.31, cvF1Mean: 0.8, trainRows: 24, testRows: 6 };
    const safe = preparePrivateContext(make(rows, { numericColumns: ['点数'], categoricalColumns: ['生徒氏名'] }, {
        target: '生徒氏名', selectedModel: '決定木', classes: ['林', '架空太郎', '見本花子'],
        features: ['点数', '生徒氏名=林', '生徒氏名=架空太郎'], ...metrics
    }, ['クラス不均衡: 最多クラス「林」が33.3%を占めています。', '除去: 生徒氏名=林, 生徒氏名=見本花子 を除去しています。30行です。']), rows);

    assert.deepEqual(safe.resultSummary.classes, ['匿名ラベル1', '匿名ラベル2', '匿名ラベル3']);
    assert.deepEqual(safe.resultSummary.features, ['点数', '生徒氏名=匿名ラベル1', '生徒氏名=匿名ラベル2']);
    assert.deepEqual(safe.notes, [
        'クラス不均衡: 最多クラス「匿名ラベル1」が33.3%を占めています。',
        '除去: 生徒氏名=匿名ラベル1, 生徒氏名=匿名ラベル3 を除去しています。30行です。'
    ]);
    assert.equal(safe.resultSummary.selectedModel, '決定木');
    assert.equal(safe.method, '分類モデル比較 (AutoML) - 決定木');
    for (const [key, value] of Object.entries(metrics)) assert.equal(safe.resultSummary[key], value);
});

test('数値IDが目的変数でも、ラベルだけを替えて同じ数字の件数は保つ', () => {
    const rows = Array.from({ length: 20 }, (_, i) => ({ 生徒ID: 1001 + (i % 2), 点数: i }));
    const safe = preparePrivateContext(make(rows, { numericColumns: ['生徒ID', '点数'] },
        { target: '生徒ID', classes: [1001, 1002], trainRows: 1001 },
        ['最少クラス「1002」は10件です。', '1001行あります。']), rows);
    assert.deepEqual(safe.resultSummary.classes, ['匿名ラベル1', '匿名ラベル2']);
    assert.equal(safe.resultSummary.trainRows, 1001);
    assert.deepEqual(safe.notes, ['最少クラス「匿名ラベル2」は10件です。', '1001行あります。']);
});

test('通常の分類ラベル・0/1・モデル名は変えない', () => {
    const rows = Array.from({ length: 20 }, (_, i) => ({ id: i, 解約: i % 2 }));
    const summary = { target: '解約', selectedModel: 'K近傍法', classes: ['0', '1'], accuracy: 1 };
    const notes = ['最多クラス「1」が50.0%を占めています。'];
    const safe = preparePrivateContext(make(rows, columnsOf(rows), summary, notes), rows);
    assert.deepEqual(safe.maskedColumns, ['id']);
    assert.deepEqual(safe.resultSummary, summary);
    assert.deepEqual(safe.notes, notes);
});

test('日英の列名から候補を検出する', () => {
    for (const name of ['氏名', '姓', '名', 'ふりがな', '生徒名', '出席番号', '顧客コード', 'メールアドレス', '電話番号', '住所', '生年月日',
        'Name', 'first_name', 'studentName', 'PassengerId', 'userID', 'student_id', 'studentid', 'E-mail', 'phone_num', 'homeAddress', 'DOB', '氏 名', 'ＩＤ']) {
        assert.deepEqual(maskedOf(column(name, [3, 5, 9, 9])), [name], name);
    }
});

test('通常の列名・測定値・日付・小数を誤って伏せない', () => {
    const cases = {
        width: [1, 2, 3], validity: [1, 2, 3], 人数: [1, 2, 3], 電話回数: [1, 2, 3], account_length: [1, 2, 3], PhoneService: ['Yes', 'No', 'Yes'],
        商品名: ['りんご', 'みかん', 'ぶどう', 'もも', 'なし'], 地点: ['北海道', '東京都', '山口県', '石川県', '千葉県'],
        日付: ['2024-01-15', '2024-02-15', '2024-03-15', '2024-04-15', '01-02-2024'], 測定日: [20240101, 20240102, 20240103, 20240104, 20240105],
        値: ['0.0123456789', '1.5', '2.25', '3.75', '4.125'], 金額: ['1,200円', '1,300円', '1,400円', '1,500円', '1,600円'],
        メール: ['あり', 'なし', 'あり'], 売上: [9123456, 8123456, 7123456, 6123456, 5123456]
    };
    for (const [name, values] of Object.entries(cases)) assert.deepEqual(maskedOf(column(name, values)), [], name);
});

test('列名が無難でも値から検出し、11行目以降だけの値も見逃さない', () => {
    const late = value => column('列1', [...Array(40).fill('特になし。'), value]);
    for (const value of ['連絡先 a.b@example.co.jp', '電話は090-0000-0000', '０９０－００００－００００', '09000000000', '(03)0000-0000', '+81 90-0000-0000', 'https://example.com/u/1', '192.0.2.1', '東京都架空区見本1-2-3']) {
        assert.deepEqual(maskedOf(late(value)), ['列1'], value);
    }
    assert.deepEqual(maskedOf(column('列1', NAMES)), ['列1']);
    assert.deepEqual(maskedOf(column('列1', Array.from({ length: 20 }, (_, i) => ['山田 架空', '佐藤 見本'][i % 2]))), ['列1']);
    assert.deepEqual(maskedOf(column('列1', ['S001', 'S002', 'S003', 'S004', 'S005'])), ['列1']);
    assert.deepEqual(maskedOf(column('列1', [9000000001, 9000000002, 8000000003, 8000000004, 7000000005])), ['列1']);
});

test('付属の公開データで、氏名等のない列を伏せない', () => {
    const directory = new URL('../datasets/', import.meta.url);
    for (const file of readdirSync(directory).filter(name => name.endsWith('.csv'))) {
        const [header, ...lines] = readFileSync(new URL(file, directory), 'utf8').replace(/^\uFEFF/, '').trim().split(/\r?\n/).map(line => line.split(','));
        const rows = lines.map(line => Object.fromEntries(header.map((name, i) => [name, line[i] !== '' && Number.isFinite(Number(line[i])) ? Number(line[i]) : line[i]])));
        assert.deepEqual(maskedOf(rows), [], file);
    }
});

test('列名がメールでも、どこにも出力しない', () => {
    const rows = [{ 'taro@example.com': 1, 点数: 2 }, { 'taro@example.com': 3, 点数: 4 }];
    const safe = preparePrivateContext(make(rows, { numericColumns: Object.keys(rows[0]) }, { target: 'taro@example.com' }), rows);
    assert.doesNotMatch(JSON.stringify(safe), /taro/);
    assert.doesNotMatch(buildMaskedCsv(rows, Object.keys(rows[0]), safe.maskedColumns), /taro/);
});

test('空・欠損・data未指定でも安全に動く', () => {
    assert.deepEqual(preparePrivateContext(make([], {}), []).preview, []);
    assert.deepEqual(preparePrivateContext(null, null).maskedColumns, []);
    const context = make(students, characteristics);
    assert.doesNotMatch(JSON.stringify(preparePrivateContext(context, null)), /架空太郎|@example/);
    assert.equal(preparePrivateContext(make([{ 氏名: null }], {}), [{ 氏名: null }]).preview[0].氏名, null);
});

test('CSVは全行を出し、指定列と他列に混ざった氏名を伏せる', () => {
    const csv = buildMaskedCsv(students, Object.keys(students[0]), ['氏名', '学籍番号', 'メール', '電話']);
    const lines = csv.split('\n');
    assert.equal(lines.length, 13);
    assert.notEqual(csv.charCodeAt(0), 0xFEFF);
    assert.equal(lines[1], `${MASK_LABEL},${MASK_LABEL},${MASK_LABEL},${MASK_LABEL},60,B組,楽しかった。`);
    for (const name of NAMES) assert.ok(!csv.includes(name));
    assert.equal(buildMaskedCsv(students, ['点数'], ['氏名']).split('\n')[1], '60');
});

test('CSVの引用・式の無効化・負数・欠損', () => {
    const cell = value => buildMaskedCsv([{ 値: value }], ['値'], []).slice(2);
    assert.equal(cell('a,"b"\nc'), '"a,""b""\nc"');
    for (const value of ['=1+1', '+SUM(A1)', '-cmd', '@x', '＝1+1', ' =1+1', '\t=1', '\r=1', '\u200B=1']) assert.equal(cell(value), `"\t${value}"`, JSON.stringify(value));
    assert.deepEqual([-5, '-5.2', '+3', 1e-7, true].map(cell), ['-5', '-5.2', '+3', '1e-7', 'true']);
    assert.deepEqual([null, undefined, '', NaN].map(cell), ['', '', '', '']);
    assert.equal(buildMaskedCsv([], ['=列', 'a,b'], []), '"\t=列","a,b"');
    assert.equal(buildMaskedCsv(null, [], []), '');
});

test('CSVでマスク列の指定が抜けたときは自動検出する', () => {
    assert.doesNotMatch(buildMaskedCsv(students, Object.keys(students[0]), undefined), /架空太郎|@example/);
});

test('2万行でも実用的な時間で終わる', () => {
    const rows = Array.from({ length: 20000 }, (_, i) => ({ 氏名: `架空${i}号`, 感想: `架空${i}号さんの感想です。`, 点数: i % 100 }));
    const started = performance.now();
    preparePrivateContext(make(rows, columnsOf(rows)), rows);
    assert.ok(!buildMaskedCsv(rows, Object.keys(rows[0]), ['氏名']).includes('架空1号'));
    assert.ok(performance.now() - started < 10000);
});

test('短い識別子でも列名付きで再掲されたら伏せ、同じ数字の集計値は残す', () => {
    const rows = [{ 生徒ID: 17, メモ: '集計17件。生徒ID=17の例。' }];
    const safe = preparePrivateContext(make(rows, columnsOf(rows)), rows);
    assert.doesNotMatch(safe.preview[0].メモ, /生徒ID=17/);
    assert.match(safe.preview[0].メモ, /集計17件/);
    const csv = buildMaskedCsv(rows, Object.keys(rows[0]), ['生徒ID']);
    assert.doesNotMatch(csv, /生徒ID=17/);
    assert.match(csv, /集計17件/);
});
