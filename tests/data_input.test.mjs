import assert from 'node:assert/strict';
import test from 'node:test';
import { prepareTrainValidationFeatures } from '../js/ml/preprocessing.js';
import { analyzeDataCharacteristics, pairedCorrelation } from '../js/data_input.js';
import { buildAnalysisQualityReport } from '../js/analysis_quality.js';

test('zero-padded codes stay distinct as features and classification targets', () => {
    const rows = Array.from({ length: 16 }, (_, i) => ({
        code: i % 2 ? '01' : '1',
        target: i % 4 < 2 ? '01' : '1'
    }));
    const fold = prepareTrainValidationFeatures(rows.slice(0, 12), rows.slice(12), 'target', {
        task: 'classification', selectedFeatures: ['code']
    });
    assert.deepEqual(fold.labelEncoder?.classes, ['01', '1']);
    assert.notDeepEqual(fold.XTest[0], fold.XTest[1]);
    const report = buildAnalysisQualityReport({
        data: rows, task: 'classification', targetCol: 'target', selectedFeatures: ['code']
    });
    assert.ok(report.items.some(item => item.title.includes('One-Hot Encoding')));
});

test('a missing first observation does not erase its column or turn blank cells into zero', () => {
    const rows = [
        { grp: 'A', x: '1', code: '01' },
        { grp: 'B', x: '2', y: '20', code: 1 },
        { grp: 'A', x: '3', y: '30', code: '01' },
        { grp: 'B', x: '4', y: '40', code: '1' }
    ];
    const chars = analyzeDataCharacteristics(rows);
    assert.deepEqual(chars.allColumns, ['grp', 'x', 'code', 'y']);
    assert.deepEqual(chars.numericColumns, ['x', 'y']);
    assert.ok(chars.categoricalColumns.includes('code'));
    assert.deepEqual(rows.map(r => r.code), ['01', '1', '01', '1']);
    assert.deepEqual(rows.map(r => r.y), [null, 20, 30, 40]);
    assert.deepEqual(Object.keys(rows[0]), chars.allColumns);
});

test('blank cells stay missing and zero and decimal measurements remain numeric', () => {
    const rows = ['0', '  ', '0.25', '', -0.5, '1e-3'].map(value => ({ value, blank: null }));
    const chars = analyzeDataCharacteristics(rows);
    assert.deepEqual(chars.allColumns, ['value', 'blank']);
    assert.deepEqual(chars.numericColumns, ['value']);
    assert.deepEqual(rows.map(r => r.value), [0, null, 0.25, null, -0.5, 0.001]);
});

test('summary shows interpolated quartiles and the midpoint of an even sample', async () => {
    const { renderSummaryStatistics } = await import('../js/utils.js');
    const output = {};
    globalThis.document = { getElementById: () => output, documentElement: { lang: 'ja' } };
    try {
        const rows = [4, 1, 2, 3, null, ''].map(x => ({ x }));
        renderSummaryStatistics('summary', rows, { numericColumns: ['x'] });
        const cells = [...output.innerHTML.matchAll(/<td>([^<]+)<\/td>/g)].map(c => c[1]);
        assert.deepEqual(cells, ['4', '2.500', '1.291', '1.000', '1.750', '2.500', '3.250', '4.000', '2']);
    } finally {
        delete globalThis.document;
    }
});

test('correlation uses only finite pairs and distinguishes zero from undefined', () => {
    const pair = pairs => pairedCorrelation(pairs.map(([x, y]) => ({ x, y })), 'x', 'y');
    const complete = pair([[1, null], [2, 20], [3, 30], [4, 40]]);
    assert.equal(complete.n, 3);
    assert.ok(Math.abs(complete.r - 1) < 1e-12);
    assert.deepEqual(pair([[1, ''], [2, 20], [null, 30]]), { n: 1, r: null });
    assert.deepEqual(pair([[1, 0.1], [2, 0.1], [3, 0.1]]), { n: 3, r: null });
    assert.deepEqual(pair([[0, 1], [1, 0], [2, 1]]), { n: 3, r: 0 });
});

test('quality checks do not flag missing cells or codes as numeric correlations', () => {
    const data = Array.from({ length: 6 }, (_, i) => ({
        x: i === 0 ? null : i, code: i === 0 ? '00' : String(i), target: i === 0 ? 1e6 : 2 * i
    }));
    const report = buildAnalysisQualityReport({
        data, task: 'regression', targetCol: 'target', selectedFeatures: ['x', 'code']
    });
    const flag = report.items.find(item => item.title === '目的変数に近すぎる特徴量があります');
    assert.match(flag?.detail || '', /x: r=1\.0000/);
    assert.doesNotMatch(flag.detail, /code/);
});

test('time-split guidance describes a minimum gap with tied times kept together', async () => {
    const { tr } = await import('../js/i18n.js');
    const report = buildAnalysisQualityReport({ splitStrategy: 'time', splitColumn: 'date', splitGap: 2 });
    const detail = report.items.find(item => item.title === '時系列順で評価').detail;
    assert.match(detail, /同じ時刻.*最低2行/);
    assert.match(tr(detail, 'en'), /at least 2 rows/);
});

test('Excelの混在列は同じ表示の群を統一し、数値列と欠損を保つ', () => {
    const rows = [1, '1', '2A', null].map((group, i) => ({ group, score: i % 2 ? '5' : 5 }));
    const columns = analyzeDataCharacteristics(rows);
    assert.deepEqual(rows.map(r => r.group), ['1', '1', '2A', null]);
    assert.deepEqual(rows.map(r => r.score), [5, 5, 5, 5]);
    assert.deepEqual(columns.numericColumns, ['score']);
});
