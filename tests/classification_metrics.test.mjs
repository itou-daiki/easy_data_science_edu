import test from 'node:test';
import assert from 'node:assert/strict';
import { confusionMatrix, logLoss, rocAucScore } from '../js/ml/metrics.js';
import { renderConfusionMatrix, renderROCCurve } from '../js/utils.js';

test('混同行列と確率の列は分類器と同じ数値順を使い、未出現クラスも明示できる', () => {
    const truth = [2, 2, 2, 10];
    const predicted = [2, 2, 2, 2];
    assert.deepEqual(confusionMatrix(truth, predicted), {
        labels: [2, 10], matrix: [[3, 0], [1, 0]]
    });
    assert.deepEqual(confusionMatrix([10], [10], [2, 10]), {
        labels: [2, 10], matrix: [[0, 0], [0, 1]]
    });
    assert.throws(() => confusionMatrix([10], [2], [10]));
    assert.throws(() => confusionMatrix([10], [10], [10, 10]));
    assert.deepEqual(confusionMatrix(['01', '1'], ['1', '1']).labels, ['01', '1']);
    assert.ok(logLoss([2, 10], [[0.99, 0.01], [0.01, 0.99]]) < 0.011);
    assert.equal(rocAucScore([2, 10], [0.1, 0.9]), 1);
});

// Inspect the public Plotly call, without needing a canvas or a network.
function plot(run) {
    const original = globalThis.Plotly;
    let chart;
    globalThis.Plotly = { newPlot: (id, data, layout) => { chart = { data, layout }; } };
    try { run(); return chart; }
    finally {
        if (original === undefined) delete globalThis.Plotly;
        else globalThis.Plotly = original;
    }
}

test('混同行列の数値ラベルは離散軸に表示する', () => {
    const { layout } = plot(() => renderConfusionMatrix('chart', [[3, 0], [1, 0]], ['2', '10']));
    assert.equal(layout.xaxis.type, 'category');
    assert.equal(layout.yaxis.type, 'category');
    assert.equal(layout.yaxis.autorange, 'reversed');
});

test('ROCは実際のスコアで折れ曲がり、同点をまとめてAUCと一致する', () => {
    for (const [truth, scores, x, y, expected] of [
        [[1, 0], [0.509, 0.501], [0, 0, 1], [0, 1, 1], 1],
        [[0, 1], [1, 1], [0, 1], [0, 1], 0.5],
        [[0, 1, 1], [1, 0, 1], [0, 1, 1], [0, 0.5, 1], 0.25],
    ]) {
        const auc = rocAucScore(truth, scores);
        assert.equal(auc, expected);
        const { data } = plot(() => renderROCCurve('chart', truth, scores, auc));
        assert.deepEqual(data[0].x, x);
        assert.deepEqual(data[0].y, y);
    }
});
