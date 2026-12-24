import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareTrainTestFeatures, prepareTrainValidationFeatures } from '../js/ml/preprocessing.js';
import { TimeSeriesSplit, crossValidateWithPreprocessing, learningCurveWithPreprocessing } from '../js/ml/model_selection.js';
import { KNNRegressor } from '../js/ml/regression/knn.js';

const timeOptions = { splitStrategy: 'time', splitColumn: 'time', testSize: 0.3 };
const observations = (periods, count = 5) => Array.from({ length: periods * count },
    (_, i) => ({ time: Math.floor(i / count), x: i % count, y: i }));

test('a 30% final test keeps simultaneous observations together, even for unsorted input', () => {
    const rows = observations(6).reverse();
    const { trainRows, testRows } = prepareTrainTestFeatures(rows, 'y', timeOptions);
    assert.deepEqual([trainRows.length, testRows.length], [20, 10]);
    assert.deepEqual([...new Set(trainRows.map(row => row.time))], [0, 1, 2, 3]);
    assert.deepEqual([...new Set(testRows.map(row => row.time))], [4, 5]);
    assert.deepEqual(rows, observations(6).reverse());
});

test('the nearest complete timestamp boundary is selected before rounding to whole rows', () => {
    const rows = observations(8, 2);
    // 30% of 16 is 4.8 rows: 4 rows are closer than 6.
    assert.equal(prepareTrainTestFeatures(rows, 'y', timeOptions).testRows.length, 4);
    // An exact tie still prefers the larger test set.
    assert.equal(prepareTrainTestFeatures(rows, 'y', { ...timeOptions, testSize: 5 / 16 }).testRows.length, 6);
});

test('gap is a minimum row count and removes a whole timestamp, including equivalent ISO instants', () => {
    const rows = observations(6);
    rows[19].time = '1970-01-01T09:00:00.003+09:00';
    const { trainRows, gapRows, testRows, preprocessInfo } =
        prepareTrainTestFeatures(rows, 'y', { ...timeOptions, splitGap: 1 });
    assert.equal(trainRows.length, 15);
    assert.deepEqual(gapRows.map(row => row.y), [15, 16, 17, 18, 19]);
    assert.equal(preprocessInfo.splitGapRows, 5);
    assert.equal(testRows[0].time, 4);
});

test('rejects invalid gap, insufficient history, missing time and single-instant data', () => {
    const split = (rows, splitGap) => prepareTrainTestFeatures(rows, 'y', { ...timeOptions, splitGap });
    for (const gap of [-1, 1.5, Infinity, 'abc']) {
        assert.throws(() => split(observations(6), gap), /gap/);
    }
    assert.throws(() => split(observations(6), 16), /gap/);
    assert.throws(() => split(observations(1), 0), /異なる時刻/);
    assert.throws(() => split([{ time: '', x: 0, y: 0 }, ...observations(6)], 0), /時刻列/);
});

test('expanding CV never divides a timestamp across folds or gap, and returns original indices', () => {
    const rows = observations(8).reverse();
    const folds = [...new TimeSeriesSplit({ nSplits: 3, gap: 1 })
        .split(rows, rows.map(row => row.time))];
    const instants = indices => indices.map(i => rows[i].time);
    assert.deepEqual(folds.map(([train, test]) =>
        [train.length, test.length, Math.max(...instants(train)), Math.min(...instants(test))]
    ), [[5, 10, 0, 2], [15, 10, 2, 4], [25, 10, 4, 6]]);
});

test('raw-row CV scores only future times, and reports when 5-fold CV is impossible after holdout', () => {
    // Six-class-period exercise data: one time, five simultaneous observations per period.
    const data = observations(6).map(({ time }) => ({ time, x: time, y: time })).reverse();
    const { trainRows } = prepareTrainTestFeatures(data, 'y', timeOptions);
    const evaluate = (rows, cv, splitGap = 0) => crossValidateWithPreprocessing(KNNRegressor, rows, 'y', {
        ...timeOptions, params: { nNeighbors: 1 }, scoring: 'neg_mae', cv, splitGap
    });
    assert.throws(() => evaluate(trainRows, 5), /異なる時刻/);
    assert.deepEqual(evaluate(trainRows, 3), [-1, -1, -1]);
    // Each validation period is one step beyond the nearest training time.
    assert.deepEqual(evaluate(data, 3), [-1, -1, -1]);
    assert.deepEqual(evaluate(data, 3, 1), [-2, -2, -2]);
    assert.throws(() => evaluate(data, 3, -1), /gap/);
    assert.throws(() => evaluate(trainRows, 3, 1), /gap/);
});

test('time-based learning curves subsample whole time blocks and report sizes actually used', () => {
    const data = observations(6).map(({ time }) => ({ time, x: time, y: time })).reverse();
    const curve = learningCurveWithPreprocessing(KNNRegressor, { nNeighbors: 1 }, data, 'y', {
        ...timeOptions, scoring: 'neg_mae', cv: 3, trainSizes: [0.1, 1]
    });
    assert.deepEqual(curve.trainSizes, [5, 20]);
    assert.deepEqual(curve.testScoresMean, [-1, -1]);
});

test('codes first seen at a later time cannot be evaluated as their unpadded numeric equivalent', () => {
    const earlier = observations(2, 4).map(({ time, x }) => ({ time, x: String(x % 2), y: String(x % 2) }));
    const evaluate = later => prepareTrainValidationFeatures(earlier, later, 'y', {
        ...timeOptions, task: 'classification'
    });
    const next = { time: 2, x: '1', y: '1' };
    assert.throws(() => evaluate([next, { ...next, x: '01' }]), /「x」.*先頭.*0/);
    assert.throws(() => evaluate([next, { ...next, y: '01' }]), /「y」.*先頭.*0/);
    assert.throws(() => evaluate([next, { ...next, x: "A" }]), /「x」.*数値/);
    assert.throws(() => evaluate([next, { ...next, y: "A" }]), /「y」.*数値/);
});

test('regression CV counts only timestamps with usable targets', () => {
    const data = observations(5).map(row => row.time === 4 ? { ...row, y: '01' } : row);
    assert.throws(() => crossValidateWithPreprocessing(KNNRegressor, data, 'y', {
        ...timeOptions, cv: 4, scoring: 'neg_mae'
    }), /異なる時刻/);
});
