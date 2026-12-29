import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareTrainTestFeatures, prepareTrainValidationFeatures } from '../js/ml/preprocessing.js';
import { crossValidateWithPreprocessing, learningCurveWithPreprocessing } from '../js/ml/model_selection.js';
import { SoftVotingClassifier } from '../js/ml/classification/soft_voting.js';
import { KNNClassifier } from '../js/ml/classification/knn.js';

const rareRows = [
    ...Array.from({ length: 60 }, (_, i) => ({ temp: 20 + i % 11, state: i % 2 ? '正常' : '注意' })),
    ...Array.from({ length: 8 }, (_, i) => ({ temp: 80 + i % 5, state: '異常' })),
];

test('外れ値除去で少数クラスを訓練データから消さない', () => {
    const result = prepareTrainTestFeatures(rareRows, 'state', { task: 'classification' });
    assert.equal(new Set(result.yTrain).size, 3);
    assert.deepEqual(result.preprocessInfo.outlierKeptClasses, ['異常']);
    assert.equal(result.XTrain.length, result.yTrain.length);

    const fold = prepareTrainValidationFeatures(result.trainRows, result.testRows, 'state', { task: 'classification' });
    assert.equal(new Set(fold.yTrain).size, 3);
    assert.deepEqual(fold.preprocessInfo.outlierKeptClasses, ['異常']);
});

test('クラスが残る外れ値と回帰の外れ値は従来どおり除去する', () => {
    const rows = Array.from({ length: 40 }, (_, i) => ({ x: i === 7 ? 999 : i % 10, y: i % 2 }));
    for (const task of ['classification', 'regression']) {
        const { preprocessInfo } = prepareTrainTestFeatures(rows, 'y', { task, testSize: 0 });
        assert.equal(preprocessInfo.outlierRows, 1);
        assert.deepEqual(preprocessInfo.outlierKeptClasses, []);
    }
});

for (const labels of [['なし', 'あり'], [0, 1]]) {
    test(`時系列CVは訓練区間のクラス不足をラベル表記によらず同じ理由で知らせる: ${labels}`, () => {
        const rows = Array.from({ length: 70 }, (_, i) => ({ day: i, x: i % 7, y: labels[i >= 40 && i % 3 === 0 ? 1 : 0] }));
        assert.throws(() => crossValidateWithPreprocessing(KNNClassifier, rows, 'y', {
            cv: 5, scoring: 'f1', stratified: true, task: 'classification', splitStrategy: 'time', splitColumn: 'day'
        }), new RegExp(`1番目.*「${labels[1]}」`));
    });
}

test('グループCVも訓練側のクラス不足を理由付きで知らせる', () => {
    const rows = Array.from({ length: 30 }, (_, i) => ({ g: i % 5, x: i, y: i % 5 === 0 ? 'b' : 'a' }));
    assert.throws(() => crossValidateWithPreprocessing(KNNClassifier, rows, 'y', {
        cv: 5, scoring: 'f1', stratified: true, task: 'classification', splitStrategy: 'group', splitColumn: 'g'
    }), /グループCV.*「b」/);
});

test('時系列の学習曲線はクラスがそろう大きさだけを使う', () => {
    const rows = Array.from({ length: 60 }, (_, i) => ({ day: i, x: i % 7, y: i < 5 ? 'b' : i % 9 === 0 ? 'b' : 'a' }));
    const curve = learningCurveWithPreprocessing(KNNClassifier, { nNeighbors: 1 }, rows, 'y', {
        cv: 3, scoring: 'f1', stratified: true, task: 'classification', splitStrategy: 'time', splitColumn: 'day'
    });
    assert.ok(curve.trainSizes.length > 0);
    assert.ok(curve.testScoresMean.every(Number.isFinite));
});

test('ブレンドの予測クラスは平均確率が最大のクラスと一致し、クラス順の違いもそろえる', () => {
    const model = (classes, probability) => ({
        classes, predictProba: X => X.map(() => probability), predict: X => X.map(() => 2)
    });
    // 多数決なら 2、確率の平均なら 10。
    const blend = new SoftVotingClassifier([
        model([2, 10], [0.51, 0.49]), model([2, 10], [0.51, 0.49]), model([10, 2], [0.95, 0.05])
    ], [2, 10]);
    const [probability] = blend.predictProba([[0]]);
    assert.ok(Math.abs(probability[0] - 1.07 / 3) < 1e-12);
    assert.ok(Math.abs(probability[1] - 1.93 / 3) < 1e-12);
    assert.deepEqual(blend.predict([[0]]), [10]);
});

test('欠損を除外して時刻順を並べ替えても、明細の番号で元データを参照できる', () => {
    const raw = Array.from({length: 40}, (_,i) => ({
        day: 40 - i, x: i % 3, cost: [1, 4].includes(i) ? null : 400 - i
    }));
    const {testRowNumbers, yTest, testRows} = prepareTrainTestFeatures(raw, 'cost', {
        splitStrategy: 'time', splitColumn: 'day', splitGap: 1, testSize: 0.3
    });
    assert.equal(testRowNumbers.at(-1), 1);
    assert.equal(testRowNumbers.length, yTest.length);
    testRowNumbers.forEach((n,i) => {
        assert.equal(raw[n-1].cost,yTest[i]);
        assert.deepEqual(raw[n-1],testRows[i]);
    });
});
