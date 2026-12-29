import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareTrainTestFeatures, prepareTrainValidationFeatures } from '../js/ml/preprocessing.js';
import { createRawRowFolds, crossValidateWithPreprocessing, learningCurveWithPreprocessing } from '../js/ml/model_selection.js';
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

test('時系列のgapと未来の値を変えても、訓練側の補完・カテゴリ・標準化は変わらない', () => {
    const rows = Array.from({length: 20}, (_, i) => ({
        day: i, x: i === 2 ? null : i, town: i === 3 ? null : i % 2 ? '北' : '南', y: i * 3
    }));
    const options = { splitStrategy: 'time', splitColumn: 'day', splitGap: 2, testSize: 0.3 };
    const original = prepareTrainTestFeatures(rows, 'y', options);
    const changed = prepareTrainTestFeatures(rows.map(row => row.day < 12 ? row
        : {...row, x: 99999, town: row.day === 14 ? null : '初見'}), 'y', options);
    assert.deepEqual(changed.trainRows.map(r => r.day), Array.from({length:12}, (_, i) => i));
    assert.deepEqual(changed.gapRows.map(r => r.day), [12, 13]);
    assert.deepEqual(changed.testRowNumbers, [15, 16, 17, 18, 19, 20]);
    assert.deepEqual(changed.XTrain, original.XTrain);
    assert.deepEqual(changed.preprocessor.pipelineSpec, original.preprocessor.pipelineSpec);
    assert.deepEqual(changed.preprocessInfo.trainingMissing, { numeric: 1, categorical: 1 });
    assert.deepEqual(changed.preprocessInfo.unknownCategories, [{ name: 'town', count: 5 }]);
    assert.deepEqual(original.preprocessInfo.unknownCategories, []);
    assert.deepEqual(changed.preprocessor.transformInput([99999, '初見'])[0], changed.XTest[1]);
});

test('人数が異なるグループでも訓練・テストと各CVの両方で所属が重ならない', () => {
    for (let seed = 1; seed <= 32; seed++) {
        const rows = Array.from({ length: 12 + seed % 8 }, (_, g) =>
            Array.from({ length: 4 + (seed * (g + 1)) % 5 }, (_, i) =>
                ({ team: '班' + g, x: g + i % 4, y: Number(i === 0) }))).flat();
        const options = {
            task: 'classification', splitStrategy: 'group', splitColumn: 'team',
            randomState: seed, cv: 3, testSize: [0.2, 0.25, 0.3][seed % 3]
        };
        const { trainRows, testRows, preprocessor } = prepareTrainTestFeatures(rows, 'y', options);
        const disjoint = (a, b) => {
            const groups = new Set(a.map(row => row.team));
            assert.ok(groups.size && b.length && b.every(row => !groups.has(row.team)), 'seed ' + seed);
        };
        disjoint(trainRows, testRows);
        assert.equal(trainRows.length + testRows.length, rows.length);
        assert.deepEqual(preprocessor.inputFeatureNames, ['x']);
        const validation = [];
        for (const [train, valid] of createRawRowFolds(trainRows, 'y', options)) {
            disjoint(train.map(i => trainRows[i]), valid.map(i => trainRows[i]));
            validation.push(...valid);
        }
        assert.deepEqual(validation.sort((a,b) => a - b), trainRows.map((_, i) => i));
    }
});
