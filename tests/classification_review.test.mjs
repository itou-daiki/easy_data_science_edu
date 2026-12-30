import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readRevealHistory, revealHoldout, canReview } from '../js/analyses/model_workflow.js';
import { practiceEnsemble } from '../js/ml/classification/ensemble_practice.js';
import { createRawRowFolds } from '../js/ml/model_selection.js';
import { DecisionTreeClassifier } from '../js/ml/classification/decision_tree.js';
import { prepareTrainTestFeatures } from '../js/ml/preprocessing.js';

const options = {selectedFeatures: ['signal'], splitStrategy: 'time', splitColumn: 'day', splitGap: 2, cv: 3};
const rows = Array.from({length: 120}, (_, day) => ({
    day, team: 'group' + Math.floor(day / 8), signal: Number(day % 4 === 1), result: day % 4 === 1 ? '停止' : '稼働'
}));
const byDay = {...options, testRowNumbers: [118,119,120]};
const tree = {name:'決定木'};
const container = {querySelector: () => ({})};

test('同一タブではクラス名を変えても分割・特徴量・学習設定が違えば再採点を止める', async t => {
    const storage = new Map();
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'sessionStorage');
    Object.defineProperty(globalThis, 'sessionStorage', { configurable: true, value: {
        getItem: key => storage.get(key) ?? null, setItem: (key, value) => storage.set(key, value)
    }});
    t.after(() => {
        if (descriptor) Object.defineProperty(globalThis, 'sessionStorage', descriptor);
        else delete globalThis.sessionStorage;
    });
    const state = {rawData: rows, targetCol:'result', ...await readRevealHistory(rows, 'result', byDay)};
    let evaluations = 0;
    const evaluate = () => { evaluations++; };
    const tuned = {...tree, tunedParams:{maxDepth: 3}};
    assert.equal(revealHoldout(state, tuned, container, evaluate), true);
    assert.equal(revealHoldout(state, tuned, container, evaluate), false);
    const renamed = rows.map(r => ({...r, result:r.result === '停止' ? '02' : '01'}));
    const same = await readRevealHistory(renamed, 'result', byDay);
    assert.equal(same.previousReveal, tree.name);
    assert.equal(canReview(same, tuned), true);
    assert.equal(canReview(same, tree), false);
    assert.equal(canReview(same, {...tuned,tunedParams:{maxDepth: 8}}), false);
    assert.equal(canReview(same, {...tuned,name:'別候補'}), false);
    for (const change of [{splitGap: 3}, {selectedFeatures:['team']}, {testRowNumbers:[119,120]}, {cv: 4}]) {
        const revised = await readRevealHistory(renamed, 'result', {...byDay, ...change});
        assert.equal(revealHoldout(revised, tuned, container, evaluate), false);
    }
    assert.equal(evaluations,1);
    assert.doesNotMatch(JSON.stringify([...storage]), /停止|稼働|signal|group|team|result|testRowNumbers/);
    const different = renamed.map((r, i) => i === 0 ? {...r,signal:99} : r);
    assert.ok(!(await readRevealHistory(different, 'result', byDay)).previousReveal);
});

test('組み合わせを練習する行は訓練側の最後の検証区間だけ。最終テストの値を変えても影響しない', () => {
    const settings = {...options, task:'classification', testSize:0.3};
    function run(data) {
        const {trainRows, XTrain, yTrain} = prepareTrainTestFeatures(data,'result',settings);
        const model = new DecisionTreeClassifier({maxDepth:3});
        model.fit(XTrain, yTrain);
        const candidates = [{cls:DecisionTreeClassifier, model}];
        const {validation} = practiceEnsemble('blend', candidates, trainRows, 'result', [0,1], settings);
        const [,valid] = createRawRowFolds(trainRows,'result',settings).at(-1);
        assert.equal(validation.actual.length, valid.length);
        assert.deepEqual(validation.single, validation.ensemble);
        assert.deepEqual(validation.ensemble, validation.actual);
        assert.throws(() => practiceEnsemble('stack', candidates, trainRows, 'result', [0,1], settings), /無作為/);
        return validation;
    }
    assert.deepEqual(run(rows),run(rows.map(r => r.day < 84 ? r : {...r,signal:1000,result:r.result==='停止'?'稼働':'停止'})));
});

test('少数クラス2件のスタッキングは検証にテストを流用せず、入力に対する予測を残す', () => {
    const data = Array.from({length:20}, (_,i) => ({signal:i%10, result:Number(i%10 === 0)}));
    const settings = {task:'classification', cv:2, selectedFeatures:['signal'], splitStrategy:'random'};
    const {XTrain,yTrain} = prepareTrainTestFeatures(data,'result',{...settings,testSize:0});
    const model = new DecisionTreeClassifier();
    model.fit(XTrain,yTrain);
    const stack = practiceEnsemble('stack', [{cls:DecisionTreeClassifier,model}],data,'result',[0,1],settings);
    assert.equal(stack.validation,null);
    assert.equal(stack.model.predict(XTrain).length,data.length);
});

test('正解率は全件を分母にし、少数の誤りを100%に丸めない', async () => {
    const { accuracyPercent } = await import('../js/utils.js');
    assert.equal(accuracyPercent(53,60),'88.3%');
    assert.equal(accuracyPercent(54,60),'90%');
    assert.equal(accuracyPercent(95,100),'95%');
    for (const n of [1000,1001,2001,5000,10000,10001,500000]) {
        assert.equal(accuracyPercent(n,n),'100%');
        assert.notEqual(accuracyPercent(n-1,n),'100%');
        assert.notEqual(accuracyPercent(1,n),'0%');
        assert.notEqual(accuracyPercent(n-1,n),accuracyPercent(n-2,n));
    }
});

test('候補と同じ名前の練習モデルでも最終テストを開示しない', () => {
    const candidate = { name: '決定木', model: new DecisionTreeClassifier() };
    const state = { rawData: rows, targetCol: 'result', predictor: { label: candidate.name, model: new DecisionTreeClassifier() } };
    let calls = 0;
    assert.equal(revealHoldout(state, candidate, container, () => { calls++; }), false);
    assert.equal(calls, 0);
    assert.equal(state.holdoutResult, undefined);
});
