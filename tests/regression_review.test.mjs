import { test } from 'node:test';
import assert from 'node:assert/strict';
import { displayedResidual } from '../js/utils.js';
import { featureRisk, readRevealHistory, canReview, revealHoldout } from '../js/analyses/model_workflow.js';
import { practiceRegression } from '../js/ml/regression/ensemble_practice.js';
import { DecisionTreeRegressor } from '../js/ml/regression/decision_tree.js';
import { prepareTrainTestFeatures } from '../js/ml/preprocessing.js';
import { createRawRowFolds } from '../js/ml/model_selection.js';

test('列名の初期提案はIDと事後の値に限り、文字列末尾のidには反応しない', () => {
    for (const name of ['受付ＩＤ','user_id','userID','学籍番号','到着後の料金','翌月売上','after_cost']) {
        assert.ok(featureRisk(name), name);
    }
    for (const name of ['grid','valid','駅コード','先月売上','緯度','成約希望額']) {
        assert.equal(featureRisk(name),null,name);
    }
});

const rows = Array.from({length:144}, (_,i) => ({
    day:1+Math.floor(i/2), machine:i%18, volume:i%7, minutes:5+3*(i%7)
}));
const target = 'minutes';

test('回帰の評価は初回の設定に限る。別の数値は分類の改名と区別する', async t => {
    const storage = new Map();
    const before = Object.getOwnPropertyDescriptor(globalThis,'sessionStorage');
    Object.defineProperty(globalThis,'sessionStorage',{configurable:true,value:{
        getItem:key=>storage.get(key) ?? null, setItem:(key,value)=>storage.set(key,value)
    }});
    t.after(()=>{
        if (before) Object.defineProperty(globalThis,'sessionStorage',before);
        else delete globalThis.sessionStorage;
    });
    const config = {selectedFeatures:['volume'],splitColumn:'day',splitGap:1,cv:3};
    const history = (data,settings=config) => readRevealHistory(data,target,settings,'regression');
    const model = {name:'決定木',tunedParams:{maxDepth:3}};
    const state = {rawData:rows,targetCol:target,...await history(rows)};
    assert.ok(revealHoldout(state,model,{querySelector:()=>({})},()=>{}));
    const copy = structuredClone(rows);
    assert.ok(canReview(await history(copy),model));
    assert.ok(!canReview(await history(copy),{...model,tunedParams:{maxDepth:4}}));
    assert.ok(!canReview(await history(copy,{...config,splitGap:0}),model));
    assert.ok(!(await history(copy.map(row=>({...row,minutes:row.minutes+5})))).previousReveal);
    assert.doesNotMatch(JSON.stringify([...storage]),/minutes|volume|day/);
});

for (const [splitStrategy,splitColumn] of [['time','day'],['group','machine'],['random',null]]) {
    test('回帰の練習用データは訓練内で完結する '+splitStrategy, () => {
        const options={task:'regression',selectedFeatures:['volume'],cv:3,splitStrategy,splitColumn,
            splitGap:splitStrategy==='time'?3:0,testSize:.25};
        function run(data) {
            const {trainRows,testRows,XTrain,yTrain,testRowNumbers} = prepareTrainTestFeatures(data,target,options);
            const model = new DecisionTreeRegressor();
            model.fit(XTrain,yTrain);
            const candidates = [{cls:DecisionTreeRegressor,model}];
            const folds = createRawRowFolds(trainRows,target,options);
            const partitions = [[trainRows,testRows],...folds.map(fold=>fold.map(indices=>indices.map(i=>trainRows[i])))];
            for (const [training,validation] of partitions) {
                if (splitStrategy==='group') {
                    const ids = new Set(training.map(r=>r.machine));
                    assert.ok(validation.every(row=>!ids.has(row.machine)));
                } else if (splitStrategy==='time') {
                    assert.ok(Math.min(...validation.map(r=>r.day))-Math.max(...training.map(r=>r.day)) >= 3);
                }
            }
            const exercise = kind=>practiceRegression(kind,candidates,trainRows,target,options);
            if (splitStrategy!=='random') assert.throws(()=>exercise('stack'),/無作為/);
            const {validation} = exercise('blend');
            assert.deepEqual(validation.actual,folds.at(-1)[1].map(i=>trainRows[i].minutes));
            assert.deepEqual(validation.ensemble,validation.single);
            return {validation,testRowNumbers};
        }
        const first = run(rows);
        const changed = rows.map((r,i)=>first.testRowNumbers.includes(i+1)?{...r,volume:888,minutes:-500}:r);
        assert.deepEqual(run(changed),first);
    });
}

test('計算精度程度の差だけ0と表示し、小さい実測値の差や符号は保つ', () => {
    assert.equal(displayedResidual(2100,2100.0000000000005),0);
    assert.equal(displayedResidual(1e-18,0),1e-18);
    assert.ok(displayedResidual(2100,2100.000000001)<0);
    assert.equal(displayedResidual(400,2500),-2100);
    assert.equal(displayedResidual(81,18),63);
});
