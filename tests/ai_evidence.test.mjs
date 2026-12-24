import { test } from 'node:test';
import assert from 'node:assert/strict';
import { unsupportedMetrics } from '../js/ai_evidence.js';
import { buildAnalysisContext } from '../js/ai_assistant.js';

const classification = { cvF1Mean: 0.6773, comparison: [{ mean: .6773 }, { mean: .5667 }] };
const revealed = { ...classification, accuracy: .76666667, macroF1: .6166, auc: .9 };
test('CVの比較表と開示後の指標を区別し、表示時の丸めや百分率を許容する', () => {
    assert.deepEqual(unsupportedMetrics('CV Macro F1 = 0.6773、CV Macro F1は0.567です。', classification), []);
    assert.deepEqual(unsupportedMetrics('正解率は76.7％、最終テストのMacro F1 = .6166', revealed), []);
    assert.deepEqual(unsupportedMetrics('Accuracy: 76.7%. AUC = 0.90', revealed), []);
    assert.deepEqual(unsupportedMetrics('Accuracy: 90%', revealed), ['accuracy']);
    assert.deepEqual(unsupportedMetrics('最終テストのMacro F1は0.6773', revealed), ['macroF1']);
    assert.deepEqual(unsupportedMetrics('CV Macro F1 = .6166', revealed), ['cvF1Mean']);
});
test('未開示の指標、MAEとRMSEの入れ違い、負のR²を確認し、目安は対象外とする', () => {
    const regression = {cvR2Mean: .84, testR2: -.4722, mae: 107.3566, rmse: 130.22};
    assert.deepEqual(unsupportedMetrics('正解率が0.9です。AUC = .95', classification), ['accuracy','auc']);
    assert.deepEqual(unsupportedMetrics('RMSE = 107.3566 / MAEは130.22', regression), ['rmse','mae']);
    assert.deepEqual(unsupportedMetrics('CV R² = .84 / Test R² = −0.472', regression), []);
    assert.deepEqual(unsupportedMetrics('テストの決定係数は0.4722', regression), ['testR2']);
    assert.deepEqual(unsupportedMetrics('正解率は0.9以上。MAEは1つの尺度。AUCは0.7ではなく、0.9です。', revealed), []);
    assert.deepEqual(unsupportedMetrics('例えばMAE = 1', {sampleCount: 4}), []);
});
test('マスク対象列を含む相関は渡さず、通常の相関は有効件数とともに残す', () => {
    const pair = {first:'x',second:'y',value:.95,n:3};
    const data = Array.from({length:3},(_,i)=>({学籍番号:100+i,x:i,y:i*2}));
    const make = first=>buildAnalysisContext({data,method:'EDA',characteristics:{numericColumns:['学籍番号','x','y']},
        resultSummary:{strongestCorrelation:{...pair,first}}}).resultSummary;
    assert.deepEqual(make('x').strongestCorrelation,pair);
    assert.equal(make('学籍番号').strongestCorrelation,undefined);
});
