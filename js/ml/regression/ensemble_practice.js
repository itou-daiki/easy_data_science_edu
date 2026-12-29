import { createRawRowFolds } from '../model_selection.js';
import { comparePractice, fitFold } from '../ensemble_practice.js';
import { LinearRegression } from './linear.js';

function predictions(models, X) {
    const columns = models.map(model => model.predict(X));
    return X.map((_, i) => columns.map(column => column[i]));
}

function blend(models) {
    return {
        predict: X => predictions(models, X).map(row => row.reduce((a, b) => a + b, 0) / row.length)
    };
}

function stack(candidates, models, rows, target, options) {
    const inputs = [];
    const labels = [];
    // Fit the meta-model only on out-of-fold predictions. Refit preprocessing
    // in each inner fold, including when evaluating the outer practice fold.
    for (const split of createRawRowFolds(rows, target, options)) {
        const fold = fitFold(candidates, rows, target, options, split);
        const values = predictions(fold.models, fold.X);
        values.forEach((row, i) => {
            inputs.push(row);
            labels.push(fold.y[i]);
        });
    }
    const meta = new LinearRegression();
    meta.fit(inputs, labels);
    return { meta, predict: X => meta.predict(predictions(models, X)) };
}

export function practiceRegression(kind, candidates, rows, target, settings) {
    const options = { ...settings, task: 'regression', stratified: false };
    if (kind === 'stack' && options.splitStrategy !== 'random') {
        throw new Error('スタッキングは無作為分割で利用できます。');
    }
    const build = (models, training) => kind === 'stack'
        ? stack(candidates, models, training, target, options)
        : blend(models);
    return comparePractice(candidates, rows, target, options, build,
        training => kind !== 'stack' || training.length >= Math.max(4, options.cv));
}
