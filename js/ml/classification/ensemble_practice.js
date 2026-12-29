import { createRawRowFolds } from '../model_selection.js';
import { comparePractice, fitFold } from '../ensemble_practice.js';
import { LogisticRegression } from './logistic.js';
import { SoftVotingClassifier, alignProbabilities } from './soft_voting.js';

// Class probability columns must have the same order in training and prediction.
function metaInputs(models, X, classes) {
    const columns = models.map(model => model.predictProba
        ? model.predictProba(X).map(row => alignProbabilities(row, model.classes, classes))
        : model.predict(X).map(pred => classes.map(c => Number(c === pred))));
    return X.map((_, i) => columns.flatMap(values => values[i]));
}

function smallestClass(rows, target) {
    const counts = new Map();
    for (const row of rows) counts.set(row[target], (counts.get(row[target]) || 0) + 1);
    return Math.min(...counts.values());
}

function stack(candidates, models, rows, target, classes, options) {
    const cv = Math.min(options.cv, smallestClass(rows, target));
    if (cv < 2) throw new Error('訓練側の各クラスに2件以上必要です。');
    const features = new Array(rows.length);
    const labels = new Array(rows.length);
    // Refit preprocessing and every base model inside each inner training fold.
    for (const split of createRawRowFolds(rows, target, { ...options, cv })) {
        const fold = fitFold(candidates, rows, target, options, split);
        const inputs = metaInputs(fold.models, fold.X, classes);
        split[1].forEach((index, i) => {
            features[index] = inputs[i];
            labels[index] = fold.y[i];
        });
    }
    const meta = new LogisticRegression({ maxIter: 1000 });
    meta.fit(features, labels);
    return {
        classes: meta.classes,
        predict: X => meta.predict(metaInputs(models, X, classes)),
        predictProba: X => meta.predictProba(metaInputs(models, X, classes))
    };
}

/** Use one fixed CV fold for practice. Never accept the final test set here. */
export function practiceEnsemble(kind, candidates, rows, target, classes, settings) {
    const options = { ...settings, task: 'classification', stratified: true };
    if (kind === 'stack' && options.splitStrategy !== 'random') {
        throw new Error('スタッキングは無作為分割で利用できます。');
    }
    const build = (models, training) => kind === 'stack'
        ? stack(candidates, models, training, target, classes, options)
        : new SoftVotingClassifier(models, classes);

    // A minority with only two examples may not support another inner split.
    return comparePractice(candidates, rows, target, options, build,
        training => kind !== 'stack' || smallestClass(training, target) >= 2);
}
