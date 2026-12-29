import { createRawRowFolds } from '../model_selection.js';
import { prepareTrainValidationFeatures } from '../preprocessing.js';
import { LogisticRegression } from './logistic.js';
import { SoftVotingClassifier, alignProbabilities } from './soft_voting.js';

function fitFold(candidates, rows, target, options, [fit, valid]) {
    const training = fit.map(i => rows[i]);
    const fold = prepareTrainValidationFeatures(training, valid.map(i => rows[i]), target, options);
    const models = candidates.map(({ cls, model }) => {
        const copy = new cls(model.getParams());
        copy.fit(fold.XTrain, fold.yTrain);
        return copy;
    });
    return { models, training, X: fold.XTest, y: fold.yTest };
}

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

    // New inputs use the full training partition, just like each single model.
    const model = build(candidates.map(c => c.model), rows);
    const split = createRawRowFolds(rows, target, options).at(-1);
    const fold = fitFold(candidates, rows, target, options, split);
    // Two minority examples suffice to train the full stack, but not a further
    // inner split in the outer training subset. Never fall back to test scores.
    if (kind === 'stack' && smallestClass(fold.training, target) < 2) {
        return { model, validation: null };
    }
    const validationModel = build(fold.models, fold.training);
    return {
        model,
        validation: {
            actual: fold.y,
            single: fold.models[0].predict(fold.X),
            ensemble: validationModel.predict(fold.X)
        }
    };
}
