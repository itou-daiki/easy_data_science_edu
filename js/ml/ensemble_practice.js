import { createRawRowFolds } from './model_selection.js';
import { prepareTrainValidationFeatures } from './preprocessing.js';

export function fitFold(candidates, rows, target, options, [fit, valid]) {
    const training = fit.map(i => rows[i]);
    const fold = prepareTrainValidationFeatures(training, valid.map(i => rows[i]), target, options);
    const models = candidates.map(({ cls, model }) => {
        const copy = new cls(model.getParams());
        copy.fit(fold.XTrain, fold.yTrain);
        return copy;
    });
    return { models, training, X: fold.XTest, y: fold.yTest };
}

// Practice always uses the last validation fold within the training partition.
// The full model is for new inputs only. Neither fit can access final test rows.
export function comparePractice(candidates, rows, target, options, build, canValidate) {
    // New inputs use the full training partition, just like each single model.
    const model = build(candidates.map(c => c.model), rows);
    const split = createRawRowFolds(rows, target, options).at(-1);
    const fold = fitFold(candidates, rows, target, options, split);
    if (!canValidate(fold.training)) return { model, validation: null };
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
