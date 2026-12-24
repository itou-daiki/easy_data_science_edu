/**
 * Soft voting: average class probabilities, then predict the largest average.
 * @module classification/soft_voting
 */

/**
 * Reorder one probability row from the model's class order to the shared order.
 * @param {number[]} proba
 * @param {number[]|undefined} sourceClasses
 * @param {number[]} targetClasses
 * @returns {number[]}
 */
export function alignProbabilities(proba, sourceClasses, targetClasses) {
    if (!Array.isArray(sourceClasses) || sourceClasses.length !== proba.length) {
        return targetClasses.map((_, idx) => proba[idx] || 0);
    }
    return targetClasses.map(cls => {
        const idx = sourceClasses.indexOf(cls);
        return idx === -1 ? 0 : (proba[idx] || 0);
    });
}

/** Ensemble of already fitted classifiers. */
export class SoftVotingClassifier {
    /**
     * @param {Object[]} models - Fitted models with predict and optionally predictProba
     * @param {number[]} classes - Shared class order
     */
    constructor(models, classes) {
        if (!models?.length) throw new Error('SoftVotingClassifier: models must not be empty');
        this.models = [...models];
        this.classes = [...classes];
    }

    /**
     * @param {number[][]} X
     * @returns {number[][]} Mean probabilities in `classes` order
     */
    predictProba(X) {
        // A model without probabilities contributes its predicted class as probability 1.
        const perModel = this.models.map(model => model.predictProba
            ? model.predictProba(X).map(row => alignProbabilities(row, model.classes, this.classes))
            : model.predict(X).map(label => this.classes.map(cls => cls === label ? 1 : 0)));
        return X.map((_, i) => this.classes.map((_, c) =>
            perModel.reduce((sum, rows) => sum + rows[i][c], 0) / perModel.length));
    }

    /**
     * @param {number[][]} X
     * @returns {number[]}
     */
    predict(X) {
        return this.predictProba(X).map(row => this.classes[row.indexOf(Math.max(...row))]);
    }

    /** @returns {Object} */
    getParams() {
        return { type: 'blend', nModels: this.models.length };
    }
}
