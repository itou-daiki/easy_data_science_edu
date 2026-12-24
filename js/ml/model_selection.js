/**
 * model_selection.js - Train/test splitting, cross-validation, and grid search
 *
 * All functions are pure where feasible: input arrays are never mutated.
 * @module model_selection
 */

import {
  rSquared,
  accuracy as accuracyMetric,
  meanSquaredError,
  meanAbsoluteError,
  f1Score,
  precisionScore,
  recallScore,
} from './metrics.js';
import { isUsableTarget, prepareTrainValidationFeatures, timeBlocks, timeBlockStart } from './preprocessing.js';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * Deterministic pseudo-random number generator (Mulberry32).
 * Returns a function that produces values in [0, 1).
 * @param {number} seed
 * @returns {() => number}
 */
function _createRng(seed) {
  let s = seed | 0;
  return function () {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Fisher-Yates shuffle (returns a new array, does not mutate input).
 * @param {Array} arr
 * @param {() => number} rng
 * @returns {Array}
 */
function _shuffle(arr, rng) {
  const result = [...arr];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = result[i];
    result[i] = result[j];
    result[j] = tmp;
  }
  return result;
}

/**
 * Select elements from an array by index.
 * @param {Array} arr
 * @param {number[]} indices
 * @returns {Array}
 */
function _selectByIndices(arr, indices) {
  return indices.map((i) => arr[i]);
}

/**
 * Validate that X and y have matching lengths.
 * @param {Array} X
 * @param {Array} y
 * @param {string} context
 */
function _validateXY(X, y, context) {
  if (!Array.isArray(X) || !Array.isArray(y)) {
    throw new Error(`${context}: X and y must be arrays`);
  }
  if (X.length === 0) {
    throw new Error(`${context}: X must not be empty`);
  }
  if (X.length !== y.length) {
    throw new Error(`${context}: X (${X.length}) and y (${y.length}) must have the same length`);
  }
}

/**
 * Look up the scoring function by name.
 * @param {string} scoring
 * @returns {(yTrue: Array, yPred: Array) => number}
 */
function _getScorer(scoring) {
  const SCORERS = {
    r2: rSquared,
    accuracy: accuracyMetric,
    mse: (yt, yp) => -meanSquaredError(yt, yp), // negate so higher is better
    neg_mse: (yt, yp) => -meanSquaredError(yt, yp),
    mae: (yt, yp) => -meanAbsoluteError(yt, yp),
    neg_mae: (yt, yp) => -meanAbsoluteError(yt, yp),
    f1: (yt, yp) => f1Score(yt, yp, 'macro'),
    precision: (yt, yp) => precisionScore(yt, yp, 'macro'),
    recall: (yt, yp) => recallScore(yt, yp, 'macro'),
  };

  const fn = SCORERS[scoring];
  if (!fn) {
    throw new Error(
      `Unknown scoring metric "${scoring}". Supported: ${Object.keys(SCORERS).join(', ')}`
    );
  }
  return fn;
}

// ===========================================================================
// trainTestSplit
// ===========================================================================

/**
 * Split arrays X and y into random train and test subsets.
 *
 * @param {Array<Array<*>>} X - Feature matrix (2D)
 * @param {Array<*>} y - Target array (1D)
 * @param {Object} [options]
 * @param {number} [options.testSize=0.2] - Fraction of data for the test set (0, 1)
 * @param {number} [options.randomState=42] - Seed for the PRNG
 * @param {boolean} [options.shuffle=true] - Whether to shuffle before splitting
 * @param {boolean} [options.stratify=false] - Stratified split (preserves class proportions in y)
 * @returns {{ XTrain: Array[], XTest: Array[], yTrain: Array, yTest: Array }}
 */
export function trainTestSplit(X, y, options = {}) {
  _validateXY(X, y, 'trainTestSplit');
  const {
    testSize = 0.2,
    randomState = 42,
    shuffle = true,
    stratify = false,
  } = options;

  if (testSize <= 0 || testSize >= 1) {
    throw new Error('trainTestSplit: testSize must be between 0 and 1 (exclusive)');
  }

  const n = X.length;
  const rng = _createRng(randomState);

  let trainIndices;
  let testIndices;

  if (stratify) {
    // Group indices by class
    const classIndices = new Map();
    for (let i = 0; i < n; i++) {
      const cls = y[i];
      if (!classIndices.has(cls)) classIndices.set(cls, []);
      classIndices.get(cls).push(i);
    }

    trainIndices = [];
    testIndices = [];

    for (const [cls, indices] of classIndices) {
      if (indices.length < 2) {
        throw new Error(
          `trainTestSplit: class "${cls}" has only ${indices.length} sample; ` +
          'stratified split requires at least 2 samples per class'
        );
      }
      const shuffled = shuffle ? _shuffle(indices, rng) : [...indices];
      const nTest = Math.min(shuffled.length - 1, Math.max(1, Math.round(shuffled.length * testSize)));
      testIndices.push(...shuffled.slice(0, nTest));
      trainIndices.push(...shuffled.slice(nTest));
    }

    // Shuffle the combined indices for good measure
    if (shuffle) {
      trainIndices = _shuffle(trainIndices, rng);
      testIndices = _shuffle(testIndices, rng);
    }
  } else {
    const indices = Array.from({ length: n }, (_, i) => i);
    const ordered = shuffle ? _shuffle(indices, rng) : indices;
    const nTest = Math.max(1, Math.round(n * testSize));
    testIndices = ordered.slice(0, nTest);
    trainIndices = ordered.slice(nTest);
  }

  return {
    XTrain: _selectByIndices(X, trainIndices),
    XTest: _selectByIndices(X, testIndices),
    yTrain: _selectByIndices(y, trainIndices),
    yTest: _selectByIndices(y, testIndices),
  };
}

// ===========================================================================
// KFold
// ===========================================================================

/**
 * K-Fold cross-validation iterator.
 *
 * @example
 * const kf = new KFold({ nSplits: 5 });
 * for (const [trainIdx, testIdx] of kf.split(X)) {
 *   // ...
 * }
 */
export class KFold {
  /**
   * @param {Object} [options]
   * @param {number} [options.nSplits=5]
   * @param {boolean} [options.shuffle=true]
   * @param {number} [options.randomState=42]
   */
  constructor({ nSplits = 5, shuffle = true, randomState = 42 } = {}) {
    if (nSplits < 2) throw new Error('KFold: nSplits must be >= 2');
    /** @type {number} */
    this.nSplits = nSplits;
    /** @type {boolean} */
    this.shuffle = shuffle;
    /** @type {number} */
    this.randomState = randomState;
  }

  /**
   * Generate train/test index pairs.
   * @param {Array} X - Used only for its length
   * @yields {[number[], number[]]} [trainIndices, testIndices]
   */
  *split(X) {
    if (!Array.isArray(X) || X.length === 0) {
      throw new Error('KFold.split: X must be a non-empty array');
    }
    const n = X.length;
    if (this.nSplits > n) {
      throw new Error(`KFold.split: nSplits (${this.nSplits}) cannot exceed number of samples (${n})`);
    }

    const rng = _createRng(this.randomState);
    const indices = Array.from({ length: n }, (_, i) => i);
    const ordered = this.shuffle ? _shuffle(indices, rng) : [...indices];

    const foldSize = Math.floor(n / this.nSplits);
    const remainder = n % this.nSplits;

    let start = 0;
    for (let fold = 0; fold < this.nSplits; fold++) {
      // Distribute remainder across the first `remainder` folds
      const currentFoldSize = foldSize + (fold < remainder ? 1 : 0);
      const end = start + currentFoldSize;

      const testIdx = ordered.slice(start, end);
      const trainIdx = [...ordered.slice(0, start), ...ordered.slice(end)];

      yield [trainIdx, testIdx];
      start = end;
    }
  }
}

// ===========================================================================
// StratifiedKFold
// ===========================================================================

/**
 * Stratified K-Fold: each fold preserves the class distribution of y.
 *
 * @example
 * const skf = new StratifiedKFold({ nSplits: 5 });
 * for (const [trainIdx, testIdx] of skf.split(X, y)) {
 *   // ...
 * }
 */
export class StratifiedKFold {
  /**
   * @param {Object} [options]
   * @param {number} [options.nSplits=5]
   * @param {boolean} [options.shuffle=true]
   * @param {number} [options.randomState=42]
   */
  constructor({ nSplits = 5, shuffle = true, randomState = 42 } = {}) {
    if (nSplits < 2) throw new Error('StratifiedKFold: nSplits must be >= 2');
    /** @type {number} */
    this.nSplits = nSplits;
    /** @type {boolean} */
    this.shuffle = shuffle;
    /** @type {number} */
    this.randomState = randomState;
  }

  /**
   * Generate stratified train/test index pairs.
   * @param {Array} X - Used only for its length
   * @param {Array} y - Class labels for stratification
   * @yields {[number[], number[]]} [trainIndices, testIndices]
   */
  *split(X, y) {
    if (!Array.isArray(X) || !Array.isArray(y)) {
      throw new Error('StratifiedKFold.split: X and y must be arrays');
    }
    if (X.length !== y.length) {
      throw new Error('StratifiedKFold.split: X and y must have the same length');
    }
    if (X.length === 0) {
      throw new Error('StratifiedKFold.split: arrays must not be empty');
    }

    const rng = _createRng(this.randomState);

    // Group indices by class
    const classIndices = new Map();
    for (let i = 0; i < y.length; i++) {
      const cls = y[i];
      if (!classIndices.has(cls)) classIndices.set(cls, []);
      classIndices.get(cls).push(i);
    }

    // Validate that each class has enough samples
    for (const [cls, indices] of classIndices) {
      if (indices.length < this.nSplits) {
        throw new Error(
          `StratifiedKFold: class "${cls}" has only ${indices.length} samples, ` +
          `but nSplits=${this.nSplits} requires at least ${this.nSplits}`
        );
      }
    }

    // Shuffle within each class if requested
    const shuffledClassIndices = new Map();
    for (const [cls, indices] of classIndices) {
      shuffledClassIndices.set(cls, this.shuffle ? _shuffle(indices, rng) : [...indices]);
    }

    // For each fold, pick the corresponding slice from each class
    for (let fold = 0; fold < this.nSplits; fold++) {
      const testIdx = [];
      const trainIdx = [];

      for (const [, indices] of shuffledClassIndices) {
        const foldSize = Math.floor(indices.length / this.nSplits);
        const remainder = indices.length % this.nSplits;

        // Compute start/end for this fold within this class
        let start = 0;
        for (let f = 0; f < fold; f++) {
          start += foldSize + (f < remainder ? 1 : 0);
        }
        const currentFoldSize = foldSize + (fold < remainder ? 1 : 0);
        const end = start + currentFoldSize;

        testIdx.push(...indices.slice(start, end));
        trainIdx.push(...indices.slice(0, start), ...indices.slice(end));
      }

      yield [trainIdx, testIdx];
    }
  }
}

/** K-fold iterator that keeps every group wholly in one validation fold. */
export class GroupKFold {
  constructor({ nSplits = 5, shuffle = true, randomState = 42 } = {}) {
    if (nSplits < 2) throw new Error('GroupKFold: nSplits must be >= 2');
    this.nSplits = nSplits;
    this.shuffle = shuffle;
    this.randomState = randomState;
  }

  *split(X, groups) {
    if (!Array.isArray(X) || !Array.isArray(groups) || X.length === 0 || X.length !== groups.length) {
      throw new Error('GroupKFold.split: X and groups must have the same non-zero length');
    }
    const byGroup = new Map();
    groups.forEach((group, index) => {
      if (group == null || (typeof group === 'string' && group.trim() === '')) {
        throw new Error('GroupKFold.split: groups must not contain missing values');
      }
      if (!byGroup.has(group)) byGroup.set(group, []);
      byGroup.get(group).push(index);
    });
    if (byGroup.size < this.nSplits) {
      throw new Error(`GroupKFold.split: ${this.nSplits} folds require at least ${this.nSplits} distinct groups`);
    }
    const rng = _createRng(this.randomState);
    let grouped = [...byGroup.entries()];
    if (this.shuffle) grouped = _shuffle(grouped, rng);
    grouped.sort((a, b) => b[1].length - a[1].length);
    const foldGroups = Array.from({ length: this.nSplits }, () => []);
    const foldSizes = Array(this.nSplits).fill(0);
    for (const entry of grouped) {
      const smallestFold = foldSizes.indexOf(Math.min(...foldSizes));
      foldGroups[smallestFold].push(entry);
      foldSizes[smallestFold] += entry[1].length;
    }
    const allIndices = Array.from({ length: X.length }, (_, index) => index);
    for (const fold of foldGroups) {
      const testSet = new Set(fold.flatMap(([, indices]) => indices));
      yield [allIndices.filter(index => !testSet.has(index)), [...testSet]];
    }
  }
}

/** Expanding-window validation. Omit times only when each row is its own ordered time step. */
export class TimeSeriesSplit {
  constructor({ nSplits = 5, gap = 0 } = {}) {
    if (!Number.isInteger(nSplits) || nSplits < 2) throw new Error('TimeSeriesSplit: nSplits must be an integer >= 2');
    if (!Number.isInteger(gap) || gap < 0) throw new Error('時系列CVのgapには0以上の整数を指定してください。');
    this.nSplits = nSplits;
    this.gap = gap;
  }

  /**
   * @param {Array} X
   * @param {Array|null} times Optional timestamps, in X's original order.
   * @param {string} column Name of the time column for input errors.
   */
  *split(X, times = null, column = 'time') {
    if (!Array.isArray(X) || X.length === 0) throw new Error('TimeSeriesSplit.split: X must be a non-empty array');
    if (times !== null && (!Array.isArray(times) || times.length !== X.length)) {
      throw new Error('時系列CVではデータ行と同じ数の時刻が必要です。');
    }
    const order = times === null ? Array.from(X.keys()) : times;
    const { indices, starts } = timeBlocks(order, column);
    const testSize = Math.floor(starts.length / (this.nSplits + 1));
    if (testSize < 1) {
      throw new Error(`時系列CVの${this.nSplits}分割には異なる時刻が${this.nSplits + 1}つ以上必要です。分割数を減らしてください。`);
    }
    const firstTestBlock = starts.length - this.nSplits * testSize;
    for (let splitIndex = 0; splitIndex < this.nSplits; splitIndex++) {
      const block = firstTestBlock + splitIndex * testSize;
      const testStart = starts[block];
      const testEnd = starts[block + testSize] ?? X.length;
      const trainEnd = timeBlockStart(starts, testStart - this.gap);
      if (trainEnd < 2) throw new Error('時系列CVの訓練データが2行未満です。分割数やgapを小さくしてください。');
      yield [indices.slice(0, trainEnd), indices.slice(testStart, testEnd)];
    }
  }
}

// ===========================================================================
// crossValidate
// ===========================================================================

/**
 * Perform k-fold cross-validation on a model.
 *
 * The model must implement:
 *   - `fit(X, y)` - Train the model
 *   - `predict(X)` - Return predictions
 *
 * A fresh model instance is created for each fold by cloning parameters.
 * If the model has a `clone()` method it is preferred; otherwise
 * the model's constructor is called with no arguments.
 *
 * @param {{ fit(X: Array[], y: Array): void, predict(X: Array[]): Array }} model
 * @param {Array<Array<*>>} X - Feature matrix
 * @param {Array<*>} y - Target array
 * @param {Object} [options]
 * @param {number} [options.cv=5] - Number of folds
 * @param {'r2'|'accuracy'|'mse'|'neg_mse'|'mae'|'neg_mae'|'f1'|'precision'|'recall'} [options.scoring='r2']
 * @param {boolean} [options.stratified=false] - Preserve class proportions across folds
 * @returns {number[]} Array of scores, one per fold
 */
export function crossValidate(model, X, y, options = {}) {
  _validateXY(X, y, 'crossValidate');
  const { cv = 5, scoring = 'r2', stratified = false } = options;

  const scorer = _getScorer(scoring);
  const splitter = stratified
    ? new StratifiedKFold({ nSplits: cv, shuffle: true, randomState: 42 })
    : new KFold({ nSplits: cv, shuffle: true, randomState: 42 });

  const scores = [];
  const folds = stratified ? splitter.split(X, y) : splitter.split(X);
  let foldIndex = 0;
  for (const [trainIdx, testIdx] of folds) {
    const XTrain = _selectByIndices(X, trainIdx);
    const yTrain = _selectByIndices(y, trainIdx);
    const XTest = _selectByIndices(X, testIdx);
    const yTest = _selectByIndices(y, testIdx);

    // Clone the model for each fold to avoid leaking state
    const foldModel = _cloneModel(model);
    foldModel.fit(XTrain, yTrain);
    const yPred = foldModel.predict(XTest);

    scores.push(scorer(yTest, yPred));
  }

  return scores;
}

/**
 * Attempt to clone a model. Tries clone() method first, then constructor.
 * @param {Object} model
 * @returns {Object}
 */
function _cloneModel(model) {
  if (typeof model.clone === 'function') {
    return model.clone();
  }
  try {
    const Constructor = model.constructor;
    if (Constructor && Constructor !== Object) {
      const params = typeof model.getParams === 'function'
        ? model.getParams()
        : (model.params || {});
      return new Constructor(params);
    }
  } catch {
    // ignore
  }
  return model;
}

// ===========================================================================
// gridSearch
// ===========================================================================

/**
 * Exhaustive grid search over parameter combinations.
 *
 * @param {Function} ModelClass - Constructor for the model (called as `new ModelClass(params)`)
 * @param {Object<string, Array<*>>} paramGrid - Parameter name -> array of candidate values
 * @param {Array<Array<*>>} X - Feature matrix
 * @param {Array<*>} y - Target array
 * @param {Object} [options]
 * @param {number} [options.cv=3] - Number of CV folds
 * @param {'r2'|'accuracy'|'mse'|'neg_mse'|'mae'|'neg_mae'|'f1'|'precision'|'recall'} [options.scoring='r2']
 * @param {boolean} [options.stratified=false] - Preserve class proportions across folds
 * @returns {{
 *   bestParams: Object,
 *   bestScore: number,
 *   results: Array<{ params: Object, meanScore: number, scores: number[] }>
 * }}
 */
export function gridSearch(ModelClass, paramGrid, X, y, options = {}) {
  _validateXY(X, y, 'gridSearch');
  const { cv = 3, scoring = 'r2', stratified = false } = options;

  if (typeof ModelClass !== 'function') {
    throw new Error('gridSearch: ModelClass must be a constructor function');
  }

  const paramNames = Object.keys(paramGrid);
  const paramValues = paramNames.map((k) => paramGrid[k]);
  const combinations = _cartesianProduct(paramValues);

  let bestScore = -Infinity;
  let bestParams = null;
  const results = [];

  for (const combo of combinations) {
    const params = {};
    paramNames.forEach((name, i) => {
      params[name] = combo[i];
    });

    const model = new ModelClass(params);
    const scores = crossValidate(model, X, y, { cv, scoring, stratified });
    const meanScore = scores.reduce((s, v) => s + v, 0) / scores.length;

    results.push({ params: { ...params }, meanScore, scores: [...scores] });

    if (meanScore > bestScore) {
      bestScore = meanScore;
      bestParams = { ...params };
    }
  }

  // Sort results by descending mean score
  results.sort((a, b) => b.meanScore - a.meanScore);

  return { bestParams, bestScore, results };
}

// ===========================================================================
// Preprocessing-aware cross-validation
// ===========================================================================

/**
 * Perform cross-validation while fitting preprocessing inside each fold.
 *
 * Use this for model comparison on raw row objects. The validation fold is not
 * used to fit imputers, encoders, transformations, feature selection, or scaler.
 *
 * @param {Function} ModelClass - Constructor for the model
 * @param {Object[]} rawRows - Array of row objects including target column
 * @param {string} targetCol - Target column name
 * @param {Object} [options]
 * @param {Object} [options.params={}] - Model parameters
 * @param {number} [options.cv=5] - Number of folds
 * @param {'r2'|'accuracy'|'mse'|'neg_mse'|'mae'|'neg_mae'|'f1'|'precision'|'recall'} [options.scoring='r2']
 * @param {boolean} [options.stratified=false] - Preserve class proportions
 * @param {'regression'|'classification'} [options.task='regression'] - ML task
 * @param {number} [options.randomState=42] - Fold shuffle seed
 * @returns {number[]} Array of scores, one per fold
 */
export function crossValidateWithPreprocessing(ModelClass, rawRows, targetCol, options = {}) {
  const {
    params = {},
    cv = 5,
    scoring = 'r2',
    stratified = false,
    task = stratified ? 'classification' : 'regression',
    randomState = 42,
    splitStrategy = 'random',
    splitColumn = null,
    splitGap = 0,
  } = options;

  if (typeof ModelClass !== 'function') {
    throw new Error('crossValidateWithPreprocessing: ModelClass must be a constructor function');
  }
  const rows = _filterModelRows(rawRows, targetCol, task);
  if (rows.length === 0) {
    throw new Error('crossValidateWithPreprocessing: no valid rows');
  }

  const folds = createRawRowFolds(rows, targetCol, {
    task,
    cv,
    stratified,
    randomState,
    splitStrategy,
    splitColumn,
    splitGap,
  });
  const scorer = _getScorer(scoring);
  const scores = [];
  let foldIndex = 0;

  for (const [trainIdx, testIdx] of folds) {
    const trainRows = _selectByIndices(rows, trainIdx);
    const validationRows = _selectByIndices(rows, testIdx);
    const { XTrain, XTest, yTrain, yTest } = prepareTrainValidationFeatures(
      trainRows,
      validationRows,
      targetCol,
      { ...options, task }
    );

    const model = new ModelClass({ randomState: randomState + foldIndex, ...params });
    model.fit(XTrain, yTrain);
    const yPred = model.predict(XTest);
    const score = scorer(yTest, yPred);
    if (!Number.isFinite(score)) {
      throw new Error(`crossValidateWithPreprocessing: fold ${foldIndex + 1} produced an undefined score`);
    }
    scores.push(score);
    foldIndex++;
  }

  return scores;
}

/**
 * Exhaustive grid search with preprocessing fitted inside each CV fold.
 *
 * @param {Function} ModelClass - Constructor for the model
 * @param {Object<string, Array<*>>} paramGrid - Parameter name -> candidate values
 * @param {Object[]} rawRows - Array of row objects including target column
 * @param {string} targetCol - Target column name
 * @param {Object} [options]
 * @returns {{
 *   bestParams: Object,
 *   bestScore: number,
 *   results: Array<{ params: Object, meanScore: number, scores: number[] }>
 * }}
 */
export function gridSearchWithPreprocessing(ModelClass, paramGrid, rawRows, targetCol, options = {}) {
  if (typeof ModelClass !== 'function') {
    throw new Error('gridSearchWithPreprocessing: ModelClass must be a constructor function');
  }

  const paramNames = Object.keys(paramGrid);
  const paramValues = paramNames.map((k) => paramGrid[k]);
  const combinations = _cartesianProduct(paramValues);

  let bestScore = -Infinity;
  let bestParams = null;
  const results = [];

  for (const combo of combinations) {
    const params = {};
    paramNames.forEach((name, i) => {
      params[name] = combo[i];
    });

    const scores = crossValidateWithPreprocessing(ModelClass, rawRows, targetCol, {
      ...options,
      params
    });
    const meanScore = scores.reduce((s, v) => s + v, 0) / scores.length;

    results.push({ params: { ...params }, meanScore, scores: [...scores] });

    if (meanScore > bestScore) {
      bestScore = meanScore;
      bestParams = { ...params };
    }
  }

  results.sort((a, b) => b.meanScore - a.meanScore);

  return { bestParams, bestScore, results };
}

function _filterModelRows(rawRows, targetCol, task) {
  if (!Array.isArray(rawRows) || rawRows.length === 0) {
    throw new Error('crossValidateWithPreprocessing: rawRows must be a non-empty array');
  }
  return rawRows.filter(row => isUsableTarget(row?.[targetCol], task));
}

/**
 * Build the folds used for preprocessing-aware CV. For classification, reject a
 * fold whose training rows lack a class: it could not be learned or encoded.
 * @param {Object[]} rows - Rows with a usable target
 * @param {string} targetCol
 * @param {Object} options
 * @returns {Array<[number[], number[]]>}
 */
export function createRawRowFolds(rows, targetCol, options) {
  const folds = [..._splitRawRows(rows, targetCol, options)];
  if (options.task !== 'classification') return folds;

  const classes = new Set(rows.map(row => row[targetCol]));
  folds.forEach(([trainIdx], index) => {
    const trainClasses = new Set(trainIdx.map(i => rows[i][targetCol]));
    const missing = [...classes].filter(label => !trainClasses.has(label));
    if (missing.length === 0) return;
    const advice = {
      time: '早い時期から全クラスがそろうデータが必要です。分割数・gap・テスト割合を小さくするか、目的変数を見直してください。',
      group: '各クラスが複数のグループに分かれている必要があります。分割数かグループ列を見直してください。',
    }[options.splitStrategy] ?? '分割数を減らしてください。';
    const method = { time: '時系列CV', group: 'グループCV' }[options.splitStrategy] ?? '交差検証';
    throw new Error(`${method}の${index + 1}番目の分割では、訓練側（${trainIdx.length}件）にクラス「${missing.join('」「')}」がありません。${advice}`);
  });
  return folds;
}

function _splitRawRows(rows, targetCol, options) {
  const { cv, stratified = false, randomState = 42, splitStrategy = 'random', splitColumn, splitGap = 0 } = options;
  if (splitStrategy === 'group') {
    if (!splitColumn) throw new Error('グループCVにはグループ列を指定してください。');
    const groups = rows.map(row => row[splitColumn]);
    return new GroupKFold({ nSplits: cv, shuffle: true, randomState }).split(rows, groups);
  }
  if (splitStrategy === 'time') {
    if (!splitColumn) throw new Error('時系列CVには時刻列を指定してください。');
    return new TimeSeriesSplit({ nSplits: cv, gap: Number(splitGap) })
      .split(rows, rows.map(row => row[splitColumn]), splitColumn);
  }
  if (splitStrategy !== 'random') throw new Error(`未知の分割方法です: ${splitStrategy}`);
  const yForSplit = rows.map(row => row[targetCol]);
  const splitter = stratified
    ? new StratifiedKFold({ nSplits: cv, shuffle: true, randomState })
    : new KFold({ nSplits: cv, shuffle: true, randomState });
  return stratified ? splitter.split(rows, yForSplit) : splitter.split(rows);
}

function _subsampleTrainingRows(rows, targetCol, requestedSize, stratified, rng) {
  const size = Math.min(rows.length, Math.max(2, requestedSize));
  if (!stratified) return _shuffle(rows, rng).slice(0, size);

  const groups = new Map();
  for (const row of rows) {
    const label = row[targetCol];
    if (!groups.has(label)) groups.set(label, []);
    groups.get(label).push(row);
  }
  if (size < groups.size) return null;

  const selected = [];
  const remainder = [];
  for (const group of groups.values()) {
    const shuffled = _shuffle(group, rng);
    selected.push(shuffled[0]);
    remainder.push(...shuffled.slice(1));
  }
  selected.push(..._shuffle(remainder, rng).slice(0, size - selected.length));
  return _shuffle(selected, rng);
}

/**
 * Generate the Cartesian product of multiple arrays.
 * @param {Array<Array<*>>} arrays
 * @returns {Array<Array<*>>}
 *
 * @example
 * _cartesianProduct([[1,2],['a','b']]) => [[1,'a'],[1,'b'],[2,'a'],[2,'b']]
 */
function _cartesianProduct(arrays) {
  if (arrays.length === 0) return [[]];
  return arrays.reduce(
    (acc, curr) => {
      const expanded = [];
      for (const existing of acc) {
        for (const val of curr) {
          expanded.push([...existing, val]);
        }
      }
      return expanded;
    },
    [[]]
  );
}

// ===========================================================================
// permutationImportance
// ===========================================================================

/**
 * Compute permutation feature importance.
 *
 * For each feature, shuffle its values nRepeats times and measure
 * the decrease in model score compared to the baseline.
 *
 * @param {{ predict(X: Array[]): Array }} model - A fitted model
 * @param {Array<Array<number>>} X - Feature matrix
 * @param {Array<number>} y - Target array
 * @param {Object} [options]
 * @param {'r2'|'accuracy'|'f1'|string} [options.scoring='r2']
 * @param {number} [options.nRepeats=5]
 * @param {number} [options.randomState=42]
 * @returns {{ importances: number[][], importancesMean: number[], importancesStd: number[] }}
 */
export function permutationImportance(model, X, y, options = {}) {
  _validateXY(X, y, 'permutationImportance');
  const { scoring = 'r2', nRepeats = 5, randomState = 42 } = options;
  const scorer = _getScorer(scoring);
  const rng = _createRng(randomState);

  // Baseline score
  const yPredBaseline = model.predict(X);
  const baselineScore = scorer(y, yPredBaseline);

  const nFeatures = X[0].length;
  const importances = []; // [nFeatures][nRepeats]

  for (let f = 0; f < nFeatures; f++) {
    const featureScores = [];
    for (let r = 0; r < nRepeats; r++) {
      // Create a copy of X with feature f shuffled
      const XShuffled = X.map(row => [...row]);
      const colValues = XShuffled.map(row => row[f]);
      const shuffledCol = _shuffle(colValues, rng);
      for (let i = 0; i < XShuffled.length; i++) {
        XShuffled[i][f] = shuffledCol[i];
      }

      const yPredShuffled = model.predict(XShuffled);
      const shuffledScore = scorer(y, yPredShuffled);
      featureScores.push(baselineScore - shuffledScore);
    }
    importances.push(featureScores);
  }

  const importancesMean = importances.map(scores =>
    scores.reduce((a, b) => a + b, 0) / scores.length
  );
  const importancesStd = importances.map((scores, i) => {
    const mean = importancesMean[i];
    return Math.sqrt(scores.reduce((a, v) => a + (v - mean) ** 2, 0) / scores.length);
  });

  return { importances, importancesMean, importancesStd };
}

// ===========================================================================
// learningCurve
// ===========================================================================

/**
 * Compute learning curve: train and validation scores at varying training sizes.
 *
 * @param {Function} ModelClass - Constructor for the model
 * @param {Object} params - Parameters for the model constructor
 * @param {Array<Array<number>>} X - Feature matrix
 * @param {Array<number>} y - Target array
 * @param {Object} [options]
 * @param {number[]} [options.trainSizes] - Fractions of training data (default [0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
 * @param {number} [options.cv=3]
 * @param {'r2'|'accuracy'|'f1'|string} [options.scoring='r2']
 * @param {boolean} [options.stratified=false] - Preserve class proportions across folds
 * @returns {{ trainSizes: number[], trainScoresMean: number[], trainScoresStd: number[], testScoresMean: number[], testScoresStd: number[] }}
 */
export function learningCurve(ModelClass, params, X, y, options = {}) {
  _validateXY(X, y, 'learningCurve');
  const {
    trainSizes = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    cv = 3,
    scoring = 'r2',
    stratified = false,
  } = options;

  const scorer = _getScorer(scoring);
  const splitter = stratified
    ? new StratifiedKFold({ nSplits: cv, shuffle: true, randomState: 42 })
    : new KFold({ nSplits: cv, shuffle: true, randomState: 42 });

  const actualSizes = [];
  const trainScoresMean = [];
  const trainScoresStd = [];
  const testScoresMean = [];
  const testScoresStd = [];

  for (const sizeFrac of trainSizes) {
    const foldTrainScores = [];
    const foldTestScores = [];

    const folds = stratified ? splitter.split(X, y) : splitter.split(X);
    for (const [trainIdx, testIdx] of folds) {
      const XTrainFull = _selectByIndices(X, trainIdx);
      const yTrainFull = _selectByIndices(y, trainIdx);
      const XTest = _selectByIndices(X, testIdx);
      const yTest = _selectByIndices(y, testIdx);

      // Subsample training data
      const nSubsample = Math.max(2, Math.round(XTrainFull.length * sizeFrac));
      const XTrainSub = XTrainFull.slice(0, nSubsample);
      const yTrainSub = yTrainFull.slice(0, nSubsample);

      const model = new ModelClass(params);
      model.fit(XTrainSub, yTrainSub);

      const yPredTrain = model.predict(XTrainSub);
      const yPredTest = model.predict(XTest);

      foldTrainScores.push(scorer(yTrainSub, yPredTrain));
      foldTestScores.push(scorer(yTest, yPredTest));
    }

    const trainMean = foldTrainScores.reduce((a, b) => a + b, 0) / foldTrainScores.length;
    const testMean = foldTestScores.reduce((a, b) => a + b, 0) / foldTestScores.length;
    const trainStd = Math.sqrt(foldTrainScores.reduce((a, v) => a + (v - trainMean) ** 2, 0) / foldTrainScores.length);
    const testStd = Math.sqrt(foldTestScores.reduce((a, v) => a + (v - testMean) ** 2, 0) / foldTestScores.length);

    actualSizes.push(Math.round(X.length * (1 - 1 / cv) * sizeFrac));
    trainScoresMean.push(trainMean);
    trainScoresStd.push(trainStd);
    testScoresMean.push(testMean);
    testScoresStd.push(testStd);
  }

  return { trainSizes: actualSizes, trainScoresMean, trainScoresStd, testScoresMean, testScoresStd };
}

/**
 * Compute a learning curve while fitting preprocessing inside every fold and
 * every training-size subset.
 *
 * @param {Function} ModelClass
 * @param {Object} params
 * @param {Object[]} rawRows
 * @param {string} targetCol
 * @param {Object} [options]
 * @returns {{ trainSizes: number[], trainScoresMean: number[], trainScoresStd: number[], testScoresMean: number[], testScoresStd: number[] }}
 */
export function learningCurveWithPreprocessing(ModelClass, params, rawRows, targetCol, options = {}) {
  const {
    trainSizes = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
    cv = 3,
    scoring = 'r2',
    stratified = false,
    task = stratified ? 'classification' : 'regression',
    randomState = 42,
    splitStrategy = 'random',
    splitColumn = null,
    splitGap = 0,
  } = options;
  const rows = _filterModelRows(rawRows, targetCol, task);
  const folds = createRawRowFolds(rows, targetCol, {
    task,
    cv,
    stratified,
    randomState,
    splitStrategy,
    splitColumn,
    splitGap,
  });
  // Every time-based training window is a prefix of the same ordered data.
  const timeStarts = splitStrategy === 'time'
    ? timeBlocks(rows.map(row => row[splitColumn]), splitColumn).starts
    : null;
  const classCount = stratified ? new Set(rows.map(row => row[targetCol])).size : 0;
  const scorer = _getScorer(scoring);
  const rng = _createRng(randomState);
  const result = {
    trainSizes: [],
    trainScoresMean: [],
    trainScoresStd: [],
    testScoresMean: [],
    testScoresStd: [],
  };

  for (const sizeFraction of trainSizes) {
    const trainScores = [];
    const testScores = [];
    const usedSizes = [];
    for (let foldIndex = 0; foldIndex < folds.length; foldIndex++) {
      const [trainIdx, testIdx] = folds[foldIndex];
      const fullTrainRows = _selectByIndices(rows, trainIdx);
      const validationRows = _selectByIndices(rows, testIdx);
      const minimumSize = stratified ? new Set(fullTrainRows.map(row => row[targetCol])).size : 2;
      const requestedSize = Math.max(minimumSize, Math.round(fullTrainRows.length * sizeFraction));
      const subset = timeStarts
        ? fullTrainRows.slice(timeBlockStart(timeStarts, fullTrainRows.length - requestedSize))
        : _subsampleTrainingRows(fullTrainRows, targetCol, requestedSize, stratified, rng);
      if (!subset) continue;
      // The most recent rows alone may not contain every class yet.
      if (stratified && new Set(subset.map(row => row[targetCol])).size < classCount) continue;

      const { XTrain, XTest, yTrain, yTest } = prepareTrainValidationFeatures(
        subset,
        validationRows,
        targetCol,
        { ...options, task }
      );
      const model = new ModelClass({ randomState: randomState + foldIndex, ...params });
      model.fit(XTrain, yTrain);
      const trainScore = scorer(yTrain, model.predict(XTrain));
      const testScore = scorer(yTest, model.predict(XTest));
      if (Number.isFinite(trainScore) && Number.isFinite(testScore)) {
        trainScores.push(trainScore);
        testScores.push(testScore);
        usedSizes.push(XTrain.length);
      }
    }

    if (trainScores.length === 0) continue;
    const trainMean = trainScores.reduce((sum, value) => sum + value, 0) / trainScores.length;
    const testMean = testScores.reduce((sum, value) => sum + value, 0) / testScores.length;
    result.trainSizes.push(Math.round(usedSizes.reduce((sum, value) => sum + value, 0) / usedSizes.length));
    result.trainScoresMean.push(trainMean);
    result.trainScoresStd.push(Math.sqrt(trainScores.reduce((sum, value) => sum + (value - trainMean) ** 2, 0) / trainScores.length));
    result.testScoresMean.push(testMean);
    result.testScoresStd.push(Math.sqrt(testScores.reduce((sum, value) => sum + (value - testMean) ** 2, 0) / testScores.length));
  }

  if (result.trainSizes.length === 0) {
    throw new Error('learningCurveWithPreprocessing: no valid learning-curve points');
  }
  return result;
}
