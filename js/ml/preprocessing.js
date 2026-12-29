/**
 * preprocessing.js - Data preprocessing utilities for easyDataScience
 *
 * Provides scalers, encoders, imputers, and a full preprocessing pipeline.
 * All classes are immutable: fit/transform return new arrays, never mutating input.
 * Depends on globally available `math` (math.js) and `jStat`.
 *
 * @module preprocessing
 */
import { isIntegerCode, isPaddedCode } from '../data_input.js';

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/**
 * Compute the arithmetic mean of a numeric array, ignoring null/undefined/NaN.
 * @param {number[]} arr
 * @returns {number}
 */
function _mean(arr) {
  const valid = arr.filter(Number.isFinite);
  if (valid.length === 0) return 0;
  return valid.reduce((s, v) => s + v, 0) / valid.length;
}

/**
 * Compute sample standard deviation, ignoring null/undefined/NaN.
 * Uses Bessel's correction (N-1) when N > 1.
 * @param {number[]} arr
 * @param {number} [mu] - Pre-computed mean (avoids double pass).
 * @returns {number}
 */
function _std(arr, mu) {
  const valid = arr.filter(Number.isFinite);
  if (valid.length <= 1) return 0;
  const m = mu !== undefined ? mu : _mean(valid);
  const variance = valid.reduce((s, v) => s + (v - m) ** 2, 0) / (valid.length - 1);
  return Math.sqrt(variance);
}

/**
 * Compute the median of a numeric array, ignoring null/undefined/NaN.
 * @param {number[]} arr
 * @returns {number}
 */
function _median(arr) {
  const sorted = arr
    .filter(Number.isFinite)
    .slice()
    .sort((a, b) => a - b);
  if (sorted.length === 0) return 0;
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0
    ? sorted[mid]
    : (sorted[mid - 1] + sorted[mid]) / 2;
}

/**
 * Compute the mode (most frequent value) of an array, ignoring null/undefined/NaN.
 * Ties are broken by returning the first-encountered most-frequent value.
 * @param {number[]} arr
 * @returns {number}
 */
function _mode(arr) {
  const valid = arr.filter(Number.isFinite);
  if (valid.length === 0) return 0;
  const freq = new Map();
  for (const v of valid) {
    freq.set(v, (freq.get(v) || 0) + 1);
  }
  let bestVal = valid[0];
  let bestCount = 0;
  for (const [val, count] of freq) {
    if (count > bestCount) {
      bestCount = count;
      bestVal = val;
    }
  }
  return bestVal;
}

/**
 * Extract a column from a 2D array.
 * @param {Array<Array<*>>} data
 * @param {number} colIdx
 * @returns {Array<*>}
 */
function _column(data, colIdx) {
  return data.map((row) => row[colIdx]);
}

/**
 * Validate that data is a non-empty 2D array.
 * @param {*} data
 * @param {string} context
 */
function _validate2D(data, context) {
  if (!Array.isArray(data) || data.length === 0) {
    throw new Error(`${context}: data must be a non-empty 2D array`);
  }
  if (!Array.isArray(data[0])) {
    throw new Error(`${context}: data must be a 2D array (array of arrays)`);
  }
}

/**
 * Compute Pearson correlation coefficient between two numeric arrays.
 * @param {number[]} a
 * @param {number[]} b
 * @returns {number} Correlation in [-1, 1], or 0 if undefined.
 */
function _pearsonCorrelation(a, b) {
  const n = a.length;
  if (n === 0) return 0;
  const meanA = a.reduce((s, v) => s + v, 0) / n;
  const meanB = b.reduce((s, v) => s + v, 0) / n;
  let num = 0, denA = 0, denB = 0;
  for (let i = 0; i < n; i++) {
    const da = a[i] - meanA;
    const db = b[i] - meanB;
    num += da * db;
    denA += da * da;
    denB += db * db;
  }
  const den = Math.sqrt(denA * denB);
  return den === 0 ? 0 : num / den;
}

/**
 * Treat UI blanks and parser blanks consistently as missing values.
 * @param {*} v
 * @returns {boolean}
 */
function _isMissing(v) {
  if (v == null) return true;
  if (typeof v === 'number') return !Number.isFinite(v);
  if (typeof v !== 'string') return false;
  const normalized = v.trim();
  return normalized === '' || /^(?:nan|[+-]?infinity)$/i.test(normalized);
}

function _isFiniteNumeric(v) {
  return !_isMissing(v) && !isIntegerCode(v) && Number.isFinite(Number(v));
}

/**
 * Use the same target eligibility before constructing a split and fitting a fold.
 * @param {*} value
 * @param {'regression'|'classification'} task
 * @returns {boolean}
 */
export function isUsableTarget(value, task) {
  return task === 'regression' ? _isFiniteNumeric(value) : !_isMissing(value);
}

// A code first seen after fitting must not collapse to a known numeric value.
function _asTrainedNumber(value, column) {
  if (isPaddedCode(value)) {
    throw new Error(`訓練時に数値と判定した列「${column}」に、先頭に0が付いたコードがあります。列の表記と分割方法を確認してください。`);
  }
  if (isIntegerCode(value)) {
    throw new Error(`訓練時に数値と判定した列「${column}」に正確に変換できない桁数の整数があります。コード列の表記を確認してください。`);
  }
  if (!_isMissing(value) && !Number.isFinite(Number(value))) {
    throw new Error(`訓練時に数値と判定した列「${column}」に数値に変換できない値があります。列の型と表記を確認してください。`);
  }
  return Number(value);
}

/**
 * Deterministic pseudo-random number generator.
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
 * Shuffle a copy of an array.
 * @param {Array} arr
 * @param {() => number} rng
 * @returns {Array}
 */
function _shuffle(arr, rng) {
  const result = [...arr];
  for (let i = result.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [result[i], result[j]] = [result[j], result[i]];
  }
  return result;
}

/**
 * Normalize array-of-objects or header-row data into row objects.
 * @param {Array} rawData
 * @returns {{ headers: string[], rows: Object[] }}
 */
function _normalizeRawRows(rawData) {
  if (!Array.isArray(rawData) || rawData.length === 0) {
    throw new Error('prepareTrainTestFeatures: rawData must be a non-empty array');
  }
  if (typeof rawData[0] === 'object' && !Array.isArray(rawData[0])) {
    const headers = Object.keys(rawData[0]);
    return { headers, rows: rawData.map(row => ({ ...row })) };
  }
  _validate2D(rawData, 'prepareTrainTestFeatures');
  if (rawData.length < 2) {
    throw new Error('prepareTrainTestFeatures: rawData must have a header row and at least one data row');
  }
  const headers = rawData[0].map(String);
  const rows = rawData.slice(1).map(row => {
    const obj = {};
    headers.forEach((h, i) => { obj[h] = row[i]; });
    return obj;
  });
  return { headers, rows };
}

/**
 * Split row objects while preserving classes for classification tasks.
 * @param {Object[]} rows
 * @param {string} targetCol
 * @param {Object} options
 * @returns {{ trainRows: Object[], testRows: Object[] }}
 */
function _splitRows(rows, targetCol, {
  testSize,
  randomState,
  stratify,
  splitStrategy = 'random',
  splitColumn = null,
  splitGap = 0,
}) {
  const rng = _createRng(randomState);
  const select = (indices) => indices.map(i => rows[i]);

  if (!['random', 'group', 'time'].includes(splitStrategy)) {
    throw new Error(`prepareTrainTestFeatures: unknown split strategy "${splitStrategy}"`);
  }

  if (splitStrategy === 'group') {
    if (!splitColumn) throw new Error('グループ分割にはグループ列を指定してください。');
    const groups = new Map();
    rows.forEach((row, index) => {
      const value = row[splitColumn];
      if (_isMissing(value)) throw new Error(`グループ列「${splitColumn}」に欠損があります。`);
      if (!groups.has(value)) groups.set(value, []);
      groups.get(value).push(index);
    });
    if (groups.size < 2) throw new Error('グループ分割には2つ以上のグループが必要です。');
    const orderedGroups = _shuffle([...groups.entries()], rng);
    const targetTestRows = Math.max(1, Math.round(rows.length * testSize));
    const testIdx = [];
    while (orderedGroups.length > 1 && testIdx.length < targetTestRows) {
      testIdx.push(...orderedGroups.shift()[1]);
    }
    const trainIdx = orderedGroups.flatMap(([, indices]) => indices);
    _validateSplitClassCoverage(rows, targetCol, trainIdx, testIdx, stratify, 'グループ分割');
    return { trainRows: select(trainIdx), testRows: select(testIdx), gapRows: [] };
  }

  if (splitStrategy === 'time') {
    if (!splitColumn) throw new Error('時系列分割には時刻列を指定してください。');
    const { indices: ordered, starts } = timeBlocks(rows.map(row => row[splitColumn]), splitColumn);
    if (starts.length < 2) throw new Error('時系列分割には異なる時刻が2つ以上必要です。');
    const gap = Number(splitGap);
    if (!Number.isInteger(gap) || gap < 0) {
      throw new Error('時系列分割のgapには0以上の整数を指定してください。');
    }
    // Choose the nearest whole-time boundary; on a tie keep more rows for testing.
    const target = rows.length - rows.length * testSize;
    const testStart = starts.slice(1).reduce((best, start) =>
      Math.abs(start - target) < Math.abs(best - target) ? start : best);
    const trainEnd = timeBlockStart(starts, testStart - gap);
    if (trainEnd < 2) throw new Error('時系列分割後の訓練データが少なすぎます。テスト割合またはgapを小さくしてください。');
    const trainIdx = ordered.slice(0, trainEnd);
    const gapIdx = ordered.slice(trainEnd, testStart);
    const testIdx = ordered.slice(testStart);
    _validateSplitClassCoverage(rows, targetCol, trainIdx, testIdx, stratify, '時系列分割');
    return { trainRows: select(trainIdx), testRows: select(testIdx), gapRows: select(gapIdx) };
  }

  if (!stratify) {
    const indices = _shuffle(Array.from({ length: rows.length }, (_, i) => i), rng);
    const nTest = Math.max(1, Math.round(rows.length * testSize));
    const testIdx = indices.slice(0, nTest);
    const trainIdx = indices.slice(nTest);
    if (trainIdx.length === 0) throw new Error('prepareTrainTestFeatures: training split is empty');
    return { trainRows: select(trainIdx), testRows: select(testIdx), gapRows: [] };
  }

  const byClass = new Map();
  rows.forEach((row, i) => {
    const label = row[targetCol];
    if (!byClass.has(label)) byClass.set(label, []);
    byClass.get(label).push(i);
  });

  const trainIdx = [];
  const testIdx = [];
  for (const [label, indices] of byClass) {
    if (indices.length < 2) {
      throw new Error(
        `prepareTrainTestFeatures: クラス "${label}" は ${indices.length} 件です。` +
        '層化分割には各クラス2件以上が必要です。'
      );
    }
    const shuffled = _shuffle(indices, rng);
    const nTest = Math.min(shuffled.length - 1, Math.max(1, Math.round(shuffled.length * testSize)));
    testIdx.push(...shuffled.slice(0, nTest));
    trainIdx.push(...shuffled.slice(nTest));
  }

  return {
    trainRows: select(_shuffle(trainIdx, rng)),
    testRows: select(_shuffle(testIdx, rng)),
    gapRows: [],
  };
}

function _parseOrderValue(value) {
  if (_isMissing(value)) return NaN;
  // A numeric time coordinate such as "01" still sorts with 1.
  if (Number.isFinite(Number(value))) return Number(value);
  const parsed = Date.parse(String(value));
  return Number.isFinite(parsed) ? parsed : NaN;
}

/**
 * Stable time order and first row of each distinct instant in that order.
 * @param {Array} times
 * @param {string} column
 * @returns {{ indices: number[], starts: number[] }}
 */
export function timeBlocks(times, column = 'time') {
  const sorted = times.map((value, index) => ({ index, order: _parseOrderValue(value) }));
  if (sorted.some(item => !Number.isFinite(item.order))) {
    throw new Error(`時刻列「${column}」に解釈できない値または欠損があります。`);
  }
  sorted.sort((a, b) => a.order - b.order || a.index - b.index);
  const starts = [];
  sorted.forEach(({ order }, i) => {
    if (i === 0 || order !== sorted[i - 1].order) starts.push(i);
  });
  return { indices: sorted.map(item => item.index), starts };
}

/**
 * Round a row cutoff down to the start of its time block.
 * @param {number[]} starts
 * @param {number} cutoff
 * @returns {number}
 */
export function timeBlockStart(starts, cutoff) {
  for (let i = starts.length - 1; i >= 0; i--) {
    if (starts[i] <= cutoff) return starts[i];
  }
  return 0;
}

function _validateSplitClassCoverage(rows, targetCol, trainIdx, testIdx, stratify, label) {
  if (!stratify) return;
  const allClasses = new Set(rows.map(row => row[targetCol]));
  const trainClasses = new Set(trainIdx.map(index => rows[index][targetCol]));
  const testClasses = new Set(testIdx.map(index => rows[index][targetCol]));
  const missingTrain = [...allClasses].filter(value => !trainClasses.has(value));
  const missingTest = [...allClasses].filter(value => !testClasses.has(value));
  if (missingTrain.length || missingTest.length) {
    throw new Error(`${label}では全クラスを訓練・テストの両方に確保できません。データ量または分割列を見直してください。`);
  }
}

// ---------------------------------------------------------------------------
// StandardScaler
// ---------------------------------------------------------------------------

/**
 * Scale features to zero mean and unit variance (z-score normalisation).
 *
 * @example
 * const scaler = new StandardScaler();
 * const scaled = scaler.fitTransform([[1,2],[3,4],[5,6]]);
 */
export class StandardScaler {
  constructor() {
    /** @type {number[]|null} Per-feature means */
    this.means = null;
    /** @type {number[]|null} Per-feature standard deviations */
    this.stds = null;
    /** @type {boolean} */
    this.isFitted = false;
  }

  /**
   * Compute per-feature mean and std from training data.
   * @param {number[][]} data - 2D array [samples x features]
   * @returns {StandardScaler} this (for chaining)
   */
  fit(data) {
    _validate2D(data, 'StandardScaler.fit');
    const nCols = data[0].length;
    const means = [];
    const stds = [];
    for (let j = 0; j < nCols; j++) {
      const col = _column(data, j);
      const m = _mean(col);
      means.push(m);
      stds.push(_std(col, m));
    }
    // Return a conceptually new state by assigning (class instances are reference-typed)
    this.means = Object.freeze(means);
    this.stds = Object.freeze(stds);
    this.isFitted = true;
    return this;
  }

  /**
   * Apply z-score scaling using previously fitted parameters.
   * @param {number[][]} data
   * @returns {number[][]} Scaled copy of data
   */
  transform(data) {
    if (!this.isFitted) throw new Error('StandardScaler: must call fit() before transform()');
    _validate2D(data, 'StandardScaler.transform');
    return data.map((row) =>
      row.map((val, j) => {
        const s = this.stds[j];
        return s === 0 ? 0 : (val - this.means[j]) / s;
      })
    );
  }

  /**
   * Fit and transform in a single step.
   * @param {number[][]} data
   * @returns {number[][]}
   */
  fitTransform(data) {
    this.fit(data);
    return this.transform(data);
  }

  /**
   * Reverse the scaling transformation.
   * @param {number[][]} data - Scaled data
   * @returns {number[][]} Data in original scale
   */
  inverseTransform(data) {
    if (!this.isFitted) throw new Error('StandardScaler: must call fit() before inverseTransform()');
    _validate2D(data, 'StandardScaler.inverseTransform');
    return data.map((row) =>
      row.map((val, j) => val * this.stds[j] + this.means[j])
    );
  }
}

// ---------------------------------------------------------------------------
// MinMaxScaler
// ---------------------------------------------------------------------------

/**
 * Scale features to the [0, 1] range using min-max normalisation.
 *
 * @example
 * const scaler = new MinMaxScaler();
 * const scaled = scaler.fitTransform([[1],[5],[3]]);
 * // scaled => [[0],[1],[0.5]]
 */
export class MinMaxScaler {
  constructor() {
    /** @type {number[]|null} */
    this.mins = null;
    /** @type {number[]|null} */
    this.maxs = null;
    /** @type {boolean} */
    this.isFitted = false;
  }

  /**
   * Compute per-feature min and max from training data.
   * @param {number[][]} data
   * @returns {MinMaxScaler}
   */
  fit(data) {
    _validate2D(data, 'MinMaxScaler.fit');
    const nCols = data[0].length;
    const mins = [];
    const maxs = [];
    for (let j = 0; j < nCols; j++) {
      const col = _column(data, j).filter(Number.isFinite);
      mins.push(Math.min(...col));
      maxs.push(Math.max(...col));
    }
    this.mins = Object.freeze(mins);
    this.maxs = Object.freeze(maxs);
    this.isFitted = true;
    return this;
  }

  /**
   * Transform data to [0, 1] range.
   * @param {number[][]} data
   * @returns {number[][]}
   */
  transform(data) {
    if (!this.isFitted) throw new Error('MinMaxScaler: must call fit() before transform()');
    _validate2D(data, 'MinMaxScaler.transform');
    return data.map((row) =>
      row.map((val, j) => {
        const range = this.maxs[j] - this.mins[j];
        return range === 0 ? 0 : (val - this.mins[j]) / range;
      })
    );
  }

  /**
   * Fit and transform in a single step.
   * @param {number[][]} data
   * @returns {number[][]}
   */
  fitTransform(data) {
    this.fit(data);
    return this.transform(data);
  }
}

// ---------------------------------------------------------------------------
// LabelEncoder
// ---------------------------------------------------------------------------

/**
 * Encode categorical labels as integers 0..N-1.
 *
 * @example
 * const le = new LabelEncoder();
 * le.fit(['cat','dog','cat','fish']);
 * le.transform(['dog','fish']); // [1, 2]
 * le.inverseTransform([0,2]);   // ['cat','fish']
 */
export class LabelEncoder {
  constructor() {
    /** @type {Array<*>|null} Sorted unique classes */
    this._classes = null;
    /** @type {Map<*,number>|null} */
    this._classToIndex = null;
    /** @type {boolean} */
    this.isFitted = false;
  }

  /** @type {Array<*>} Unique classes discovered during fit (read-only copy). */
  get classes() {
    if (!this.isFitted) throw new Error('LabelEncoder: must call fit() first');
    return [...this._classes];
  }

  /**
   * Discover unique classes from the provided labels.
   * Classes are sorted lexicographically for determinism.
   * @param {Array<*>} labels - 1D array of labels
   * @returns {LabelEncoder}
   */
  fit(labels) {
    if (!Array.isArray(labels) || labels.length === 0) {
      throw new Error('LabelEncoder.fit: labels must be a non-empty array');
    }
    const unique = [...new Set(labels)].sort((a, b) => String(a).localeCompare(String(b)));
    this._classes = Object.freeze(unique);
    const map = new Map();
    unique.forEach((c, i) => map.set(c, i));
    this._classToIndex = map;
    this.isFitted = true;
    return this;
  }

  /**
   * Transform labels to integer codes.
   * @param {Array<*>} labels
   * @returns {number[]}
   */
  transform(labels) {
    if (!this.isFitted) throw new Error('LabelEncoder: must call fit() before transform()');
    return labels.map((l) => {
      const idx = this._classToIndex.get(l);
      if (idx === undefined) throw new Error(`LabelEncoder.transform: unseen label "${l}"`);
      return idx;
    });
  }

  /**
   * Convert integer codes back to original labels.
   * @param {number[]} encoded
   * @returns {Array<*>}
   */
  inverseTransform(encoded) {
    if (!this.isFitted) throw new Error('LabelEncoder: must call fit() before inverseTransform()');
    return encoded.map((i) => {
      if (i < 0 || i >= this._classes.length) {
        throw new Error(`LabelEncoder.inverseTransform: index ${i} out of range`);
      }
      return this._classes[i];
    });
  }
}

// ---------------------------------------------------------------------------
// OneHotEncoder
// ---------------------------------------------------------------------------

/**
 * One-hot encode categorical labels into a 2D binary matrix.
 *
 * @example
 * const ohe = new OneHotEncoder();
 * ohe.fit(['a','b','c']);
 * ohe.transform(['b','a']); // [[0,1,0],[1,0,0]]
 */
export class OneHotEncoder {
  /**
   * @param {Object} [options]
   * @param {'error'|'ignore'} [options.handleUnknown='error']
   */
  constructor({ handleUnknown = 'error' } = {}) {
    if (!['error', 'ignore'].includes(handleUnknown)) {
      throw new Error('OneHotEncoder: handleUnknown must be "error" or "ignore"');
    }
    /** @type {Array<*>|null} */
    this._classes = null;
    /** @type {Map<*,number>|null} */
    this._classToIndex = null;
    /** @type {boolean} */
    this.isFitted = false;
    /** @type {'error'|'ignore'} */
    this.handleUnknown = handleUnknown;
  }

  /** @type {Array<*>} */
  get classes() {
    if (!this.isFitted) throw new Error('OneHotEncoder: must call fit() first');
    return [...this._classes];
  }

  /**
   * Discover unique categories.
   * @param {Array<*>} labels
   * @returns {OneHotEncoder}
   */
  fit(labels) {
    if (!Array.isArray(labels) || labels.length === 0) {
      throw new Error('OneHotEncoder.fit: labels must be a non-empty array');
    }
    const unique = [...new Set(labels)].sort((a, b) => String(a).localeCompare(String(b)));
    this._classes = Object.freeze(unique);
    const map = new Map();
    unique.forEach((c, i) => map.set(c, i));
    this._classToIndex = map;
    this.isFitted = true;
    return this;
  }

  /**
   * Transform labels into a 2D one-hot matrix.
   * @param {Array<*>} labels
   * @returns {number[][]} Binary matrix [labels.length x nClasses]
   */
  transform(labels) {
    if (!this.isFitted) throw new Error('OneHotEncoder: must call fit() before transform()');
    const nClasses = this._classes.length;
    return labels.map((l) => {
      const idx = this._classToIndex.get(l);
      const row = new Array(nClasses).fill(0);
      if (idx === undefined) {
        if (this.handleUnknown === 'ignore') return row;
        throw new Error(`OneHotEncoder.transform: unseen label "${l}"`);
      }
      row[idx] = 1;
      return row;
    });
  }
}

// ---------------------------------------------------------------------------
// SimpleImputer
// ---------------------------------------------------------------------------

/**
 * Fill missing values (null, undefined, NaN) column-by-column in a 2D array.
 *
 * @example
 * const imp = new SimpleImputer({ strategy: 'mean' });
 * imp.fit([[1,2],[NaN,4],[3,NaN]]);
 * imp.transform([[NaN, NaN]]); // [[2, 3]]
 */
export class SimpleImputer {
  /**
   * @param {Object} [options]
   * @param {'mean'|'median'|'mode'} [options.strategy='mean']
   */
  constructor({ strategy = 'mean' } = {}) {
    const VALID_STRATEGIES = ['mean', 'median', 'mode'];
    if (!VALID_STRATEGIES.includes(strategy)) {
      throw new Error(`SimpleImputer: strategy must be one of ${VALID_STRATEGIES.join(', ')}`);
    }
    /** @type {'mean'|'median'|'mode'} */
    this.strategy = strategy;
    /** @type {number[]|null} Per-column fill values */
    this.fillValues = null;
    /** @type {boolean} */
    this.isFitted = false;
  }

  /**
   * Compute the fill value for each column.
   * @param {number[][]} data - 2D array
   * @returns {SimpleImputer}
   */
  fit(data) {
    _validate2D(data, 'SimpleImputer.fit');
    const nCols = data[0].length;
    const fillValues = [];
    const strategyFn =
      this.strategy === 'mean' ? _mean : this.strategy === 'median' ? _median : _mode;

    for (let j = 0; j < nCols; j++) {
      fillValues.push(strategyFn(_column(data, j)));
    }
    this.fillValues = Object.freeze(fillValues);
    this.isFitted = true;
    return this;
  }

  /**
   * Replace missing values with the fitted fill values.
   * @param {number[][]} data
   * @returns {number[][]} New 2D array with missing values filled
   */
  transform(data) {
    if (!this.isFitted) throw new Error('SimpleImputer: must call fit() before transform()');
    _validate2D(data, 'SimpleImputer.transform');
    return data.map((row) =>
      row.map((val, j) =>
        !Number.isFinite(val) ? this.fillValues[j] : val
      )
    );
  }

  /**
   * Fit and transform in a single step.
   * @param {number[][]} data
   * @returns {number[][]}
   */
  fitTransform(data) {
    this.fit(data);
    return this.transform(data);
  }
}

// ---------------------------------------------------------------------------
// encodeCategorials
// ---------------------------------------------------------------------------

/**
 * Automatically label-encode specified categorical columns in a 2D dataset.
 *
 * @param {Array<Array<*>>} data - 2D array [samples x features]
 * @param {number[]} columns - Column indices to encode
 * @returns {{ encodedData: Array<Array<*>>, encoders: Map<number, LabelEncoder> }}
 */
export function encodeCategorials(data, columns) {
  _validate2D(data, 'encodeCategorials');
  if (!Array.isArray(columns)) {
    throw new Error('encodeCategorials: columns must be an array of column indices');
  }

  /** @type {Map<number, LabelEncoder>} */
  const encoders = new Map();

  // Fit encoders for each categorical column
  for (const colIdx of columns) {
    const colValues = _column(data, colIdx);
    const encoder = new LabelEncoder();
    encoder.fit(colValues.filter((v) => v != null));
    encoders.set(colIdx, encoder);
  }

  // Produce a new dataset with encoded columns
  const encodedData = data.map((row) => {
    const newRow = [...row];
    for (const colIdx of columns) {
      const encoder = encoders.get(colIdx);
      const val = newRow[colIdx];
      if (val != null) {
        newRow[colIdx] = encoder.transform([val])[0];
      }
    }
    return newRow;
  });

  return { encodedData, encoders };
}

// ---------------------------------------------------------------------------
// prepareFeatures
// ---------------------------------------------------------------------------

/**
 * Fit preprocessing on training rows only, then transform the holdout rows.
 *
 * This is the reliability-safe path for model comparison: imputation,
 * categorical encoding, skew transforms, multicollinearity selection, and
 * scaling are all learned from training data only.
 *
 * @param {Array} rawData
 * @param {string} targetCol
 * @param {Object} [options]
 * @param {number} [options.testSize=0.3] - Holdout fraction. Use 0 to fit preprocessing on all valid rows.
 * @returns {{
 *   XTrain: number[][],
 *   XTest: number[][],
 *   yTrain: Array,
 *   yTest: Array,
 *   featureNames: string[],
 *   encoders: Map<number, OneHotEncoder>,
 *   scaler: StandardScaler|null,
 *   labelEncoder: LabelEncoder|null,
 *   preprocessInfo: Object,
 *   preprocessor: Object
 * }}
 */
export function prepareTrainTestFeatures(rawData, targetCol, options = {}) {
  const {
    imputeStrategy = 'mean',
    scale = true,
    selectedFeatures = null,
    task = 'regression',
    removeOutliers = true,
    removeMulticollinearity = true,
    multicollinearityThreshold = 0.95,
    transformFeatures = true,
    skewnessThreshold = 2.0,
    testSize = 0.3,
    randomState = 42,
    splitStrategy = 'random',
    splitColumn = null,
    splitGap = 0,
  } = options;

  const { headers, rows: allRows } = _normalizeRawRows(rawData);
  if (!headers.includes(targetCol)) {
    throw new Error(`prepareTrainTestFeatures: target column "${targetCol}" not found`);
  }

  const rows = allRows.filter(row => isUsableTarget(row[targetCol], task));
  const targetRowsDropped = allRows.length - rows.length;
  if (rows.length < 3) {
    throw new Error('prepareTrainTestFeatures: 有効な目的変数を持つ行が少なすぎます。');
  }

  const initialFeatures = headers.filter(h => h !== targetCol);
  const requestedFeatures = selectedFeatures && selectedFeatures.length > 0
    ? initialFeatures.filter(h => selectedFeatures.includes(h) && h !== splitColumn)
    : initialFeatures.filter(h => h !== splitColumn);
  if (requestedFeatures.length === 0) {
    throw new Error('prepareTrainTestFeatures: 特徴量を1つ以上選択してください。');
  }

  if (testSize < 0 || testSize >= 1) {
    throw new Error('prepareTrainTestFeatures: testSize must be 0 or between 0 and 1 (exclusive)');
  }

  let trainRows;
  let testRows;
  let gapRows = [];
  if (testSize === 0) {
    trainRows = [...rows];
    testRows = [];
  } else {
    ({ trainRows, testRows, gapRows } = _splitRows(rows, targetCol, {
      testSize,
      randomState,
      stratify: task === 'classification',
      splitStrategy,
      splitColumn,
      splitGap,
    }));
  }

  const preprocessInfo = {
    outlierRows: 0,
    outlierKeptClasses: [],
    removedMulticollinear: [],
    transformedFeatures: [],
    droppedFeatures: [],
    targetRowsDropped,
    splitStrategy,
    splitColumn,
    splitGapRows: gapRows.length,
  };

  let featureNames = [...requestedFeatures];

  // Drop columns that are entirely missing in training data.
  featureNames = featureNames.filter(name => {
    const hasValue = trainRows.some(row => !_isMissing(row[name]));
    if (!hasValue) preprocessInfo.droppedFeatures.push(name);
    return hasValue;
  });
  if (featureNames.length === 0) {
    throw new Error('prepareTrainTestFeatures: 学習に使える特徴量がありません。');
  }
  const fittedFeatureNames = [...featureNames];

  const yRawTrain = trainRows.map(row => row[targetCol]);
  const yRawTest = testRows.map(row => row[targetCol]);
  let labelEncoder = null;
  let yTrain;
  let yTest;
  if (task === 'classification') {
    const targetNumeric = yRawTrain.every(_isFiniteNumeric);
    if (targetNumeric) {
      yTrain = yRawTrain.map(Number);
      yTest = yRawTest.map(value => _asTrainedNumber(value, targetCol));
    } else {
      labelEncoder = new LabelEncoder();
      labelEncoder.fit(yRawTrain);
      yTrain = labelEncoder.transform(yRawTrain);
      yTest = labelEncoder.transform(yRawTest);
    }
  } else {
    yTrain = yRawTrain.map(Number);
    yTest = yRawTest.map(Number);
  }

  const numericCols = [];
  const categoricalCols = [];
  for (let j = 0; j < fittedFeatureNames.length; j++) {
    const values = trainRows.map(row => row[fittedFeatureNames[j]]).filter(v => !_isMissing(v));
    const isNumeric = values.length > 0 && values.every(_isFiniteNumeric);
    if (isNumeric) numericCols.push(j);
    else categoricalCols.push(j);
  }

  const toMatrix = (sourceRows) => sourceRows.map(row =>
    fittedFeatureNames.map((name, j) => {
      const val = row[name];
      if (_isMissing(val)) return null;
      return numericCols.includes(j) ? _asTrainedNumber(val, name) : val;
    })
  );

  let XTrain = toMatrix(trainRows);
  // Count only cells actually passed to the training imputers, before outlier removal.
  const missingIn = columns => columns.reduce((sum, j) =>
    sum + XTrain.reduce((n, row) => n + Number(row[j] === null), 0), 0);
  preprocessInfo.trainingMissing = {
    numeric: missingIn(numericCols),
    categorical: missingIn(categoricalCols),
  };

  let numericFillValues = [];
  if (numericCols.length > 0) {
    const numericData = XTrain.map(row => numericCols.map(j => row[j]));
    const imputer = new SimpleImputer({ strategy: imputeStrategy });
    const imputed = imputer.fitTransform(numericData);
    numericFillValues = [...imputer.fillValues];
    XTrain = XTrain.map((row, i) => {
      const newRow = [...row];
      numericCols.forEach((j, k) => { newRow[j] = imputed[i][k]; });
      return newRow;
    });
  }

  let categoricalModes = new Map();
  let encoders = new Map();
  if (categoricalCols.length > 0) {
    for (const j of categoricalCols) {
      const modeVal = _modeCategorical(XTrain.map(row => row[j])) ?? '__missing__';
      categoricalModes.set(j, modeVal);
      XTrain = XTrain.map(row => {
        const next = [...row];
        if (_isMissing(next[j])) next[j] = modeVal;
        return next;
      });
    }
  }

  if (removeOutliers && numericCols.length > 0) {
    const { keepMask, keptClasses } = _outlierKeepMask(
      XTrain, numericCols, task === 'classification' ? yTrain : null
    );
    preprocessInfo.outlierKeptClasses = labelEncoder
      ? labelEncoder.inverseTransform(keptClasses)
      : keptClasses;
    const before = XTrain.length;
    XTrain = XTrain.filter((_, i) => keepMask[i]);
    yTrain = yTrain.filter((_, i) => keepMask[i]);
    preprocessInfo.outlierRows = before - XTrain.length;
  }

  const transformedCols = new Set();
  if (transformFeatures && numericCols.length > 0) {
    for (const j of numericCols) {
      const vals = XTrain.map(row => row[j]).filter(v => !_isMissing(v));
      if (vals.length < 5) continue;
      const n = vals.length;
      const mu = vals.reduce((s, v) => s + v, 0) / n;
      const m2 = vals.reduce((s, v) => s + (v - mu) ** 2, 0) / n;
      const stdDev = Math.sqrt(m2);
      if (stdDev === 0) continue;
      const m3 = vals.reduce((s, v) => s + (v - mu) ** 3, 0) / n;
      const skewness = m3 / stdDev ** 3;
      if (Math.abs(skewness) > skewnessThreshold && Math.min(...vals) >= 0) {
        transformedCols.add(j);
        preprocessInfo.transformedFeatures.push(fittedFeatureNames[j]);
        XTrain = XTrain.map(row => {
          const next = [...row];
          next[j] = Math.log1p(next[j]);
          return next;
        });
      }
    }
  }

  if (categoricalCols.length > 0) {
    for (const j of categoricalCols) {
      const finalMode = _modeCategorical(XTrain.map(row => row[j])) ?? categoricalModes.get(j) ?? '__missing__';
      categoricalModes.set(j, finalMode);
      const encoder = new OneHotEncoder({ handleUnknown: 'ignore' });
      encoder.fit(XTrain.map(row => _isMissing(row[j]) ? finalMode : row[j]));
      encoders.set(j, encoder);
    }
  }

  const expandedFeatureDefs = [];
  for (let j = 0; j < fittedFeatureNames.length; j++) {
    const sourceName = fittedFeatureNames[j];
    if (numericCols.includes(j)) {
      expandedFeatureDefs.push({
        name: sourceName,
        sourceName,
        type: 'numeric',
        fillValue: numericFillValues[numericCols.indexOf(j)] ?? 0,
        transformed: transformedCols.has(j),
      });
      continue;
    }
    const encoder = encoders.get(j);
    for (const category of encoder?.classes || []) {
      expandedFeatureDefs.push({
        name: `${sourceName}=${String(category)}`,
        sourceName,
        type: 'onehot',
        category,
        fillValue: categoricalModes.get(j),
        transformed: false,
      });
    }
  }

  const expandRow = (row) => expandedFeatureDefs.map(def => {
    const sourceIdx = fittedFeatureNames.indexOf(def.sourceName);
    let value = row[sourceIdx];
    if (def.type === 'numeric') return Number(value);
    if (_isMissing(value)) value = def.fillValue;
    return String(value) === String(def.category) ? 1 : 0;
  });
  XTrain = XTrain.map(expandRow);
  featureNames = expandedFeatureDefs.map(def => def.name);

  let keepCols = Array.from({ length: featureNames.length }, (_, i) => i);
  if (removeMulticollinearity && XTrain.length > 0 && XTrain[0].length > 1) {
    const remove = new Set();
    for (let a = 0; a < XTrain[0].length; a++) {
      if (remove.has(a)) continue;
      for (let b = a + 1; b < XTrain[0].length; b++) {
        if (remove.has(b)) continue;
        const corr = _pearsonCorrelation(XTrain.map(row => row[a]), XTrain.map(row => row[b]));
        if (Math.abs(corr) > multicollinearityThreshold) {
          remove.add(b);
          preprocessInfo.removedMulticollinear.push(expandedFeatureDefs[b].name);
        }
      }
    }
    keepCols = keepCols.filter(i => !remove.has(i));
    XTrain = XTrain.map(row => keepCols.map(i => row[i]));
    featureNames = keepCols.map(i => expandedFeatureDefs[i].name);
  }

  const outputFeatureDefs = keepCols.map(i => ({ ...expandedFeatureDefs[i] }));
  const inputFeatureNames = fittedFeatureNames.filter(name =>
    outputFeatureDefs.some(def => def.sourceName === name)
  );

  let scaler = null;
  if (scale) {
    scaler = new StandardScaler();
    XTrain = scaler.fitTransform(XTrain);
  }

  const transformRows = (sourceRows, includeTarget = false) => {
    if (sourceRows.length === 0) {
      return includeTarget ? { X: [], y: [] } : [];
    }
    let X = toMatrix(sourceRows);
    X = X.map(row => {
      const next = [...row];
      numericCols.forEach((j, k) => {
        if (!_isFiniteNumeric(next[j])) next[j] = numericFillValues[k];
        else next[j] = Number(next[j]);
      });
      for (const j of categoricalCols) {
        if (_isMissing(next[j])) next[j] = categoricalModes.get(j);
      }
      for (const j of transformedCols) {
        next[j] = Math.log1p(Math.max(0, Number(next[j])));
      }
      const expanded = expandRow(next);
      return keepCols.map(i => Number(expanded[i]));
    });
    if (scaler) X = scaler.transform(X);
    if (!includeTarget) return X;
    return { X, y: transformTarget(sourceRows.map(row => row[targetCol])) };
  };

  const transformTarget = (targetValues) => {
    if (task === 'classification') {
      if (labelEncoder) return labelEncoder.transform(targetValues);
      return targetValues.map(value => _asTrainedNumber(value, targetCol));
    }
    return targetValues.map(Number);
  };

  const featureSpecs = inputFeatureNames.map((name) => {
    const oldIdx = fittedFeatureNames.indexOf(name);
    const isCategorical = categoricalCols.includes(oldIdx);
    return {
      name,
      type: isCategorical ? 'categorical' : 'numeric',
      categories: isCategorical && encoders.has(oldIdx) ? encoders.get(oldIdx).classes : null,
      transformed: transformedCols.has(oldIdx),
    };
  });

  const transformInput = (inputValues, providedFeatureNames = inputFeatureNames) => {
    const sourceRow = fittedFeatureNames.map((name, oldIdx) => {
      const finalIdx = providedFeatureNames.indexOf(name);
      let value = finalIdx === -1 ? null : inputValues[finalIdx];

      if (numericCols.includes(oldIdx)) {
        const fillIdx = numericCols.indexOf(oldIdx);
        let numericValue = _asTrainedNumber(value, name);
        if (!_isFiniteNumeric(value)) {
          numericValue = numericFillValues[fillIdx] ?? 0;
        }
        return transformedCols.has(oldIdx)
          ? Math.log1p(Math.max(0, numericValue))
          : numericValue;
      }

      const encoder = encoders.get(oldIdx);
      if (_isMissing(value)) {
        value = categoricalModes.get(oldIdx);
      }
      return encoder ? value : Number(value);
    });
    const expanded = expandRow(sourceRow);
    const row = keepCols.map(i => Number(expanded[i]));
    return scaler ? scaler.transform([row]) : [row];
  };

  const pipelineSpec = {
    version: 1,
    inputFeatureNames: [...inputFeatureNames],
    outputFeatureNames: [...featureNames],
    featureSpecs: featureSpecs.map(spec => ({
      ...spec,
      categories: spec.categories ? [...spec.categories] : null,
    })),
    outputFeatures: outputFeatureDefs.map(def => ({ ...def })),
  };

  const preprocessor = {
    featureNames: [...featureNames],
    inputFeatureNames: [...inputFeatureNames],
    featureSpecs,
    transformRows,
    transformInput,
    pipelineSpec,
    preprocessInfo,
  };

  const XTest = transformRows(testRows);
  // Diagnostics only. Never extend a fitted encoder with holdout categories.
  preprocessInfo.unknownCategories = [];
  for (const { name, categories } of featureSpecs) {
    if (!categories) continue;
    const known = new Set(categories.map(String));
    const count = testRows.reduce((n, row) =>
      n + Number(!_isMissing(row[name]) && !known.has(String(row[name]))), 0);
    if (count) preprocessInfo.unknownCategories.push({ name, count });
  }
  const numberByRow = new Map(allRows.map((row, i) => [row, i + 1]));
  return {
    XTrain,
    XTest,
    yTrain,
    yTest,
    featureNames,
    encoders,
    scaler,
    labelEncoder,
    preprocessInfo,
    preprocessor,
    trainRows,
    testRows,
    testRowNumbers: testRows.map(row => numberByRow.get(row)),
    gapRows,
  };
}

/**
 * Fit preprocessing on a provided training fold and transform validation rows.
 *
 * This is used by cross-validation so that each fold learns imputation,
 * categorical encoders, skew transforms, multicollinearity removal, and scaling
 * from that fold's training rows only.
 *
 * @param {Object[]} trainRowsInput
 * @param {Object[]} validationRowsInput
 * @param {string} targetCol
 * @param {Object} [options]
 * @returns {{
 *   XTrain: number[][],
 *   XTest: number[][],
 *   yTrain: Array,
 *   yTest: Array,
 *   featureNames: string[],
 *   labelEncoder: LabelEncoder|null,
 *   preprocessInfo: Object
 * }}
 */
export function prepareTrainValidationFeatures(trainRowsInput, validationRowsInput, targetCol, options = {}) {
  const {
    imputeStrategy = 'mean',
    scale = true,
    selectedFeatures = null,
    task = 'regression',
    removeOutliers = true,
    removeMulticollinearity = true,
    multicollinearityThreshold = 0.95,
    transformFeatures = true,
    skewnessThreshold = 2.0,
    splitColumn = null,
  } = options;

  const keep = row => isUsableTarget(row?.[targetCol], task);
  const trainRows = (trainRowsInput || []).filter(keep);
  const validationRows = (validationRowsInput || []).filter(keep);
  if (trainRows.length < 2 || validationRows.length === 0) {
    throw new Error('prepareTrainValidationFeatures: fold has too few valid rows');
  }

  const headers = Object.keys(trainRows[0] || validationRows[0] || {});
  if (!headers.includes(targetCol)) {
    throw new Error(`prepareTrainValidationFeatures: target column "${targetCol}" not found`);
  }
  const initialFeatures = headers.filter(h => h !== targetCol);
  const requestedFeatures = selectedFeatures && selectedFeatures.length > 0
    ? initialFeatures.filter(h => selectedFeatures.includes(h) && h !== splitColumn)
    : initialFeatures.filter(h => h !== splitColumn);
  if (requestedFeatures.length === 0) {
    throw new Error('prepareTrainValidationFeatures: 特徴量を1つ以上選択してください。');
  }

  const preprocessInfo = {
    outlierRows: 0,
    outlierKeptClasses: [],
    removedMulticollinear: [],
    transformedFeatures: [],
    droppedFeatures: [],
    targetRowsDropped: (trainRowsInput?.length || 0) + (validationRowsInput?.length || 0) - trainRows.length - validationRows.length,
  };

  let featureNames = [...requestedFeatures];
  featureNames = featureNames.filter(name => {
    const hasValue = trainRows.some(row => !_isMissing(row[name]));
    if (!hasValue) preprocessInfo.droppedFeatures.push(name);
    return hasValue;
  });
  if (featureNames.length === 0) {
    throw new Error('prepareTrainValidationFeatures: 学習に使える特徴量がありません。');
  }
  const fittedFeatureNames = [...featureNames];

  const yRawTrain = trainRows.map(row => row[targetCol]);
  const yRawTest = validationRows.map(row => row[targetCol]);
  let labelEncoder = null;
  let yTrain;
  let yTest;
  if (task === 'classification') {
    const targetNumeric = yRawTrain.every(_isFiniteNumeric);
    if (targetNumeric) {
      yTrain = yRawTrain.map(Number);
      yTest = yRawTest.map(value => _asTrainedNumber(value, targetCol));
    } else {
      labelEncoder = new LabelEncoder();
      labelEncoder.fit(yRawTrain);
      yTrain = labelEncoder.transform(yRawTrain);
      yTest = labelEncoder.transform(yRawTest);
    }
  } else {
    yTrain = yRawTrain.map(Number);
    yTest = yRawTest.map(Number);
  }

  const numericCols = [];
  const categoricalCols = [];
  for (let j = 0; j < fittedFeatureNames.length; j++) {
    const values = trainRows.map(row => row[fittedFeatureNames[j]]).filter(v => !_isMissing(v));
    const isNumeric = values.length > 0 && values.every(_isFiniteNumeric);
    if (isNumeric) numericCols.push(j);
    else categoricalCols.push(j);
  }

  const toMatrix = (sourceRows) => sourceRows.map(row =>
    fittedFeatureNames.map((name, j) => {
      const val = row[name];
      if (_isMissing(val)) return null;
      return numericCols.includes(j) ? _asTrainedNumber(val, name) : val;
    })
  );

  let XTrain = toMatrix(trainRows);

  let numericFillValues = [];
  if (numericCols.length > 0) {
    const numericData = XTrain.map(row => numericCols.map(j => row[j]));
    const imputer = new SimpleImputer({ strategy: imputeStrategy });
    const imputed = imputer.fitTransform(numericData);
    numericFillValues = [...imputer.fillValues];
    XTrain = XTrain.map((row, i) => {
      const newRow = [...row];
      numericCols.forEach((j, k) => { newRow[j] = imputed[i][k]; });
      return newRow;
    });
  }

  const categoricalModes = new Map();
  const encoders = new Map();
  if (categoricalCols.length > 0) {
    for (const j of categoricalCols) {
      const modeVal = _modeCategorical(XTrain.map(row => row[j])) ?? '__missing__';
      categoricalModes.set(j, modeVal);
      XTrain = XTrain.map(row => {
        const next = [...row];
        if (_isMissing(next[j])) next[j] = modeVal;
        return next;
      });
    }
  }

  if (removeOutliers && numericCols.length > 0) {
    const { keepMask, keptClasses } = _outlierKeepMask(
      XTrain, numericCols, task === 'classification' ? yTrain : null
    );
    preprocessInfo.outlierKeptClasses = labelEncoder
      ? labelEncoder.inverseTransform(keptClasses)
      : keptClasses;
    const before = XTrain.length;
    XTrain = XTrain.filter((_, i) => keepMask[i]);
    yTrain = yTrain.filter((_, i) => keepMask[i]);
    preprocessInfo.outlierRows = before - XTrain.length;
  }

  const transformedCols = new Set();
  if (transformFeatures && numericCols.length > 0) {
    for (const j of numericCols) {
      const vals = XTrain.map(row => row[j]).filter(v => !_isMissing(v));
      if (vals.length < 5) continue;
      const n = vals.length;
      const mu = vals.reduce((s, v) => s + v, 0) / n;
      const m2 = vals.reduce((s, v) => s + (v - mu) ** 2, 0) / n;
      const stdDev = Math.sqrt(m2);
      if (stdDev === 0) continue;
      const m3 = vals.reduce((s, v) => s + (v - mu) ** 3, 0) / n;
      const skewness = m3 / stdDev ** 3;
      if (Math.abs(skewness) > skewnessThreshold && Math.min(...vals) >= 0) {
        transformedCols.add(j);
        preprocessInfo.transformedFeatures.push(fittedFeatureNames[j]);
        XTrain = XTrain.map(row => {
          const next = [...row];
          next[j] = Math.log1p(next[j]);
          return next;
        });
      }
    }
  }

  if (categoricalCols.length > 0) {
    for (const j of categoricalCols) {
      const finalMode = _modeCategorical(XTrain.map(row => row[j])) ?? categoricalModes.get(j) ?? '__missing__';
      categoricalModes.set(j, finalMode);
      const encoder = new OneHotEncoder({ handleUnknown: 'ignore' });
      encoder.fit(XTrain.map(row => _isMissing(row[j]) ? finalMode : row[j]));
      encoders.set(j, encoder);
    }
  }

  const expandedFeatureDefs = [];
  for (let j = 0; j < fittedFeatureNames.length; j++) {
    const sourceName = fittedFeatureNames[j];
    if (numericCols.includes(j)) {
      expandedFeatureDefs.push({
        name: sourceName,
        sourceName,
        type: 'numeric',
        fillValue: numericFillValues[numericCols.indexOf(j)] ?? 0,
        transformed: transformedCols.has(j),
      });
      continue;
    }
    const encoder = encoders.get(j);
    for (const category of encoder?.classes || []) {
      expandedFeatureDefs.push({
        name: `${sourceName}=${String(category)}`,
        sourceName,
        type: 'onehot',
        category,
        fillValue: categoricalModes.get(j),
        transformed: false,
      });
    }
  }

  const expandRow = (row) => expandedFeatureDefs.map(def => {
    const sourceIdx = fittedFeatureNames.indexOf(def.sourceName);
    let value = row[sourceIdx];
    if (def.type === 'numeric') return Number(value);
    if (_isMissing(value)) value = def.fillValue;
    return String(value) === String(def.category) ? 1 : 0;
  });
  XTrain = XTrain.map(expandRow);
  featureNames = expandedFeatureDefs.map(def => def.name);

  let keepCols = Array.from({ length: featureNames.length }, (_, i) => i);
  if (removeMulticollinearity && XTrain.length > 0 && XTrain[0].length > 1) {
    const remove = new Set();
    for (let a = 0; a < XTrain[0].length; a++) {
      if (remove.has(a)) continue;
      for (let b = a + 1; b < XTrain[0].length; b++) {
        if (remove.has(b)) continue;
        const corr = _pearsonCorrelation(XTrain.map(row => row[a]), XTrain.map(row => row[b]));
        if (Math.abs(corr) > multicollinearityThreshold) {
          remove.add(b);
          preprocessInfo.removedMulticollinear.push(expandedFeatureDefs[b].name);
        }
      }
    }
    keepCols = keepCols.filter(i => !remove.has(i));
    XTrain = XTrain.map(row => keepCols.map(i => row[i]));
    featureNames = keepCols.map(i => expandedFeatureDefs[i].name);
  }

  let scaler = null;
  if (scale) {
    scaler = new StandardScaler();
    XTrain = scaler.fitTransform(XTrain);
  }

  let XTest = toMatrix(validationRows);
  XTest = XTest.map(row => {
    const next = [...row];
    numericCols.forEach((j, k) => {
      if (!_isFiniteNumeric(next[j])) next[j] = numericFillValues[k];
      else next[j] = Number(next[j]);
    });
    for (const j of categoricalCols) {
      if (_isMissing(next[j])) next[j] = categoricalModes.get(j);
    }
    for (const j of transformedCols) {
      next[j] = Math.log1p(Math.max(0, Number(next[j])));
    }
    const expanded = expandRow(next);
    return keepCols.map(i => Number(expanded[i]));
  });
  if (scaler) XTest = scaler.transform(XTest);

  return { XTrain, XTest, yTrain, yTest, featureNames, labelEncoder, preprocessInfo };
}

/**
 * Mark training rows inside the IQR fences. Removal must not make a class
 * impossible to learn, so a class left with fewer than two rows keeps all of its rows.
 * @param {number[][]} X
 * @param {number[]} numericCols
 * @param {Array|null} labels - Class labels, or null for regression
 * @returns {{ keepMask: boolean[], keptClasses: Array }}
 */
function _outlierKeepMask(X, numericCols, labels = null) {
  const keepMask = Array(X.length).fill(true);
  for (const j of numericCols) {
    const vals = X.map(row => row[j]).filter(v => !_isMissing(v));
    if (vals.length < 10) continue;
    const sorted = [...vals].sort((a, b) => a - b);
    const q1 = _quantile(sorted, 0.25);
    const q3 = _quantile(sorted, 0.75);
    const iqr = q3 - q1;
    if (iqr === 0) continue;
    const lower = q1 - 1.5 * iqr;
    const upper = q3 + 1.5 * iqr;
    X.forEach((row, i) => {
      if (row[j] < lower || row[j] > upper) keepMask[i] = false;
    });
  }
  if (!labels) return { keepMask, keptClasses: [] };

  const keptClasses = [...new Set(labels)].filter(label => {
    const mask = keepMask.filter((_, i) => labels[i] === label);
    const remaining = mask.filter(Boolean).length;
    return remaining < 2 && remaining < mask.length;
  });
  return {
    keepMask: keepMask.map((keep, i) => keep || keptClasses.includes(labels[i])),
    keptClasses,
  };
}

/**
 * Linear interpolation quantile for a pre-sorted numeric array.
 * @param {number[]} sorted
 * @param {number} q
 * @returns {number}
 */
function _quantile(sorted, q) {
  if (sorted.length === 0) return NaN;
  if (sorted.length === 1) return sorted[0];
  const pos = (sorted.length - 1) * q;
  const base = Math.floor(pos);
  const rest = pos - base;
  return sorted[base + 1] !== undefined
    ? sorted[base] + rest * (sorted[base + 1] - sorted[base])
    : sorted[base];
}

/**
 * Full preprocessing pipeline: separate target, impute, encode, and scale.
 *
 * @param {Array<Array<*>>} rawData - 2D array including headers as the first row
 * @param {string} targetCol - Name of the target column (must match a header value)
 * @param {Object} [options]
 * @param {'mean'|'median'|'mode'} [options.imputeStrategy='mean'] - Strategy for numeric imputation
 * @param {boolean} [options.scale=true] - Whether to standard-scale numeric features
 * @returns {{
 *   X: number[][],
 *   y: Array<*>,
 *   featureNames: string[],
 *   encoders: Map<number, LabelEncoder>,
 *   scaler: StandardScaler|null
 * }}
 */
export function prepareFeatures(rawData, targetCol, options = {}) {
  const {
    imputeStrategy = 'mean',
    scale = true,
    selectedFeatures = null,
    task = 'regression',
    removeOutliers = true,
    removeMulticollinearity = true,
    multicollinearityThreshold = 0.95,
    transformFeatures = true,
    skewnessThreshold = 2.0
  } = options;

  // --- 0. Handle array-of-objects format (from CSV/XLSX parsing) ------------
  let headers, body;
  if (rawData.length > 0 && typeof rawData[0] === 'object' && !Array.isArray(rawData[0])) {
    headers = Object.keys(rawData[0]);
    body = rawData.map(row => headers.map(h => row[h]));
  } else {
    _validate2D(rawData, 'prepareFeatures');
    if (rawData.length < 2) {
      throw new Error('prepareFeatures: rawData must have a header row and at least one data row');
    }
    headers = rawData[0].map(String);
    body = rawData.slice(1);
  }

  const targetIdx = headers.indexOf(targetCol);
  if (targetIdx === -1) {
    throw new Error(`prepareFeatures: target column "${targetCol}" not found in headers`);
  }

  // --- 1. Filter to selected features if specified --------------------------
  let featureIndices = headers.map((_, i) => i).filter((i) => i !== targetIdx);
  if (selectedFeatures && Array.isArray(selectedFeatures) && selectedFeatures.length > 0) {
    featureIndices = featureIndices.filter(i => selectedFeatures.includes(headers[i]));
  }
  const featureNames = featureIndices.map((i) => headers[i]);

  // --- 2. Separate target and features --------------------------------------
  const yRaw = body.map((row) => row[targetIdx]);
  let X = body.map((row) => featureIndices.map((i) => row[i]));

  // --- 2b. Encode target for classification ---------------------------------
  let y;
  let labelEncoder = null;
  if (task === 'classification') {
    const isTargetNumeric = yRaw.every(_isFiniteNumeric);
    if (isTargetNumeric) {
      y = yRaw.map(Number);
    } else {
      labelEncoder = new LabelEncoder();
      labelEncoder.fit(yRaw.filter(v => v != null));
      y = labelEncoder.transform(yRaw);
    }
  } else {
    y = yRaw.map(v => v != null ? Number(v) : null);
  }

  // --- 3. Identify categorical vs numeric columns ---------------------------
  const categoricalCols = [];
  const numericCols = [];

  for (let j = 0; j < featureNames.length; j++) {
    const colValues = _column(X, j).filter((v) => v != null);
    const isNumeric = colValues.length > 0 && colValues.every(_isFiniteNumeric);
    if (isNumeric) {
      numericCols.push(j);
    } else {
      categoricalCols.push(j);
    }
  }

  // --- 4. Convert numeric string values to numbers --------------------------
  X = X.map((row) =>
    row.map((val, j) => {
      if (numericCols.includes(j) && val != null) {
        const n = Number(val);
        return Number.isFinite(n) ? n : null;
      }
      return val;
    })
  );

  // --- Preprocessing info tracking -------------------------------------------
  const preprocessInfo = {
    outlierRows: 0,
    removedMulticollinear: [],
    transformedFeatures: []
  };

  // --- 5. Impute missing values for numeric columns -------------------------
  if (numericCols.length > 0) {
    const numericData = X.map((row) => numericCols.map((j) => row[j]));
    const imputer = new SimpleImputer({ strategy: imputeStrategy });
    const imputedNumeric = imputer.fitTransform(numericData);

    X = X.map((row, i) => {
      const newRow = [...row];
      numericCols.forEach((j, k) => {
        newRow[j] = imputedNumeric[i][k];
      });
      return newRow;
    });
  }

  // --- 5.5 Remove outliers (IQR method) ------------------------------------
  if (removeOutliers && numericCols.length > 0) {
    const keepMask = Array(X.length).fill(true);
    for (const j of numericCols) {
      const vals = X.map(row => row[j]).filter(Number.isFinite);
      if (vals.length < 10) continue; // skip columns with too few values
      const sorted = [...vals].sort((a, b) => a - b);
      const q1 = sorted[Math.floor(sorted.length * 0.25)];
      const q3 = sorted[Math.floor(sorted.length * 0.75)];
      const iqr = q3 - q1;
      if (iqr === 0) continue;
      const lower = q1 - 1.5 * iqr;
      const upper = q3 + 1.5 * iqr;
      for (let i = 0; i < X.length; i++) {
        const v = X[i][j];
        if (v != null && (v < lower || v > upper)) {
          keepMask[i] = false;
        }
      }
    }
    const originalLen = X.length;
    X = X.filter((_, i) => keepMask[i]);
    y = y.filter((_, i) => keepMask[i]);
    preprocessInfo.outlierRows = originalLen - X.length;
  }

  // --- 5.6 Feature transformation (log for skewed features) ----------------
  if (transformFeatures && numericCols.length > 0) {
    for (const j of numericCols) {
      const vals = X.map(row => row[j]).filter(Number.isFinite);
      if (vals.length < 5) continue;
      const n = vals.length;
      const mu = vals.reduce((s, v) => s + v, 0) / n;
      const m3 = vals.reduce((s, v) => s + Math.pow(v - mu, 3), 0) / n;
      const m2 = vals.reduce((s, v) => s + Math.pow(v - mu, 2), 0) / n;
      const stdDev = Math.sqrt(m2);
      if (stdDev === 0) continue;
      const skewness = m3 / Math.pow(stdDev, 3);
      // Apply log1p for positively skewed features with all non-negative values
      if (Math.abs(skewness) > skewnessThreshold) {
        const minVal = Math.min(...vals);
        if (minVal >= 0) {
          X = X.map(row => {
            const newRow = [...row];
            newRow[j] = Math.log1p(newRow[j]);
            return newRow;
          });
          preprocessInfo.transformedFeatures.push(featureNames[j]);
        }
      }
    }
  }

  // --- 6. Encode categorical columns ----------------------------------------
  let encoders = new Map();
  if (categoricalCols.length > 0) {
    const catData = X.map((row) => categoricalCols.map((j) => row[j]));
    for (let k = 0; k < categoricalCols.length; k++) {
      const colVals = _column(catData, k);
      const modeVal = _modeCategorical(colVals);
      X = X.map((row) => {
        const newRow = [...row];
        if (newRow[categoricalCols[k]] == null) {
          newRow[categoricalCols[k]] = modeVal;
        }
        return newRow;
      });
    }

    const result = encodeCategorials(X, categoricalCols);
    X = result.encodedData;
    encoders = result.encoders;
  }

  // Ensure all values are numbers at this point
  X = X.map((row) => row.map((v) => (typeof v === 'number' ? v : Number(v))));

  // --- 6.5 Remove multicollinear features ----------------------------------
  if (removeMulticollinearity && X.length > 0 && X[0].length > 1) {
    const nFeats = X[0].length;
    const colsToRemove = new Set();
    for (let a = 0; a < nFeats; a++) {
      if (colsToRemove.has(a)) continue;
      for (let b = a + 1; b < nFeats; b++) {
        if (colsToRemove.has(b)) continue;
        const colA = X.map(row => row[a]);
        const colB = X.map(row => row[b]);
        const corr = _pearsonCorrelation(colA, colB);
        if (Math.abs(corr) > multicollinearityThreshold) {
          colsToRemove.add(b);
          preprocessInfo.removedMulticollinear.push(featureNames[b]);
        }
      }
    }
    if (colsToRemove.size > 0) {
      const keepCols = Array.from({ length: nFeats }, (_, i) => i).filter(i => !colsToRemove.has(i));
      X = X.map(row => keepCols.map(i => row[i]));
      const newFeatureNames = keepCols.map(i => featureNames[i]);
      // Update encoders keys
      const newEncoders = new Map();
      for (const [oldIdx, enc] of encoders) {
        const newIdx = keepCols.indexOf(oldIdx);
        if (newIdx !== -1) newEncoders.set(newIdx, enc);
      }
      featureNames.length = 0;
      featureNames.push(...newFeatureNames);
      encoders = newEncoders;
    }
  }

  // --- 7. Scale numeric features --------------------------------------------
  let scaler = null;
  if (scale) {
    scaler = new StandardScaler();
    X = scaler.fitTransform(X);
  }

  return { X, y, featureNames, encoders, scaler, labelEncoder, preprocessInfo };
}

/**
 * Mode for categorical (string) values.
 * @param {Array<*>} arr
 * @returns {*}
 */
function _modeCategorical(arr) {
  const valid = arr.filter((v) => v != null);
  if (valid.length === 0) return null;
  const freq = new Map();
  for (const v of valid) {
    freq.set(v, (freq.get(v) || 0) + 1);
  }
  let bestVal = valid[0];
  let bestCount = 0;
  for (const [val, count] of freq) {
    if (count > bestCount) {
      bestCount = count;
      bestVal = val;
    }
  }
  return bestVal;
}
