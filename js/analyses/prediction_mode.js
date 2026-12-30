// ==========================================
// 予測モード Module
// JSONモデルファイルを読み込んで予測を実行
// ==========================================
import { escapeHtml, formatNumber, deserializeModel } from '../utils.js';
import { targetUnit } from './test_cases.js?v=20261230-design';
import { predictionField, bindPredictionInputs, readPredictionInputs, revealPrediction } from './prediction_inputs.js';
import { StandardScaler, MinMaxScaler, LabelEncoder, OneHotEncoder } from '../ml/preprocessing.js';

// Regression models
import { LinearRegression } from '../ml/regression/linear.js';
import { RidgeRegression } from '../ml/regression/ridge.js';
import { LassoRegression } from '../ml/regression/lasso.js';
import { DecisionTreeRegressor } from '../ml/regression/decision_tree.js';
import { RandomForestRegressor } from '../ml/regression/random_forest.js';
import { KNNRegressor } from '../ml/regression/knn.js';
import { GradientBoostingRegressor } from '../ml/regression/gradient_boosting.js';

// Classification models
import { LogisticRegression } from '../ml/classification/logistic.js';
import { DecisionTreeClassifier } from '../ml/classification/decision_tree.js';
import { RandomForestClassifier } from '../ml/classification/random_forest.js';
import { KNNClassifier } from '../ml/classification/knn.js';
import { GaussianNaiveBayes } from '../ml/classification/naive_bayes.js';
import { SVMClassifier } from '../ml/classification/svm.js';
import { GradientBoostingClassifier } from '../ml/classification/gradient_boosting.js';

const THEME = 'var(--dit-blue)';
const MAX_MODEL_FILE_SIZE = 25 * 1024 * 1024;
const MAX_TREE_DEPTH = 512;

// ---------------------------------------------------------------------------
// Tree reconstruction
// ---------------------------------------------------------------------------

function deserializeTree(nodeData, depth = 0) {
    if (!nodeData) return null;
    if (depth > MAX_TREE_DEPTH) throw new Error('モデル木の深さが上限を超えています');
    if (nodeData.leaf !== undefined) {
        if (nodeData.leaf) {
            return {
                leaf: true,
                classDist: { ...nodeData.classDist },
                prediction: nodeData.prediction
            };
        }
        return {
            leaf: false,
            featureIdx: nodeData.featureIdx,
            threshold: nodeData.threshold,
            left: deserializeTree(nodeData.left, depth + 1),
            right: deserializeTree(nodeData.right, depth + 1)
        };
    }
    if (nodeData.left === undefined && nodeData.right === undefined) {
        return { value: nodeData.value, classCounts: nodeData.classCounts };
    }
    return {
        featureIndex: nodeData.featureIndex,
        threshold: nodeData.threshold,
        left: deserializeTree(nodeData.left, depth + 1),
        right: deserializeTree(nodeData.right, depth + 1),
        value: nodeData.value,
        classCounts: nodeData.classCounts
    };
}

// ---------------------------------------------------------------------------
// Preprocessing reconstruction
// ---------------------------------------------------------------------------

function reconstructScaler(scalerData) {
    if (!scalerData) return null;
    if (scalerData.type === 'StandardScaler') {
        const s = new StandardScaler();
        s.means = scalerData.means;
        s.stds = scalerData.stds;
        s.isFitted = true;
        return s;
    }
    if (scalerData.type === 'MinMaxScaler') {
        const s = new MinMaxScaler();
        s.mins = scalerData.mins;
        s.maxs = scalerData.maxs;
        s.isFitted = true;
        return s;
    }
    return null;
}

function reconstructLabelEncoder(leData) {
    if (!leData) return null;
    const le = new LabelEncoder();
    le._classes = Object.freeze(leData.classes);
    const map = new Map();
    leData.classes.forEach((c, i) => map.set(c, i));
    le._classToIndex = map;
    le.isFitted = true;
    return le;
}

function reconstructEncoders(encodersData) {
    if (!encodersData) return null;
    const map = new Map();
    for (const enc of encodersData) {
        const le = enc.type === 'OneHotEncoder'
            ? new OneHotEncoder({ handleUnknown: 'ignore' })
            : new LabelEncoder();
        le._classes = Object.freeze(enc.classes);
        const classMap = new Map();
        enc.classes.forEach((c, i) => classMap.set(c, i));
        le._classToIndex = classMap;
        le.isFitted = true;
        map.set(enc.columnIndex, le);
    }
    return map;
}

function transformWithPipeline(inputValues, inputFeatureNames, pipeline, scaler) {
    const valuesByName = new Map(inputFeatureNames.map((name, index) => [name, inputValues[index]]));
    const row = pipeline.outputFeatures.map(def => {
        let value = valuesByName.get(def.sourceName);
        if (def.type === 'numeric') {
            let numericValue = Number(value);
            if (!Number.isFinite(numericValue)) numericValue = Number(def.fillValue);
            return def.transformed ? Math.log1p(Math.max(0, numericValue)) : numericValue;
        }
        if (value == null || String(value).trim() === '') value = def.fillValue;
        return String(value) === String(def.category) ? 1 : 0;
    });
    return scaler ? scaler.transform([row]) : [row];
}

// ---------------------------------------------------------------------------
// Model reconstruction
// ---------------------------------------------------------------------------

export function reconstructModel(modelInfo, taskType) {
    const { badge, params } = modelInfo;

    switch (badge) {
        case 'Linear': {
            const m = new LinearRegression({});
            m.coefficients = params.coefficients;
            m.intercept = params.intercept;
            m.nFeatures = params.nFeatures;
            return m;
        }
        case 'Ridge': {
            const m = new RidgeRegression({ alpha: params.alpha });
            m.coefficients = params.coefficients;
            m.intercept = params.intercept;
            m.nFeatures = params.nFeatures;
            return m;
        }
        case 'Lasso': {
            const m = new LassoRegression({ alpha: params.alpha });
            m.coefficients = params.coefficients;
            m.intercept = params.intercept;
            m.nFeatures = params.nFeatures;
            return m;
        }
        case 'Tree': {
            const Cls = taskType === 'classification' ? DecisionTreeClassifier : DecisionTreeRegressor;
            const m = new Cls({ maxDepth: params.maxDepth, minSamplesSplit: params.minSamplesSplit, minSamplesLeaf: params.minSamplesLeaf });
            m.tree = deserializeTree(params.tree);
            m.nFeatures = params.nFeatures;
            if (params.classes) m.classes = [...params.classes];
            return m;
        }
        case 'RF': {
            const TreeCls = taskType === 'classification' ? DecisionTreeClassifier : DecisionTreeRegressor;
            const Cls = taskType === 'classification' ? RandomForestClassifier : RandomForestRegressor;
            const m = new Cls({ nEstimators: params.nEstimators, maxDepth: params.maxDepth, maxFeatures: params.maxFeatures });
            m.nFeatures = params.nFeatures;
            if (params.classes) m.classes = [...params.classes];
            m.trees = params.trees.map(tData => {
                const sub = new TreeCls({ maxDepth: tData.maxDepth });
                sub.tree = deserializeTree(tData.tree);
                sub.featureIndices = tData.featureIndices || null;
                sub.nFeatures = tData.featureIndices ? tData.featureIndices.length : params.nFeatures;
                if (tData.classes) sub.classes = [...tData.classes];
                return sub;
            });
            return m;
        }
        case 'KNN': {
            const Cls = taskType === 'classification' ? KNNClassifier : KNNRegressor;
            const m = new Cls({ nNeighbors: params.nNeighbors, weights: params.weights || 'uniform' });
            m.XTrain = params.XTrain;
            m.yTrain = params.yTrain;
            m.weights = params.weights || 'uniform';
            m.nFeatures = params.nFeatures || params.XTrain?.[0]?.length || null;
            if (taskType === 'classification') {
                m.classes = params.classes
                    ? [...params.classes]
                    : [...new Set(params.yTrain)].sort((a, b) => a - b);
            } else {
                m._X = params.XTrain;
                m._y = params.yTrain;
            }
            return m;
        }
        case 'GBM': {
            if (taskType === 'classification') {
                const m = new GradientBoostingClassifier({
                    nEstimators: params.nEstimators,
                    learningRate: params.learningRate,
                    maxDepth: params.maxDepth || 3,
                    subsample: params.subsample,
                    randomState: params.randomState
                });
                m.nFeatures = params.nFeatures;
                m.classes = params.classes ? [...params.classes] : null;
                m.models = (params.models || []).map(binaryModel => ({
                    initPred: binaryModel.initPred,
                    trees: binaryModel.trees.map(tData => {
                        const sub = new DecisionTreeRegressor({
                            maxDepth: tData.maxDepth,
                            minSamplesSplit: tData.minSamplesSplit,
                            minSamplesLeaf: tData.minSamplesLeaf
                        });
                        sub.tree = deserializeTree(tData.tree);
                        sub.nFeatures = tData.nFeatures || params.nFeatures;
                        return sub;
                    })
                }));
                m.initialPredictions = params.initialPredictions
                    ? [...params.initialPredictions]
                    : m.models.map(model => model.initPred);
                return m;
            }
            const m = new GradientBoostingRegressor({ nEstimators: params.nEstimators, learningRate: params.learningRate, maxDepth: params.maxDepth || 3 });
            m.initialPrediction = params.initialPrediction;
            m.nFeatures = params.nFeatures;
            m.trees = params.trees.map(tData => {
                const sub = new DecisionTreeRegressor({ maxDepth: tData.maxDepth });
                sub.tree = deserializeTree(tData.tree);
                return sub;
            });
            return m;
        }
        case 'LR': {
            const m = new LogisticRegression({
                learningRate: params.learningRate,
                maxIter: params.maxIter,
                tol: params.tol,
                C: params.C
            });
            m.weights = params.weights.map(w => Array.isArray(w) ? [...w] : [...w.w, w.b]);
            m.classes = [...params.classes];
            m.nFeatures = params.nFeatures || m.weights[0].length - 1;
            return m;
        }
        case 'NB': {
            const m = new GaussianNaiveBayes({});
            m.classPriors = { ...params.classPriors };
            m.classMeans = params.classMeans || params.means;
            m.classVars = params.classVars || params.variances;
            m.classes = [...params.classes];
            m.nFeatures = params.nFeatures || m.classMeans?.[m.classes[0]]?.length || null;
            return m;
        }
        case 'SVM': {
            const m = new SVMClassifier({
                C: params.C,
                learningRate: params.learningRate,
                maxIter: params.maxIter,
                randomState: params.randomState
            });
            m.weights = params.weights.map(w => Array.isArray(w) ? [...w] : [...w.w, w.b]);
            m.classes = [...params.classes];
            m.nFeatures = params.nFeatures || m.weights[0].length - 1;
            return m;
        }
        default:
            throw new Error(`未対応のモデルタイプ: ${badge}`);
    }
}

// ---------------------------------------------------------------------------
// Main render
// ---------------------------------------------------------------------------

export function render(container, _data, _characteristics) {
    container.innerHTML = `
        <div class="prediction-workspace">
            <div id="pm-upload-area">
                <div>
                    <h3 data-i18n-en="Load a saved model (JSON)">保存したモデル（JSON）を読み込む</h3>
                    <p data-i18n-en="Drop a file here or select one on your device.">ファイルをここにドロップするか、端末から選びます。</p>
                </div>
                <input type="file" id="pm-file-input" accept=".json" hidden>
                <button type="button" id="pm-select-btn"><i class="fas fa-file-import" aria-hidden="true"></i> ファイルを選択</button>
            </div>

            <div id="pm-model-info" style="display: none;"></div>
            <div id="pm-predict-form" style="display: none;"></div>
            <div id="pm-result" style="display: none;"></div>
        </div>
    `;

    let loadedModel = null;
    let loadedScaler = null;
    let loadedEncoders = null;
    let loadedLabelEncoder = null;
    let loadVersion = 0;
    const form = container.querySelector('#pm-predict-form');
    const output = container.querySelector('#pm-result');
    output.setAttribute('role', 'status');
    function clearPrediction() {
        output.style.display = 'none';
        output.replaceChildren();
    }
    bindPredictionInputs(form, clearPrediction);

    const uploadArea = container.querySelector('#pm-upload-area');
    const fileInput = container.querySelector('#pm-file-input');
    const selectBtn = container.querySelector('#pm-select-btn');

    // Drag & drop handlers
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragging');
    });
    uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragging'));
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragging');
        const file = e.dataTransfer.files[0];
        if (file) processFile(file);
    });

    selectBtn.addEventListener('click', () => fileInput.click());
    uploadArea.addEventListener('click', (e) => {
        if (!e.target.closest('button, input')) fileInput.click();
    });
    fileInput.addEventListener('change', () => {
        const file = fileInput.files[0];
        fileInput.value = '';
        if (file) processFile(file);
    });

    function processFile(file) {
        const version = ++loadVersion;
        const current = () => version === loadVersion && form.isConnected;
        clearPrediction();
        form.replaceChildren();
        form.style.display = 'none';
        container.querySelector('#pm-model-info').replaceChildren();
        if (!/\.json$/i.test(file.name)) {
            showError('JSON形式のモデルファイルを選択してください。');
            return;
        }
        if (file.size > MAX_MODEL_FILE_SIZE) {
            showError('モデルファイルが大きすぎます（上限25 MiB）。', 'Choose a model file up to 25 MiB.');
            return;
        }
        const reader = new FileReader();
        reader.onload = (ev) => {
            if (!current()) return;
            try {
                loadModelFromData(deserializeModel(ev.target.result), file.name);
            } catch (err) {
                showError(err.message);
            }
        };
        reader.onerror = () => current() && showError('モデルファイルを読み取れませんでした。');
        reader.onabort = () => current() && showError('モデルファイルの読み取りが中断されました。');
        reader.readAsText(file);
    }

    function showError(message, en = 'Unable to load this file. Choose a valid model JSON saved by easyDataScience.') {
        const infoDiv = container.querySelector('#pm-model-info');
        infoDiv.innerHTML = `
            <div style="background: var(--ds-danger-bg); border: 1px solid #fecaca; border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem;">
                <p style="color: var(--ds-danger); margin: 0;" role="alert"><span data-i18n-en="${escapeHtml(en)}">${escapeHtml(message)}</span></p>
            </div>
        `;
        infoDiv.style.display = 'block';
        container.querySelector('#pm-predict-form').style.display = 'none';
        container.querySelector('#pm-result').style.display = 'none';
    }

    function loadModelFromData(data, fileName) {
        try {
            const taskType = data.taskType || 'regression';

            loadedScaler = reconstructScaler(data.preprocessing?.scaler);
            loadedEncoders = reconstructEncoders(data.preprocessing?.encoders);
            loadedLabelEncoder = reconstructLabelEncoder(data.preprocessing?.labelEncoder);
            loadedModel = reconstructModel(data.modelInfo, taskType);

            renderModelInfo(data, taskType, fileName);
            renderPredictForm(data, taskType, fileName);
        } catch (err) {
            showError(`モデル復元エラー: ${err.message}`);
            console.error('Model reconstruction error:', err);
        }
    }

    function renderModelInfo(data, taskType, fileName) {
        const infoDiv = container.querySelector('#pm-model-info');
        const taskLabel = taskType === 'regression' ? '回帰' : '分類';
        const exportDate = data.exportDate ? new Date(data.exportDate).toLocaleString('ja-JP') : '不明';
        const inputFeatureNames = data.preprocessing?.pipeline?.inputFeatureNames || data.inputFeatureNames || data.featureNames;

        infoDiv.innerHTML = `
            <header class="loaded-model">
                <div><span data-i18n-en="Model file">モデルファイル</span>　<strong data-i18n-ignore>${escapeHtml(fileName)}</strong></div>
                <h3><span data-i18n-ignore>${escapeHtml(data.targetCol)}</span> · <span>${escapeHtml(data.modelInfo.name)}</span></h3>
                <details>
                    <summary><span>${taskLabel}</span> · <span data-i18n-en="${inputFeatureNames.length} inputs · Model details">入力${inputFeatureNames.length}項目・モデルの詳細</span></summary>
                    <dl>
                        <dt data-i18n-en="Training data">学習データ</dt><dd data-i18n-ignore>${escapeHtml(data.datasetName || 'unknown')}</dd>
                        <dt>エクスポート日</dt><dd data-i18n-ignore>${escapeHtml(exportDate)}</dd>
                        <dt>モデル</dt><dd data-i18n-ignore>${escapeHtml(data.modelInfo.badge)}</dd>
                        <dt data-i18n-en="Features after preprocessing">前処理後の列数</dt><dd>${data.featureNames.length}</dd>
                        ${data.classLabels ? `<dt>クラス</dt><dd data-i18n-ignore>${escapeHtml(data.classLabels.join(', '))}</dd>` : ''}
                    </dl>
                </details>
            </header>`;
        infoDiv.style.display = 'block';
    }

    function renderPredictForm(data, taskType, fileName) {
        const pipeline = data.preprocessing?.pipeline;
        const names = pipeline?.inputFeatureNames || data.inputFeatureNames || data.featureNames;
        const fields = names.map((name, i) => {
            const categories = pipeline
                ? pipeline.featureSpecs.find(spec => spec.name === name)?.categories
                : loadedEncoders?.get(i)?._classes;
            return predictionField('pm-feat-' + i, name, categories);
        });
        form.innerHTML = `
            <h4>特徴量を入力して予測</h4>
            <div class="prediction-fields">${fields.join('')}</div>
            <button type="button" class="btn-analysis" id="pm-predict-btn">予測を実行</button>`;
        form.style.display = 'block';
        form.querySelector('#pm-predict-btn').onclick = () => runPrediction(data, taskType, names, fileName);
    }

    function runPrediction(data, taskType, inputFeatureNames, fileName) {
        const resultDiv = output;
        const pipeline = data.preprocessing?.pipeline;
        const inputValues = readPredictionInputs(form);
        if (!inputValues) {
            clearPrediction();
            return;
        }

        const resultTitle = `<p class="prediction-source">
            <span data-i18n-en="Prediction">予測結果</span> · <span>${escapeHtml(data.modelInfo.name)}</span>
            <span data-i18n-ignore>${escapeHtml(fileName)}</span>
        </p>`;
        try {
            let processedInput;
            if (pipeline) {
                processedInput = transformWithPipeline(inputValues, inputFeatureNames, pipeline, loadedScaler);
            } else {
                const legacyValues = inputValues.map((value, index) => {
                    const encoder = loadedEncoders?.get(index);
                    if (!encoder) return value;
                    const encoded = encoder._classToIndex.get(value);
                    if (encoded === undefined) throw new Error(`カテゴリ値「${value}」は無効です。`);
                    return encoded;
                });
                processedInput = loadedScaler ? loadedScaler.transform([legacyValues]) : [legacyValues];
            }

            const prediction = loadedModel.predict(processedInput);

            if (taskType === 'regression') {
                resultDiv.innerHTML = `
                    <div class="regression-prediction">
                        ${resultTitle}
                        <p class="estimate">
                            ${formatNumber(prediction[0], 4)}<small data-i18n-ignore>${targetUnit(data.targetCol)}</small>
                        </p>
                        <p style="font-size: 0.85rem; color: var(--dit-muted);"><span data-i18n-en="Target">目的変数</span>　<span data-i18n-ignore>${escapeHtml(data.targetCol)}</span></p>
                        <p data-i18n-en="This is a point estimate. It gives no prediction interval for an individual case." style="font-size: 0.82rem; color: var(--ds-warn);">この値は点予測です。個別の将来観測に対する予測区間ではありません。</p>
                    </div>
                `;
            } else {
                const predictedLabel = loadedLabelEncoder
                    ? loadedLabelEncoder.inverseTransform(prediction)[0]
                    : prediction[0];

                let probaHtml = '';
                if (loadedModel.predictProba) {
                    try {
                        const proba = loadedModel.predictProba(processedInput);
                        if (proba && proba[0]) {
                            const classLabels = data.classLabels || proba[0].map((_, i) => `Class ${i}`);
                            probaHtml = `
                                <div style="margin-top: 1.5rem; text-align: left; max-width: 400px; margin-left: auto; margin-right: auto;">
                                    <p style="font-weight: 600; margin-bottom: 0.5rem;">クラス別確率:</p>
                                    ${classLabels.map((label, idx) => {
                                        const p = Math.min(1, Math.max(0, Number(proba[0][idx]) || 0));
                                        return `<div style="display: flex; align-items: center; margin: 0.35rem 0;">
                                            <span style="width: 100px; font-size: 0.85rem; flex-shrink: 0;" data-i18n-ignore>${escapeHtml(label)}</span>
                                            <div style="flex: 1; background: var(--dit-ground); border-radius: 4px; height: 22px; margin: 0 0.5rem;">
                                                <div style="width: ${(p * 100).toFixed(1)}%; background: ${THEME}; border-radius: 4px; height: 100%; transition: width 0.5s;"></div>
                                            </div>
                                            <span class="probability-value">${(p * 100).toFixed(1)}%</span>
                                        </div>`;
                                    }).join('')}
                                </div>
                            `;
                        }
                    } catch (_) { /* predictProba may not work for all reconstructed models */ }
                }

                resultDiv.innerHTML = `
                    <div class="regression-prediction">
                        ${resultTitle}
                        <p class="estimate">
                            <span data-i18n-ignore>${escapeHtml(predictedLabel)}</span>
                        </p>
                        <p style="font-size: 0.85rem; color: var(--dit-muted);"><span data-i18n-en="Target">目的変数</span>　<span data-i18n-ignore>${escapeHtml(data.targetCol)}</span></p>
                        ${probaHtml}
                    </div>
                `;
            }

            resultDiv.style.display = 'block';
            revealPrediction(resultDiv);
        } catch (err) {
            showResultError(resultDiv, `予測エラー: ${err.message}`);
            console.error('Prediction error:', err);
        }
    }

    function showResultError(div, message) {
        div.innerHTML = `
            <div style="background: var(--ds-danger-bg); border: 1px solid #fecaca; border-radius: 12px; padding: 1rem; margin-top: 1rem;">
                <p style="color: var(--ds-danger); margin: 0;" role="alert"><i class="fas fa-exclamation-triangle"></i> ${escapeHtml(message)}</p>
            </div>
        `;
        div.style.display = 'block';
        revealPrediction(div);
    }
}
