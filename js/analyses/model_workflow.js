import { predictionField, bindPredictionInputs } from './prediction_inputs.js';
import { toCSV, createVariableChips, escapeHtml, formatNumber, createDownloadButton, serializeModel, downloadJSON, makeModelFileName } from '../utils.js';
import { createRawRowFolds } from '../ml/model_selection.js';

// The detail view offers several optional ways to evaluate a candidate.
export const MODEL_STEPS = [
    { ja: '設定', en: 'Setup' }, { ja: '前処理', en: 'Prepare' },
    { ja: '比較', en: 'Compare' }, { ja: '評価', en: 'Evaluate' },
    { ja: '予測', en: 'Predict' }
];

// Keep small differences readable without rounding them down to zero.
export function comparisonGap(first, second) {
    if (!second) return null;
    const gap = first.cvMean - second.cvMean;
    return gap.toLocaleString('en-US', { maximumSignificantDigits: 3, useGrouping: false });
}

// Every row shares a scale. R² can be negative, including on all folds.
export function comparisonTable(results, metric) {
    const all = results.flatMap(r => r.model ? r.cvScores : []).filter(Number.isFinite);
    const lo = Math.min(...all), hi = Math.max(...all);
    const x = value => hi > lo ? 6 + 188 * ((value - lo) / (hi - lo)) : 100;
    const strip = scores => {
        const values = scores.filter(Number.isFinite);
        if (!values.length) return '';
        const label = values.map(value => formatNumber(value)).join(', ');
        return `<svg class="fold-strip" viewBox="0 0 200 24" role="img" aria-label="${label}">
            <title>${label}</title>
            <path d="M6 12H194" stroke="var(--dit-line)"/>
            <path d="M${x(Math.min(...values))} 12H${x(Math.max(...values))}" stroke="currentColor" stroke-width="2"/>
            ${values.map(value => `<circle cx="${x(value)}" cy="12" r="4"/>`).join('')}
        </svg>`;
    };
    return `<div class="table-container">
        <table class="table model-comparison-table">
            <thead>
                <tr>
                    <th scope="col">順位</th>
                    <th scope="col">モデル</th>
                    <th scope="col" data-i18n-en="Mean CV ${metric}">CV ${metric} 平均</th>
                    <th scope="col">fold間SD</th>
                    <th scope="col" class="fold-heading">
                        <span data-i18n-en="Score per fold">各回のスコア</span>
                        <small>${all.length ? formatNumber(lo) + ' – ' + formatNumber(hi) : ''}</small>
                    </th>
                    <th scope="col">詳細</th>
                </tr>
            </thead>
            <tbody>
                ${results.map((r, i) => `
                    <tr class="${r.model ? '' : 'error-row'}">
                        <td>${r.model ? i + 1 : '-'}</td>
                        <td>${escapeHtml(r.name)}${renderModelError(r)}</td>
                        <td><span class="mobile-stat" aria-hidden="true" data-i18n-en="Mean CV ${metric}">CV ${metric} 平均</span><strong>${r.model ? formatNumber(r.cvMean) : '-'}</strong></td>
                        <td><span class="mobile-stat" aria-hidden="true" data-i18n-en="Fold SD">fold間SD</span>${r.model ? formatNumber(r.cvStd) : '-'}</td>
                        <td class="fold-scores">${r.model ? strip(r.cvScores) : ''}</td>
                        <td>${r.model ? `<button type="button" class="btn-detail" data-index="${i}">詳細</button>` : '-'}</td>
                    </tr>`).join('')}
            </tbody>
        </table>
    </div>`;
}

export function markModelDetail(container, results, selected) {
    container.querySelectorAll('#comparison-results .btn-detail').forEach(button => {
        if (results[Number(button.dataset.index)] === selected) {
            button.setAttribute('aria-current', 'true');
        } else {
            button.removeAttribute('aria-current');
        }
    });
}

export function modelDataOverview(prefix) {
    return `<div id="data-overview-section">
        <details>
            <summary><i class="fas fa-table" aria-hidden="true"></i><span data-i18n-en="Data preview">データプレビュー</span></summary>
            <div id="${prefix}-dataframe-container"></div>
        </details>
        <details>
            <summary><i class="fas fa-chart-bar" aria-hidden="true"></i><span data-i18n-en="Summary statistics">要約統計量</span></summary>
            <div id="${prefix}-summary-stats-container"></div>
        </details>
    </div>`;
}

/**
 * Derive all CV fields from the same run, including after grid search.
 * @param {number[]} scores - validation scores in fold order
 * @returns {{cvScores: number[], cvMean: number, cvStd: number}}
 */
export function summarizeCv(scores) {
    const cvScores = [...scores];
    const cvMean = cvScores.reduce((sum, score) => sum + score, 0) / cvScores.length;
    const variance = cvScores.reduce((sum, score) => sum + (score - cvMean) ** 2, 0) / cvScores.length;
    return { cvScores, cvMean, cvStd: Math.sqrt(variance) };
}

/** Only the displayed CV fields may be shared across candidates, including after a reveal. */
export function comparisonForAI(state, metric) {
    return {
        splitStrategy: state.splitStrategy,
        ...(state.splitColumn ? { splitColumn: state.splitColumn } : {}),
        ...(state.splitStrategy === 'time' ? { minimumGap: state.splitGap } : {}),
        trainingPartitionRows: state.trainRows.length,
        scope: 'Statistics and any sample rows use the training partition before outlier filtering. Scores refer to the selected candidate before final refit. Do not tune using final test results.',
        comparisonMetric: metric,
        comparison: state.results.filter(row => row.model && Number.isFinite(row.cvMean)).map(row => ({
            model: row.name,
            mean: Number(row.cvMean.toFixed(4)),
            sd: Number(row.cvStd.toFixed(4))
        }))
    };
}

/** Return to the current inputs so an invalid split can be corrected in place. */
export function showSetupError(container, message) {
    const setup = container.querySelector('#setup-section');
    setup.style.display = 'block';
    container.querySelector('#compare-section').style.display = 'none';
    const alert = setup.querySelector('[data-setup-error]');
    alert.textContent = message;
    alert.scrollIntoView({ block: 'nearest' });
}

// Only use column names here. Looking at the values would use future/test data.
// Conservative defaults are reversible, even when the split column changes.
export function featureRisk(name) {
    const text = name.normalize('NFKC').trim();
    if (/[a-z]ID$|[a-z]Id$|^(?:連番|識別子|番号)$|(?:受付|個体|顧客|学籍|会員|注文|管理|物件)番号$/u.test(text)
        || /(?:^|[^A-Za-z])ID$/i.test(text)) return ['識別子候補', 'Possible ID'];
    if (/(?:完了|終了|成約|契約|決済|配達|到着|採点|試験|退院|解約|予測)後|^事後|^翌(?:日|月|年)|^(?:future|after|post)[ _-]/i.test(text)) {
        return ['事後の値？', 'Known later?'];
    }
    return null;
}

export function featureSelectionFor(chips) {
    const choices = new Map();
    chips.addEventListener('change', ({ target }) => {
        if (target.name === 'feature') choices.set(target.value, target.checked);
    });
    return features => {
        const selected = features.filter(name => choices.get(name) ?? !featureRisk(name));
        chips.innerHTML = createVariableChips('feature', features, selected);
        for (const label of chips.querySelectorAll('label')) {
            const risk = featureRisk(label.dataset.value);
            if (!risk) continue;
            const hint = document.createElement('small');
            hint.textContent = risk[0];
            hint.dataset.i18nEn = risk[1];
            label.append(hint);
        }
    };
}

/** Distinguish training-only imputation from missing targets and test inputs. */
export function trainingMissingSummary({trainingMissing, targetRowsDropped, droppedFeatures}) {
    const {numeric, categorical} = trainingMissing;
    const ja = [
        numeric && `数値${numeric}個を平均値`,
        categorical && `カテゴリ${categorical}個を最頻値`
    ].filter(Boolean).join('、');
    const en = [
        numeric && `${numeric} numeric (mean)`,
        categorical && `${categorical} categorical (mode)`
    ].filter(Boolean).join(', ');
    const dropped = droppedFeatures.length;
    return `<span data-i18n-en="Training inputs: ${en || 'no missing values'}${dropped ? `. Skipped ${dropped} empty columns.` : ''}${targetRowsDropped ? ` Excluded ${targetRowsDropped} rows without usable targets.` : ''}">訓練側の欠損　${ja ? ja + 'で補完' : 'なし'}${dropped ? `。全て欠損の${dropped}列は除外` : ''}${targetRowsDropped ? `。目的変数が無効な${targetRowsDropped}行は分割前に除外` : ''}</span>`;
}

/** Check the actual folds before fitting any of the seven models. */
export function validateFolds(rows, targetCol, options) {
    const folds = createRawRowFolds(rows, targetCol, options);
    if (options.task === 'regression' && folds.some(([, validation]) => validation.length < 2)) {
        throw new Error(`${options.splitStrategy === 'time' ? '時系列の各検証区間' : '各検証fold'}にはR²の計算に２件以上必要です。分割数を減らしてください。`);
    }
}

/** Return to setup when nothing can be compared, instead of showing an empty ranking. */
export function requireSuccessfulModel(results) {
    if (results.some(result => result.model)) return;
    throw new Error(`すべてのモデルを評価できませんでした。理由: ${results[0]?.error ?? '不明'}`);
}

/** Explain a failed row in the comparison table. */
export function renderModelError(result) {
    return result.error
        ? `<div style="color: var(--ds-danger); font-size: 0.85rem; white-space: normal;">評価できません: ${escapeHtml(result.error)}</div>`
        : '';
}

/** Preprocessing that belongs to the model currently used for prediction. */
export function activePipeline(state) {
    return state.predictor?.preprocessor ? state.predictor : state;
}

/** Each detail view owns its draft. Do not transfer it across candidates or data loads. */
export function prepareDetail(container, state, result) {
    state.viewed = result;
    markModelDetail(container, state.results, result);
}

export function predictionArea(isRevealed) {
    return `<div class="prediction-area">
        <section class="model-action finalize-action">
            <h4 data-i18n-en="Finalize and save">モデルを確定・保存</h4>
            <p data-i18n-en="After the final test, refit the model and preprocessing on all rows.">最終テストの後、前処理を含めて全データで再学習します。</p>
            <button id="btn-finalize" class="btn-analysis" ${isRevealed ? '' : 'disabled'}>
                <i class="fas fa-check" aria-hidden="true"></i><span data-i18n-en="Finalize model">モデルを確定</span>
            </button>
            <div id="finalize-results" role="status"></div>
        </section>
        <section class="model-action practice-action" hidden>
            <h4 data-i18n-en="Practice prediction">練習用の予測</h4>
            <p data-i18n-en="Practice models are not used for the final test or saved as JSON.">練習用モデルは最終テストとJSON保存の対象外です。</p>
            <button id="restore-candidate" type="button"></button>
        </section>
        <section class="model-action predict-action">
            <h4 data-i18n-en="Predict a new case">新しいデータで予測</h4>
            <p id="predict-inputs-title" tabindex="-1"></p>
            <div id="predict-inputs"></div>
            <button id="btn-predict" class="btn-analysis" data-i18n-en="Predict">予測する</button>
            <div id="predict-result"></div>
        </section>
    </div>`;
}

export function showFinalized(container, state, result) {
    const saved = result.finalized;
    const panel = container.querySelector('#finalize-results');
    panel.innerHTML = `
        <strong>${escapeHtml(result.name)}</strong>
        <span data-i18n-en="Refitted on all ${saved.count} rows.">全${saved.count}件で再学習しました。</span>
        <p data-i18n-en="The test scores refer to the model before refitting. The saved model has no independent test score.">テスト結果は確定前の評価です。確定済みモデルの独立した評価はありません。</p>
        ${createDownloadButton('dl-model-json', 'モデルをJSONダウンロード')}`;
    panel.querySelector('#dl-model-json').onclick = () => {
        if (state.predictor !== saved) return;
        const data = serializeModel(
            { model: saved.model, name: result.name, badge: result.badge },
            {
                featureNames: saved.featureNames,
                inputFeatureNames: saved.preprocessor?.inputFeatureNames,
                pipelineSpec: saved.preprocessor?.pipelineSpec,
                scaler: saved.scaler, encoders: saved.encoders,
                labelEncoder: saved.labelEncoder, classLabels: saved.classLabels,
                targetCol: state.targetCol, fileName: state.fileName, taskType: saved.task
            }
        );
        downloadJSON(data, makeModelFileName(state.fileName, result.badge, saved.task));
    };
}

export function restorePrediction(container, state, result) {
    setPredictor(container, state, candidatePredictor(result));
    if (result.finalized) showFinalized(container, state, result);
}

// The automatic detail preview must not scroll past the candidate table.
export function focusResult(section) {
    const heading = section.querySelector('h3');
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    heading.scrollIntoView({ block: 'start', behavior: 'instant' });
}

function candidatePredictor(result) {
    return result.finalized ?? { model: result.model, label: result.name };
}

/** Only the selected candidate can be tested, refitted or saved. */
function syncPredictionActions(container, state) {
    const candidate = candidatePredictor(state.viewed);
    // A practice fit can have the same algorithm and label as the selected model.
    const practicing = state.predictor.model !== candidate.model;
    const practice = container.querySelector('.practice-action');
    practice.hidden = !practicing;
    container.querySelector('.finalize-action').hidden = practicing;
    const panel = container.querySelector('[data-holdout-action]');
    if (panel) panel.hidden = practicing;
    if (!practicing) return;

    const restore = practice.querySelector('#restore-candidate');
    restore.innerHTML = `<span>${escapeHtml(candidate.label)}</span> <span data-i18n-en="· Use for prediction">に戻る</span>`;
    restore.onclick = () => {
        setPredictor(container, state, candidate);
        container.querySelector('#predict-inputs-title').focus();
    };
}

/** Input columns of the active preprocessing pipeline. */
export function predictFeatureNames(state) {
    return activePipeline(state).preprocessor?.inputFeatureNames ?? state.featureNames;
}

/**
 * Switch the prediction model together with its input form. Finalizing refits the
 * preprocessing, which can add columns or categories. Values already typed are kept.
 */
export function setPredictor(container, state, predictor) {
    const form = container.querySelector('#predict-inputs');
    // Record edits only. A practice model can lack columns or categories
    // learned during refitting. Its absent fields must not erase those edits.
    const typed = state.viewed.draft ??= new Map();
    state.predictor = predictor;
    syncPredictionActions(container, state);
    const title = container.querySelector('#predict-inputs-title');
    title.innerHTML = `<span data-i18n-ignore>${escapeHtml(state.targetCol)}</span> · <span>${escapeHtml(predictor.label)}</span>`;
    const specs = activePipeline(state).preprocessor?.featureSpecs;
    const names = predictFeatureNames(state);
    form.innerHTML = names.map((name, i) =>
        predictionField('pred-' + i, name, specs?.find(spec => spec.name === name)?.categories)).join('');
    names.forEach((name, i) => {
        if (!typed.has(name)) return;
        const input = form.querySelector(`#pred-${i}`);
        input.value = typed.get(name);
        if (input.selectedIndex === -1) input.selectedIndex = 0;
    });
    const output = container.querySelector('#predict-result');
    output.replaceChildren();
    // The point estimate, chart and CSV describe only the exact values used.
    bindPredictionInputs(form, input => {
        typed.set(input.labels[0].textContent, input.value);
        output.replaceChildren();
    });
    output.setAttribute('role', 'status');
}

/** Evaluate the holdout and record the reveal only when evaluation succeeds. */
export function revealHoldout(state, result, container, evaluate) {
    if (state.holdoutResult || (state.predictor && state.predictor.model !== result.model) || !canReview(state, result)) return false;
    try {
        evaluate(result);
    } catch (error) {
        console.error('Holdout evaluation error:', error);
        container.querySelector('[data-reveal-error]').textContent = `最終テストを評価できませんでした: ${error.message}`;
        return false;
    }
    markRevealed(state, result, container);
    return true;
}

// Keep a memory fallback for browsers that block session storage or Web Crypto.
const firstReveal = new WeakMap();

async function digest(value) {
    const bytes = new TextEncoder().encode(JSON.stringify(value));
    const hash = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
    return Array.from(hash, b => b.toString(16).padStart(2, '0')).join('');
}

// Class names and the positive side describe errors, not a new test set.
// Assign IDs in first-appearance order so exchanging names preserves membership.
function membership(data, target) {
    const ids = new Map();
    return data.map(row => {
        const label = row[target];
        if (label == null) return row;
        if (!ids.has(label)) ids.set(label, ids.size);
        return { ...row, [target]: ids.get(label) };
    });
}

/** Preserve the original data/target key for older sessions and regression. */
export async function readRevealHistory(data, target, setup = null, task = 'classification') {
    const prior = firstReveal.get(data)?.get(target);
    const history = { previousReveal: prior?.name, previousSetup: prior?.setup, previousTuning: prior?.tuning };
    if (setup) history.setup = JSON.stringify(setup);
    if (!globalThis.crypto?.subtle) return history;
    try {
        history.revealKey = 'easyDS.reveal.' + await digest([target, data]);
        history.previousReveal ??= sessionStorage.getItem(history.revealKey);
        if (setup) {
            const key = task === 'regression'
                ? history.revealKey.replace('easyDS.reveal.', 'easyDS.regReview.')
                : 'easyDS.classReview.' + await digest([target, membership(data, target)]);
            history.setup = await digest(setup);
            history.reviewKey = key;
            const saved = JSON.parse(sessionStorage.getItem(key));
            if (saved && typeof saved.name === 'string') {
                history.previousReveal ??= saved.name;
                history.previousSetup ??= saved.setup;
                history.previousTuning ??= saved.tuning;
            }
        }
    } catch {
        // Storage or Web Crypto unavailable. Keep the in-memory check.
    }
    return history;
}

// Only the same training recipe may be revisited for a change of perspective.
export function canReview(state, result) {
    return !state.setup || !state.previousReveal ||
        (state.previousReveal === result.name && state.previousSetup === state.setup &&
         state.previousTuning === JSON.stringify(result.tunedParams ?? null));
}

// A previously tuned model can only be reconstructed with the same CV grid.
// canReview also verifies the resulting parameters before evaluating it.
export function canTune(state, result) {
    return !state.holdoutResult && (!state.previousReveal ||
        (state.previousReveal === result.name && state.previousSetup === state.setup &&
            state.previousTuning != null && state.previousTuning !== 'null'));
}

export function comparisonCSV(state, metric) {
    const headers = ['順位', 'モデル', 'Badge', metric + ' (mean)', 'fold間SD',
        '目的変数', '分割方法', '分割列', 'gap', 'CV回数', '訓練側件数', '最終テスト件数', '入力列', '陽性クラス'];
    const common = [state.targetCol, state.splitStrategy, state.splitColumn,
        state.splitStrategy === 'time' ? state.splitGap : '', state.cvFolds,
        state.trainRows.length, state.testRows.length, JSON.stringify(state.preprocessor.inputFeatureNames),
        state.positiveLabel ?? ''];
    const rows = state.results.map((r, i) => [
        r.model ? i + 1 : '-', r.name, r.badge,
        r.model ? formatNumber(r.cvMean) : '-', r.model ? formatNumber(r.cvStd) : '-', ...common
    ]);
    return toCSV(headers, rows);
}

/** Bind the independent evaluation to just the selected candidate. */
export function markRevealed(state, result, container) {
    state.holdoutResult = result;
    if (!firstReveal.has(state.rawData)) firstReveal.set(state.rawData, new Map());
    const record = {
        name: state.previousReveal || result.name,
        setup: state.previousSetup ?? state.setup,
        tuning: state.previousTuning ?? JSON.stringify(result.tunedParams ?? null)
    };
    firstReveal.get(state.rawData).set(state.targetCol, record);
    if (state.revealKey && !state.previousReveal) {
        try {
            sessionStorage.setItem(state.revealKey, record.name);
            if (state.reviewKey) sessionStorage.setItem(state.reviewKey, JSON.stringify(record));
        } catch {
            // Storage unavailable or full. Keep the in-memory record.
        }
    }
    container.querySelector('[data-test-status]').textContent = testStatus(state);
}

/** Keep the comparison heading consistent with the detail panel. */
export function testStatus(state) {
    const model = state.holdoutResult?.name ?? state.previousReveal;
    if (model) return `最終テストは${model}で開示済みです`;
    return `最終テスト ${state.yTest.length} 件はモデル選択が終わるまで未開封です。`;
}

/** Provide the same disclosure rules in regression and classification. */
export function renderHoldoutPanel(state, result, renderIntervals, accent) {
    const previous = state.previousReveal;
    const opened = state.holdoutResult;
    if (opened && opened !== result) {
        return `<div class="model-config" style="margin-top: 1.5rem;">
            <h4>${escapeHtml(testStatus(state))}</h4>
            <p>この候補は交差検証の結果だけを表示しています。最終テストの結果は、開示したモデルの「詳細」で確認できます。</p>
        </div>`;
    }
    if (!opened && !canReview(state, result)) {
        return `<div class="model-config">
            <h4>${escapeHtml(testStatus(state))}</h4>
            <p data-i18n-en="Only the original model with the same inputs, split and parameters can be reviewed. Use new data to evaluate a change.">同じ入力列・分割・設定で開示したモデルだけを見直せます。条件を変えたモデルの評価には新しいデータを使ってください。</p>
        </div>`;
    }
    const warning = '開示済みのデータを含む可能性があります。結果は参考値です。独立した評価には新しいデータを使ってください。';
    if (opened) {
        return `<div class="model-config" style="margin-top: 1.5rem;">
            <h4><i class="fas fa-lock-open"></i> 最終テスト評価 (${state.yTest.length}件)</h4>
            <p style="color: var(--text-secondary); font-size: 0.9rem;">
                ${previous ? warning : 'このモデルを選んで開示したときの評価です。別の候補の独立評価には新しいデータが必要です。'}
                ${result.badge === 'SVM' ? ' SVMの確率は未校正なのでLog Lossは表示していません。' : ''}
            </p>
            ${renderIntervals(result)}
        </div>`;
    }
    return `<div data-holdout-action class="model-config" style="margin-top: 1.5rem; border-left: 4px solid ${accent};">
        <h4><i class="fas fa-lock"></i> ${previous ? escapeHtml(testStatus(state)) : '最終テストは未開封です'}</h4>
        <p style="color: var(--text-secondary); font-size: 0.9rem;">
            ${previous ? warning : 'まずCVだけでアルゴリズムとパラメータを決めてください。開示すると、このセッションでは同じテストデータを独立評価として再利用できません。'}
        </p>
        <button id="btn-reveal-holdout" class="btn-analysis" style="background: ${accent};">
            <i class="fas fa-lock-open"></i> ${previous ? '参考値として開示' : 'このモデルで最終テストを開示'}
        </button>
        <p role="alert" data-reveal-error class="error-message"></p>
    </div>`;
}
