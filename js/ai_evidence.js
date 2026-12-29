// Check explicit metric/value claims against the values the model was given.
// Unqualified R² and Macro F1 can refer to either CV or the disclosed final test.
const CLAIM = /(?<![A-Za-z])(?:(CV|交差検証|(?:最終)?テスト|(?:final )?test)(?:の|\s)*)?(Macro\s*F1|マクロF1|R[²2]|決定係数|MAE|RMSE|正解率|Accuracy|(?:ROC[- ])?AUC|Log\s*Loss)\s*(?:は|が|[:=]|is\b)\s*(?:約|about\s*)?\s*([+−-]?(?:\d*\.\d+|\d+))(\s*%)?/gi;
const KEYS = new Map([
    ['mae', 'mae'], ['rmse', 'rmse'], ['accuracy', 'accuracy'], ['正解率', 'accuracy'],
    ['auc', 'auc'], ['rocauc', 'auc'], ['logloss', 'logLoss']
]);

export function unsupportedMetrics(text, summary) {
    if (!summary || !('cvF1Mean' in summary || 'cvR2Mean' in summary)) return [];
    const normalized = text.normalize('NFKC');
    const unsupported = new Set();
    for (const match of normalized.matchAll(CLAIM)) {
        const [, scope, metric, number, percent] = match;
        const following = normalized.slice(match.index + match[0].length).trimStart();
        if (/^(?:以上|以下|未満|超|つ|から|ではな|[~〜]|[eE][+-]?\d|,\d{3})/.test(following)) continue;
        const key = KEYS.get(metric.toLowerCase().replace(/[\s-]/g, ''));
        const isF1 = /F1/i.test(metric);
        const test = key || (isF1 ? 'macroF1' : 'testR2');
        const cv = isF1 ? 'cvF1Mean' : 'cvR2Mean';
        const candidates = [];
        if (!scope || !/CV|交差検証/i.test(scope)) candidates.push(summary[test]);
        if (!key && cv in summary && (!scope || /CV|交差検証/i.test(scope))) {
            candidates.push(summary[cv], ...(summary.comparison || []).map(row => row.mean));
        }
        // A baseline MAE, RMSE or accuracy is a different claim from a model score.
        const prefix = normalized.slice(0,match.index).split(/[。！？!?\n,、]/).at(-1);
        if (summary.baseline && !/CV|交差検証/i.test(scope ?? '')) {
            const baseline = /(?:基準(?:予測)?|ベースライン|baseline|多数派)(?:の|予測|\s|[:=])*$/i.test(prefix);
            if (baseline) candidates.splice(0, candidates.length, summary.baseline[key ?? (isF1 ? 'macroF1' : 'r2')]);
        }
        const value = Number(number.replace('−', '-'));
        const decimals = number.split('.')[1]?.length || 0;
        const scale = percent ? 100 : 1;
        // Allow rounding to the precision used in the answer or the displayed four decimals.
        const tolerance = Math.max(.5 * 10 ** -decimals, .00005 * scale) + 1e-10;
        if (!candidates.some(v => Number.isFinite(v) && Math.abs(v * scale - value) <= tolerance)) {
            unsupported.add(scope && /CV|交差検証/i.test(scope) && !key ? cv : test);
        }
    }
    return [...unsupported];
}
