/** Leading zeros in an integer identifier are significant (e.g. "01" and "1"). */
export function isPaddedCode(value) {
    return typeof value === 'string' && /^0\d+$/.test(value.trim());
}

/** CSV identifiers beyond Number.MAX_SAFE_INTEGER must retain every digit. */
export function isIntegerCode(value) {
    if (typeof value !== 'string') return false;
    const text = value.trim();
    return isPaddedCode(text) || (/^[+-]?\d+$/.test(text) && !Number.isSafeInteger(Number(text)));
}

/** Numeric observations exclude blanks and codes, even when Number() accepts them. */
export function isNumericCell(value) {
    return Number.isFinite(value) || (
        typeof value === 'string' && value.trim() !== '' &&
        !isIntegerCode(value) && Number.isFinite(Number(value))
    );
}

/**
 * Normalize imported cells in place, preserving every column and identifier.
 * Numeric columns with a small number of values may also be used for classification.
 */
export function analyzeDataCharacteristics(data) {
    if (!data?.length) return null;
    const names = new Set();
    for (const row of data) {
        for (const name of Object.keys(row)) names.add(name);
    }
    const allColumns = [...names];
    const numericColumns = [], categoricalColumns = [], textColumns = [];
    for (const col of allColumns) {
        const values = [];
        for (const row of data) {
            const value = Object.hasOwn(row, col) ? row[col] : null;
            if (value == null || (typeof value === 'string' && value.trim() === '')) {
                row[col] = null;
            } else {
                values.push(value);
            }
        }
        if (values.length === 0) continue;

        if (values.every(isNumericCell)) {
            numericColumns.push(col);
            for (const row of data) {
                if (row[col] != null) row[col] = Number(row[col]);
            }
            if (new Set(values.map(Number)).size <= 10) categoricalColumns.push(col);
        } else {
            // Excel may store one group label as both numeric 1 and text "1".
            // Leave codes like "01" distinct and keep missing cells null.
            for (const row of data) {
                if (row[col] != null) row[col] = String(row[col]);
            }
            const count = new Set(values.map(String)).size;
            if (count <= 20 || (count / values.length < 0.5 && values.length > 5)) {
                categoricalColumns.push(col);
            } else {
                textColumns.push(col);
            }
        }
    }
    return { numericColumns, categoricalColumns, textColumns, allColumns };
}

/** Linear interpolation on a sorted sample, shared by summary, EDA and outlier checks. */
export function quantile(sorted, q) {
    if (sorted.length === 0) return NaN;
    if (sorted.length === 1) return sorted[0];
    const pos = (sorted.length - 1) * q;
    const base = Math.floor(pos);
    const rest = pos - base;
    return sorted[base + 1] !== undefined
        ? sorted[base] + rest * (sorted[base + 1] - sorted[base])
        : sorted[base];
}

/** Pearson's r on complete pairs. A missing coefficient is distinct from r = 0. */
export function pairedCorrelation(data, first, second) {
    let n = 0;
    let meanX = 0, meanY = 0, sumX = 0, sumY = 0, cross = 0;
    for (const row of data) {
        if (!isNumericCell(row[first]) || !isNumericCell(row[second])) continue;
        const x = Number(row[first]), y = Number(row[second]);
        // Update the centered sums in one pass without allocating two arrays per pair.
        n++;
        const dx = x - meanX, dy = y - meanY;
        meanX += dx / n;
        meanY += dy / n;
        sumX += dx * (x - meanX);
        sumY += dy * (y - meanY);
        cross += dx * (y - meanY);
    }
    if (n < 2 || sumX <= 0 || sumY <= 0) return { n, r: null };
    const r = cross / Math.sqrt(sumX) / Math.sqrt(sumY);
    return { n, r: Number.isFinite(r) ? Math.max(-1, Math.min(1, r)) : null };
}

/** Decode Japanese spreadsheets exported as CSV without replacement characters. */
export function decodeCsv(bytes) {
    try {
        return new TextDecoder('utf-8', { fatal: true }).decode(bytes);
    } catch {
        try {
            return new TextDecoder('shift_jis', { fatal: true }).decode(bytes);
        } catch {
            throw new Error('CSVの文字コードを判定できません。UTF-8で保存して読み直してください。');
        }
    }
}
