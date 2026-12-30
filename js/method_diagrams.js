// 図に使う数値は公開デモの集計または明示した説明用の例。
const blue = 'var(--dit-blue)',
    rust = 'var(--dit-accent)',
    ink = 'var(--dit-ink)',
    teal = 'var(--ds-teal)';
const sum = (items, draw) => items.map(draw).join('');
const seq = (n, draw) => Array.from({ length: n }, (_, j) => draw(j)).join('');
const svg = (w, h, body, alt) =>
    `<svg viewBox="0 0 ${w} ${h}" ${alt ? `role="img" aria-label="${alt}"` : 'aria-hidden="true"'}>${body}</svg>`;
const rect = (x, y, w, h, fill = blue) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}"/>`;
const dot = (x, y, r, fill = blue) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${fill}"/>`;
const line = (x, y, a, b, color = ink, width = 2) =>
    `<line x1="${x}" y1="${y}" x2="${a}" y2="${b}" stroke="${color}" stroke-width="${width}"/>`;
const label = (x, y, text, color = ink, size = 14) =>
    `<text x="${x}" y="${y}" fill="${color}" font-size="${size}" text-anchor="middle" font-weight="bold">${text}</text>`;

function icon(id) {
    const icons = {
        regression:
            line(4, 43, 68, 5, rust, 3) +
            sum([37, 41, 22, 26, 9], (v, j) => dot(9 + j * 12, v, 3.4)) +
            dot(58, 11, 5, rust),
        classification: seq(8, (j) =>
            j < 4 ? dot(10 + 16 * j, 12, 6) : rect(5 + 16 * (j - 4), 30, 11, 11, teal)
        ),
        eda: sum([9, 18, 36, 29, 12, 4], (v, j) => rect(4 + 11 * j, 44 - v, 10, v)),
        'data-rules': seq(9, (j) =>
            rect(3 + (j % 3) * 23, 4 + Math.floor(j / 3) * 14, 21, 12, j < 3 ? blue : 'var(--dit-border)')
        ),
        workflow: seq(5, (j) => rect(2 + 14 * j, 8, 12, 31, j === 4 ? rust : blue)),
        'prediction-mode':
            rect(2, 8, 40, 32, ink) +
            label(22, 28, 'JSON', 'var(--dit-paper)', 11) +
            line(45, 24, 69, 24) +
            line(61, 16, 69, 24) +
            line(61, 32, 69, 24),
        image:
            rect(5, 3, 62, 42, '#dbedfc') +
            dot(51, 14, 6, rust) +
            '<path d="M5 45L26 16L49 45Z" fill="#0c679e"/><path d="M31 45L52 25L67 45Z" fill="#037569"/>',
        audio: sum([5, 16, 10, 32, 42, 21, 12, 29, 18, 8, 4], (v, j) => rect(3 + 6 * j, 24 - v / 2, 4, v, teal)),
        video:
            rect(2, 7, 68, 35, ink) +
            seq(3, (j) => rect(5 + 22 * j, 10, 18, 29, 'var(--dit-paper)') + dot(12 + 22 * j, 31 - j * 8, 5, rust)),
    };
    return svg(72, 48, icons[id]);
}

export { blue, rust, ink, teal, sum, seq, svg, rect, dot, line, label, icon };
