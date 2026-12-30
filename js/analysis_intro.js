// Static learning examples. Never take labels or results from the uploaded file.
const text = (x, y, ja, en = ja, size = 15) =>
    `<text x="${x}" y="${y}" font-size="${size}" data-i18n-en="${en}">${ja}</text>`;
const arrow = '<path d="M153 86h48m-10-9 10 9-10 9" stroke="currentColor" stroke-width="3" fill="none"/>';
const circle = (x, y, r = 5) => `<circle cx="${x}" cy="${y}" r="${r}" fill="var(--dit-blue)"/>`;
const house = `<path d="M51 79 92 46l41 33M61 71v45h62V71M84 116V91h16v25" fill="var(--dit-selected)" stroke="var(--dit-blue)" stroke-width="4" stroke-linejoin="round"/>`;
const price = text(275, 94, '3,000万円', '¥30 million', 19);
const figures = {
    eda: {
        title: ['住宅デモの例　どの価格帯が多い？', 'Demo · Which price band is largest?'],
        body: [16, 52, 43, 32, 6, 1].map((count, i) => {
            const x = i * 52 + 24, y = 124 - count * 1.35;
            return `<rect x="${x}" y="${y}" width="50" height="${124 - y}" fill="${i === 1 ? 'var(--dit-accent)' : 'var(--dit-blue)'}"/>` +
                text(x + 25, y - 5, count) + text(x + 25, 141, (i + 1) + ',000', (i + 1) + ',000', 13);
        }).join(''),
        caption: ['価格帯の下限（万円）と件数。幅は1,000万円。', 'Homes per ¥10m band · axis in ¥10,000']
    },
    regression: {
        title: ['例　住宅価格の予測と実際の差', 'Example · Predicted and actual prices'],
        body: text(85, 62, '予測 2,900万円', 'Predicted ¥29m', 14) +
            text(271, 62, '実際 3,000万円', 'Actual ¥30m', 14) +
            '<path d="M85 81v22m0-11h186m0-11v22" fill="none" stroke="var(--dit-blue)" stroke-width="2"/>' +
            '<circle cx="85" cy="92" r="6" fill="var(--dit-blue)"/><circle cx="271" cy="92" r="6" fill="var(--dit-accent)"/>' +
            text(178, 123, '差は100万円', 'Error ¥1m', 17),
        caption: ['高く予測しても安く予測しても、差の大きさを見る', 'Use the absolute size of the error.']
    },
    classification: {
        title: ['分類の例　どちらのグループ？', 'Classification example · Which group?'],
        body: text(82, 79, '利用頻度', 'Usage') + text(82, 102, '契約期間', 'Contract length') + arrow +
            '<rect x="224" y="42" width="110" height="38" rx="4" fill="var(--dit-selected)"/>' +
            '<rect x="224" y="89" width="110" height="38" rx="4" fill="var(--dit-ground)"/>' +
            text(279, 67, '継続', 'Stay') + text(279, 114, '解約', 'Leave'),
        caption: ['利用状況から「継続」か「解約」かを予測', 'Predict whether a customer will stay or leave']
    },
    preprocessing: {
        title: ['前処理の例　空欄を平均で補う', 'Example · Fill a gap with the mean'],
        body: [60, '？', 80].map((v, i) => {
            const y = 40 + i * 31;
            return [65, 240].map((x, j) =>
                `<rect x="${x}" y="${y}" width="55" height="29" fill="${i === 1 ? j ? 'var(--dit-selected)' : 'var(--ds-warn-bg)' : 'var(--dit-ground)'}"/>` +
                text(x + 27, y + 20, i === 1 && j ? 70 : v)).join('');
        }).join('') + arrow,
        caption: ['（60 ＋ 80）÷ 2 ＝ 70', '(60 + 80) ÷ 2 = 70']
    },
    image_classification: {
        title: ['画像分類の例　形を見分ける', 'Image example · Distinguish shapes'],
        body: circle(90, 86, 30) + arrow + text(273, 92, '丸', 'Circle', 21),
        caption: ['丸と四角の写真を分けて学習させる', 'Train on separate sets of circles and squares']
    },
    audio_classification: {
        title: ['音声分類の例　音を聞き分ける', 'Audio example · Distinguish sounds'],
        body: [5, 9, 17, 34, 27, 20, 11, 17, 9, 5, 4, 3, 2].map((h, i) =>
            `<path d="M${39 + i * 8} ${86 - h}v${h * 2}" stroke="var(--dit-blue)" stroke-width="5"/>`).join('') +
            arrow + text(273, 92, '拍手', 'Clapping', 21),
        caption: ['拍手と周囲の音を分けて録音する', 'Record claps and ambient noise separately']
    },
    video_analysis: {
        title: ['動画分析の例　ボールの動きを追う', 'Video example · Track a ball'],
        body: [0, 1, 2].map(i => `<rect x="${22 + i * 109}" y="48" width="98" height="72" fill="var(--dit-selected)"/>` +
            circle(46 + 132 * i, [100, 67, 91][i], 9)).join(''),
        caption: ['コマ送りで同じボールの位置を比べる', 'Compare positions frame by frame']
    },
    prediction_mode: {
        title: ['予測の例　保存したモデルを使う', 'Example · Reuse a saved model'],
        body: text(85, 77, 'モデル', 'Model') + text(85, 103, '＋ 新しい住宅', '+ new home') + arrow + price,
        caption: ['モデルに新しい住宅の条件を入力する', 'Enter the details of a new home']
    },
    learning_guide: {
        title: ['予測したいのは数値？ グループ？', 'Predict a number or a group?'],
        body: house + `<g transform="translate(48 25.8) scale(.7)">${arrow}</g>` + text(272, 73, '価格 → 回帰', 'Price → Regression', 13) +
            text(272, 104, '種類 → 分類', 'Type → Classification', 13),
        caption: ['予測したい答えに合わせて手法を選ぶ', 'Choose a method to match your target']
    }
};

export function mountAnalysisIntro(container, type) {
    const heading = container.querySelector('h2');
    const lead = heading?.nextElementSibling;
    const figure = figures[type];
    if (!figure || !lead?.matches('p')) return;

    const guide = lead.nextElementSibling;
    const intro = document.createElement('div');
    intro.className = 'analysis-intro';
    intro.innerHTML = `
        <div class="analysis-intro-text"><div class="analysis-title"></div></div>
        <button type="button" class="analysis-illustration" aria-haspopup="dialog">
            <svg viewBox="0 0 360 180" text-anchor="middle" aria-hidden="true" focusable="false">
                ${text(180, 25, ...figure.title, 16)}
                ${figure.body}
                ${text(180, 165, ...figure.caption, 13)}
            </svg>
            <span><i class="fas fa-expand" aria-hidden="true"></i>
                <span data-i18n-en="Enlarge example">説明図を拡大</span>
            </span>
        </button>
        <dialog class="analysis-example" aria-labelledby="example-title">
            <form method="dialog"><button autofocus data-i18n-en="Close">閉じる</button></form>
        </dialog>`;
    heading.before(intro);
    intro.querySelector('.analysis-title').append(heading, lead);
    if (guide?.matches('.beginner-guide')) intro.querySelector('.analysis-intro-text').append(guide);

    const trigger = intro.querySelector('.analysis-illustration');
    const dialog = intro.querySelector('dialog');
    const large = trigger.querySelector('svg').cloneNode(true);
    large.removeAttribute('aria-hidden');
    large.querySelector('text').id = 'example-title';
    dialog.append(large);
    trigger.addEventListener('click', () => dialog.showModal());
}
