// 実習の固定例だけを使う。アプリの分析条件や学習データには触れない。
import { examples, resultButton } from './manual_examples.js?v=20261230-design';
import { getLanguage, LANGUAGE_CHANGE_EVENT } from './i18n.js';

const t = (ja, en) => (getLanguage() === 'en' ? en : ja);
const join = (items, render) => items.map(render).join('');
const repeat = (n, render) => Array.from({ length: n }, (_, i) => render(i)).join('');
const updates = [];
function mount(parent, draw, tag = 'div') {
    const node = document.createElement(tag);
    node.dataset.i18nIgnore = '';
    node.className = 'lesson-picture';
    const render = () => draw(node);
    updates.push(render);
    render();
    parent.append(node);
    return node;
}

// 各図の選択は言語を切り替えても保持する。
function picture(parent, build, initial = 0, tag = 'figure') {
    let active = initial;
    return mount(
        parent,
        (node) => {
            const [question, choices, body] = build();
            const title = tag === 'figure' ? 'figcaption' : 'strong';
            node.innerHTML = `<${title}>${question}</${title}>`;
            if (!choices) {
                node.insertAdjacentHTML('beforeend', body);
                return;
            }
            const options = document.createElement('div');
            options.className = 'picture-options';
            options.setAttribute('role', 'group');
            options.setAttribute('aria-label', question);
            const result = document.createElement('div');
            result.setAttribute('role', 'status');
            result.setAttribute('aria-atomic', 'true');
            const select = (i) => {
                active = i;
                Array.from(options.children).forEach((btn, j) =>
                    btn.setAttribute('aria-pressed', String(i === j))
                );
                result.innerHTML = body(i);
            };
            choices.forEach((label, i) => {
                const button = document.createElement('button');
                button.type = 'button';
                button.textContent = label;
                button.addEventListener('click', () => select(i));
                options.append(button);
            });
            node.append(options, result);
            select(active);
        },
        tag
    );
}

function showSplit() {
    const hero = document.querySelector('#housing .lab-hero');
    const old = hero.querySelector('figure');
    picture(hero, () => [
        t('住宅150件をどう使う？', 'How are the 150 homes used?'),
        [t('全体', 'All'), t('学習・比較', 'Compare'), t('最終テスト', 'Final test')],
        (i) => `<div class="split-rows">
            <img width="300" height="140" src="image/manual/houses-105.svg" alt="" class="${i === 2 ? 'dim' : ''}">
            <div><b>105</b>${t('学習・比較', 'Compare')}</div>
            <img width="300" height="60" src="image/manual/houses-45.svg" alt="" class="${i === 1 ? 'dim' : ''}">
            <div class="focus-note"><b>45</b>${t('最終テスト', 'Final test')}</div>
            </div><p class="figure-note">${
                [
                    t('105件で方法を選び、45件で確認。', 'Compare on 105 homes. Test on the remaining 45.'),
                    t(
                        '150 − 45 ＝ 105件。比較中は残り45件を使わない。',
                        '150 − 45 = 105 homes. Leave the test set untouched.'
                    ),
                    t(
                        '150 × 30% ＝ 45件。選んだ方法で一度だけ確認。',
                        '150 × 30% = 45 homes. Test the chosen model once.'
                    ),
                ][i]
            }</p>`,
    ]);
    old.remove();
}

export function initializeFigures() {
    showLab();
    showGuide();
    showChecklist();
    window.addEventListener(LANGUAGE_CHANGE_EVENT, () => updates.forEach((update) => update()));
}

// The app uses a different tab. These pictures show which controls to find there.
function showRoute(id, key) {
    const pair = document.querySelector('#' + id + ' .lab-pair');
    const original = pair.querySelector('p');
    const route = mount(pair, (node) => {
        const reg = key === 'r';
        const dataset = reg
            ? t('住宅価格データ（推奨）', 'Housing price data (recommended)')
            : t('顧客離反データ', 'Customer churn data');
        const task = reg
            ? t('回帰モデル比較', 'Regression model comparison')
            : t('分類モデル比較', 'Classification model comparison');
        const step = (name, title, alt) =>
            `<div><b>${title}</b><img src="image/manual/${key}-${name}-${getLanguage()}.png?v=20261230-design" alt="${alt}"></div>`;
        node.innerHTML =
            step(
                'demo',
                t('アプリの「デモデータを試す」で選ぶ', 'In the app, choose under “Try demo data”'),
                dataset
            ) +
            '<span class="picture-arrow" aria-hidden="true">→</span>' +
            step('card', t('「分析を選ぶ」で開く', 'Open under “Choose an analysis”'), task);
    });
    route.className = 'route-pictures';
    const group = document.createElement('div');
    group.className = 'entry-route';
    pair.before(group);
    const first = pair.querySelector('h3');
    if (key === 'r') group.append(first);
    else {
        const title = mount(
            group,
            (node) => {
                node.innerHTML = `<b>1</b>${t('解約のデモを開く', 'Open the churn demo')}`;
            },
            'h3'
        );
        title.removeAttribute('class');
        first.querySelector('b').remove();
    }
    group.append(route, pair.querySelector('.fix'));
    original.remove();
}

function showFolds() {
    const drawer = document.querySelector('#housing details');
    const chart = picture(drawer, () => [
        t('確認に使う組を順番に変えよう', 'Rotate the validation group'),
        ['１', '２', '３', '４', '５'].map((n, i) => t(n + '回目', 'Fold ' + (i + 1))),
        (
            i
        ) => `<div class="fold-row">${repeat(5, (j) => `<div class="${j === i ? 'testing' : ''}"><b>${'ABCDE'[j]}</b>${j === i ? t('確認', 'Check') : t('学習', 'Train')}</div>`)}</div>
        <p>${t('４組の84件で学習し、' + 'ABCDE'[i] + '組の21件で確認。最終テストの45件はまだ使わない。', 'Train with 84 homes. Check the 21 in group ' + 'ABCDE'[i] + '. Keep the 45 final test homes aside.')}</p>`,
    ]);
    chart.classList.add('fold-demo');
    drawer.querySelector('p').after(chart);
}

function showError() {
    const old = document.querySelector('#housing .distance');
    const graph = picture(
        old.parentNode,
        () => [
            t('予測価格を選ぶ（万円）', 'Choose a prediction (¥10,000)'),
            ['2,900', '3,000', '3,100'],
            (i) => {
                const error = Math.abs(i - 1) * 100;
                return `<div class="price-rail" aria-hidden="true"><i style="left:${i * 50}%"></i><span style="left:${i === 0 ? 0 : 50}%;width:${error / 2}%"></span></div>
            <div class="scale"><span>2,900</span><b>3,000</b><span>3,100</span></div>
            <div class="price-result">${t('実際は3,000万円。予測との差は', 'Actual price 3,000. Absolute error ')}<strong>${error}${t('万円', ' × ¥10,000')}</strong></div>`;
            },
        ],
        0
    );
    graph.classList.add('distance', 'error-demo');
    old.remove();
}

// Keep the four observed counts in the original text table as the source of truth.
function showMatrix() {
    const matrix = document.querySelector('#churn .matrix');
    const cells = [...matrix.querySelectorAll('td')];
    const [tn, fp, fn, tp] = cells.map((cell) => Number(cell.textContent));
    const buttons = cells.map((cell, i) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.textContent = cell.textContent;
        cell.classList.remove('miss', 'match');
        cell.replaceChildren(button);
        button.addEventListener('click', () => {
            selected = i;
            render();
        });
        return button;
    });
    let selected = -1;
    const output = document.createElement('div');
    output.setAttribute('role', 'status');
    output.className = 'cell-readout';
    output.dataset.i18nIgnore = '';
    const block = document.createElement('div');
    matrix.before(block);
    block.append(matrix, output);
    function render() {
        buttons.forEach((button, i) => button.setAttribute('aria-pressed', String(selected === i)));
        const row = Math.floor(selected / 2),
            col = selected % 2;
        matrix.querySelectorAll('th').forEach((cell) => cell.classList.remove('trace'));
        if (selected >= 0) {
            matrix.rows[row + 1].cells[0].classList.add('trace');
            matrix.rows[0].cells[col + 1].classList.add('trace');
        }
        const recall = Math.round((100 * tp) / (tp + fn));
        output.textContent =
            selected < 0
                ? t('表の数字を押して、どんな人か確かめよう。', 'Pick a number in the table to read it.')
                : [
                      t(`継続を正しく予測した${tn}人。`, `Correctly predicted that ${tn} people would stay.`),
                      t(`誤って解約と予測した${fp}人。実際は継続。`, `False alarms. These ${fp} people stayed.`),
                      t(
                          `見逃した${fn}人。実際に解約したのに、継続と予測した。`,
                          `Missed ${fn} people who cancelled. We predicted they would stay.`
                      ),
                      t(
                          `解約を見つけた${tp}人。再現率は ${tp} ÷ ${fn + tp} ≈ ${recall}%。`,
                          `Detected ${tp} cancellations. Recall = ${tp} / ${fn + tp} ≈ ${recall}%.`
                      ),
                  ][selected];
    }
    updates.push(render);
    render();
}

function showVotes() {
    const hero = document.querySelector('#churn .lab-hero figure');
    hero.querySelector('.legend b:last-child').remove();
    picture(
        hero,
        () => [
            t('多数決の予測は？', 'Which group wins?'),
            [t('継続', 'Stay'), t('解約', 'Cancel')],
            (i) =>
                `<p class="vote-note">${i === 0 ? t('継続は２人。解約した人のほうが多いよ。', 'Two stayed. More people cancelled.') : i === 1 ? t('正解。５人のうち３人が解約。', 'Correct. Three of the five cancelled.') : t('５人のうち、多い方を選ぼう。', 'Choose the larger group.')}</p>`,
        ],
        -1,
        'div'
    );
}

function showLab() {
    showSplit();
    showRoute('housing', 'r');
    showRoute('churn', 'c');
    showFolds();
    showError();
    showMatrix();
    showVotes();
    for (const id of ['housing', 'churn']) {
        const parent = document.querySelector('#' + id + ' .test-instruction');
        const hint = mount(
            parent,
            (el) => (el.innerHTML = resultButton(t, getLanguage(), id === 'churn', true)),
            'span'
        );
        hint.className = 'hint-container';
    }
}

function showGuide() {
    // Attach figures once. On a language change only redraw each bilingual example.
    let examplesForLocale = examples(t, getLanguage());
    updates.push(() => {
        examplesForLocale = examples(t, getLanguage());
    });
    for (const id of Object.keys(examplesForLocale)) {
        const section = document.getElementById(id);
        const heading = section.querySelector('h2');
        const details = document.createElement('details');
        details.className = 'guide-notes';
        const summary = mount(details, (n) => (n.textContent = examplesForLocale[id][3]), 'summary');
        summary.removeAttribute('class');
        while (heading.nextSibling) details.append(heading.nextSibling);
        picture(section, () => examplesForLocale[id]);
        section.append(details);
        if (id !== 'overview') {
            const back = mount(
                section,
                (node) => (node.textContent = t('図から選び直す', 'Back to visual index')),
                'a'
            );
            back.className = 'back-to-index';
            back.href = '#overview';
        }
    }
    const help = document.getElementById('trouble');
    for (const heading of help.querySelectorAll('h3')) {
        const answer = heading.nextElementSibling;
        const details = document.createElement('details');
        details.className = 'guide-notes';
        const summary = document.createElement('summary');
        heading.replaceWith(details);
        summary.append(...heading.childNodes);
        details.append(summary, answer);
    }
}

function showChecklist() {
    const ul = document.querySelector('#checklist ul');
    const items = Array.from(ul.children);
    const boxes = items.map((li) => {
        const box = document.createElement('input');
        box.type = 'checkbox';
        box.autocomplete = 'off';
        const label = document.createElement('label');
        const text = document.createElement('span');
        text.append(...li.childNodes);
        label.append(box, text);
        li.append(label);
        return box;
    });
    const score = document.createElement('div');
    score.className = 'check-progress';
    score.setAttribute('role', 'status');
    score.dataset.i18nIgnore = '';
    ul.before(score);
    const render = () => {
        const n = boxes.filter((b) => b.checked).length;
        score.innerHTML = `<b>${t('確認済み', 'Reviewed')} ${n} / ${items.length}</b><progress value="${n}" max="${items.length}"></progress><span>${t('チェックはこのページを開いている間だけ。', 'Checks last until you reload the page.')}</span>`;
    };
    ul.addEventListener('change', render);
    updates.push(render);
    render();
}

let printOnly = [];
window.addEventListener('beforeprint', () => {
    printOnly = Array.from(document.querySelectorAll('main details:not([open])'));
    printOnly.forEach((d) => (d.open = true));
});
window.addEventListener('afterprint', () => {
    printOnly.forEach((d) => (d.open = false));
    printOnly = [];
});
