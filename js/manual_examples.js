// 図に使う数値は公開デモの集計または明示した説明用の例。
const blue = '#1066ae',
    rust = '#ae430d',
    ink = '#183654',
    teal = '#067469';
const sum = (items, draw) => items.map(draw).join('');
const seq = (n, draw) => Array.from({ length: n }, (_, j) => draw(j)).join('');
const arrow = '<span class="picture-arrow" aria-hidden="true">→</span>';
const pair = (a, b) => `<div class="picture-pair"><div>${a}</div><div>${b}</div></div>`;
const flow = (parts) => `<div class="picture-flow">${parts.map((part) => `<div>${part}</div>`).join(arrow)}</div>`;
const note = (s) => `<p class="figure-note">${s}</p>`;
const link = (id, s) => `<a href="#${id}">${s}</a>`;
const big = (s) => `<strong class="picture-result">${s}</strong>`;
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
            rect(3 + (j % 3) * 23, 4 + Math.floor(j / 3) * 14, 21, 12, j < 3 ? blue : '#b4d7f3')
        ),
        workflow: seq(5, (j) => rect(2 + 14 * j, 8, 12, 31, j === 4 ? rust : blue)),
        'prediction-mode':
            rect(2, 8, 40, 32, ink) +
            label(22, 28, 'JSON', 'white', 11) +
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
            seq(3, (j) => rect(5 + 22 * j, 10, 18, 29, '#e1effa') + dot(12 + 22 * j, 31 - j * 8, 5, rust)),
    };
    return svg(72, 48, icons[id]);
}

function index(t) {
    const choices = [
        ['regression', t('価格を予測', 'Predict a price'), t('回帰', 'Regression')],
        ['classification', t('解約を予測', 'Predict churn'), t('分類', 'Classification')],
        ['eda', t('分布を調べる', 'Explore a distribution'), t('探索的データ分析', 'Explore data')],
        ['data-rules', t('手元の表を使う', 'Use my data'), t('表の作り方', 'Prepare a table')],
        ['workflow', t('データを分ける', 'Split the data'), t('学習とテスト', 'Training and test')],
        ['prediction-mode', t('モデルを再利用', 'Reuse a model'), t('保存と予測', 'Save and predict')],
        ['image', t('写真を見分ける', 'Classify photos'), t('画像分類', 'Images')],
        ['audio', t('音を聞き分ける', 'Identify sounds'), t('音声分類', 'Audio')],
        ['video', t('動きを比べる', 'Compare motion'), t('動画・画像分析', 'Video and images')],
    ];
    return `<nav class="picture-map" aria-label="${t('目的から選ぶ', 'Choose a goal')}">${sum(
        choices,
        ([id, a, b]) =>
            `<a href="#${id}">${icon(id)}<span><b>${a}</b><small>${b}</small></span><span aria-hidden="true">›</span></a>`
    )}</nav>`;
}

function chart(t, percent) {
    const bins = [16, 52, 43, 32, 6, 1];
    const values = bins.map((v) => (percent ? ((100 * v) / 150).toFixed(1) + '%' : v));
    const plot = svg(
        348,
        172,
        sum(
            bins,
            (n, i) =>
                rect(i * 57 + 4, 138 - n * 2.1, 56, n * 2.1, i === 1 ? rust : blue) +
                label(i * 57 + 32, 131 - n * 2.1, values[i], i === 1 ? rust : ink) +
                label(i * 57 + 32, 159, i + 1 + ',000', ink, 13)
        ) + line(3, 138, 345, 138),
        t('価格帯別の件数。', 'Counts by price band. ') + bins.join(', ')
    );
    return pair(
        plot +
            `<small>${t('横軸は価格帯の下限（万円）。幅は1,000万円。', 'Lower edge of each ¥10 million band, in ¥10,000.')}</small>`,
        `<b>${t('最も多いのは2,000万円台', 'Most common band · ¥20–30 million')}</b>` +
            big(percent ? '52 ÷ 150 ≈ 34.7%' : t('150件中52件', '52 of 150 homes')) +
            t(
                '2,000万円以上、3,000万円未満。3,000万円ちょうどなら右隣へ。',
                'The band includes ¥20 million. A price of exactly ¥30 million goes in the next bar.'
            )
    );
}

function compareClasses(t, alwaysStay) {
    // Order in the app: observed class is the row, prediction is the column.
    const [tn, fp, fn, tp] = alwaysStay ? [42, 0, 18, 0] : [31, 11, 13, 5];
    const count = tn + tp;
    const people = svg(
        280,
        170,
        seq(60, (j) => {
            const x = 14 + (j % 10) * 28,
                y = 14 + Math.floor(j / 10) * 28;
            if (j < tn || j >= 60 - tp) return dot(x, y, 9, blue);
            if (j < tn + fp) return rect(x - 7, y - 7, 14, 14, '#6b7889');
            return line(x - 7, y - 7, x + 7, y + 7, rust, 4) + line(x - 7, y + 7, x + 7, y - 7, rust, 4);
        }),
        t('最終テスト60人の正誤', 'Results for 60 test customers')
    );
    return (
        pair(
            people,
            `<b>${t('正解率', 'Accuracy')}</b>` +
                big(`${count} ÷ 60 ＝ ${Math.round((count / 60) * 100)}%`) +
                `<b class="ink-rust">${t('× 解約の見逃し ' + fn + '人', '× Missed cancellations ' + fn)}</b><br>${t('■ 継続を解約と予測 ' + fp + '人', '■ False alarms ' + fp)}<br>${t('● 正解 ' + count + '人', '● Correct ' + count)}`
        ) +
        note(
            t(
                '全員を継続とすると正解率は上がるが、解約した18人を誰も見つけられない。',
                'Always predicting stay raises accuracy but misses all 18 customers who cancelled.'
            )
        ) +
        link('churn', t('実習２で混同行列を読む', 'Practice 2 · Read the confusion matrix'))
    );
}

function split(t, i) {
    const rows = [
        ['A', 'A', 'A', 'B', 'B', 'B', 'C', 'C', 'C'],
        ['A', 'A', 'A', 'B', 'B', 'B', 'C', 'C', 'C'],
        ['1', '2', '3', '4', '5', '6', '7', '8', '9'],
    ];
    const cells = rows[i]
        .map(
            (v, j) =>
                `<span class="${(i === 0 ? [2, 4, 6].includes(j) : j >= 6) ? 'test-part' : ''}">${i === 0 ? j + 1 : v}</span>`
        )
        .join('');
    return (
        `<div class="split-key"><span>${t('学習', 'Train')}</span><span class="test-part">${t('テスト', 'Test')}</span></div><div class="split-plan">${cells}</div>` +
        note(
            [
                t(
                    '互いに独立な９件の例。行を無作為に分ける。分類ではクラスの比率を保つ「無作為層化」を使う。',
                    'For nine independent cases, split rows at random. For classification, stratify to preserve class proportions.'
                ),
                t(
                    '３人を３回ずつ測定。初めて見る人に使うなら、同じ人の行はまとめる。この例ではＣさんの３行でテスト。',
                    'Three people measured three times each. To predict for a new person, hold out all three rows for person C.'
                ),
                t(
                    '月が１〜９月の例。過去の１〜６月から、未来の７〜９月を予測する。日付の列を選ぶ。',
                    'Use months 1–6 to predict months 7–9. Choose the date column to keep the past before the future.'
                ),
            ][i]
        )
    );
}

function fieldTable(title, a, b) {
    return `<table class="example-table"><caption>${title}</caption><tbody><tr>${sum(a, (v) => `<th scope="col">${v}</th>`)}</tr><tr>${sum(b, (v) => `<td>${v}</td>`)}</tr></tbody></table>`;
}

const iconText = (id, label) => icon(id) + `<b>${label}</b>`;
const row = (a, b) => `<b>${a}</b>` + big(b);

function media(t, id, i) {
    if (id === 'image') {
        const paint = (round) =>
            svg(
                170,
                84,
                seq(2, (j) => {
                    const x = 42 + j * 86;
                    const bg = i ? (j ? '#ffdca9' : '#d8eeff') : round ? '#ffdca9' : '#d8eeff';
                    return (
                        rect(x - 39, 3, 78, 78, bg) + (round ? dot(x, 42, 24, ink) : rect(x - 22, 20, 44, 44, ink))
                    );
                })
            );
        return (
            pair(
                paint(true) + t('クラスＡ　丸', 'Class A · Circles'),
                paint(false) + t('クラスＢ　四角', 'Class B · Squares')
            ) +
            note(
                i
                    ? t(
                          '両方の背景で丸と四角を撮る。学習後は別に撮った写真で試す。',
                          'Photograph both shapes on each background. Then test with new photos.'
                      )
                    : t(
                          '背景の色だけでも区別できてしまう。「背景を混ぜる」を押してみよう。',
                          'Colour alone could predict the class. Try mixing backgrounds.'
                      )
            ) +
            note(
                t(
                    '「クラスを追加」→ 各クラスに最低２枚 →「学習を開始する」→「学習を実行」。',
                    'Add class → at least two photos per class → Start training → Train model.'
                )
            )
        );
    }
    if (id === 'audio') {
        const wave = svg(
            320,
            115,
            line(10, 53, 310, 53, '#96adc4') +
                seq(147, (j) => {
                    const seconds = j / 49;
                    const amp = i
                        ? Math.abs(seconds - 0.7) < 0.13 || Math.abs(seconds - 2.2) < 0.13
                            ? 1
                            : 0.04
                        : 0.72;
                    const v = amp * (32 + 11 * Math.sin(j * 2.1));
                    return line(13 + j * 2, 53 - v, 13 + j * 2, 53 + v, teal, 1.65);
                }) +
                seq(4, (j) => label(12 + j * 98, 111, j + 's'))
        );
        return (
            pair(
                wave,
                row(
                    t('３秒の録音例（模式図）', '3-second recording · sketch'),
                    i ? t('手拍子２回', 'Two claps') : t('長い音', 'A steady tone')
                ) +
                    t(
                        '「追加」で２クラスを用意。「録音」でそれぞれ２回以上。',
                        'Add two classes. Record each at least twice.'
                    )
            ) +
            note(
                t(
                    '同じ部屋で両方の音を録り、別の場所でも聞き分けられるか確かめよう。',
                    'Record both sounds in the same room. Try new recordings in another room.'
                )
            )
        );
    }
    const frame = svg(
        300,
        128,
        seq(
            3,
            (j) =>
                rect(6 + j * 98, 4, 92, 96, '#dceaf5') +
                dot(52 + j * 98, [80, 26, 53][j], 10, j === i ? rust : blue) +
                label(52 + j * 98, 121, ['0.0 s', '0.2 s', '0.4 s'][j], j === i ? rust : ink)
        ) + `<rect x="${8 + i * 98}" y="6" width="88" height="92" fill="none" stroke="${rust}" stroke-width="3"/>`
    );
    return (
        pair(
            frame,
            row(
                t('ボールの位置（例）', 'Example · Ball position'),
                [t('投げる', 'Launch'), t('３枚で一番高い', 'Highest of the three'), t('落ちる', 'Descending')][i]
            ) +
                t(
                    '「ファイルを開く」→ 一時停止 → コマ送りで位置を比べる。',
                    'Open file → pause → step through the frames to compare positions.'
                )
        ) +
        note(
            t(
                '２画面なら、描く前に「ツール対象」がＡとＢのどちらかを確認する。',
                'With two views, check the tool target (A or B) before drawing.'
            )
        )
    );
}

// [見出し, 切替ボタン（静止図はnull）, 表示内容, 詳細見出し]
export function examples(t, lang) {
    const practice = [t('住宅価格', 'House prices'), t('解約', 'Churn')];
    const unit = t('万円', ' × ¥10,000');
    const app = `<a href="index.html" target="_blank" rel="noopener">${t('アプリを別タブで開く', 'Open the app in a new tab')} ↗</a>`;
    const price = t('価格', 'Price'),
        area = t('面積', 'Area');
    return {
        overview: [
            t('やりたいことに近い図を選ぶ', 'Choose the picture closest to your goal'),
            null,
            index(t),
            t('学べることと、外部に渡すデータ', 'Features and data sharing'),
        ],
        startup: [
            t('初めてならデモから始めよう', 'Start with a demo'),
            null,
            flow([
                app,
                iconText('data-rules', t('デモデータを試す', 'Try demo data')),
                link('housing', t('住宅の実習へ', 'Housing exercise')),
            ]) +
                note(
                    t(
                        '別タブでアプリを開き、このページと行き来しよう。初回はインターネット接続が必要。',
                        'Keep this page open beside the app. Connect to the internet on first use.'
                    )
                ),
            t('言語の切替とローカルでの起動', 'Switch languages or run locally'),
        ],
        'basic-flow': [
            t('初めての表は、どの順で調べる？', 'How do I start with a new table?'),
            null,
            flow([
                link('data-rules', iconText('data-rules', t('表を整える', 'Prepare'))),
                link('eda', iconText('eda', t('分布を見る', 'Explore'))),
                link('workflow', iconText('workflow', t('分けて比較', 'Split and compare'))),
                link('reading', iconText('regression', t('答え合わせ', 'Evaluate'))),
            ]) +
                note(
                    t(
                        '予測したい列を１つ決める。その列が「目的変数」、予測の手がかりにする列が「特徴量」。',
                        'The column you predict is the target. The columns you use as clues are features.'
                    )
                ),
            t('読み込みから予測までの詳しい手順', 'Steps from loading to prediction'),
        ],
        'data-rules': [
            t('面積の単位はどこに書く？', 'Where does the unit go?'),
            null,
            pair(
                fieldTable(
                    t('読み込み前', 'Before'),
                    [area, price],
                    ['<strong class="ink-rust">76 m²</strong>', '3,116' + unit]
                ),
                fieldTable(
                    t('単位を列名に移す', 'Units in headers'),
                    [area + ' (m²)', price + t('（万円）', ' (¥10,000)')],
                    [76, 3116]
                )
            ) +
                note(
                    t(
                        '住宅デモの１軒目から２列を抜粋。１行に１軒、数値のセルには数字だけ。未測定の値は空欄のまま。',
                        'Two columns from the first demo home. One row per home. Use numbers alone and keep missing cells blank.'
                    )
                ),
            t('表の例と読み込み前の確認', 'Table example and checks'),
        ],
        'data-types': [
            t('同じ数字でも、何を当てたい？', 'What do these numbers stand for?'),
            practice,
            (i) =>
                flow(
                    i
                        ? [
                              row(t('手がかり', 'Inputs'), t('契約月数など', 'Months on plan')),
                              iconText('classification', t('分類', 'Classification')),
                              row(t('解約した？', 'Cancelled?'), '0 / 1'),
                          ]
                        : [
                              row(t('手がかり', 'Inputs'), t('面積・築年数など', 'Area, age')),
                              iconText('regression', t('回帰', 'Regression')),
                              row(price, '3,116' + unit),
                          ]
                ) +
                note(
                    i
                        ? t(
                              '０は継続、１は解約。数字は２種類の名前として使っている。',
                              '0 means stayed. 1 means cancelled. Here the numbers are labels.'
                          )
                        : t(
                              '住宅デモ１軒目の実際の価格。いくらずれたかを金額で比べられる。',
                              'This is the first home’s actual price. Price differences have monetary units.'
                          )
                ),
            t('数値・カテゴリ・画像・音声の例', 'Numeric, categorical and media examples'),
        ],
        'demo-data': [
            t('２つの実習で使うデータ', 'Which dataset matches each exercise?'),
            null,
            pair(
                row(t('住宅価格データ', 'Housing prices'), t('150行 × ７列', '150 rows × 7')) +
                    link('housing', t('価格を予測する', 'Predict a price')),
                row(t('顧客離反データ', 'Customer churn'), t('200行 × ７列', '200 rows × 7')) +
                    link('churn', t('解約を予測する', 'Predict churn'))
            ) +
                note(
                    t(
                        '解約デモの内訳は継続141人、解約59人。このうち60人で最終テストを行う。',
                        'The churn demo has 141 stays and 59 cancellations. The final test uses 60 of the 200 people.'
                    )
                ),
            t(
                'チップ・花・ワイン・ペンギンのデモも見る',
                'Other datasets including tips, iris, wine and penguins'
            ),
        ],
        eda: [
            t('住宅150件でいちばん多い価格帯は？', 'Which price band has the most homes?'),
            [t('件数で見る', 'Counts'), t('割合で見る', 'Percentages')],
            (i) => chart(t, i),
            t('分布・欠損値の確認と前処理', 'Distributions, missing values and preprocessing'),
        ],
        regression: [
            t('モデル比較と最終テストでは、どの値を見る？', 'Which result answers your question?'),
            [t('方法を比べる', 'Compare models'), t('誤差を読む', 'Read errors')],
            (i) =>
                (i
                    ? pair(
                          row(t('線形回帰で初めて予測', 'New predictions'), t('45件', '45 homes')),
                          row('TEST MAE', '107.3566' + unit)
                      ) +
                      note(
                          t(
                              'ずれの大きさは平均で約107万円。１軒ずつのずれはこれより大きいこともある。',
                              'Average absolute error is about ¥1.07 million. Individual errors may be larger.'
                          )
                      )
                    : pair(
                          row(t('線形回帰', 'Linear regression'), '0.9858'),
                          row(t('Lasso回帰', 'Lasso'), '0.9857')
                      ) +
                      note(
                          t(
                              '105件を５組に分けて比べた CV R² の平均。高いほどよく、今回はほぼ同じ。最終テストを見る前に方法を決める。',
                              'Mean CV R² from five folds on 105 homes. Higher is better. The two are nearly tied. Choose before viewing test results.'
                          )
                      )) + link('housing', t('実習１で試す', 'Try practice 1')),
            t('回帰の設定・モデル・評価指標', 'Regression setup, models and measures'),
        ],
        classification: [
            t('同じ60人。正解率が高い方を選んでいい？', 'Same 60 people. Does higher accuracy mean fewer misses?'),
            [t('K近傍法', 'K-nearest neighbors'), t('全員を継続と予測', 'Always predict stay')],
            (i) => compareClasses(t, i),
            t('分類の設定・モデル・評価指標', 'Classification setup, models and measures'),
        ],
        workflow: [
            t('どの行で答え合わせをする？', 'Which rows should we test on?'),
            [t('無作為', 'Random'), t('グループ非重複', 'By group'), t('時系列', 'Time series')],
            (i) => split(t, i),
            t('設定から最終予測までの流れ', 'Setup through prediction'),
        ],
        'ai-assist': [
            t('AIの説明を元の表で確かめる', 'Check an AI explanation against the results'),
            null,
            pair(
                fieldTable(
                    t('解約「1」の行', 'Class 1 · Cancelled'),
                    ['Precision', 'Recall'],
                    ['0.3125', '<strong>0.2778</strong>']
                ),
                row(t('実際に解約した18人のうち', 'Among 18 cancellations'), '5 ÷ 18 ≈ 28%') +
                    t(
                        '全クラスの平均 0.5079 を、解約を見つけた割合と取り違えない。',
                        'Macro Recall (0.5079) averages both classes.'
                    )
            ) +
                note(
                    t(
                        '「AIに渡す内容を確認」で列名・自由記述・質問も見直す。個人情報は送らない。「ChatGPTで解釈」は依頼文が履歴に残ることがある。',
                        'Preview the AI context, including column names, comments and questions. Keep personal data out. Opening ChatGPT may leave the prompt in browser history.'
                    )
                ),
            t('送信する内容と、回答を読む順番', 'Sharing settings and how to review answers'),
        ],
        'prediction-mode': [
            t('今のモデルで試す？　あとで使う？', 'Predict now or save for later?'),
            [t('実習で予測', 'Predict now'), t('保存する', 'Save'), t('読み直す', 'Reload')],
            (i) =>
                [
                    flow(['82 m² ＋ …', 'predict_model', '3410.3208' + unit]) +
                        note(
                            t(
                                '住宅の実習では確定を飛ばす。６項目の入力例は実習１の最後にある。',
                                'Skip finalization for this exercise. Find all six inputs at the end of practice 1.'
                            )
                        ) +
                        link('housing', t('実習１へ', 'Practice 1')),
                    flow([
                        t('最終テストを開示', 'Reveal test'),
                        'finalize_model',
                        iconText('prediction-mode', t('JSONを保存', 'Save JSON')),
                    ]) +
                        note(
                            t(
                                '確定すると全件で学び直す。実習の予測と値が変わることがある。',
                                'Finalizing refits on all rows, so the prediction can change.'
                            )
                        ),
                    flow([
                        t('モデル読み込み＆予測', 'Load model and predict'),
                        iconText('prediction-mode', t('JSONを選ぶ', 'Choose JSON')),
                        t('値を入力して予測', 'Enter values and predict'),
                    ]) +
                        note(
                            t(
                                '目的変数の名前と入力する列を確認する。',
                                'Check the target and the required inputs.'
                            )
                        ),
                ][i],
            t('保存後に予測する手順', 'Steps to reuse a saved model'),
        ],
        image: [
            t('形を学習した？　背景の色を覚えた？', 'Shape or background colour?'),
            [t('背景を分ける', 'Separate backgrounds'), t('背景を混ぜる', 'Mix backgrounds')],
            (i) => media(t, 'image', i),
            t('画像の条件と学習手順', 'Image requirements and training'),
        ],
        audio: [
            t('どんな音を聞き分ける？', 'Which sounds can we distinguish?'),
            [t('長い音', 'Steady tone'), t('手拍子', 'Claps')],
            (i) => media(t, 'audio', i),
            t('録音方法とファイルの条件', 'Recording and file requirements'),
        ],
        video: [
            t('３つの時刻でボールの高さを比べる', 'Compare the height of the ball'),
            ['0.0 s', '0.2 s', '0.4 s'],
            (i) => media(t, 'video', i),
            t('描画・タグ・２画面比較の手順', 'Drawing, tags and two-view comparisons'),
        ],
        reading: [
            t('実際の結果画面で数字を探そう', 'Find the values on the result screen'),
            practice,
            (i) =>
                pair(
                    resultButton(t, lang, i),
                    i
                        ? row(t('実際１・予測０', 'Actual 1 · Predicted 0'), t('見逃し13人', '13 missed')) +
                              t(
                                  '「評価信頼性チェック」の次の図。行が実際、列が予測。',
                                  'Find the chart after the evaluation reliability check. Rows are actual classes. Columns are predictions.'
                              )
                        : row(t('MAEの行・推定値の列', 'MAE row · Estimate column'), '107.3566' + unit) +
                              t('前後のR²やRMSEと区別しよう。', 'Look between R² and RMSE.')
                ),
            t('評価するときの注意点', 'Checks before interpreting results'),
        ],
    };
}

// Both the practice hint and the reference example open the same marked screenshot.
export function resultButton(t, lang, classification, hint = false) {
    const alt = classification
        ? t('混同行列の左下、実際１・予測０', 'Bottom left, actual 1 and predicted 0')
        : t('MAEの推定値', 'MAE estimate');
    const bounds = classification
        ? 'left:19%;top:54%;width:24%;height:15%'
        : 'left:16%;top:53%;width:16%;height:17%';
    const caption = hint
        ? classification
            ? t('混同行列の場所を画面で確認', 'Find the cell on the result screen')
            : t('MAEの場所を画面で確認', 'Find MAE on the result screen')
        : t('画面を拡大', 'Enlarge screenshot');
    return `<button class="${hint ? 'result-hint' : 'result-shot'}" type="button" aria-haspopup="dialog">
        <span class="shot-frame"><img width="${classification ? 764 : 1358}" height="${classification ? 920 : 372}" src="image/manual/${classification ? 'c' : 'r'}-result-${lang}.png?v=20261226-ui" alt="${alt}"><i style="${bounds}"></i></span>
        <span class="shot-caption">${caption}</span></button>`;
}
