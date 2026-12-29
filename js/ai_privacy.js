/**
 * 生成AIへ渡す前に、個人情報の可能性がある列・値を伏せる。
 * ブラウザAPI・通信に依存しない。入力は変更せず、生の値を戻り値に残さない。
 * 列名と値の特徴による推定なので、完全な匿名化を保証するものではない。
 */

const MAX_PREVIEW_ROWS = 10;
const MAX_CELL_LENGTH = 80;
export const MASK_LABEL = '[個人情報の可能性により非表示]';
const INLINE_MASK = '[個人情報非表示]';

// ---- 列名の規則 -----------------------------------------------------------

const PERSON_JA = '(?:生徒|児童|学生|園児|受験者|回答者|被験者|対象者|参加者|保護者|担任|教員|教師|先生|職員|社員|従業員|担当者|顧客|患者|会員|利用者|ユーザー?|本人|友人|親|父|母)';
const NAME_JA = new RegExp(
    `氏名|姓名|名前|本名|旧姓|苗字|名字|ふりがな|フリガナ|よみがな|ヨミガナ|フルネーム|ニックネーム|ハンドルネーム|^(?:姓|名|かな|カナ|セイ|メイ)$|^${PERSON_JA}(?:の)?名?$`
);
const ID_JA = new RegExp(
    `番号$|学番$|識別子|マイナンバー|アカウント|${PERSON_JA}(?:の)?(?:番号|コード)`
);
const CONTACT_JA = /メール|電話|携帯|連絡先|住所|所在地|郵便|生年月日|誕生日|^生年$/;

const NAME_TOKENS = new Set(['surname', 'nickname', 'username', 'fullname', 'firstname', 'lastname', 'givenname', 'familyname', 'furigana', 'kana']);
const PERSON_TOKENS = new Set(['full', 'first', 'last', 'given', 'family', 'middle', 'maiden', 'user', 'student', 'pupil', 'customer', 'client', 'patient', 'employee', 'staff', 'teacher', 'parent', 'guardian', 'member', 'respondent', 'participant', 'person', 'passenger', 'contact', 'display', 'nick']);
const PERSON_ALONE = new Set(['student', 'pupil', 'respondent', 'participant', 'teacher', 'guardian', 'patient']);
const ID_TOKENS = new Set(['id', 'ids', 'uuid', 'guid', 'identifier', 'ssn', 'passport', 'account']);
const JOINED_ID = /^(?:student|user|customer|client|patient|employee|staff|member|passenger|person|respondent|participant|account)(?:id|no|number|code)$/;
const CONTACT_TOKENS = new Set(['email', 'mail', 'phone', 'telephone', 'tel', 'mobile', 'cellphone', 'fax', 'address', 'addr', 'zip', 'zipcode', 'postcode', 'postal', 'birthday', 'birthdate', 'dob', 'sns', 'ip']);
/** 「電話回数」「phone_service」のような集計・利用状況の列は、列名だけでは伏せない。 */
const METRIC_JA = /(?:数|率|量|有無|時間|料金|金額|頻度|割合|長さ|種類|種別)$/;
const METRIC_TOKENS = new Set(['count', 'counts', 'rate', 'ratio', 'service', 'usage', 'opens', 'length', 'balance', 'minutes', 'charge', 'charges', 'type', 'age']);
/** 人以外の名称だと列名からわかる列。値の種類が多いだけでは伏せない。 */
const NON_PERSON_COLUMN = /(?:商品|製品|品|国|都市|市町村|市区町村|県|都道府県|地域|地方|店|店舗|駅|会社|企業|学校|大学|学部|学科|科目|曲|作品|書籍|本|種|品種|チーム|部活動?|食品|料理)名?$|^(?:country|city|region|state|prefecture|species|(?:product|item|country|city|company|store|school|team|movie|book|car|model)[ _-]?name)$/i;

// ---- 値の規則 -------------------------------------------------------------

const digitCount = text => text.replace(/\D/g, '').length;
const isPhone = text => digitCount(text) >= 10 && digitCount(text) <= 11;
/** 前後が数字・小数の途中でないこと（小数や長い番号の一部を電話と誤認しない）。 */
const VALUE_RULES = [
    { label: '[メールアドレス非表示]', pattern: /[A-Z0-9._%+-]{1,64}@[A-Z0-9-]{1,63}(?:\.[A-Z0-9-]{1,63})+/gi, hint: '@' },
    { label: '[URL非表示]', pattern: /(?:https?:\/\/|www\.)[^\s<>"'」）)]+/gi },
    { label: '[IPアドレス非表示]', pattern: /(?:\d{1,3}\.){3}\d{1,3}/g, numeric: true, accept: text => text.split('.').every(part => Number(part) <= 255) },
    { label: '[電話番号非表示]', pattern: /\+\d{1,3}[-\s]?\(?\d{1,4}\)?(?:[-\s]?\d{2,4}){2,4}/g, numeric: true, accept: text => digitCount(text) >= 10 && digitCount(text) <= 15 },
    { label: '[電話番号非表示]', pattern: /0\d{9,10}/g, numeric: true },
    { label: '[電話番号非表示]', pattern: /\(?0\d{1,4}\)?[-\s(]{0,2}\d{1,4}[-\s)]{1,2}\d{3,4}/g, numeric: true, accept: isPhone },
    { label: '[電話番号非表示]', pattern: /\(?\d{3}\)?[-.\s]\d{3}[-.]\d{4}/g, numeric: true, accept: isPhone },
    { label: '[郵便番号非表示]', pattern: /〒\s*\d{3}-?\d{4}/g },
    { label: '[住所非表示]', pattern: /(?:東京都|北海道|京都府|大阪府|[一-龥]{2,3}県)[一-龥ぁ-んァ-ヶー]{1,12}[市区町村郡][^\s、。,]{0,20}?\d+[-\d丁目番地号の]*/g }
];

const FLAG_WORDS = new Set(['0', '1', 'yes', 'no', 'y', 'n', 'true', 'false', 'はい', 'いいえ', 'あり', 'なし', '有', '無', '有り', '無し', '○', '×']);
/** 個人を示さない一般語。文章中の置換対象にしない。 */
const COMMON_WORDS = new Set([...FLAG_WORDS, '男', '女', '男性', '女性', 'male', 'female', 'その他', '不明', '未回答', '匿名', '有料', '無料', 'unknown', 'other', 'none', 'null', 'nan', 'na', 'n/a']);
const PREFECTURES = new Set('北海道 青森 岩手 宮城 秋田 山形 福島 茨城 栃木 群馬 埼玉 千葉 東京 神奈川 新潟 富山 石川 福井 山梨 長野 岐阜 静岡 愛知 三重 滋賀 京都 大阪 兵庫 奈良 和歌山 鳥取 島根 岡山 広島 山口 徳島 香川 愛媛 高知 福岡 佐賀 長崎 熊本 大分 宮崎 鹿児島 沖縄'.split(' '));
const SURNAMES = new Set('佐藤 鈴木 高橋 田中 伊藤 渡辺 渡邊 山本 中村 小林 加藤 吉田 山田 山口 松本 井上 木村 清水 斎藤 斉藤 山崎 阿部 池田 橋本 石川 山下 中島 石井 小川 前田 岡田 長谷 藤田 後藤 近藤 村上 遠藤 青木 坂本 福田 太田 西村 藤井 岡本 金子 藤原 三浦 中野 中川 原田 松田 竹内 小野 田村 中山 和田 石田 森田 上田 内田 柴田 酒井 宮崎 横山 高木 安藤 宮本 大野 小島 工藤 谷口 今井 高田 丸山 増田 杉山 村田 大塚 新井 小山 平野 藤本 河野 上野 野口 武田 松井 千葉 菅原 岩崎 久保 木下 佐野 野村 松尾 菊地 市川'.split(' '));
const PLAIN_NUMBER = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;
const MEASUREMENT = /^[¥￥$]?\s*[+-]?\d[\d,]*(?:\.\d+)?\s*(?:%|％|円|万円|歳|才|年|月|日|時|時間|分|秒|度|℃|個|人|回|点|kg|g|mg|cm|mm|m|km|ml|l)?$/i;
const DATE_OR_TIME = /^(?:\d{1,4}[-/.年]\d{1,2}(?:[-/.月]\d{1,4}日?|月)?(?:[T\s]+\d{1,2}:\d{2}.*)?|\d{1,2}:\d{2}(?::\d{2})?)$/;

const isMissing = value => value == null || (typeof value === 'number' && Number.isNaN(value)) || String(value).trim() === '';
const textOf = value => (value instanceof Date && !Number.isNaN(value.getTime()) ? value.toISOString() : String(value));
/** 全角の英数字・記号と、数字の間の各種ハイフンをそろえる。 */
const normalizeText = value => String(value).normalize('NFKC').replace(/(\d)[‐‑‒–—―−ー](?=\d)/g, '$1-');

function applyRule(text, rule) {
    if (rule.hint && !text.includes(rule.hint)) return text;
    const { pattern } = rule;
    pattern.lastIndex = 0;
    let result = '';
    let copied = 0;
    for (let match = pattern.exec(text); match; match = pattern.exec(text)) {
        const end = match.index + match[0].length;
        const cutsNumber = rule.numeric &&
            (/[\d.]$/.test(text.slice(0, match.index)) || /^(?:\d|\.\d)/.test(text.slice(end)));
        if (cutsNumber || (rule.accept && !rule.accept(match[0]))) {
            pattern.lastIndex = match.index + 1;
            continue;
        }
        result += text.slice(copied, match.index) + rule.label;
        copied = end;
    }
    return result + text.slice(copied);
}

/** メール・電話・URL・IP・郵便番号・番地付き住所を伏せる。該当がなければ元の表記を保つ。 */
function redactPatterns(value) {
    const original = String(value);
    const normalized = normalizeText(original);
    const redacted = VALUE_RULES.reduce(applyRule, normalized);
    return redacted === normalized ? original : redacted;
}

const hasPersonalPattern = value => redactPatterns(value) !== String(value);

// ---- 列の検出 -------------------------------------------------------------

function tokenize(column) {
    return String(column).normalize('NFKC')
        .replace(/([a-z\d])([A-Z])/g, '$1 $2')
        .replace(/([A-Z])([A-Z][a-z])/g, '$1 $2')
        .toLowerCase()
        .match(/[a-z]+|\d+|[^\x00-\x7F]+/g) || [];
}

/** @returns {'name'|'id'|'contact'|null} 列名から推定した種類 */
function classifyColumnName(column) {
    const compact = String(column).normalize('NFKC').replace(/[\s_\-./\\()[\]]/g, '');
    const tokens = tokenize(column);
    if (METRIC_JA.test(compact) || tokens.some(token => METRIC_TOKENS.has(token))) return null;
    if (NAME_JA.test(compact) || tokens.some(token => NAME_TOKENS.has(token))) return 'name';
    if (tokens.includes('name') && (tokens.length === 1 || tokens.some(token => PERSON_TOKENS.has(token)))) return 'name';
    if (tokens.length === 1 && PERSON_ALONE.has(tokens[0])) return 'name';
    if (ID_JA.test(compact) || tokens.some(token => ID_TOKENS.has(token) || JOINED_ID.test(token))) return 'id';
    if (/^(?:no|number)$/i.test(compact) || (tokens.length === 2 && JOINED_ID.test(tokens.join('')))) return 'id';
    if (CONTACT_JA.test(compact) || tokens.some(token => CONTACT_TOKENS.has(token))) return 'contact';
    return null;
}

function looksLikePersonName(text) {
    if (PREFECTURES.has(text.replace(/[都府県]$/, ''))) return false;
    if (/^[一-龥々]{1,4}[ \u3000][一-龥々ぁ-んァ-ヶー]{1,5}$/.test(text)) return true;
    return SURNAMES.has(text.slice(0, 2)) && /^[一-龥々ぁ-んァ-ヶー]{3,6}$/.test(text) &&
        !/[都府県市区町村駅店校]$/.test(text);
}

function isCalendarNumber(text) {
    const match = /^(19|20)\d{2}(\d{2})(\d{2})$/.exec(text);
    return Boolean(match) && Number(match[2]) >= 1 && Number(match[2]) <= 12 &&
        Number(match[3]) >= 1 && Number(match[3]) <= 31;
}

/** 列名が「列1」などでも、値の並びから氏名・番号と推定できるか。 */
function classifyValues(column, values) {
    const texts = values.map(value => textOf(value).trim());
    const unique = [...new Set(texts)];
    const share = (items, test) => items.filter(test).length / Math.max(1, items.length);
    if (unique.some(hasPersonalPattern)) return 'contact';
    if (unique.length >= 2 && share(unique, looksLikePersonName) >= 0.5) return 'name';
    if (texts.length < 5) return null;
    const normalized = unique.map(normalizeText);
    if (share(normalized, text => /^[789]0\d{8}$/.test(text)) >= 0.8) return 'contact';
    if (share(normalized, text => /^\d{3}-\d{4}$/.test(text)) >= 0.8) return 'contact';

    const uniqueRate = unique.length / texts.length;
    const sameLength = new Set(normalized.map(text => text.length)).size === 1;
    if (uniqueRate >= 0.95 && sameLength && normalized.every(text => /^\d{8,}$/.test(text)) &&
        !normalized.every(isCalendarNumber)) return 'id';
    if (NON_PERSON_COLUMN.test(String(column).trim()) || uniqueRate < 0.75) return null;

    const codes = normalized.filter(text => /^0\d+$/.test(text) || !(MEASUREMENT.test(text) || PLAIN_NUMBER.test(text) || DATE_OR_TIME.test(text)));
    if (codes.length / unique.length < 0.8) return null;
    if (share(codes, text => PREFECTURES.has(text.replace(/[都府県]$/, ''))) >= 0.8) return null;
    if (share(codes, text => /[。！？!?\n]/.test(text)) >= 0.2) return null;
    const averageLength = codes.reduce((sum, text) => sum + text.length, 0) / codes.length;
    return averageLength <= 20 ? 'name' : null;
}

function classifyColumn(column, rows) {
    if (hasPersonalPattern(column)) return 'contact';
    const values = rows.map(row => row?.[column]).filter(value => !isMissing(value));
    const byName = classifyColumnName(column);
    const isFlag = values.length >= 3 && values.every(value => FLAG_WORDS.has(String(value).trim().toLowerCase()));
    const isPersonOrContactFlag = isFlag && (byName === 'contact' || PERSON_ALONE.has(String(column).trim().toLowerCase()));
    if (byName && !isPersonOrContactFlag) return byName;
    return classifyValues(column, values);
}

// ---- 値の置換 -------------------------------------------------------------

/** 文章中から探しても、件数や一般語を壊しにくい値だけを対象にする。 */
function isSearchable(text) {
    if (COMMON_WORDS.has(text.toLowerCase())) return false;
    if (/^[\d\s.,+-]+$/.test(text)) return digitCount(text) >= 7;
    return text.length >= 2;
}

function collectValues(rows, column, kind) {
    const values = new Map();
    rows.forEach(row => {
        if (isMissing(row?.[column])) return;
        const text = textOf(row[column]).trim();
        if (values.has(text)) return;
        values.set(text, text);
        const parts = kind === 'name' ? text.split(/[\s\u3000・]+/).filter(Boolean) : [];
        if (parts.length < 2) return;
        [parts.join(''), parts.join(' '), parts.join('\u3000'), ...parts.filter(part => part.length >= (/^[\x00-\x7F]+$/.test(part) ? 3 : 2))]
            .forEach(part => { if (!values.has(part)) values.set(part, text); });
    });
    return values;
}

/** 多数の値でも文章を一度走査するだけで済む、最長一致の置換器。 */
function createReplacer(entries) {
    // Search distinct lengths, not every name with the same prefix. Keep
    // the first occurrence for ties (column=value before plain values).
    const byText = new Map();
    const lengths = new Map();
    for (const entry of entries) {
        if (byText.has(entry.text)) continue;
        byText.set(entry.text, entry);
        const prefix = entry.text.slice(0, 2);
        if (!lengths.has(prefix)) lengths.set(prefix, new Set());
        lengths.get(prefix).add(entry.text.length);
    }
    for (const [prefix, sizes] of lengths) {
        lengths.set(prefix, [...sizes].sort((a, b) => b - a));
    }
    const isWord = char => char !== undefined && /[A-Za-z\d]/.test(char);

    return (source, replacementFor) => {
        const text = String(source);
        let result = '';
        let index = 0;
        while (index < text.length) {
            let found;
            const sizes = lengths.get(text.slice(index, index + 2));
            if (sizes && !(isWord(text[index]) && isWord(text[index - 1]))) {
                for (const size of sizes) {
                    const end = index + size;
                    if (end > text.length || (isWord(text[end - 1]) && isWord(text[end]))) continue;
                    found = byText.get(text.slice(index, end));
                    if (found) break;
                }
            }
            result += found ? replacementFor(found) : text[index];
            index += found ? found.text.length : 1;
        }
        return result;
    };
}

function buildSensitiveEntries(rows, maskedKinds, includeAssignments = true) {
    const plain = new Map();
    const assignments = [];
    maskedKinds.forEach((kind, column) => {
        collectValues(rows, column, kind).forEach((owner, text) => {
            const searchable = isSearchable(text);
            if (searchable && !plain.has(text)) plain.set(text, { text, owner });
            if (owner === text && (includeAssignments || !searchable)) assignments.push({ text: `${column}=${text}`, owner, column });
        });
    });
    return { plain: [...plain.values()], assignments };
}

const truncate = text => (text.length > MAX_CELL_LENGTH ? `${text.slice(0, MAX_CELL_LENGTH - 3)}...` : text);
const roundCell = value => (Number.isFinite(value) ? Number(value.toFixed(6)) : null);

// ---- 分析文脈の保護 -------------------------------------------------------

/** 目的変数の値そのものが入る項目 */
const LABEL_KEYS = new Set(['classes', 'classLabels', 'labels', 'positiveLabel', 'positiveClass', 'majorityClass', 'minorityClass']);
/** 伏せた列について残してよい集計項目 */
const SAFE_COLUMN_KEYS = new Set(['column', 'feature', 'count', 'missing', 'missingRate']);

function listColumns(context, rows) {
    const structure = context?.dataStructure || {};
    const names = new Set();
    rows.forEach(row => Object.keys(row || {}).forEach(key => names.add(key)));
    [structure.numericColumns, structure.categoricalColumns, structure.textColumns]
        .forEach(list => (Array.isArray(list) ? list : []).forEach(name => names.add(String(name))));
    return [...names];
}

function createSanitizer(rows, columns, maskedKinds, target) {
    const safeNames = new Map(columns.map((column, index) => [column, safeColumnName(column, index)]));
    const maskedNames = [...maskedKinds.keys()].sort((a, b) => b.length - a.length);
    const targetMasked = maskedKinds.has(target);
    const { plain, assignments } = buildSensitiveEntries(rows, maskedKinds);
    const targetValues = targetMasked ? new Set(collectValues(rows, target, 'id').keys()) : new Set();
    const plainOwners = new Map(plain.map(entry => [entry.text, entry.owner]));
    const replaceAll = createReplacer([...assignments, ...plain]);
    const aliases = new Map();

    const alias = value => {
        const key = String(value).trim();
        const owner = plainOwners.get(key) ?? key;
        if (!aliases.has(owner)) aliases.set(owner, `匿名ラベル${aliases.size + 1}`);
        return aliases.get(owner);
    };
    const text = value => {
        const source = String(value);
        if (safeNames.has(source)) return safeNames.get(source);
        const owner = maskedNames.find(column => source.startsWith(`${column}=`));
        if (owner !== undefined && !/[,、。]/.test(source)) {
            return `${safeNames.get(owner)}=${alias(source.slice(owner.length + 1))}`;
        }
        const quoted = source.replace(/「([^「」]*)」/g, (whole, inner) => {
            if (safeNames.has(inner)) return `「${safeNames.get(inner)}」`;
            return targetValues.has(inner.trim()) || plainOwners.has(inner.trim()) ? `「${alias(inner)}」` : whole;
        });
        return redactPatterns(replaceAll(quoted, entry =>
            (entry.column === undefined ? '' : `${safeNames.get(entry.column)}=`) + alias(entry.owner)));
    };
    const label = value => {
        if (Array.isArray(value)) return value.map(label);
        if (value && typeof value === 'object') return walk(value);
        return isMissing(value) ? value : alias(value);
    };
    const walk = (value, topLevel = false) => {
        if (typeof value === 'string') return text(value);
        if (Array.isArray(value)) return value.map(item => walk(item));
        if (value instanceof Date) return text(textOf(value));
        if (!value || typeof value !== 'object') return typeof value === 'function' ? undefined : value;
        const aboutMasked = maskedKinds.has(value.column) || maskedKinds.has(value.feature);
        return Object.fromEntries(Object.entries(value)
            .filter(([key]) => !aboutMasked || SAFE_COLUMN_KEYS.has(key))
            .map(([key, item]) => {
                const safeKey = topLevel ? key : text(key);
                if (targetMasked && LABEL_KEYS.has(key)) return [safeKey, label(item)];
                // モデル名はアプリが付ける固定の名称
                return [safeKey, key === 'selectedModel' && typeof item === 'string' ? redactPatterns(item) : walk(item)];
            }));
    };
    const cell = (column, value) => {
        if (isMissing(value)) return value === undefined || typeof value === 'number' ? null : value;
        if (maskedKinds.has(column)) return MASK_LABEL;
        if (typeof value === 'number') return roundCell(value);
        if (typeof value === 'boolean') return value;
        return truncate(redactPatterns(replaceAll(textOf(value), () => INLINE_MASK)));
    };
    return { safeNames, walk, cell };
}

/** 列名自体がメール等の場合だけ、位置を使った名前へ替える。 */
function safeColumnName(column, index) {
    return hasPersonalPattern(column) ? `列${index + 1}（列名を非表示）` : String(column);
}

/**
 * 未加工の分析文脈を、AIへ渡せる形に複製する。
 * @param {Object} context 分析文脈（変更しない）
 * @param {Object[]} data 全行（検出に使うだけで、戻り値には先頭10行の保護済みプレビューだけを含む）
 * @returns {Object} context と同じ構造に maskedColumns を加えたもの
 */
export function preparePrivateContext(context, data, sample = data) {
    const source = context && typeof context === 'object' ? context : {};
    const previewRows = Array.isArray(source.preview) ? source.preview : [];
    const rows = Array.isArray(data) && data.length > 0 ? data : previewRows;
    const columns = listColumns(source, rows);
    const maskedKinds = new Map();
    columns.forEach(column => {
        const kind = classifyColumn(column, rows);
        if (kind) maskedKinds.set(column, kind);
    });

    const { preview: _preview, resultSummary, maskedColumns: _previous, ...rest } = source;
    const sanitizer = createSanitizer(rows, columns, maskedKinds, resultSummary?.target);
    // 仮名の番号を分類ラベルの並び順にそろえるため、結果を先に処理する
    const safeResult = sanitizer.walk(resultSummary ?? {}, true);
    return {
        ...sanitizer.walk(rest, true),
        preview: (Array.isArray(sample) ? sample : rows).slice(0, MAX_PREVIEW_ROWS).map(row => Object.fromEntries(
            Object.entries(row || {}).map(([column, value]) => [sanitizer.safeNames.get(column), sanitizer.cell(column, value)])
        )),
        resultSummary: safeResult,
        maskedColumns: [...maskedKinds.keys()].map(column => sanitizer.safeNames.get(column))
    };
}

// ---- CSV ------------------------------------------------------------------

function escapeCsv(value) {
    let text = textOf(value);
    // 表計算ソフトが式として実行し得る先頭文字を無効にする。通常の負の数は保つ。
    if (!PLAIN_NUMBER.test(text.trim()) && /^(?:[\t\r\n]|[\s\u0000-\u001F\u200B-\u200F\u2060\uFEFF]*[=+\-@＝＋－＠])/.test(text)) {
        text = `\t${text}`;
    }
    return /[",\r\n\t]|^\s|\s$/.test(text) ? `"${text.replace(/"/g, '""')}"` : text;
}

/**
 * 指定列を伏せたCSV（BOMなし・LF区切り）を返す。
 * 他の列の文章にも、伏せた列の値やメール等が含まれていれば伏せる。
 * @param {Object[]} data 全行
 * @param {string[]} columns 出力する全列名
 * @param {string[]} maskedColumns 伏せる列名。配列でない場合は安全のため自動検出する
 * @returns {string}
 */
export function buildMaskedCsv(data, columns, maskedColumns) {
    const rows = Array.isArray(data) ? data : [];
    const names = Array.isArray(columns) && columns.length > 0
        ? columns
        : [...new Set(rows.flatMap(row => Object.keys(row || {})))];
    if (names.length === 0) return '';

    const requested = Array.isArray(maskedColumns) ? new Set(maskedColumns) : null;
    const maskedKinds = new Map();
    // 出力列に含めない列でも、指定された列の値は他の文章から取り除く
    new Set([...names, ...(requested || [])]).forEach(column => {
        if (requested && !requested.has(column) && !hasPersonalPattern(column)) return;
        const kind = classifyColumn(column, rows);
        if (requested || kind) maskedKinds.set(column, kind || 'id');
    });
    // A short ID such as 17 is sensitive in "生徒ID=17", not in a count.
    const { plain, assignments } = buildSensitiveEntries(rows, maskedKinds, false);
    const replace = createReplacer([...assignments, ...plain]);
    const cell = (column, value) => {
        if (isMissing(value)) return '';
        if (maskedKinds.has(column)) return escapeCsv(MASK_LABEL);
        if (typeof value === 'number' || typeof value === 'boolean') return String(value);
        return escapeCsv(redactPatterns(replace(textOf(value), () => INLINE_MASK)));
    };
    return [
        names.map((column, index) => escapeCsv(safeColumnName(column, index))).join(','),
        ...rows.map(row => names.map(column => cell(column, row?.[column])).join(','))
    ].join('\n');
}
