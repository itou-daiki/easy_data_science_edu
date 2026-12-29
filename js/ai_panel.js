import { getLanguage, tr } from './i18n.js';

const text = (ja, en) => getLanguage() === 'en' ? en : ja;

export function panelMarkup({ direct, beginnerGuide, collapsed }) {
    const t = text;
    const questions = [
        [t('高校生向け', 'For students'), t('結論を一文で示し、用語を高校生にもわかる言葉で説明してください。', 'Give the main finding in one sentence and define terms for high-school students.')],
        [t('200字で要約', 'Summarize'), t('結果と注意点をレポート用に200字程度でまとめてください。', 'Summarize the results and limitations in about 80 words.')],
        [t('前提を確認', 'Check assumptions'), t('データの分割方法、過学習の可能性、結果の限界を確認してください。', 'Check the split, possible overfitting, and limitations.')],
        [t('次の分析', 'Next steps'), t('結果を確かめるために次に行う分析や確認を提案してください。', 'Suggest the next analysis or check for this result.')]
    ];
    return `
        <div class="ai-assist-header">
            <div>
                <div class="ai-assist-title">${t('生成AIによる解釈の補助', 'AI interpretation support')}</div>
                <div class="ai-assist-subtitle" id="ai-assist-status" role="status"></div>
            </div>
            <div class="ai-assist-icon-actions">
                <button type="button" id="ai-clear-conversation-btn" class="ai-assist-icon-button" ${direct ? '' : 'hidden'} title="${t('会話を消去', 'Clear conversation')}" disabled>
                    <i class="fas fa-rotate-left"></i>
                </button>
                <button type="button" id="ai-assist-toggle" class="ai-assist-icon-button" data-action="collapse"
                        aria-expanded="${!collapsed}" aria-controls="ai-assist-panel-body">
                    <i aria-hidden="true"></i>
                </button>
                <button type="button" id="ai-assist-close" class="ai-assist-icon-button" data-action="close"
                        title="${t('AI補助を非表示にする', 'Dismiss AI support')}" aria-label="${t('AI補助を非表示にする', 'Dismiss AI support')}">
                    <i class="fas fa-xmark"></i>
                </button>
            </div>
        </div>
        <div class="ai-assist-body" id="ai-assist-panel-body" ${collapsed ? 'hidden' : ''}>
            <div class="ai-context-note">${t('AIの説明は、画面の数値と照合してください。交差検証と最終テストは分けて読みます。', 'Check AI answers against the displayed values. Distinguish cross-validation from the final test.')}</div>
            <div id="ai-result-summary" class="ai-result-summary"></div>
            <details class="ai-guide">
                <summary>${t('生成AI支援の使い方', 'How to use AI support')}</summary>
                ${beginnerGuide}
            </details>
            <details class="ai-context-settings">
                <summary><i class="fas fa-sliders" aria-hidden="true"></i> ${t('AIに渡す内容と説明設定', 'AI context and explanation settings')}</summary>
                <div class="ai-context-settings-body">
                    <label for="ai-explanation-level">${t('説明レベル', 'Explanation level')}</label>
                    <select id="ai-explanation-level">
                        <option value="simple">${t('高校生向け（やさしく）', 'High school (simple)')}</option>
                        <option value="standard">${t('標準', 'Standard')}</option>
                        <option value="detailed">${t('研究・論文向け（詳しく）', 'Research (detailed)')}</option>
                    </select>
                    <label class="ai-check">
                        <input id="ai-include-raw-preview" type="checkbox" aria-describedby="ai-raw-data-warning">
                        <span>${t('原データも含める（ChatGPTは先頭5行、その他は10行まで）', 'Include sample data (first 5 rows for ChatGPT, up to 10 elsewhere)')}</span>
                    </label>
                    <p id="ai-raw-data-warning">${t('通常は集計結果だけを使います。氏名やIDなどを自動で隠しますが、見落としがないか確認してください。', 'Only summaries are included by default. Check for personal data that automatic masking may miss.')}</p>
                    <p id="ai-mask-status"></p>
                    <button type="button" id="ai-preview-context-btn" class="btn-ai-secondary" aria-expanded="false" aria-controls="ai-context-preview">
                        <i class="fas fa-eye"></i> ${t('AIに渡す内容を確認', 'Preview AI context')}
                    </button>
                    <div id="ai-context-preview" hidden>
                        <label for="ai-preview-target">${t('プレビューの対象', 'Preview for')}</label>
                        <select id="ai-preview-target">
                            <option value="general">${direct ? t('コピー・直接解釈', 'Copy / direct interpretation') : t('コピー', 'Copy')}</option>
                            <option value="chatgpt">ChatGPT</option>
                        </select>
                        <pre id="ai-context-preview-json" tabindex="0"></pre>
                    </div>
                    <button type="button" id="ai-assist-dismiss" class="btn-ai-secondary">
                        ${t('この分析ではAIボタンを非表示にする', 'Hide the AI button for this analysis')}
                    </button>
                </div>
            </details>
            <div class="ai-assist-output" id="ai-assist-output" role="log" aria-live="polite" tabindex="0"></div>
            ${direct ? `<div class="ai-quick-actions">
                ${questions.map(([title, question]) => `<button type="button" class="btn-ai-secondary" data-ai-question="${question}">${title}</button>`).join('')}
            </div>
            <div class="ai-assist-chat-area">
                <textarea id="ai-chat-input" class="ai-assist-chat-input" rows="2" maxlength="2000" aria-label="${t('追加質問', 'Follow-up')}" placeholder="${t('例：予測の誤差はどのくらい？', 'Example: How large is the prediction error?')}"></textarea>
                <button id="ai-chat-send-btn" class="btn-ai-primary ai-assist-chat-send" type="button">${tr('質問')}</button>
            </div>` : ''}
            <p class="ai-context-note" id="ai-row-count" role="status"></p>
            <p class="ai-transfer-note">${t('「ChatGPTで解釈」は依頼文をURLに含めて新しいタブを開きます。履歴に残るので、個人情報や機密情報を含めないでください。', 'Interpret in ChatGPT opens a new tab with the prompt in the URL. It can appear in browser history. Do not include personal or confidential information.')}</p>
            <label class="ai-check ai-assist-send-confirmation" hidden>
                <input type="checkbox" class="ai-assist-send-confirm" autocomplete="off">
                <span>${t('送信内容を確認し、個人情報・機密情報を含まないことを確認しました', 'I checked that the content contains no personal or confidential information.')}</span>
            </label>
            <div class="ai-assist-actions">
                <button id="ai-open-chatgpt-btn" class="btn-ai-primary" type="button"><i class="fas fa-arrow-up-right-from-square"></i> ${t('ChatGPTで解釈', 'Interpret in ChatGPT')}</button>
                <button id="ai-copy-context-btn" class="btn-ai-secondary ai-assist-copy" type="button"><i class="fas fa-clipboard-list"></i> ${t('AI用テキストをコピー', 'Copy text for AI')}</button>
                <button id="ai-download-masked-csv-btn" class="btn-ai-secondary" type="button"><i class="fas fa-file-csv"></i> ${t('マスク済みCSVを保存', 'Save masked CSV')}</button>
                ${direct ? `<button id="ai-generate-interpretation-btn" class="btn-ai-primary ai-assist-generate" type="button">${t('解釈を生成', 'Generate interpretation')}</button>
                <button id="ai-cancel-request-btn" class="btn-ai-secondary" type="button" hidden>${t('中止', 'Cancel')}</button>
                <button id="ai-copy-interpretation-btn" class="btn-ai-secondary" type="button" disabled>${t('回答をコピー', 'Copy answer')}</button>` : ''}
            </div>
            <p id="ai-action-status" role="status"></p>
        </div>`;
}
