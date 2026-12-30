// ==========================================
// easyDataScience - Main Entry Point
// ==========================================
import { clearLoadError, reportLoadError } from './data_feedback.js';
import { showLoadingMessage, hideLoadingMessage, toggleCollapsible, renderDataPreview, renderSummaryStatistics, escapeHtml } from './utils.js';
import { setupAIAssistSettingsUI, clearAIAssistPanelContext } from './ai_assistant.js?v=20261230-depth';
import { icon } from './method_diagrams.js';
import { mountAnalysisIntro } from './analysis_intro.js';
import { initializeI18n } from './i18n.js';
import { analyzeDataCharacteristics, isPaddedCode, decodeCsv } from './data_input.js';
import { ensureSpreadsheetLibrary, ensureAnalysisDependencies } from './dependencies.js';

// ==========================================
// Global Variables
// ==========================================
export let currentData = null;
export let dataCharacteristics = null;
let activeAnalysisModule = null;
let lastAnalysisTrigger = null;
let dataRequest = 0;
let viewVersion = 0;

// ==========================================
// DOM Elements
// ==========================================
const loadingScreen = document.getElementById('loading-screen');
const mainApp = document.getElementById('main-app');
const uploadArea = document.getElementById('main-upload-area');
const uploadBtn = document.getElementById('main-upload-btn');
const fileInput = document.getElementById('main-data-file');
const fileInfo = document.getElementById('main-file-info');
const demoBtn = document.getElementById('load-demo-btn');
const featureGrid = document.querySelector('.feature-grid');

// ==========================================
// Initialization
// ==========================================
initializeI18n();

document.addEventListener('DOMContentLoaded', () => {
    loadingScreen.style.display = 'none';
    mainApp.style.display = 'block';
    setupEventListeners();
});

// ==========================================
// Event Listeners
// ==========================================
function setupEventListeners() {
    document.getElementById('go-to-analysis').addEventListener('click', () => {
        const heading = document.querySelector('#navigation-section > h2');
        heading.focus({ preventScroll: true });
        heading.scrollIntoView({ block: 'start' });
    });

    setupAIAssistSettingsUI();

    const methods = document.querySelectorAll('.input-method button');
    function selectInput(id) {
        for (const method of methods) {
            const panel = document.getElementById(method.getAttribute('aria-controls'));
            panel.hidden = panel.id !== id;
            method.setAttribute('aria-selected', String(!panel.hidden));
            method.tabIndex = panel.hidden ? -1 : 0;
        }
    }
    for (const method of methods) {
        method.addEventListener('click', () => {
            if (method.getAttribute('aria-selected') === 'true') return;
            clearLoadError();
            selectInput(method.getAttribute('aria-controls'));
        });
    }

    const table = document.getElementById('paste-table');
    const loadTable = document.getElementById('import-table');
    loadTable.addEventListener('click', async () => {
        // Use the same decoding, row limits, request ordering and error recovery as file input.
        const text = table.value;
        loadTable.disabled = true;
        try {
            const loaded = await handleFile(new File([text], 'table.csv', { type: 'text/csv' }));
            if (loaded && table.value === text) {
                table.value = '';
                selectInput('main-upload-area');
                document.getElementById('go-to-analysis').focus();
            }
        } finally {
            loadTable.disabled = false;
        }
    });
    uploadBtn.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', (event) => {
        const file = event.target.files[0];
        // Let the browser fire change again after a failed import of the same file.
        event.target.value = '';
        if (file) handleFile(file);
    });
    uploadArea.addEventListener('dragover', (event) => {
        event.preventDefault();
        uploadArea.classList.add('drag-over');
    });
    uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('drag-over'));
    uploadArea.addEventListener('drop', (event) => {
        event.preventDefault();
        uploadArea.classList.remove('drag-over');
        const file = event.dataTransfer.files[0];
        if (file) handleFile(file);
    });
    const demoModal = document.getElementById('demo-modal');
    const closeDemoModal = document.getElementById('close-demo-modal');
    let lastModalTrigger = null;

    const openModal = (modal, trigger) => {
        lastModalTrigger = trigger || document.activeElement;
        modal.style.display = 'block';
        modal.setAttribute('aria-hidden', 'false');
        const first = modal.querySelector('button, input, select, textarea, [href], [tabindex]:not([tabindex="-1"])');
        if (first) first.focus();
    };
    const hideModal = (modal) => {
        modal.style.display = 'none';
        modal.setAttribute('aria-hidden', 'true');
        if (lastModalTrigger?.focus) lastModalTrigger.focus();
    };
    const trapModalFocus = (modal, event) => {
        if (event.key === 'Escape') {
            event.preventDefault();
            hideModal(modal);
            return;
        }
        if (event.key !== 'Tab') return;
        const focusable = [...modal.querySelectorAll('button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [href], [tabindex]:not([tabindex="-1"])')]
            .filter(element => element.offsetParent !== null);
        if (!focusable.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (event.shiftKey && document.activeElement === first) {
            event.preventDefault();
            last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
            event.preventDefault();
            first.focus();
        }
    };

    const openDemo = trigger => {
        const purpose = document.getElementById('demo-purpose');
        const name = trigger.querySelector('.feature-card-title')?.textContent;
        const task = trigger.dataset.analysis;
        const specific = task === 'regression' || task === 'classification';
        demoModal.querySelectorAll('[data-demo-group]').forEach(group => {
            group.hidden = specific && group.dataset.demoGroup !== task;
        });
        demoModal.querySelector('.demo-modal-content').scrollTop = 0;
        purpose.hidden = !name;
        purpose.textContent = !name ? '' : document.documentElement.lang === 'en'
            ? `Choose a dataset to open ${name}.`
            : `データを選ぶと「${name}」が開きます。`;
        openModal(demoModal, trigger);
    };
    demoBtn.addEventListener('click', () => openDemo(demoBtn));

    closeDemoModal.addEventListener('click', () => {
        hideModal(demoModal);
    });

    window.addEventListener('click', (event) => {
        if (event.target === demoModal) {
            hideModal(demoModal);
        }
    });

    document.querySelectorAll('.demo-option-btn').forEach(btn => {
        btn.addEventListener('click', () => {
            const requestedCard = lastModalTrigger?.closest('.feature-card');
            hideModal(demoModal);
            loadDemoData(btn.dataset.demo, requestedCard);
        });
    });

    document.querySelectorAll('.collapsible-header').forEach(configureCollapsibleHeader);

    demoModal.addEventListener('keydown', event => trapModalFocus(demoModal, event));

    featureGrid.querySelectorAll('[data-diagram]').forEach(el => {
        el.innerHTML = icon(el.dataset.diagram);
    });
    featureGrid.addEventListener('click', event => {
        const card = event.target.closest('.feature-card');
        if (!card || card.disabled) return;
        if (!currentData && card.dataset.requires !== 'none') {
            openDemo(card);
            return;
        }
        showAnalysisView(card.dataset.analysis);
    });
}

function configureCollapsibleHeader(header) {
    if (header.dataset.a11yReady === 'true') return;
    const content = header.nextElementSibling;
    if (!content) return;
    header.dataset.a11yReady = 'true';
    header.setAttribute('role', 'button');
    header.tabIndex = 0;
    if (!content.id) content.id = `collapsible-${Math.random().toString(36).slice(2)}`;
    header.setAttribute('aria-controls', content.id);
    const expanded = !header.classList.contains('collapsed');
    header.setAttribute('aria-expanded', String(expanded));
    content.hidden = !expanded;
    header.addEventListener('click', () => toggleCollapsible(header));
    header.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggleCollapsible(header);
        }
    });
}

// ==========================================
// File Handling & Data Processing
// ==========================================
const MAX_DATA_FILE_SIZE = 25 * 1024 * 1024;
const MAX_DATA_ROWS = 50000;
const MAX_DATA_COLUMNS = 500;
const MAX_DATA_CELLS = 2000000;

function validateWorksheetShape(worksheet) {
    if (!worksheet?.['!ref']) throw new Error('シートに読み取れるデータがありません。');
    const range = XLSX.utils.decode_range(worksheet['!ref']);
    const rowCount = range.e.r - range.s.r + 1;
    const columnCount = range.e.c - range.s.c + 1;
    if (rowCount > MAX_DATA_ROWS) throw new Error(`行数が上限（${MAX_DATA_ROWS.toLocaleString()}行）を超えています。`);
    if (columnCount > MAX_DATA_COLUMNS) throw new Error(`列数が上限（${MAX_DATA_COLUMNS}列）を超えています。`);
    if (rowCount * columnCount > MAX_DATA_CELLS) throw new Error('データのセル数が上限（2,000,000セル）を超えています。');
}

function readDataRows(source, isCsv) {
    const workbook = XLSX.read(source, {
        type: isCsv ? 'string' : 'array', raw: true, sheetRows: MAX_DATA_ROWS + 1
    });
    const worksheet = workbook.Sheets[workbook.SheetNames[0]];
    validateWorksheetShape(worksheet);
    if (!isCsv) {
        // Retain zero-padded Excel number formats without rounding normal measurements.
        for (const address in worksheet) {
            const cell = worksheet[address];
            if (cell?.t === 'n' && isPaddedCode(cell.w) && Number(cell.w) === cell.v) {
                worksheet[address] = { t: 's', v: cell.w };
            }
        }
    }
    // SheetJS otherwise omits blank cells, including columns absent from the first row.
    return XLSX.utils.sheet_to_json(worksheet, { defval: null });
}

async function handleFile(file) {
    const request = ++dataRequest;
    hideLoadingMessage();
    const lowerName = file.name.toLowerCase();
    const isCsv = lowerName.endsWith('.csv');
    const isSpreadsheet = lowerName.endsWith('.xlsx') || lowerName.endsWith('.xls');
    if (!isCsv && !isSpreadsheet) {
        reportLoadError('CSVまたはExcelファイル（.csv、.xlsx、.xls）を選んでください。',
            'Choose a CSV or Excel file (.csv, .xlsx or .xls).');
        return;
    }
    if (file.size > MAX_DATA_FILE_SIZE) {
        reportLoadError('ファイルが大きすぎます（上限25 MiB）。', 'The file exceeds 25 MiB.');
        return;
    }

    try {
        await ensureSpreadsheetLibrary();
        if (request !== dataRequest) return;
        const bytes = await file.arrayBuffer();
        if (request !== dataRequest) return;
        const jsonData = readDataRows(isCsv ? decodeCsv(bytes) : bytes, isCsv);
        if (!jsonData.length) {
            reportLoadError('最初のシートの1行目に列名、2行目以降にデータを入れてください。',
                'On the first sheet, put column names in row 1 and data in row 2 and below.');
            return;
        }
        processData(file.name, jsonData);
        return true;
    } catch (error) {
        if (request !== dataRequest) return;
        reportLoadError(error.message || 'ファイルを読み込めませんでした。',
            'Could not read this file. Check the first sheet, file size and CSV encoding.');
    }
}

async function loadDemoData(fileName, requestedCard) {
    const request = ++dataRequest;
    showLoadingMessage(`デモデータ (${fileName}) を読み込み中...`);
    try {
        await ensureSpreadsheetLibrary();
        const response = await fetch(`./datasets/${fileName}`);
        if (!response.ok) throw new Error(`Server responded with ${response.status}`);

        const text = await response.text();
        if (request !== dataRequest) return;
        const jsonData = readDataRows(text, true);
        processData(fileName, jsonData);
        if (requestedCard && !requestedCard.disabled) showAnalysisView(requestedCard.dataset.analysis);
    } catch (error) {
        if (request !== dataRequest) return;
        hideLoadingMessage();
        reportLoadError('デモデータを読み込めませんでした。通信状態を確認してもう一度選んでください。',
            'Could not load the demo. Check the connection and choose the dataset again.');
    }
}

function processData(fileName, jsonData) {
    clearLoadError();
    clearAIAssistPanelContext();
    currentData = jsonData;

    const characteristics = analyzeDataCharacteristics(jsonData);
    // Store filename (without extension) for CSV export naming
    characteristics.fileName = fileName.replace(/\.[^.]+$/, '');
    window.dataCharacteristics = characteristics;
    dataCharacteristics = characteristics;

    updateFileInfo(fileName, jsonData);

    renderDataPreview('dataframe-container', currentData, 'データプレビュー');
    renderSummaryStatistics('summary-stats-container', currentData, characteristics, '要約統計量');

    const dataPreviewSection = document.getElementById('data-preview-section');
    dataPreviewSection.style.display = 'block';

    dataPreviewSection.querySelectorAll('.collapsible-header').forEach(configureCollapsibleHeader);

    updateFeatureCards();
    hideLoadingMessage();
}

window.analyzeDataCharacteristics = analyzeDataCharacteristics;

// ==========================================
// UI Updates & View Management
// ==========================================
function updateFileInfo(fileName, data) {
    const nRows = data.length;
    const nCols = Object.keys(data[0] || {}).length;

    fileInfo.innerHTML = `
        <h3 class="file-info-title">データ情報</h3>
        <dl class="file-info-list">
            <div><dt data-i18n-en="Data source">データソース</dt><dd data-i18n-ignore>${escapeHtml(fileName)}</dd></div>
            <div><dt>行数</dt><dd>${nRows.toLocaleString()}</dd></div>
            <div><dt>列数</dt><dd>${nCols.toLocaleString()}</dd></div>
        </dl>
    `;
    fileInfo.style.display = 'block';
    document.getElementById('table-demo-tip').hidden = true;
    document.getElementById('go-to-analysis').hidden = false;
}

function updateFeatureCards() {
    if (!dataCharacteristics) return;
    const counts = {
        numeric: dataCharacteristics.numericColumns.length,
        categorical: dataCharacteristics.categoricalColumns.length,
        text: dataCharacteristics.textColumns.length
    };

    featureGrid.querySelectorAll('.feature-card').forEach(card => {
        const req = card.dataset.requires;

        if (req === 'none') {
            enableCard(card);
            return;
        }

        if (!req) {
            enableCard(card);
            return;
        }

        if (req === 'regression') {
            const ready = counts.numeric >= 1 && dataCharacteristics.allColumns.length >= 2;
            ready ? enableCard(card) : disableCard(card);
            return;
        }

        if (req === 'classification') {
            const hasTargetCandidate = dataCharacteristics.allColumns.some(column => {
                const values = currentData.map(row => row[column]).filter(value => value != null && value !== '');
                const uniqueCount = new Set(values).size;
                return uniqueCount >= 2 && uniqueCount <= 20;
            });
            const ready = hasTargetCandidate && dataCharacteristics.allColumns.length >= 2;
            ready ? enableCard(card) : disableCard(card);
            return;
        }

        const meetsRequirements = req.split(',').every(r => {
            const [type, count] = r.split(':');
            return counts[type] >= parseInt(count, 10);
        });
        meetsRequirements ? enableCard(card) : disableCard(card);
    });
}
window.updateFeatureCards = updateFeatureCards;

function enableCard(card) {
    card.classList.remove('disabled');
    const requirementText = card.querySelector('.feature-card-requirement');
    if (requirementText) requirementText.style.display = 'none';
    card.disabled = false;
    card.setAttribute('aria-disabled', 'false');
}

function disableCard(card) {
    card.classList.add('disabled');
    const requirementText = card.querySelector('.feature-card-requirement');
    if (requirementText) requirementText.style.display = 'block';
    card.disabled = true;
    card.setAttribute('aria-disabled', 'true');
}

async function showAnalysisView(analysisType) {
    const version = ++viewVersion;
    // A pending replacement must not change the data behind an already-open analysis.
    ++dataRequest;
    hideLoadingMessage();
    const focusedCard = document.activeElement?.closest?.('.feature-card');
    lastAnalysisTrigger = focusedCard || featureGrid.querySelector(`.feature-card[data-analysis="${CSS.escape(analysisType)}"]`);
    clearAIAssistPanelContext();
    document.getElementById('navigation-section').style.display = 'none';
    document.getElementById('upload-section-main').style.display = 'none';

    const analysisHeader = document.getElementById('analysis-header');
    const analysisArea = document.getElementById('analysis-area');
    const analysisContent = document.getElementById('analysis-content');

    analysisContent.innerHTML = `<div class="loading"><i class="fas fa-spinner fa-spin"></i> 分析モジュールを読み込み中...</div>`;

    analysisHeader.style.display = 'flex';
    analysisArea.style.display = 'block';

    try {
        if (activeAnalysisModule?.dispose) activeAnalysisModule.dispose();
        activeAnalysisModule = null;
        await ensureAnalysisDependencies(analysisType);
        if (version !== viewVersion) return;
        const modulePath = `./analyses/${analysisType}.js?v=20261230-design`;
        const analysisModule = await import(modulePath);
        if (version !== viewVersion) return;
        activeAnalysisModule = analysisModule;
        analysisModule.render(analysisContent, currentData, dataCharacteristics);
        mountAnalysisIntro(analysisContent, analysisType);
        const heading = analysisContent.querySelector('h2');
        if (heading) {
            heading.tabIndex = -1;
            heading.focus({ preventScroll: true });
        }
    } catch (error) {
        if (version !== viewVersion) return;
        console.error(error);
        analysisContent.innerHTML = `<p class="error-message" role="alert">分析機能の読み込みに失敗しました。(${escapeHtml(analysisType)}.js)<br>エラー詳細: ${escapeHtml(error.message)}</p>`;
    }
}

window.backToHome = () => {
    ++viewVersion;
    if (activeAnalysisModule?.dispose) activeAnalysisModule.dispose();
    activeAnalysisModule = null;
    clearAIAssistPanelContext();
    const analysisContent = document.getElementById('analysis-content');
    analysisContent.querySelectorAll('.js-plotly-plot').forEach(plot => globalThis.Plotly?.purge(plot));
    analysisContent.replaceChildren();
    document.getElementById('analysis-header').style.display = 'none';
    document.getElementById('analysis-area').style.display = 'none';
    document.getElementById('navigation-section').style.display = 'block';
    document.getElementById('upload-section-main').style.display = 'block';
    if (lastAnalysisTrigger?.isConnected) lastAnalysisTrigger.focus({ preventScroll: true });
};
