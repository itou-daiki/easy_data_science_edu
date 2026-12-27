/** Keep the active table identifiable when replacing it fails. */
export function reportLoadError(ja, en) {
    const message = document.getElementById('data-load-error');
    const source = document.querySelector('#main-file-info dd')?.textContent;
    message.replaceChildren();
    for (const [locale, text] of [['ja', ja], ['en', en]]) {
        const line = document.createElement('span');
        line.lang = locale;
        line.textContent = text;
        if (source) {
            const note = document.createElement('strong');
            note.textContent = locale === 'ja'
                ? `分析対象は引き続き「${source}」です。`
                : `The active dataset is still “${source}”.`;
            line.append(note);
        }
        message.append(line);
    }
    message.hidden = false;
}

export function clearLoadError() {
    const message = document.getElementById('data-load-error');
    message.hidden = true;
    message.replaceChildren();
}
