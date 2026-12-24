const CHATGPT_BASE_URL = 'https://chatgpt.com/';
// Longer prompts can leave the new tab blank. Use the clipboard for those requests.
const CHATGPT_MAX_URL_LENGTH = 48000;

export async function copyTextToClipboard(text) {
    if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(text);
        return;
    }

    const textarea = document.createElement('textarea');
    textarea.value = text;
    textarea.setAttribute('readonly', '');
    textarea.style.position = 'fixed';
    textarea.style.left = '-9999px';
    textarea.style.top = '0';
    document.body.appendChild(textarea);
    textarea.select();
    const copied = document.execCommand('copy');
    textarea.remove();
    if (!copied) throw new Error('クリップボードへのコピーが許可されませんでした。');
}

export async function openChatGPT(prompt) {
    const url = `${CHATGPT_BASE_URL}?q=${encodeURIComponent(prompt)}`;
    const fitsInUrl = url.length <= CHATGPT_MAX_URL_LENGTH;
    // Start both actions inside the click handler, before awaiting clipboard permission.
    const copy = !fitsInUrl && copyTextToClipboard(prompt).then(() => true, () => false);
    const tab = window.open(fitsInUrl ? url : CHATGPT_BASE_URL, '_blank');
    if (tab) tab.opener = null;
    return { opened: Boolean(tab), fitsInUrl, copied: await copy };
}
