const menu = document.querySelector('.contents');
const narrow = window.matchMedia('(max-width: 850px)');
const updateLayout = () => { menu.open = !narrow.matches; };
updateLayout();
narrow.addEventListener('change', updateLayout);

// Native links preserve deep links, keyboard focus and the Back button.
menu.addEventListener('click', event => {
    if (narrow.matches && event.target.closest('a[href^="#"]')) menu.open = false;
});

function highlightSection() {
    const sections = document.querySelectorAll('main section[id], #reference');
    const top = narrow.matches ? 72 : 32;
    const current = Array.from(sections).reverse().find(s => s.getBoundingClientRect().top <= top) ?? sections[0];
    for (const link of menu.querySelectorAll('a')) {
        const active = link.hash === '#' + current.id;
        if (active && !link.hasAttribute('aria-current')) link.setAttribute('aria-current', 'location');
        if (!active && link.hasAttribute('aria-current')) link.removeAttribute('aria-current');
    }
}

window.addEventListener('scroll', highlightSection, { passive: true });
window.addEventListener('resize', highlightSection);
window.addEventListener('load', highlightSection);
window.addEventListener('easyDataScience:languagechange', highlightSection);
highlightSection();

// Copy the marked view into a native dialog so narrow screens can pan across it.
document.addEventListener('click', event => {
    const source = event.target.closest('.lab-shot, .result-shot, .result-hint');
    if (!source) return;
    const zoom = document.createElement('dialog');
    zoom.className = 'shot-zoom';
    zoom.setAttribute('aria-labelledby', 'zoom-title');
    const bar = document.createElement('form');
    bar.method = 'dialog';
    const title = document.createElement('strong');
    title.id = 'zoom-title';
    title.textContent = source.querySelector('img').alt;
    const close = document.createElement('button');
    close.textContent = document.documentElement.lang === 'en' ? 'Close' : '閉じる';
    bar.append(title, close);
    const view = document.createElement('div');
    view.className = 'shot-view';
    view.tabIndex = 0;
    view.append(source.querySelector('.shot-frame').cloneNode(true));
    zoom.append(bar, view);
    document.body.append(zoom);
    zoom.addEventListener('close', () => zoom.remove(), { once: true });
    zoom.showModal();
    const mark = view.querySelector('i');
    if (view.scrollWidth > view.clientWidth) {
        const hint = document.createElement('small');
        hint.id = 'zoom-hint';
        hint.textContent = document.documentElement.lang === 'en'
            ? 'Scroll sideways to see the full image.' : '画像を左右に動かせます。';
        view.setAttribute('aria-describedby', hint.id);
        zoom.append(hint);
        // Keep left-aligned controls visible, even if the entire option is wider than the screen.
        const offset = mark.hasAttribute('data-focus-start') ? -8 : (mark.offsetWidth - view.clientWidth) / 2;
        view.scrollLeft = mark.getBoundingClientRect().left - view.getBoundingClientRect().left + offset;
    }
});
