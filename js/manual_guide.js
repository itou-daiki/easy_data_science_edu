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
document.addEventListener('easystat:localechange', highlightSection);
highlightSection();
