// =============================================================
// 從櫻花早開到夏季缺電 — 互動腳本
// 1) TOC active state on scroll
// 2) Smooth offset for nav anchors
// =============================================================

(function () {
  const tocLinks = document.querySelectorAll('.toc a[href^="#"]');
  const sections = Array.from(document.querySelectorAll('.prose section[id]'));

  if (!sections.length || !tocLinks.length) return;

  const setActive = (id) => {
    tocLinks.forEach((a) => {
      const isActive = a.getAttribute('href') === '#' + id;
      a.style.color = isActive ? 'var(--accent-deep)' : '';
      a.style.fontWeight = isActive ? '600' : '';
    });
  };

  const observer = new IntersectionObserver(
    (entries) => {
      const visible = entries
        .filter((e) => e.isIntersecting)
        .sort((a, b) => a.target.getBoundingClientRect().top - b.target.getBoundingClientRect().top)[0];
      if (visible) setActive(visible.target.id);
    },
    { rootMargin: '-100px 0px -60% 0px', threshold: 0 }
  );

  sections.forEach((s) => observer.observe(s));
})();
