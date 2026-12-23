// 滚动淡入（无障碍：尊重 prefers-reduced-motion）
(function () {
  var reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var els = document.querySelectorAll('.reveal');

  if (reduce || !('IntersectionObserver' in window)) {
    els.forEach(function (el) { el.classList.add('is-visible'); });
    return;
  }

  var io = new IntersectionObserver(function (entries) {
    entries.forEach(function (e) {
      if (e.isIntersecting) {
        e.target.classList.add('is-visible');
        io.unobserve(e.target);
      }
    });
  }, { threshold: 0, rootMargin: '0px 0px -8% 0px' });

  els.forEach(function (el) { io.observe(el); });
})();

// 作品卡片视频画廊下拉展开
(function () {
  var toggles = document.querySelectorAll('[data-drawer-toggle]');
  toggles.forEach(function (btn) {
    var targetId = btn.getAttribute('aria-controls');
    var panel = targetId ? document.getElementById(targetId) : null;
    if (!panel) return;
    var card = btn.closest('.card');
    var label = btn.querySelector('.btn__label');
    var openText = btn.getAttribute('data-open-label') || '展开视频';
    var closeText = btn.getAttribute('data-close-label') || '收起视频';

    btn.addEventListener('click', function () {
      var next = btn.getAttribute('aria-expanded') !== 'true';
      btn.setAttribute('aria-expanded', String(next));
      panel.classList.toggle('is-open', next);
      panel.setAttribute('aria-hidden', String(!next));
      if (card) card.classList.toggle('is-expanded', next);
      if (label) label.textContent = next ? closeText : openText;
    });
  });
})();

// 视频合集正序 / 倒序切换
(function () {
  var groups = document.querySelectorAll('[data-video-sort]');
  groups.forEach(function (group) {
    var content = group.closest('.video-drawer__content');
    var grid = content ? content.querySelector('.video-grid') : null;
    if (!grid) return;
    var summary = content.querySelector('[data-sort-summary]');
    var buttons = group.querySelectorAll('[data-sort-dir]');

    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        var dir = btn.getAttribute('data-sort-dir');
        var cur = group.getAttribute('data-order');
        if (!dir || dir === cur) return;

        var items = Array.prototype.slice.call(grid.children);
        var frag = document.createDocumentFragment();
        for (var i = items.length - 1; i >= 0; i--) {
          frag.appendChild(items[i]);
        }
        grid.appendChild(frag);
        group.setAttribute('data-order', dir);

        buttons.forEach(function (b) {
          var active = b.getAttribute('data-sort-dir') === dir;
          b.classList.toggle('is-active', active);
          b.setAttribute('aria-pressed', String(active));
        });

        if (summary) {
          var text = summary.getAttribute(dir === 'asc' ? 'data-asc-text' : 'data-desc-text');
          if (text) summary.textContent = text;
        }
      });
    });
  });
})();
