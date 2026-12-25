(function () {
  var root = document.documentElement;
  function $(id) { return document.getElementById(id); }

  // 어두운 화면
  var toggle = $('theme-toggle');
  function isDark() {
    return root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
  }
  function label() { toggle.setAttribute('aria-label', isDark() ? '밝은 화면으로 바꾸기' : '어두운 화면으로 바꾸기'); }
  if (toggle) {
    label();
    toggle.addEventListener('click', function () {
      root.dataset.theme = isDark() ? 'light' : 'dark';
      try { localStorage.setItem('theme', root.dataset.theme); } catch (e) {}
      label();
    });
  }

  // 글 옆 목차
  var body = document.querySelector('.wrap-content'), toc = $('toc');
  if (body && toc) {
    var pick = function (selector) {
      return Array.prototype.filter.call(body.querySelectorAll(selector), function (h) {
        return h.id && h.textContent.trim() && h.textContent.trim() !== '목차';
      });
    };
    var heads = pick('h2');
    if (heads.length < 2) heads = pick('.wrap-content > h3');
    if (heads.length > 1) {
      var title = document.createElement('p'), list = document.createElement('ul'), links = {};
      title.textContent = '이 글의 목차';
      heads.forEach(function (h) {
        var li = document.createElement('li'), a = document.createElement('a');
        a.href = '#' + encodeURIComponent(h.id);
        a.textContent = h.textContent.trim();
        links[h.id] = a;
        li.appendChild(a);
        list.appendChild(li);
      });
      toc.appendChild(title);
      toc.appendChild(list);
      toc.hidden = false;
      var mark = function () {
        var now = heads[0];
        heads.forEach(function (h) { if (h.getBoundingClientRect().top < 120) now = h; });
        heads.forEach(function (h) { links[h.id].classList.toggle('on', h === now); });
      };
      var waiting = false;
      addEventListener('scroll', function () {
        if (waiting) return;
        waiting = true;
        requestAnimationFrame(function () { waiting = false; mark(); });
      }, { passive: true });
      mark();
    }
    // 코드 복사
    body.querySelectorAll('div.highlight, figure.highlight').forEach(function (box) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'copy';
      b.textContent = '복사';
      b.addEventListener('click', function () {
        copy(box.querySelector('code').textContent, b);
      });
      box.appendChild(b);
    });
  }
  function copy(text, button) {
    var before = button.textContent;
    function say(t) { button.textContent = t; setTimeout(function () { button.textContent = before; }, 1500); }
    if (!navigator.clipboard) return say('복사 실패');
    navigator.clipboard.writeText(text).then(function () { say('복사됨'); }, function () { say('복사 실패'); });
  }
  var share = $('copy-link');
  if (share) share.addEventListener('click', function () { copy(location.href, share); });

  // 나와 우리 가족의 이야기: 좁은 화면에서 탭으로 전환. 주소 끝에 #family 를 붙이면 가족 기록이 먼저 보임
  var records = $('records');
  if (records) {
    var tabs = records.querySelectorAll('[data-tab]');
    var show = function (name) {
      records.dataset.show = name;
      tabs.forEach(function (t) { t.setAttribute('aria-pressed', String(t.dataset.tab === name)); });
    };
    records.classList.add('tabs-on');
    tabs.forEach(function (t) {
      t.addEventListener('click', function () {
        show(t.dataset.tab);
        // 아래쪽을 읽다가 바꾸면 새로 고른 기록의 맨 위부터 보이게 함
        if (records.getBoundingClientRect().top < 60) scrollTo({ top: records.getBoundingClientRect().top + scrollY - 60, behavior: 'instant' });
      });
    });
    var fromAddress = function () {
      var name = location.hash.slice(1);
      if (name === 'me' || name === 'family') show(name);
    };
    fromAddress();
    addEventListener('hashchange', fromAddress);
  }

  // 태그 페이지: 고른 태그의 글만 표시
  var tags = $('tag-list');
  if (tags) {
    var all = Array.prototype.slice.call(tags.querySelectorAll('a'));
    // 많이 쓴 태그부터 표시
    all.sort(function (a, b) { return b.dataset.n - a.dataset.n; });
    all.forEach(function (a) { tags.appendChild(a.parentNode); });
    var groups = document.querySelectorAll('.tag-group');
    var pick = function (name) {
      all.forEach(function (a) { a.classList.toggle('on', a.dataset.tag === name); });
      groups.forEach(function (g) { g.classList.toggle('on', g.dataset.tag === name); });
    };
    var fromHash = function () {
      var name = '';
      try { name = decodeURIComponent(location.hash.slice(1).replace(/\+/g, ' ')); } catch (e) {}
      if (!all.some(function (a) { return a.dataset.tag === name; })) {
        name = all[0].dataset.tag;
      }
      pick(name);
    };
    root.classList.add('tags-js');
    fromHash();
    addEventListener('hashchange', function () {
      fromHash();
      var on = document.querySelector('.tag-group.on');
      if (on) on.scrollIntoView({ block: 'nearest' });
    });
    $('tag-filter').addEventListener('input', function () {
      var q = this.value.trim().toLowerCase();
      all.forEach(function (a) { a.parentNode.hidden = a.dataset.tag.toLowerCase().indexOf(q) < 0; });
    });
  }
})();
