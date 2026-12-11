// Lesson progress, stored only in this browser (localStorage), plus small page helpers.
//
// - Every page whose front matter sets `level:` (and every Math in Depth lesson)
//   gets a "Mark complete" button at the bottom.
// - Any list inside an element with class "progress-list" shows a ✓ / ● next to
//   completed pages, and a ".progress-meter" + ".progress-label" pair shows totals.
// - Sections marked `{ .optional }` are tagged in the left sidebar too.
(function () {
  var KEY = "am-progress-v1";
  // Old keys were "calculus/limits" for Math in Depth lessons; they now carry the full path.
  var LEGACY_DIRS = ["foundations", "calculus", "linear-algebra", "multivariable", "probability",
    "statistics", "optimization", "information-theory", "discrete", "further"];

  function load() {
    var s;
    try { s = JSON.parse(localStorage.getItem(KEY) || "{}") || {}; } catch (e) { s = {}; }
    if (!s.__v2) {
      Object.keys(s).forEach(function (k) {
        if (k.indexOf("/") > 0 && LEGACY_DIRS.indexOf(k.split("/")[0]) >= 0) {
          s["math-in-depth/" + k] = s[k];
          delete s[k];
        }
      });
      s.__v2 = 1;
      save(s);
    }
    return s;
  }
  function save(s) {
    try { localStorage.setItem(KEY, JSON.stringify(s)); } catch (e) { /* storage blocked */ }
  }
  function root() {
    // Material defines __md_scope as the site root URL.
    try { if (window.__md_scope) return new URL(window.__md_scope).pathname; } catch (e) { /* ignore */ }
    var base = document.querySelector('link[rel="canonical"]');
    return base ? new URL(base.href).pathname.replace(/[^/]*\/?$/, "") : "/";
  }
  // Turn any internal URL into a stable key like "nn/mlp" or "math-in-depth/calculus/limits".
  function keyOf(href) {
    var a = document.createElement("a");
    a.href = href;
    if (a.origin !== location.origin) return null;
    var r = root(), p = a.pathname;
    if (p.indexOf(r) !== 0) return null;
    p = p.slice(r.length).replace(/index\.html$/, "").replace(/\.html$/, "").replace(/\/+$/, "");
    return p || null;
  }
  function isTrackable() {
    var m = document.querySelector('meta[name="ldd-level"]');
    if (m) return true;
    var k = keyOf(location.href) || "";
    var parts = k.split("/");
    return parts[0] === "math-in-depth" && LEGACY_DIRS.indexOf(parts[1]) >= 0 && !!parts[2];
  }

  function addButton() {
    var key = keyOf(location.href);
    var content = document.querySelector(".md-content__inner");
    if (!key || !content || !isTrackable() || content.querySelector(".lesson-done-bar")) return;
    var bar = document.createElement("div");
    bar.className = "lesson-done-bar";
    var btn = document.createElement("button");
    var note = document.createElement("span");
    function paint() {
      var done = !!load()[key];
      btn.className = done ? "done" : "";
      btn.textContent = done ? "✓ Completed" : "Mark as complete";
      note.textContent = done ? "Nice. Come back in a few days and redo the 'Check yourself' questions from memory."
        : "Answered the 'Check yourself' questions without peeking? Then you own this page.";
    }
    btn.addEventListener("click", function () {
      var s = load();
      if (s[key]) delete s[key]; else s[key] = Date.now();
      save(s); paint(); paintLists();
    });
    bar.appendChild(btn); bar.appendChild(note);
    content.appendChild(bar);
    paint();
  }

  function paintLists() {
    var s = load();
    document.querySelectorAll(".progress-list").forEach(function (list) {
      var total = 0, done = 0;
      list.querySelectorAll("a[href]").forEach(function (a) {
        var k = keyOf(a.href);
        if (!k || a.hash) return;
        total++;
        var li = a.closest("li");
        if (s[k]) { done++; a.classList.add("is-done"); if (li) li.classList.add("is-done"); }
        else { a.classList.remove("is-done"); if (li) li.classList.remove("is-done"); }
      });
      list.__progress = { total: total, done: done };
    });
    // Page-level totals: a .progress-meter may name its list with data-for="#id".
    document.querySelectorAll(".progress-meter").forEach(function (meter) {
      var sel = meter.getAttribute("data-for");
      var lists = sel ? document.querySelectorAll(sel) : document.querySelectorAll(".progress-list");
      var total = 0, done = 0;
      lists.forEach(function (l) { if (l.__progress) { total += l.__progress.total; done += l.__progress.done; } });
      var bar = meter.querySelector("div");
      if (bar && total) bar.style.width = (100 * done / total).toFixed(1) + "%";
      var prev = meter.previousElementSibling, next = meter.nextElementSibling;
      var label = (next && next.classList.contains("progress-label")) ? next
        : (prev && prev.classList.contains("progress-label")) ? prev : document.querySelector(".progress-label");
      if (label && total) label.textContent = done + " of " + total + " complete";
    });
  }

  function markOptionalSections() {
    document.querySelectorAll(".md-typeset h2.optional[id], .md-typeset h3.optional[id]").forEach(function (h) {
      document.querySelectorAll('.md-nav__link[href="#' + h.id + '"]').forEach(function (a) { a.classList.add("is-optional"); });
    });
  }

  window.LDDProgress = { load: load, keyOf: keyOf };

  function run() { addButton(); paintLists(); markOptionalSections(); }
  if (window.document$ && window.document$.subscribe) window.document$.subscribe(run);
  else if (document.readyState !== "loading") run();
  else document.addEventListener("DOMContentLoaded", run);
})();
