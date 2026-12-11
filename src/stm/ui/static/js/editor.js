/* Lightweight code editor in the design's style: textarea over a highlighted <pre>,
   line numbers, Python / YAML colouring, Tab indent, Ctrl+S, read-only mode. */
(function () {
  "use strict";
  const PY_KW = new Set(("False None True and as assert async await break class continue def del elif else except finally for from " +
    "global if import in is lambda nonlocal not or pass raise return try while with yield").split(" "));

  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  const span = (cls, s) => `<span class="${cls}">${esc(s)}</span>`;

  function highlightPython(src) {
    let out = "", i = 0, prevWord = "";
    const n = src.length;
    while (i < n) {
      const c = src[i];
      if (c === "#") { const j = src.indexOf("\n", i); const e = j < 0 ? n : j; out += span("tk-com", src.slice(i, e)); i = e; continue; }
      if (c === '"' || c === "'") {
        const triple = src.startsWith(c.repeat(3), i);
        const q = triple ? c.repeat(3) : c;
        let j = i + q.length;
        while (j < n && !src.startsWith(q, j)) { if (src[j] === "\\") j++; if (!triple && src[j] === "\n") break; j++; }
        j = Math.min(n, j + q.length);
        out += span("tk-str", src.slice(i, j)); i = j; continue;
      }
      if (/[0-9]/.test(c) && !/[A-Za-z_]/.test(src[i - 1] || "")) {
        const m = /^[0-9][0-9_]*(\.[0-9_]*)?([eE][+-]?[0-9]+)?/.exec(src.slice(i)); out += span("tk-num", m[0]); i += m[0].length; continue;
      }
      if (/[A-Za-z_]/.test(c)) {
        const m = /^[A-Za-z_][A-Za-z0-9_]*/.exec(src.slice(i)); const w = m[0];
        if (PY_KW.has(w)) out += span("tk-kw", w);
        else if (prevWord === "def" || prevWord === "class") out += span("tk-fn", w);
        else out += esc(w);
        prevWord = w; i += w.length; continue;
      }
      if (!/\s/.test(c)) prevWord = "";
      out += esc(c); i++;
    }
    return out;
  }

  function highlightYaml(src) {
    return src.split("\n").map((line) => {
      const ci = line.search(/(^|\s)#/);
      let body = ci >= 0 ? line.slice(0, ci) : line, com = ci >= 0 ? line.slice(ci) : "";
      let html = "";
      const km = /^(\s*-?\s*)([A-Za-z_][\w.-]*)(\s*:)(.*)$/.exec(body);
      if (km) { html = esc(km[1]) + span("tk-key", km[2]) + esc(km[3]) + yamlValue(km[4]); }
      else html = yamlValue(body);
      return html + (com ? span("tk-com", com) : "");
    }).join("\n");
  }
  function yamlValue(v) {
    return esc(v).replace(/(&quot;|")(.*?)(&quot;|")/g, (m) => `<span class="tk-str">${m}</span>`)
      .replace(/(^|[\s\[{,:])(-?\d+(\.\d+)?)(?=[\s\]},]|$)/g, (m, a, b) => `${a}<span class="tk-num">${b}</span>`)
      .replace(/\b(true|false|null)\b/g, '<span class="tk-kw">$1</span>');
  }

  function create(root, opts) {
    const ta = root.querySelector("textarea"), pre = root.querySelector(".code-wrap pre"), gutter = root.querySelector(".gutter");
    const state = { lang: "python", readonly: false, onSave: opts.onSave, onChange: opts.onChange };
    function paint() {
      const v = ta.value;
      pre.innerHTML = (state.lang === "yaml" ? highlightYaml(v) : highlightPython(v)) + "\n";
      const lines = v.split("\n").length;
      gutter.textContent = Array.from({ length: lines }, (_, i) => i + 1).join("\n");
      // size the textarea to the content so the outer box scrolls (keeps pre and textarea aligned)
      ta.style.height = pre.scrollHeight + "px";
      ta.style.width = Math.max(pre.scrollWidth, root.clientWidth - gutter.offsetWidth) + "px";
    }
    ta.addEventListener("input", () => { paint(); if (state.onChange) state.onChange(); });
    ta.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); if (state.onSave) state.onSave(); return; }
      if (e.key === "Tab" && !state.readonly) {
        e.preventDefault();
        const s = ta.selectionStart, end = ta.selectionEnd;
        ta.value = ta.value.slice(0, s) + "    " + ta.value.slice(end);
        ta.selectionStart = ta.selectionEnd = s + 4;
        paint(); if (state.onChange) state.onChange();
      }
    });
    return {
      set(text, lang, readonly) {
        state.lang = lang || "python"; state.readonly = !!readonly;
        ta.readOnly = state.readonly; ta.value = text || ""; ta.scrollTop = 0; paint();
      },
      get: () => ta.value,
      focus: () => ta.focus(),
    };
  }

  window.MiniEditor = { create, highlightPython, highlightYaml };
})();
