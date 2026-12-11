/* Multi-select for a list (Strategy: Mine, Runs: table rows) + confirm dialog.   STM.multiSelect({root, rowSel, selectable, onChange, onOpen, menu, onDelete, scroller}) and STM.dialog({...}). */
(function () {
  "use strict";
  const esc = (s) => STM.fmt.esc(s);
  const frame = () => document.getElementById("frame");
  const scale = () => STM.scale || 1;
  const toFrame = (cx, cy) => { const r = frame().getBoundingClientRect(); return [(cx - r.left) / scale(), (cy - r.top) / scale()]; };
  const typing = (el) => !!el.closest("input:not([type=checkbox]), textarea, select, [contenteditable]");

  let liveTimer = null;
  function announce(n) {                                  // screen readers: "3 selected" (debounced)
    let el = document.getElementById("sel-live");
    if (!el) {
      el = document.createElement("div");
      el.id = "sel-live"; el.className = "sr-only"; el.setAttribute("role", "status");
      frame().appendChild(el);
    }
    clearTimeout(liveTimer);
    liveTimer = setTimeout(() => { el.textContent = `${n} selected`; }, 300);
  }

  function multiSelect(o) {
    const root = o.root, sel = new Set();
    let anchor = null, focusId = null, menuEl = null, swallow = false;
    const idOf = (r) => r.dataset.id;
    const rows = () => Array.from(root.querySelectorAll(o.rowSel));
    const can = (r) => (o.selectable ? o.selectable(r) : true);
    const pickable = () => rows().filter(can);
    const find = (id) => rows().find((r) => idOf(r) === id);

    function apply() {
      const ps = pickable();
      const ids = new Set(ps.map(idOf));
      Array.from(sel).forEach((id) => { if (!ids.has(id)) sel.delete(id); });   // hidden / deleted rows drop out
      if (!ids.has(focusId)) focusId = ps.length ? idOf(ps[0]) : null;
      rows().forEach((r) => {
        const on = sel.has(idOf(r));
        r.classList.toggle("selected", on);
        if (can(r)) { r.setAttribute("aria-selected", on ? "true" : "false"); r.tabIndex = idOf(r) === focusId ? 0 : -1; }
        const c = r.querySelector("input[type=checkbox]");
        if (c) c.checked = on;
      });
      if (o.onChange) o.onChange(sel);
    }
    function commit() { apply(); announce(sel.size); }
    function focusRow(id) {
      const r = find(id);
      if (r) { r.focus({ preventScroll: true }); r.scrollIntoView({ block: "nearest" }); }
    }
    function range(a, b) {
      const ids = pickable().map(idOf), i = ids.indexOf(a), j = ids.indexOf(b);
      sel.clear();
      if (i < 0 || j < 0) { sel.add(b); return; }
      ids.slice(Math.min(i, j), Math.max(i, j) + 1).forEach((x) => sel.add(x));
    }
    const only = (id) => { sel.clear(); sel.add(id); anchor = id; };

    /* click / checkbox */
    root.addEventListener("click", (e) => {
      if (swallow) { e.preventDefault(); e.stopPropagation(); return; }
      const row = e.target.closest(o.rowSel);
      if (!row || !root.contains(row)) return;
      const id = idOf(row);
      if (!can(row)) { sel.clear(); anchor = null; commit(); if (o.onOpen) o.onOpen(id, row); return; }
      const chk = e.target.matches("input[type=checkbox]");
      let plain = false;
      if (e.shiftKey && anchor) range(anchor, id);
      else if (e.ctrlKey || e.metaKey || chk) { sel.has(id) ? sel.delete(id) : sel.add(id); anchor = id; }
      else { only(id); plain = true; }
      focusId = id;
      commit();
      if (!chk) focusRow(id);
      if (plain && o.onOpen) o.onOpen(id, row);
    });

    /* drag marquee */
    root.addEventListener("mousedown", (e) => {
      if (e.button !== 0 || !e.target.closest(o.rowSel) || e.target.closest("input, button, textarea, select")) return;
      const x0 = e.clientX, y0 = e.clientY, base = e.ctrlKey || e.metaKey ? new Set(sel) : new Set();
      let box = null, x = x0, y = y0, timer = null;
      const hit = () => {
        const l = Math.min(x0, x), r = Math.max(x0, x), t = Math.min(y0, y), b = Math.max(y0, y);
        sel.clear(); base.forEach((id) => sel.add(id));
        pickable().forEach((row) => {
          const q = row.getBoundingClientRect();
          if (q.right >= l && q.left <= r && q.bottom >= t && q.top <= b) sel.add(idOf(row));
        });
        const [fx0, fy0] = toFrame(l, t), [fx1, fy1] = toFrame(r, b);
        Object.assign(box.style, { left: fx0 + "px", top: fy0 + "px", width: fx1 - fx0 + "px", height: fy1 - fy0 + "px" });
        apply();
      };
      const move = (ev) => {
        x = ev.clientX; y = ev.clientY;
        if (!box) {
          if (Math.hypot(x - x0, y - y0) < 4) return;       // below 4 px it is a click
          box = document.createElement("div"); box.className = "marquee"; frame().appendChild(box);
          root.classList.add("dragging");
          timer = setInterval(() => {                       // auto-scroll at the top and bottom edge
            const sc = o.scroller || root, q = sc.getBoundingClientRect();
            if (y < q.top + 24) sc.scrollTop -= 8; else if (y > q.bottom - 24) sc.scrollTop += 8; else return;
            hit();
          }, 30);
        }
        hit();
      };
      const up = () => {
        window.removeEventListener("mousemove", move); window.removeEventListener("mouseup", up);
        clearInterval(timer);
        if (!box) return;
        box.remove(); root.classList.remove("dragging");
        const ids = pickable().map(idOf).filter((id) => sel.has(id));
        anchor = ids[0] || null; focusId = ids[0] || focusId;
        swallow = true; setTimeout(() => { swallow = false; }, 0);
        commit();
      };
      window.addEventListener("mousemove", move); window.addEventListener("mouseup", up);
    });

    /* keyboard */
    root.addEventListener("keydown", (e) => {
      if (typing(e.target) || document.querySelector("dialog[open]") || menuEl) return;
      const ps = pickable(), ids = ps.map(idOf), k = e.key;
      if (k === "ArrowDown" || k === "ArrowUp") {
        if (!ids.length) return;
        e.preventDefault();
        const i = Math.max(0, ids.indexOf(focusId)), j = Math.min(ids.length - 1, Math.max(0, i + (k === "ArrowDown" ? 1 : -1)));
        if (e.shiftKey) range(anchor || ids[i], ids[j]); else only(ids[j]);
        focusId = ids[j]; commit(); focusRow(focusId);
      } else if (k === " " && focusId) {
        e.preventDefault();
        sel.has(focusId) ? sel.delete(focusId) : sel.add(focusId); anchor = focusId; commit();
      } else if ((e.ctrlKey || e.metaKey) && k.toLowerCase() === "a") {
        e.preventDefault(); ids.forEach((id) => sel.add(id)); commit();
      } else if (k === "Escape" && sel.size) {
        sel.clear(); commit();
      } else if (k === "Delete" && sel.size) {
        e.preventDefault(); if (o.onDelete) o.onDelete();
      } else if (k === "ContextMenu" || (e.shiftKey && k === "F10")) {
        e.preventDefault();
        const r = find(focusId) || e.target.closest(o.rowSel);
        if (r) { const q = r.getBoundingClientRect(); showMenu(r, q.left + 12, q.bottom - 4); }
      }
    });

    /* context menu */
    root.addEventListener("contextmenu", (e) => {
      const row = e.target.closest(o.rowSel);
      if (!row || !root.contains(row)) return;
      e.preventDefault();
      if (can(row) && !sel.has(idOf(row))) { only(idOf(row)); focusId = idOf(row); commit(); }
      showMenu(row, e.clientX, e.clientY);
    });
    function closeMenu(refocus) {
      if (!menuEl) return;
      menuEl.remove(); menuEl = null;
      document.removeEventListener("mousedown", outside, true);
      if (refocus) focusRow(focusId);
    }
    const outside = (e) => { if (menuEl && !menuEl.contains(e.target)) closeMenu(false); };
    function showMenu(row, cx, cy) {
      closeMenu(false);
      const items = o.menu ? o.menu(Array.from(sel), row, can(row)) : [];
      if (!items.length) return;
      const m = document.createElement("div");
      m.className = "ctx-menu"; m.setAttribute("role", "menu");
      m.innerHTML = items.map((it, i) => `<button type="button" role="menuitem" class="${it.danger ? "danger" : ""}" data-i="${i}"${it.disabled ? ' aria-disabled="true"' : ""}>${esc(it.label)}${it.hint ? `<span class="hint">${esc(it.hint)}</span>` : ""}</button>`).join("");
      frame().appendChild(m);
      const [fx, fy] = toFrame(cx, cy), f = frame();
      m.style.left = Math.max(4, Math.min(fx, f.offsetWidth - m.offsetWidth - 4)) + "px";
      m.style.top = Math.max(4, Math.min(fy, f.offsetHeight - m.offsetHeight - 4)) + "px";
      const btns = Array.from(m.querySelectorAll("button"));
      const run = (b) => { const it = items[+b.dataset.i]; if (it.disabled) return; closeMenu(false); it.run(); };
      btns.forEach((b) => b.addEventListener("click", () => run(b)));
      m.addEventListener("keydown", (e) => {
        const i = btns.indexOf(document.activeElement);
        if (e.key === "ArrowDown") { e.preventDefault(); btns[(i + 1) % btns.length].focus(); }
        else if (e.key === "ArrowUp") { e.preventDefault(); btns[(i - 1 + btns.length) % btns.length].focus(); }
        else if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); closeMenu(true); }
        else if (e.key === "Tab") { e.preventDefault(); closeMenu(true); }
      });
      menuEl = m;
      document.addEventListener("mousedown", outside, true);
      btns[0].focus();
    }

    return {
      sel, apply, focusRow,
      ids: () => Array.from(sel),
      set(ids) { sel.clear(); ids.forEach((id) => sel.add(id)); anchor = ids[0] || null; apply(); },
      clear() { sel.clear(); commit(); },
      setFocus(id) { focusId = id; apply(); },
    };
  }

  /* Native modal confirm: Cancel has the initial focus. onConfirm(ctl) may throw: the message shows inline and
     the button becomes "Try again". Returns the dialog controller; onClosed(result) runs after it closed. */
  let dlgN = 0;
  function dialog(o) {
    const d = document.createElement("dialog"), id = "dlg" + ++dlgN;
    d.className = "dlg";
    d.setAttribute("aria-labelledby", id + "t"); d.setAttribute("aria-describedby", id + "b");
    d.innerHTML = `<h2 id="${id}t">${esc(o.title)}</h2><div id="${id}b" class="dlg-body">${o.body}</div>
      <div class="dlg-err" role="alert" hidden></div>
      <div class="dlg-btns">${o.okOnly ? `<button type="button" class="btn2" data-cancel>OK</button>`
        : `<button type="button" class="btn2" data-cancel>Cancel</button><button type="button" class="btn-danger" data-go>${esc(o.confirmLabel)}</button>`}</div>`;
    document.body.appendChild(d);
    const cancel = d.querySelector("[data-cancel]"), go = d.querySelector("[data-go]"), err = d.querySelector(".dlg-err");
    let busy = false;
    const ctl = { el: d, go, q: (s) => d.querySelector(s) };
    const close = (result) => { d.close(); d.remove(); if (o.onClosed) o.onClosed(result); };
    d.addEventListener("cancel", (e) => { if (busy) e.preventDefault(); else { e.preventDefault(); close(); } });
    cancel.addEventListener("click", () => { if (!busy) close(); });
    if (go) go.addEventListener("click", async () => {
      busy = true; cancel.disabled = true; go.disabled = true; go.classList.add("busy"); err.hidden = true;
      try { const r = await o.onConfirm(ctl); busy = false; close(r); }
      catch (e) {
        busy = false; cancel.disabled = false; go.disabled = false; go.classList.remove("busy");
        err.textContent = `Nothing was deleted: ${e.message || e}.`; err.hidden = false;
        go.textContent = "Try again";
      }
    });
    d.showModal();
    cancel.focus();
    return ctl;
  }

  window.STM = Object.assign(window.STM || {}, { multiSelect, dialog });
})();
