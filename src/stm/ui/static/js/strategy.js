/* Screen 2 · Strategy (creation bench) */
(function () {
  "use strict";
  const { api, runJob, busy, toast, fmt, nav } = STM;
  const $ = (id) => document.getElementById(id);
  const S = { list: [], cur: null, file: null, dirty: false, savedText: "", autosave: null, mcp: null };
  let ed = null, ms = null;

  /* ---------- list ---------- */
  async function loadList(selectId) {
    S.list = await api.get("/api/strategies");
    renderList();
    const want = selectId || nav.param("strategy") || nav.recall("strategy", null);
    const pick = S.list.find((s) => s.id === (want || "").split("@")[0]) || S.list.find((s) => s.source === "mine") || S.list[0];
    if (pick) await open(pick.id);
  }

  function renderList() {
    const q = $("search").value.trim().toLowerCase();
    const a = document.activeElement, keepFocus = a && a.classList && a.classList.contains("list-item") ? a.dataset.id : null;   // innerHTML below drops focus
    const match = (s) => !q || s.id.toLowerCase().includes(q) || (s.description || "").toLowerCase().includes(q) || (s.family || "").includes(q);
    const item = (s, showVer) => `<a class="list-item${S.cur && S.cur.id === s.id ? " active" : ""}" role="option" tabindex="-1" data-src="${s.source}" data-id="${fmt.esc(s.id)}" title="${fmt.esc(s.description || "")}">
        <span class="name">${fmt.esc(s.id)}</span><span class="meta">${showVer ? fmt.esc(s.version) : ""}</span></a>`;
    const mine = S.list.filter((s) => s.source === "mine" && match(s));
    const lib = S.list.filter((s) => s.source === "library" && match(s));
    $("mine").innerHTML = mine.map((s) => item(s, true)).join("") || `<div class="sub">${S.list.some((s) => s.source === "mine") ? "No match." : "No strategies yet. Press New strategy to create one."}</div>`;
    $("library").innerHTML = lib.map((s) => item(s, false)).join("") || `<div class="sub">No match.</div>`;
    if (ms) { ms.apply(); if (keepFocus) ms.focusRow(keepFocus); }
  }

  /* ---------- delete (multi-select) ---------- */
  const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

  async function deleteSelected() {
    const ids = ms.ids();
    if (!ids.length) return;
    const pv = (await api.post("/api/strategies/delete-preview", { ids })).items.filter((i) => i.kind !== "library");
    const busyIds = pv.filter((i) => i.running), ok = pv.filter((i) => !i.running);
    const names = (arr) => arr.map((i) => fmt.esc(i.id)).join(", ");
    if (!ok.length) {
      STM.dialog({ title: "Can't delete right now", okOnly: true,
        body: busyIds.length === 1 ? `<div>${names(busyIds)} is running a job. Wait for it to finish, then try again.</div>`
          : `<div>${busyIds.length} strategies are running jobs: ${names(busyIds)}. Wait for them to finish, then try again.</div>`,
        onClosed: () => ms.focusRow(ids[0]) });
      return;
    }
    const n = ok.length, versions = ok.reduce((a, i) => a + i.versions, 0), runs = ok.reduce((a, i) => a + i.runs, 0);
    const shown = ok.slice(0, 5).map((i) => `<div>${fmt.esc(i.id)}<span>v${fmt.esc(i.version)} · ${plural(i.versions, "version", "versions")}</span></div>`).join("")
      + (n > 5 ? `<div>+ ${n - 5} more</div>` : "");
    const what = n === 1 ? "strategy" : `${n} strategies`;
    const label = (withRuns) => `Delete ${n === 1 ? "strategy" : what}${withRuns ? ` and ${plural(runs, "run", "runs")}` : ""}`;
    const warn = busyIds.map((i) => `<div class="dlg-warn">${fmt.esc(i.id)} is running a job and is skipped. Try again when it has finished.</div>`).join("");
    const mineBefore = S.list.filter((x) => x.source === "mine").map((x) => x.id);
    const dlg = STM.dialog({
      title: n === 1 ? `Delete "${ok[0].id}"?` : `Delete ${n} strategies?`,
      body: (n === 1 ? "" : `<div class="dlg-names">${shown}</div>`)
        + `<div>${n === 1 ? `Its code, parameters, presets and ${plural(versions, "saved version", "saved versions")} are deleted.`
          : `Their code, presets and ${plural(versions, "saved version", "saved versions")} are deleted.`} This cannot be undone.</div>`
        + (runs ? `<div>${plural(runs, "saved run uses", "saved runs use")} ${n === 1 ? "this strategy" : "these strategies"}.</div>
          <label class="chk"><input type="checkbox" id="dl-runs" checked> Also delete ${runs === 1 ? "this run" : `these ${runs} runs`}</label>
          <div id="dl-keep" class="muted" hidden>The runs stay in the Runs list and their reports stay readable.</div>` : "") + warn,
      confirmLabel: label(runs > 0),
      onConfirm: async (c) => {
        const withRuns = runs > 0 && c.q("#dl-runs").checked;
        const r = await api.post("/api/strategies/delete", { ids: ok.map((i) => i.id), delete_runs: withRuns });
        if (!r.deleted.length && (r.failed.length || r.skipped_running.length)) {
          throw new Error(r.failed.length ? r.failed[0].reason : `${r.skipped_running[0]} is running a job`);
        }
        return r;
      },
      onClosed: async (r) => {
        if (!r) { ms.focusRow(ids[0]); return; }
        const total = ok.length;
        if (r.failed.length || r.skipped_running.length) {
          const f = r.failed[0] || { id: r.skipped_running[0], reason: "it is running a job" };
          toast(`Deleted ${r.deleted.length} of ${total} strategies. "${f.id}" could not be deleted: ${f.reason}.`, true);
        } else toast(`Deleted ${plural(r.deleted.length, "strategy", "strategies")}${r.runs_deleted ? ` and ${plural(r.runs_deleted, "run", "runs")}` : ""}`);
        const left = r.failed.map((f) => f.id);
        const at = mineBefore.indexOf(S.cur && S.cur.id);
        let next = null;
        if (S.cur && r.deleted.includes(S.cur.id)) {           // the open one went: no autosave may recreate it
          clearTimeout(S.autosave); S.dirty = false;
          next = mineBefore.slice(at + 1).concat(mineBefore.slice(0, at).reverse()).find((id) => !r.deleted.includes(id)) || null;
          S.cur = null;
        }
        const keep = Math.max(0, Math.min(...ids.map((id) => mineBefore.indexOf(id))));
        await loadList(next || (S.cur && S.cur.id));
        ms.set(left);
        const mine = S.list.filter((x) => x.source === "mine");
        const f = left[0] || (mine[Math.max(0, Math.min(keep, mine.length - 1))] || {}).id;
        if (f) { ms.setFocus(f); ms.focusRow(f); } else $("mine").focus();
      },
    });
    const box = dlg.q("#dl-runs");
    if (box) box.addEventListener("change", () => {
      dlg.go.textContent = label(box.checked);
      dlg.q("#dl-keep").hidden = box.checked;
    });
  }

  /* ---------- open / files ---------- */
  async function open(id) {
    if (S.dirty && S.cur && !S.cur.readonly) await save(true);
    S.cur = await api.get(`/api/strategies/${encodeURIComponent(id)}`);
    nav.remember("strategy", id);
    $("name").textContent = id;
    $("to-backtest").href = `/backtest?strategy=${encodeURIComponent(id)}`;
    $("saveas").hidden = false;
    $("saveas").textContent = S.cur.readonly ? "Save as mine" : "Save as";
    const files = S.cur.readonly ? ["strategy.py"] : S.cur.files.concat(["presets"]);
    $("tabs").innerHTML = files.map((f) => `<button type="button" class="editor-tab mono" data-file="${f}">${f}</button>`).join("");
    $("tabs").querySelectorAll(".editor-tab").forEach((b) => b.addEventListener("click", () => openFile(b.dataset.file)));
    renderMeta();
    renderFreeze();
    renderList();
    await openFile(files[0]);
  }

  function renderMeta() {
    const c = S.cur;
    const ago = c.saved ? timeAgo(c.saved) : "";
    $("saved").textContent = c.readonly ? `v${c.version} · library (read-only)` : `v${c.version}${ago ? " · saved " + ago : ""}${S.dirty ? " · unsaved" : ""}`;
  }

  function timeAgo(iso) {
    const t = new Date(iso.replace(" ", "T")).getTime();
    const s = Math.max(0, (Date.now() - t) / 1000);
    if (s < 60) return "just now";
    if (s < 3600) return Math.round(s / 60) + " min ago";
    if (s < 86400) return Math.round(s / 3600) + " h ago";
    return Math.round(s / 86400) + " d ago";
  }

  async function openFile(file) {
    if (S.dirty && S.file !== file) await save(true);
    S.file = file;
    $("tabs").querySelectorAll(".editor-tab").forEach((b) => b.classList.toggle("active", b.dataset.file === file));
    if (file === "presets") {
      const ps = await api.get(`/api/strategies/${encodeURIComponent(S.cur.id)}/presets`);
      const text = ps.length ? ps.map((p) => `${p.label}:\n` + Object.entries(p.values).map(([k, v]) => `  ${k}: ${v}`).join("\n")).join("\n\n")
        : "# no presets yet: save one from the Backtest screen (\"save as preset\")";
      ed.set(text, "yaml", true);
    } else {
      const f = await api.get(`/api/strategies/${encodeURIComponent(S.cur.id)}/files/${encodeURIComponent(file)}`);
      ed.set(f.content, file.endsWith(".yaml") ? "yaml" : "python", f.readonly);
      S.savedText = f.content;
    }
    S.dirty = false;
    renderMeta();
  }

  function onChange() {
    if (!S.cur || S.cur.readonly || S.file === "presets") return;
    S.dirty = ed.get() !== S.savedText;
    renderMeta();
    clearTimeout(S.autosave);
    if (S.dirty) S.autosave = setTimeout(() => save(true), 2500);     // auto-save after idle
  }

  async function save(quiet) {
    if (!S.cur || S.cur.readonly || S.file === "presets" || !S.dirty) return;
    clearTimeout(S.autosave);
    const text = ed.get();
    try {
      const r = await api.put(`/api/strategies/${encodeURIComponent(S.cur.id)}/files/${encodeURIComponent(S.file)}`, { content: text });
      S.savedText = text;
      S.dirty = false;
      const d = await api.get(`/api/strategies/${encodeURIComponent(S.cur.id)}`);
      const bumped = d.version !== S.cur.version;
      S.cur = d;
      if (bumped && S.file !== "params.yaml") {      // the version line in the code was updated by the server
        const f = await api.get(`/api/strategies/${encodeURIComponent(S.cur.id)}/files/${encodeURIComponent(S.file)}`);
        const pos = document.getElementById("code").selectionStart;
        ed.set(f.content, S.file.endsWith(".yaml") ? "yaml" : "python", false);
        S.savedText = f.content;
        document.getElementById("code").selectionStart = document.getElementById("code").selectionEnd = pos;
      }
      renderMeta();
      if (!quiet) toast(`Saved ${S.cur.id}/${S.file} · v${r.version}`);
      S.list = await api.get("/api/strategies"); renderList();
    } catch (e) { toast(e.message, true); }
  }

  /* file changes made by Claude via MCP reload in the editor */
  async function watchOutside() {
    if (!S.cur || S.cur.readonly || S.file === "presets") return;
    try {
      const d = await api.get(`/api/strategies/${encodeURIComponent(S.cur.id)}`);
      if (d.saved !== S.cur.saved || d.version !== S.cur.version) {
        const f = await api.get(`/api/strategies/${encodeURIComponent(S.cur.id)}/files/${encodeURIComponent(S.file)}`);
        if (f.content !== S.savedText) {
          if (S.dirty) { consoleLines([["warn", `${S.file} was changed outside the editor (Claude?). Save to keep yours, or reopen to load theirs.`]], true); }
          else { ed.set(f.content, S.file.endsWith(".yaml") ? "yaml" : "python", false); S.savedText = f.content; toast(`${S.file} updated (v${d.version})`); }
        }
        S.cur = d; renderMeta();
      }
    } catch (e) { /* ignore transient errors */ }
  }

  /* ---------- console: validate / probe ---------- */
  function consoleLines(lines, append) {
    const mark = { ok: ["ok", "✓"], warn: ["warn", "!"], error: ["err", "✗"] };
    const html = lines.map(([st, text]) => {
      const [cls, m] = mark[st] || ["", "·"];
      return `<div><span class="${cls}">${m}</span> <span${st === "warn" ? ' class="muted"' : ""}>${fmt.esc(text)}</span></div>`;
    }).join("");
    $("console").innerHTML = append ? $("console").innerHTML + html : html;
    $("console").scrollTop = $("console").scrollHeight;
  }

  async function check(kind, button) {
    if (!S.cur) return;
    if (S.dirty) await save(true);
    consoleLines([["ok", kind === "probe" ? "Running lookahead probe ..." : "Validating ..."]]);
    await busy(button, async () => {
      const rep = await runJob(`/api/strategies/${encodeURIComponent(S.cur.id)}/${kind}`, {});
      consoleLines(rep.lines.length ? rep.lines : [["ok", "no findings"]], kind === "probe" && !!S.lastValidate);
      if (kind === "validate") S.lastValidate = rep;
    });
  }

  /* ---------- new / save as ---------- */
  async function newStrategy() {
    const id = (window.prompt("New strategy id (lower_case, letters / digits / _):", "my_strategy") || "").trim();
    if (!id) return;
    const yaml = window.confirm("Use the no-code YAML rule DSL?\nOK = YAML rules, Cancel = Python code");
    await api.post("/api/strategies", { id, kind: yaml ? "yaml" : "python" });
    toast(`Created ${id}`);
    await loadList(id);
  }

  async function saveAs() {
    const id = (window.prompt(`Copy ${S.cur.id} to a new strategy of yours:`, S.cur.id + "_v2") || "").trim();
    if (!id) return;
    await api.post(`/api/strategies/${encodeURIComponent(S.cur.id)}/save-as`, { new_id: id });
    toast(`Saved as ${id}`);
    await loadList(id);
  }

  /* ---------- MCP panel ---------- */
  function renderMcp(st) {
    S.mcp = st;
    $("mcp-dot").style.background = st.connected ? "var(--positive)" : "var(--faint)";
    $("mcp-state").textContent = st.connected ? "Connected" : "Not connected";
    const cfg = JSON.stringify(st.config, null, 2);
    $("cfg").innerHTML = fmt.esc(cfg).replace(/(&quot;[^&]*?&quot;)/g, '<span style="color:#86efac">$1</span>');
    $("tool-count").textContent = `${st.enabled_count} of ${st.total} on`;
    const tools = $("tools");
    if (!tools.dataset.built || tools.children.length !== st.tools.length) {
      tools.innerHTML = st.tools.map((t) => `<label class="chip"><input type="checkbox" data-tool="${t.name}"${t.enabled ? " checked" : ""}><span>${t.name}</span></label>`).join("");
      tools.querySelectorAll("input").forEach((i) => i.addEventListener("change", () => setTools({ [i.checked ? "enable" : "disable"]: [i.dataset.tool] })));
      tools.dataset.built = "1";
    } else {
      st.tools.forEach((t) => { const i = tools.querySelector(`[data-tool="${t.name}"]`); if (i && i.checked !== t.enabled) i.checked = t.enabled; });
    }
    $("pending").hidden = !st.pending_change;
    $("activity").innerHTML = (st.activity || []).slice(0, 6).map((a) => `<div><span class="num muted">${a.time.slice(11, 16)}</span> ${fmt.esc(a.message)}</div>`).join("")
      || `<div class="sub">Nothing yet.</div>`;
  }

  async function setTools(body) {
    try { await api.put("/api/mcp/tools", body); renderMcp(await api.get("/api/mcp/status")); }
    catch (e) { toast(e.message, true); }
  }

  async function restart() {
    const r = await api.post("/api/mcp/restart", {});
    toast(r.connected ? "Asked the MCP server to restart; Claude Desktop reconnects with the new tool set." :
      "No MCP session is connected; the new tool set applies when Claude Desktop connects.");
  }

  /* ---------- export (milestone 12) ---------- */
  function renderFreeze() {
    const c = S.cur;
    $("freeze").innerHTML = `<option value="">${fmt.esc(c.id)}@${fmt.esc(c.version)} · current params</option>` +
      (c.presets || []).map((p) => `<option value="${fmt.esc(p)}">${fmt.esc(c.id)}@${fmt.esc(p)}</option>`).join("");
  }

  async function exportStrategy() {
    await busy($("export"), async () => {
      const r = await api.post(`/api/strategies/${encodeURIComponent(S.cur.id)}/export`, {
        format: $("fmt").value, timeframe: $("tfx").value || null, preset: $("freeze").value || null, include_risk: $("inclrisk").checked,
        include_report: $("inclrep").checked, include_run_log: $("incllog").checked });
      toast(`Exported ${r.file}`);
    });
  }

  /* ---------- wiring ---------- */
  document.addEventListener("DOMContentLoaded", async () => {
    ed = MiniEditor.create($("editor"), { onSave: () => save(false), onChange });
    ms = STM.multiSelect({
      root: document.querySelector("aside.side"), rowSel: ".list-item", selectable: (r) => r.dataset.src === "mine",
      onOpen: (id) => open(id).catch((e) => toast(e.message, true)), onDelete: () => deleteSelected().catch((e) => toast(e.message, true)),
      menu: (ids, row, mine) => mine
        ? [{ label: ids.length > 1 ? `Delete ${ids.length} strategies` : "Delete strategy", danger: true, run: () => deleteSelected().catch((e) => toast(e.message, true)) }]
        : [{ label: "Delete strategy", disabled: true, hint: "Library strategies are read-only" }],
    });
    $("mine").setAttribute("role", "listbox"); $("mine").setAttribute("aria-multiselectable", "true"); $("mine").tabIndex = -1;
    $("library").setAttribute("role", "listbox");
    $("search").addEventListener("input", renderList);
    $("new").addEventListener("click", () => newStrategy().catch((e) => toast(e.message, true)));
    $("saveas").addEventListener("click", () => saveAs().catch((e) => toast(e.message, true)));
    $("validate").addEventListener("click", () => check("validate", $("validate")));
    $("probe").addEventListener("click", () => check("probe", $("probe")));
    $("copy-cfg").addEventListener("click", async () => {
      const text = JSON.stringify(S.mcp ? S.mcp.config : {}, null, 2);
      try { await navigator.clipboard.writeText(text); toast("Config copied: paste it into Claude Desktop's claude_desktop_config.json"); }
      catch (e) { window.prompt("Copy the config:", text); }
    });
    $("restart").addEventListener("click", () => restart().catch((e) => toast(e.message, true)));
    $("restart2").addEventListener("click", () => restart().catch((e) => toast(e.message, true)));
    $("read-only").addEventListener("click", () => setTools({ read_only: true }));
    $("export").addEventListener("click", () => exportStrategy().catch(() => {}));
    document.addEventListener("mcp-status", (e) => renderMcp(e.detail));
    window.addEventListener("beforeunload", (e) => { if (S.dirty) { save(true); e.preventDefault(); } });
    try { await loadList(); renderMcp(await api.get("/api/mcp/status")); } catch (e) { toast(e.message, true); }
    setInterval(watchOutside, 3000);
    setInterval(() => S.cur && renderMeta(), 30000);
  });
})();
