/* Screen 5 · Runs */
(function () {
  "use strict";
  const { api, busy, toast, fmt } = STM;
  const $ = (id) => document.getElementById(id);
  let rows = [];
  let ms = null, mine = null;      // ms: selection (rows and checkboxes are one set); mine: ids of existing strategies

  async function load() {
    rows = (await api.get("/api/runs")).reverse();          // newest first
    try { mine = new Set((await api.get("/api/strategies")).map((s) => s.id)); } catch (e) { mine = null; }
    render();
  }

  function pctCell(v) {
    if (v === "" || v === null || v === undefined) return "–";
    const n = parseFloat(v);
    return (n < 0 ? "−" : "") + Math.abs(n).toFixed(1) + " %";
  }

  /* "us_stocks · 42 · CFD": the instrument shows as a small muted tag (Shares runs have none) */
  function tagged(market) {
    const m = /^(.*) · (CFD|FX)$/.exec(String(market));
    return m ? `${fmt.esc(m[1])}<span class="tag-mute" title="${m[2] === "FX" ? "Forex: spread and swap" : "CFD cost model"}">${m[2]}</span>` : fmt.esc(market);
  }

  function render() {
    const q = $("q").value.trim().toLowerCase();
    const shown = rows.filter((r) => !q || Object.values(r).some((v) => String(v).toLowerCase().includes(q)));
    const gone = (r) => mine && !r.strategy.includes("+") && !mine.has(r.strategy.split("@")[0]);   // strategy deleted since
    $("rows").innerHTML = shown.map((r) => `<tr data-id="${fmt.esc(r.run_id)}" tabindex="-1" aria-selected="false">
      <td><input type="checkbox" aria-label="Select ${fmt.esc(r.run_id)}" data-sel="${fmt.esc(r.run_id)}"></td>
      <td class="num" style="color:var(--muted)">${fmt.esc(r.run_id)}</td>
      <td style="font-weight:500${gone(r) ? ";color:var(--muted)" : ""}" title="${gone(r) ? "This strategy has been deleted." : fmt.esc(r.notes || "")}">${fmt.esc(r.strategy)}</td>
      <td>${tagged(r.market)}${r.used_ticks === "true" ? ` <span class="muted" style="font-size:11px" title="Replayed trade by trade on days with tick data">tick</span>` : ""}</td>
      <td class="num">${pctCell(r.cagr)}</td><td class="num">${pctCell(r.max_dd)}</td>
      <td class="num">${r.sharpe === "" ? "–" : parseFloat(r.sharpe).toFixed(2)}</td>
      <td class="num">${fmt.esc(r.trades)}</td>
      <td style="color:var(--muted)">${fmt.esc(r.verdict || "—")}</td>
      <td style="color:var(--accent)">${r.export_status ? "Exported" : ""}</td></tr>`).join("")
      || `<tr><td colspan="10" class="muted">${rows.length ? "No run matches the filter." : "No runs yet: run a backtest on the Backtest screen."}</td></tr>`;
    $("rows").querySelectorAll("tr[data-id]").forEach((tr) => tr.addEventListener("dblclick", () => openReport(tr.dataset.id)));
    ms.apply();                                              // hidden rows drop out of the selection
  }

  function onSelect(sel) {
    $("compare").textContent = `Compare ${sel.size} selected`;
    $("delete").hidden = !sel.size;
    $("delete").textContent = `Delete ${sel.size}`;
  }

  function firstSelected() { return ms.sel.size ? ms.ids()[0] : (rows[0] && rows[0].run_id); }

  /* ---------- delete ---------- */
  function deleteSelected() {
    const ids = ms.ids().sort().reverse();
    if (!ids.length) return;
    const n = ids.length, label = n === 1 ? "Delete run" : `Delete ${n} runs`;
    const exported = rows.filter((r) => ms.sel.has(r.run_id) && r.export_status).length;
    const list = ids.slice(0, 5).join(", ") + (n > 5 ? ` + ${n - 5} more` : "");
    const at = Math.max(0, Math.min(...ids.map((id) => rows.findIndex((r) => r.run_id === id))));
    STM.dialog({
      title: n === 1 ? `Delete run ${ids[0]}?` : `Delete ${n} runs?`,
      body: `${n === 1 ? "" : `<div class="dlg-names">${fmt.esc(list)}</div>`}<div>Their reports, trades and risk logs are deleted. This cannot be undone.</div>`
        + (exported ? `<div>${exported} ${exported === 1 ? "was" : "were"} exported; the files in exports\\runs are kept.</div>` : ""),
      confirmLabel: label,
      onConfirm: async () => {
        const r = await api.post("/api/runs/delete", { ids });
        if (!r.deleted.length && r.failed.length) throw new Error(r.failed[0].reason);
        return r;
      },
      onClosed: async (r) => {
        if (!r) { ms.focusRow(ids[0]); return; }
        if (r.failed.length) toast(`Deleted ${r.deleted.length} of ${n} runs. "${r.failed[0].id}" could not be deleted: ${r.failed[0].reason}.`, true);
        else toast(`Deleted ${n === 1 ? "1 run" : n + " runs"}`);
        await load();
        ms.set(r.failed.map((f) => f.id));
        const f = r.failed.length ? r.failed[0].id : (rows[Math.min(at, rows.length - 1)] || {}).run_id;
        if (f) { ms.setFocus(f); ms.focusRow(f); } else $("tbl").focus();
      },
    });
  }

  function openReport(id) {
    if (!id) return toast("No run selected", true);
    window.open(`/api/runs/${encodeURIComponent(id)}/report`, "_blank");
  }

  document.addEventListener("DOMContentLoaded", async () => {
    ms = STM.multiSelect({
      root: $("tbl"), rowSel: "tbody tr[data-id]", scroller: $("scr"), onChange: onSelect, onDelete: deleteSelected,
      menu: (ids) => (ids.length === 1 ? [{ label: "Open report", run: () => openReport(ids[0]) }] : [])
        .concat([{ label: ids.length > 1 ? `Delete ${ids.length} runs` : "Delete run", danger: true, run: deleteSelected }]),
    });
    $("tbl").tabIndex = -1;
    $("delete").addEventListener("click", deleteSelected);
    $("q").addEventListener("input", render);
    $("open").addEventListener("click", () => openReport(firstSelected()));
    $("export-log").addEventListener("click", () => busy($("export-log"), async () => {
      const r = await api.post("/api/runs/export-log", { filter: $("q").value.trim() });
      toast(`Run log exported to ${r.file}`);
    }));
    $("export-run").addEventListener("click", () => busy($("export-run"), async () => {
      const ids = ms.sel.size ? ms.ids() : [firstSelected()].filter(Boolean);
      if (!ids.length) throw new Error("No run selected");
      for (const id of ids) await api.post(`/api/runs/${encodeURIComponent(id)}/export`, {});
      toast(`Exported ${ids.length} run(s) to exports\\runs`);
      await load();
    }));
    $("compare").addEventListener("click", () => busy($("compare"), async () => {
      if (ms.sel.size < 2) throw new Error("Select at least two runs to compare");
      const r = await api.post("/api/runs/compare", { run_ids: ms.ids() });
      window.open(r.url, "_blank");
    }));
    try { await load(); } catch (e) { toast(e.message, true); }
  });
})();
