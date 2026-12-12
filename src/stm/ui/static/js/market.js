/* Screen 1 · Market */
(function () {
  "use strict";
  const { api, runJob, busy, toast, fmt, nav, seg } = STM;
  const $ = (id) => document.getElementById(id);
  let current = null;            // market summary
  const ORDER = ["bull", "range", "bear", "crash"];

  let presets = [];
  /* what the panel shows: tab, asset class, real / synthetic; the length slider decides the rest (docs/design-market-simplify.md) */
  const ST = Object.assign({ asset: "stocks", source: "real", tab: "build" }, nav.recall("market.state", {}));
  const isFx = () => ST.asset === "forex";
  const isReal = () => ST.source === "real";
  /* slider stops: d = sessions (Intraweek), h = hours (Intraday), y = years (Daily) */
  const STOCK_STOPS = [{ d: 1 }, { d: 2 }, { d: 3 }, { d: 4 }, { d: 5 }, { y: 1 / 12 }, { y: 0.25 }, { y: 0.5 }, { y: 1 }, { y: 2 }, { y: 3 }, { y: 5 }, { y: 10 }];
  const FX_STOPS = [1, 2, 4, 8, 12, 24].map((h) => ({ h }));
  const STOCK_DEFAULT = 12, FX_DEFAULT = 5;
  const stops = () => (isFx() ? FX_STOPS : STOCK_STOPS);
  const stop = () => stops()[parseInt($("len").value, 10)];
  const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
  function stopWords(t) {
    if (t.d) return [t.d === 5 ? "1 week" : plural(t.d, "day"), "Intraweek"];
    if (t.h) return [plural(t.h, "hour"), "Intraday"];
    return [t.y < 1 ? plural(Math.round(t.y * 12), "month") : plural(t.y, "year"), "Daily"];
  }
  const stopShort = (t) => (t.d ? `${t.d}d` : t.h ? `${t.h}h` : t.y < 1 ? `${Math.round(t.y * 12)}M` : `${t.y}Y`);
  const isIntraweek = () => !isFx() && !!stop().d;
  const sessions = () => stop().d || 1;
  const realPreset = () => presets.find((x) => x.kind === "real" && x.name === $("real-preset").value);
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
  const dparts = (d) => { const [y, m, dd] = d.split("-").map(Number); return { y, m, dd, wd: new Date(Date.UTC(y, m - 1, dd)).getUTCDay() }; };
  const dayLong = (d) => { const p = dparts(d); return `${DAYS[p.wd]} ${p.dd} ${MONTHS[p.m - 1]} ${p.y}`; };
  const dayShort = (d) => { const p = dparts(d); return `${p.dd} ${MONTHS[p.m - 1]} ${p.y}`; };
  const dayNoYear = (d) => { const p = dparts(d); return `${p.dd} ${MONTHS[p.m - 1]}`; };

  function saveState() { nav.remember("market.state", ST); }

  /* ---------- sub-tabs: Build | Data (roving tabindex; arrows move and activate) ---------- */
  function setTab(t, focus) {
    ST.tab = t; saveState();
    document.querySelectorAll('[role="tab"]').forEach((b) => {
      const on = b.dataset.v === t;
      b.classList.toggle("on", on); b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1;
      if (on && focus) b.focus();
    });
    $("pane-build").hidden = t !== "build"; $("pane-data").hidden = t !== "data";
    document.querySelector(".side").scrollTop = 0;
  }
  function wireTabs() {
    const tabs = [...document.querySelectorAll('[role="tab"]')];
    tabs.forEach((b, i) => {
      b.addEventListener("click", () => setTab(b.dataset.v));
      b.addEventListener("keydown", (e) => {
        const to = { ArrowRight: (i + 1) % tabs.length, ArrowLeft: (i + tabs.length - 1) % tabs.length, Home: 0, End: tabs.length - 1 }[e.key];
        if (to === undefined) return;
        e.preventDefault(); setTab(tabs[to].dataset.v, true);
      });
    });
  }

  function loadingState() {
    ["preset", "real-preset"].forEach((id) => { $(id).innerHTML = `<option>Loading</option>`; $(id).disabled = true; });
  }

  async function loadPresets() {
    try { presets = await api.get("/api/presets"); }
    catch (e) { ["preset", "real-preset"].forEach((id) => { $(id).innerHTML = ""; }); throw e; }
    fillPresets();
    $("preset").disabled = $("real-preset").disabled = false;
    panelState();
  }

  /* the pickers hold only what fits the asset class */
  function fillPresets() {
    const opt = (p, text) => `<option value="${fmt.esc(p.name)}" title="${fmt.esc(p.description)}">${fmt.esc(text)}</option>`;
    const status = (c) => (!c.first ? "not downloaded" : c.missing.length ? `partial ${c.symbols.length - c.missing.length}/${c.symbols.length}` : "downloaded");
    const keep = $("preset").value;
    const syn = presets.filter((p) => p.kind === "synthetic" && (isFx() ? p.session === "fx" : p.session !== "fx"));
    $("preset").innerHTML = syn.map((p) => opt(p, p.name + (p.builtin ? "" : " (custom)"))).join("");
    $("preset").value = syn.some((p) => p.name === keep) ? keep : isFx() ? "fx_majors" : "realistic";
    const reals = presets.filter((p) => p.kind === "real" && (isFx() ? p.class === "forex" : p.class !== "forex"));
    $("real-preset").innerHTML = reals.map((p) => opt(p, `${p.name} – ${isFx() ? "ticks per day" : status(p.coverage)}`)).join("");
  }

  /* the slider: stops of the asset class, text value, spelled-out aria-valuetext, three decorative stop labels */
  function drawSlider(reset) {
    const st = stops(), len = $("len");
    if (reset || len.max !== String(st.length - 1)) { len.max = st.length - 1; len.value = isFx() ? FX_DEFAULT : STOCK_DEFAULT; }
    const [w, type] = stopWords(stop());
    $("len-val").textContent = `${w} · ${type}`;
    len.setAttribute("aria-valuetext", `${w}, ${type}`);
    const at = (i) => (i / (st.length - 1)) * 100;
    const mk = (i, css, txt) => `<span style="position:absolute;${css}">${txt || stopShort(st[i])}</span>`;
    $("len-lbls").innerHTML = mk(0, "left:0", isFx() ? "" : "Intraweek") + (isFx() ? "" : mk(5, `left:${at(5)}%;transform:translateX(-50%)`, "Daily")) + mk(st.length - 1, "right:0");
  }

  /* one function decides which controls show (the per-state table in docs/design-market-simplify.md) */
  function panelState() {
    const real = isReal(), fx = isFx(), week = isIntraweek(), p = realPreset();
    seg_asset.set(ST.asset);
    seg_src.set(ST.source);
    drawSlider(false);
    $("real-box").hidden = !(real && p);
    $("day-box").hidden = !(real && (fx || week));
    $("day-lbl").textContent = fx ? "Day" : "End day";
    $("syn-box").hidden = real;
    $("f-syms").hidden = real;
    $("shock-box").hidden = real || fx || week;
    $("legend").hidden = $("strip-lbl").parentElement.parentElement.hidden = fx;
    $("regimes-card").hidden = fx;
    $("edit-box").hidden = fx;
    $("tick-quotes-row").hidden = fx;
    $("depth-line").hidden = !fx;
    $("fetch-data").hidden = fx;                        // forex bars come from the tick days
    $("data-note").hidden = real;
    if (fx && parseInt($("syms").value, 10) > 7) $("syms").value = 7;
    realInfo();
    dataInfo();
    drawDays();
    genState();
    savedFilter();
    $("chart").querySelector(".empty") && ($("chart").querySelector(".empty").textContent = "Generate a market or pick a saved one.");
  }

  const yearsHave = (c) => (c.first && c.last ? (Date.parse(c.last) - Date.parse(c.first)) / (365.25 * 864e5) : 0);

  /* Build tab: what the real market would be built from */
  function realInfo() {
    const p = realPreset(), hint = $("len-hint");
    hint.hidden = true;
    if (!p) { $("real-info").innerHTML = ""; return; }
    const total = p.symbols.filter((s) => s !== p.benchmark).length;
    if (isFx() || isIntraweek()) {
      const days = dayRows.find((r) => r.day === $("day").value);
      const have = days ? days.symbols : 0;
      $("real-info").innerHTML = statusCard(have >= total && total ? "Pass" : "Mute", $("day").value ? `${Math.min(have, total)} of ${total} downloaded` : "No day downloaded");
      return;
    }
    const c = p.coverage, n = c.symbols.length, k = n - c.missing.length;
    const need = stop().y, have = yearsHave(c);
    const short = !c.first || c.missing.length || have + 0.02 < need;
    $("real-info").innerHTML = statusCard(short ? "Mute" : "Pass", `${k} of ${n} downloaded`);
    if (c.first && !c.missing.length && have + 0.02 < need) {
      hint.textContent = `Only ${Math.max(Math.floor(have), 0) || "<1"}Y of data downloaded. Fetch more in Data.`; hint.hidden = false;
    }
  }

  function statusCard(dot, label) {
    return `<div class="status-line"><span class="st-dot ${dot}" role="img" aria-label="${label}"></span><span class="sub">${label}</span></div>`;
  }

  /* Data tab block 1: bar coverage + Fetch */
  function dataInfo() {
    const p = realPreset();
    $("edit-stocks").textContent = "Edit stocks";
    if (!p) { $("data-info").innerHTML = ""; return; }
    const c = p.coverage, n = c.symbols.length, k = n - c.missing.length;
    if (isFx()) {
      const last = dayRows.length ? dayShort(dayRows[0].day) : null;
      $("data-info").innerHTML = statusCard(last ? "Pass" : "Mute", `Bars: ${n} pairs, 1Min${last ? `, to ${last}` : ", from tick days"}`);
      return;
    }
    $("data-info").innerHTML = statusCard(c.first && !c.missing.length ? "Pass" : "Mute",
      c.first ? `Bars: ${k} symbols, ${c.first.slice(0, 4)} to ${dayShort(c.last)}` : "No bars downloaded");
  }

  function wireFetch() {
    const b = $("fetch-data"), bar = $("fetch-progress");
    b.addEventListener("click", () => busy(b, async () => {
      const p = realPreset();
      if (!p) return;
      try {
        if (p.coverage.missing.length) {
          bar.hidden = false;
          const res = await runJob("/api/data/fetch", { symbols: p.coverage.missing }, (j) => {
            bar.firstElementChild.style.width = (j.progress * 100).toFixed(0) + "%";
            bar.setAttribute("aria-valuenow", (j.progress * 100).toFixed(0));
            if (j.message) b.title = j.message;
          });
          if (res.failed.length) toast(`Fetched ${res.fetched.length} symbol(s); failed: ${res.failed.join(", ")}`, true);
          else toast(`Fetched ${res.fetched.length} symbol(s)`);
        } else toast("Bars are downloaded. Add tick days below.");
      } catch (e) { toast(e.message, true); }
      bar.hidden = true;
      await loadPresets();
    }));
  }

  /* ---------- Edit stocks: the user's list (benchmark is fixed) ---------- */
  let draft = [];
  function drawStocks() {
    $("stocks-list").innerHTML = draft.map((t) => `<div class="saved-row"><span class="name">${fmt.esc(t)}</span>
      <button class="linkbtn" type="button" data-rm="${fmt.esc(t)}" aria-label="Remove ${fmt.esc(t)}">Remove</button></div>`).join("");
    $("stocks-list").querySelectorAll("[data-rm]").forEach((b) => b.addEventListener("click", () => { draft = draft.filter((t) => t !== b.dataset.rm); drawStocks(); }));
  }
  async function editStocks() {
    try { draft = (await api.get("/api/data/stocks")).symbols.slice(); } catch (e) { return toast(e.message, true); }
    $("stock-err").textContent = ""; $("stock-new").value = "";
    drawStocks();
    $("stocks-edit").hidden = false;
  }
  async function addStock() {
    const t = $("stock-new").value.trim().toUpperCase();
    if (!t) return;
    if (draft.includes(t)) { $("stock-err").textContent = `${t} is already in the list.`; return; }
    await busy($("stock-add"), async () => {
      try {
        const r = await api.post("/api/data/stocks/check", { symbol: t });
        draft.push(r.symbol); $("stock-err").textContent = ""; $("stock-new").value = ""; drawStocks();
      } catch (e) { $("stock-err").textContent = e.message; }
    });
  }
  async function saveStocks() {
    try { await api.put("/api/data/stocks", { symbols: draft }); } catch (e) { $("stock-err").textContent = e.message; return; }
    $("stocks-edit").hidden = true;
    toast("Stock list saved");
    await loadPresets();
  }

  /* ---------- End day (real intraweek and forex): the days that are downloaded ---------- */
  let dayRows = [];
  async function loadDays() {
    const sel = $("day");
    sel.innerHTML = `<option>Loading days...</option>`; sel.disabled = true; $("day-empty").hidden = true;
    $("day-err").hidden = true; $("day-sub").textContent = "";
    try { dayRows = await api.get(`/api/data/fine?asset=${isFx() ? "forex" : "stocks"}`); }
    catch (e) { dayRows = []; sel.innerHTML = ""; $("day-err").hidden = false; genState(); return; }
    const p = realPreset();
    const need = p ? p.symbols.filter((s) => s !== p.benchmark).length : 0;
    dayRows = dayRows.filter((r) => r.symbols >= need);          // days every listed symbol has
    drawDays();
  }
  function drawDays() {
    const sel = $("day"), rows = dayRows;
    if (!$("day-err").hidden) return;
    $("day-empty").hidden = true;
    if (!rows.length) {
      sel.innerHTML = `<option value="">No days downloaded</option>`; sel.disabled = true;
      $("day-empty-txt").textContent = `Download ${isFx() ? "a day" : plural(sessions(), "day")} in Data to build this.`; $("day-empty").hidden = false;
    } else {
      const keep = sel.value || nav.recall("market.day", null);
      sel.innerHTML = rows.map((r) => `<option value="${fmt.esc(r.day)}">${dayLong(r.day)}</option>`).join("");
      sel.disabled = false;
      if (keep && rows.some((r) => r.day === keep)) sel.value = keep;
    }
    const miss = missingDays();
    $("day-sub").textContent = miss.length ? `Missing: ${miss.map(dayNoYear).join(", ")}. Download them in Data.` : "";
    realInfo(); genState();
  }
  /* the sessions of an intraweek market that are not downloaded (the server's session calendar) */
  function missingDays() {
    if (isFx() || !isReal() || !isIntraweek() || !$("day").value) return [];
    const have = new Set(dayRows.map((r) => r.day));
    const row = dayRows.find((r) => r.day === $("day").value);
    return ((row && row.sessions) || []).slice(-sessions()).filter((d) => !have.has(d));
  }

  /* ---------- Data tab: download a tick day (stocks: trades + optional quotes; forex: bid / ask ticks) ---------- */
  const gb = (mb) => (mb >= 1000 ? `${(mb / 1000).toFixed(mb >= 10000 ? 0 : 1)} GB` : `${Math.round(mb)} MB`);
  const listedSyms = () => {
    const p = realPreset();
    return p ? p.symbols.filter((s) => s !== p.benchmark) : [];
  };

  function tickEstimate() {
    const n = listedSyms().length;
    $("tick-kind").textContent = isFx() ? "Ticks" : "Ticks and quotes";
    $("tick-est").textContent = isFx() ? `About ${gb(n * 13)}: bid/ask ticks for ${n} pairs.`
      : $("tick-quotes").checked ? `About ${gb(n * 18)}: trades + NBBO quotes for ${n} stocks.` : `About ${n * 10}-${n * 30} MB: trades for ${n} stocks.`;
    $("tick-hint").textContent = isFx() ? "Tick replay is used only by intraday strategies."
      : "Tick replay is used only by intraday strategies. Fills use quotes when downloaded.";
    $("tick-dl").disabled = !n || !$("tick-day").value;
  }

  async function loadTicks() {
    const asset = isFx() ? "forex" : "stocks";
    let rows = [], opts = [];
    try { [rows, opts] = await Promise.all([api.get(`/api/data/fine?asset=${asset}`), api.get(`/api/data/fine/options?asset=${asset}`)]); }
    catch (e) { $("tick-list").innerHTML = ""; return; }
    $("tick-day").innerHTML = opts.length ? opts.map((d) => `<option value="${fmt.esc(d)}">${dayLong(d)}</option>`).join("") : `<option value="">Nothing to download</option>`;
    $("tick-day").disabled = !opts.length;
    $("tick-list").innerHTML = rows.length ? rows.map((r) =>
      `<div class="list-item"><span class="name">${dayShort(r.day)}</span><span class="meta">${r.symbols} symbols${r.quotes ? " · quotes" : ""}</span>
       <button class="linkbtn" type="button" data-del="${fmt.esc(r.day)}" aria-label="Delete ${dayShort(r.day)}">Delete</button></div>`).join("")
      : `<div class="empty">No tick days yet. Pick a day and download.</div>`;
    $("tick-del-all").hidden = !rows.length;
    $("tick-list").querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
      if (!window.confirm(`Delete tick data for ${dayShort(b.dataset.del)}? Bar data stays.`)) return;
      try { await api.del(`/api/data/fine?day=${encodeURIComponent(b.dataset.del)}&asset=${asset}`); } catch (e) { toast(e.message, true); }
      loadTicks(); loadDays();
    }));
    tickEstimate();
    if (isFx()) {
      try {
        const d = await api.get("/api/data/depth");
        $("depth-line").innerHTML = d.days
          ? `<span class="st-dot ${d.gap_days ? "Watch" : "Pass"}"></span><span title="Order book events from cTrader. Not used by backtests yet.">Depth collected: ${d.days} days${d.gap_days ? `, ${d.gap_days} with gaps` : ""}</span>`
          : `<span class="st-dot Mute"></span>Depth collector not run yet. <button class="linkbtn" type="button" id="depth-how" title="stm collect depth --source ctrader --symbols EURUSD">How</button>`;
      } catch (e) { $("depth-line").textContent = ""; }
    }
  }

  async function downloadTicks() {
    const syms = listedSyms(), day = $("tick-day").value;
    if (!syms.length || !day) return;
    const msg = $("tick-msg"), bar = $("tick-progress"), cancel = $("tick-cancel"), btn = $("tick-dl");
    let jobId = null;
    btn.disabled = true; bar.hidden = false; cancel.hidden = false; msg.style.color = ""; msg.removeAttribute("role"); msg.textContent = "Calculating...";
    cancel.onclick = () => { if (jobId) api.del(`/api/jobs/${jobId}`).catch(() => {}); };
    try {
      const res = await runJob("/api/data/fetch", { symbols: syms, fine: !isFx(), day, quotes: !isFx() && $("tick-quotes").checked }, (j) => {
        jobId = j.id;
        bar.firstElementChild.style.width = (j.progress * 100).toFixed(0) + "%";
        bar.setAttribute("aria-valuenow", (j.progress * 100).toFixed(0));
        msg.textContent = j.message || "";
      });
      if (res.failed && res.failed.length) {
        msg.style.color = "#f87171"; msg.setAttribute("role", "alert");
        msg.textContent = `Download failed for ${res.failed.length} symbol${res.failed.length === 1 ? "" : "s"}. Retry resumes where it stopped.`;
      } else { msg.textContent = `Downloaded ${dayShort(day)}.`; toast(`Downloaded ${dayShort(day)}.`); }
    } catch (e) {
      if (/cancel/i.test(e.message)) msg.textContent = "Cancelled. Finished symbols are kept.";
      else {
        msg.style.color = "#f87171"; msg.setAttribute("role", "alert");
        msg.textContent = /Alpaca keys|rejected/i.test(e.message) ? "Check APCA_API_KEY_ID / APCA_API_SECRET_KEY" : /CTRADER/.test(e.message) ? e.message : `Download failed (${e.message}). Retry resumes where it stopped.`;
      }
    } finally { bar.hidden = true; cancel.hidden = true; btn.disabled = false; loadTicks(); loadDays(); }
  }

  function genState() {
    const real = isReal(), p = realPreset();
    let why = "";
    if (real && (isFx() || isIntraweek())) {
      if (!$("day").value) why = "Download the missing days first.";
      else if (missingDays().length) why = `Missing: ${missingDays().map(dayNoYear).join(", ")}. Download them in Data.`;
    } else if (real) {
      const c = p && p.coverage;
      if (!c || !c.first || c.missing.length) why = "Fetch the missing data first.";
      else if (yearsHave(c) + 0.02 < stop().y) why = "Fetch more data first.";
    }
    $("gen").disabled = !!why;
    $("gen").title = why;
    $("gen").textContent = real ? "Build market" : "Generate market";
  }

  /* ---------- saved markets: filter by asset class only ---------- */
  let savedAll = [];
  function lengthText(m) {
    if (m.mode === "intraday") return m.hours ? `${+m.hours}h` : plural(m.n_days || 1, "day");
    const y = Number(m.years);
    return y < 1 ? `${Math.round(y * 12)}M` : `${+y.toFixed(1)}Y`;
  }
  function metaText(m) {
    const src = m.kind === "real" ? "Real" : "Synthetic";
    return `${src} · ${lengthText(m)}${m.kind === "real" && m.mode === "intraday" && m.day ? ` · ${dayShort(m.day)}` : ""}`;
  }
  function savedFilter() {
    const rows = savedAll.filter((m) => m.asset === ST.asset);
    $("saved").innerHTML = rows.length ? rows.map((m) => m.unsupported
      ? `<span class="saved-row" aria-disabled="true" style="opacity:.45;cursor:default" title="${m.kind === "hybrid" ? "Built with a removed feature (hybrid). Rebuild it." : "Built before forex support was removed. Rebuild it."}"><span class="name">${fmt.esc(m.label)}</span><span class="num muted">Unsupported</span></span>`
      : `<a class="saved-row${current && current.id === m.id ? " active" : ""}" data-id="${fmt.esc(m.id)}" title="${fmt.esc(m.id)}">
         <span class="name">${fmt.esc(m.label)}</span><span class="num muted">${fmt.esc(metaText(m))}</span></a>`).join("")
      : `<div class="empty">No saved ${isFx() ? "Forex" : "Stocks"} markets. Build one above.</div>`;
    $("saved").querySelectorAll("[data-id]").forEach((a) => a.addEventListener("click", () => openMarket(a.dataset.id)));
  }

  async function loadSaved(selectId) {
    try { savedAll = await api.get("/api/markets"); }
    catch (e) {
      $("saved").innerHTML = `<div class="empty">Could not load saved markets. <button class="linkbtn" type="button" id="saved-retry">Retry</button></div>`;
      $("saved-retry").addEventListener("click", () => loadSaved(selectId));
      return;
    }
    const want = selectId || nav.param("market") || nav.recall("market", null);
    const target = savedAll.find((m) => m.id === want);
    if (target && !target.unsupported && target.asset !== ST.asset) {
      ST.asset = target.asset; ST.source = target.kind === "real" ? "real" : "synthetic";   // the switches follow the market that is opened
      saveState(); fillPresets(); drawSlider(true); panelState(); loadDays(); loadTicks();
    } else savedFilter();
    const inAsset = savedAll.filter((m) => m.asset === ST.asset && !m.unsupported);
    const pick = (target && !target.unsupported ? target : null) || inAsset[0];
    if (pick && (!current || current.id !== pick.id)) await openMarket(pick.id);
  }

  async function openMarket(id) {
    current = await api.get(`/api/markets/${encodeURIComponent(id)}`);
    nav.remember("market", id);
    $("use").href = `/backtest?market=${encodeURIComponent(id)}`;
    const fx = current.asset === "forex";
    const syms = [...current.symbols].sort((a, b) => (b === "INDEX") - (a === "INDEX"));   // INDEX first
    const asked = nav.param("symbol");
    const prefer = asked && syms.includes(asked) ? asked : syms.includes("INDEX") ? "INDEX" : syms[0];
    $("sym").innerHTML = syms.map((s) => `<option${s === prefer ? " selected" : ""}>${s}</option>`).join("");
    const sp = current.spec;
    $("mkt-sub").textContent = current.mode === "intraday"
      ? `${sp.preset} · ${current.day ? dayShort(current.day) : `seed ${sp.seed}`} · ${sp.symbols} sym · ${current.hours ? `${current.hours}h` : plural(current.n_days || 1, "day")} · ${current.timeframe}`
      : `${sp.preset} · seed ${sp.seed} · ${sp.symbols} sym · ${sp.years}y · ${current.timeframe}`;
    document.querySelectorAll("#saved [data-id]").forEach((a) => a.classList.toggle("active", a.dataset.id === id));
    rangeButtons();
    $("legend").hidden = fx;
    $("strip-lbl").parentElement.parentElement.hidden = fx;
    $("regimes-card").hidden = fx;
    renderRegimes();
    await showSymbol(prefer);
  }

  const TF_MIN = { "1Hour": 60, "15Min": 15, "5Min": 5, "1Min": 1 };
  /* intraday markets: All 1D 3H 1H 15m 5m (1D only with several sessions); daily: 1M ... All */
  function rangeButtons() {
    const intra = current && current.mode === "intraday";
    document.querySelectorAll(".zbtn[data-days]").forEach((b) => { b.hidden = b.id === "r-1d" ? !(intra && current.n_days > 1) : intra; });
    document.querySelectorAll(".zbtn[data-hours]").forEach((b) => { b.hidden = !intra; });
  }

  /* ---------- zoomable chart: candles follow the visible range (monthly ... daily ... native bars) ---------- */
  const SIZE = { "1Min": "1-minute", "5Min": "5-minute", "10Min": "10-minute", "15Min": "15-minute", "30Min": "30-minute",
                 "1Hour": "Hourly", "1Day": "Daily",
                 "1Week": "Weekly", "1Month": "Monthly", "1Quarter": "Quarterly", "1Year": "Yearly" };
  const minBars = () => (Z.win && Z.win.timeframe === "1Min" ? 5 : 20);   // 5m must fit on 1-minute bars
  const Z = { sym: null, mid: null, win: null, geo: null, seq: 0, timer: null, drag: null, ma: nav.recall("market.ma", true),
             size: "auto" };
  const MAX_CANDLES = 260;

  async function loadWindow(start, end) {
    if (!current || !Z.sym) return null;
    const seq = ++Z.seq;
    const range = start === undefined ? "" : `&start=${start}&end=${end}`;
    const size = Z.size !== "auto" ? `&size=${Z.size}` : "";
    const ch = await api.get(`/api/markets/${encodeURIComponent(current.id)}/chart?symbol=${encodeURIComponent(Z.sym)}&max=${MAX_CANDLES}${range}${size}`);
    if (seq !== Z.seq) return null;            // a newer zoom / pan already asked
    Z.win = ch;
    drawChart();
    return ch;
  }

  const maName = (i, k) => (i ? `MA ${i[k]}${i.unit === "d" ? "d" : " bars"}` : "MA");

  function drawChart() {
    const w = Z.win;
    if (!w) return;
    $("ma-fast").textContent = maName(w.ma_info, "fast");
    $("ma-slow").textContent = maName(w.ma_info, "slow");
    hideHover();                               // the candle under the mouse changed
    Z.geo = SVGCharts.candlesZoom($("chart"), w, { ma: Z.ma });
    const lbl = Z.sym === "INDEX" ? "Index regime" : `${Z.sym} regime`;   // the strip follows the selected symbol
    $("strip-lbl").textContent = lbl;
    SVGCharts.regimeStrip($("strip"), w.regimes || [], { label: `${lbl} strip` });
    const all = w.start === 0 && w.end === w.bars;
    const stepped = Z.size !== "auto" && w.size !== Z.size ? ` (${SIZE[Z.size] || Z.size}: zoom in)` : "";
    $("zoom-info").textContent = `${SIZE[w.size] || w.size} candles${stepped} · ${w.first} – ${w.last}${all ? " · scroll to zoom" : " · double-click for all"}`;
    const can = new Set((w.sizes || []).map((x) => x.size));
    document.querySelectorAll(".zbtn[data-size]").forEach((b) => {
      const sz = b.dataset.size;
      b.disabled = sz !== "auto" && !can.has(sz);
      b.title = b.disabled ? `This market has ${w.timeframe} bars; generate a market of 1 year or less with finer bars` : (sz === "auto" ? "The finest size that fits the visible range" : "");
      b.classList.toggle("on", sz === Z.size);
    });
    const days = (w.end - w.start) / Math.max(w.bars_per_day, 1e-9);
    document.querySelectorAll(".zbtn[data-days]").forEach((b) => {
      const d = Number(b.dataset.days);
      b.classList.toggle("on", d === 0 ? all : !all && Math.abs(days - d) <= Math.max(2, d * 0.03));
    });
    const hrs = (w.end - w.start) * (TF_MIN[w.timeframe] || 5) / 60;       // one session: hours in view
    document.querySelectorAll(".zbtn[data-hours]").forEach((b) => {
      const h = Number(b.dataset.hours);
      b.classList.toggle("on", !h || b.dataset.hours === "all" ? all : !all && Math.abs(hrs - h) <= Math.max(0.1, h * 0.05));
    });
  }

  function setView(start, end, now) {
    const w = Z.win;
    if (!w) return;
    const n = w.bars;
    const span = Math.max(Math.min(Math.round(end - start), n), Math.min(minBars(), n));
    start = Math.round(Math.max(0, Math.min(start, n - span)));
    if (start === w.start && start + span === w.end) return;
    Z.target = [start, start + span];
    clearTimeout(Z.timer);
    Z.timer = setTimeout(() => loadWindow(start, start + span).catch((e) => toast(e.message, true)), now ? 0 : 60);
  }

  function current_view() {
    const w = Z.win;
    return Z.target && Z.timer && Z.target[0] !== undefined ? Z.target : [w.start, w.end];
  }

  function zoomAt(frac, factor) {
    const w = Z.win;
    if (!w) return;
    const [s, e] = current_view();
    const span = e - s, anchor = s + frac * span;
    const ns = Math.max(minBars(), Math.min(w.bars, Math.round(span * factor)));
    setView(anchor - frac * ns, anchor - frac * ns + ns);
  }

  function showRange(days) {
    const w = Z.win;
    if (!w) return;
    if (!days) return setView(0, w.bars, true);
    const span = Math.round(days * w.bars_per_day);
    const e = current_view()[1];
    setView(e - span, e, true);
  }

  function showHours(h) {
    const w = Z.win;
    if (!w) return;
    if (h === "all" || h === "0") return setView(0, w.bars, true);
    const span = Math.max(1, Math.round(Number(h) * 60 / (TF_MIN[w.timeframe] || 5)));
    const e = current_view()[1];
    setView(e - span, e, true);
  }

  function pickSize(size) {
    /* a chosen candle size: zoom in (around the middle of the view) until it fits; it steps up by itself
       when zooming out past what fits */
    Z.size = size;
    const w = Z.win;
    if (!w) return;
    const info = (w.sizes || []).find((x) => x.size === size);
    const [s, e] = current_view();
    if (info && (e - s) / info.bars > MAX_CANDLES) {
      const span = Math.max(minBars(), Math.floor(MAX_CANDLES * info.bars));
      const mid = (s + e) / 2;
      setView(mid - span / 2, mid + span / 2, true);
    } else {
      clearTimeout(Z.timer);
      loadWindow(s, e).catch((err) => toast(err.message, true));
    }
  }

  function fracOf(e) {
    const r = $("chart").getBoundingClientRect();
    return Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
  }

  function hideHover() { $("chart-tip").hidden = true; $("chart-cross").hidden = true; }

  function hover(e) {
    const tip = $("chart-tip"), cross = $("chart-cross");
    const g = Z.geo;
    if (!g || Z.drag) return hideHover();
    const bar = g.start + fracOf(e) * g.span;
    const c = g.candles.find((d) => bar >= d.a && bar < d.b) || g.candles[g.candles.length - 1];
    const ch = $("chart"), cardW = ch.closest(".card").offsetWidth; // layout px: the frame is CSS-scaled
    const x = ch.offsetLeft + g.X((c.a + c.b) / 2) / 1000 * ch.offsetWidth;
    cross.style.left = x + "px"; cross.style.top = ch.offsetTop + "px"; cross.style.height = ch.offsetHeight + "px";
    const sq = (k) => `<span class="sq" style="background:${SVGCharts.REGIME[k] || "#3f3f46"}"></span>`;
    const f = (v) => (v === null || v === undefined ? "–" : Number(v).toFixed(2));
    const chg = c.o ? (c.c / c.o - 1) * 100 : 0;
    const bars = c.b - c.a > 1 ? ` <span class="muted">(${c.b - c.a} bars)</span>` : "";
    const ma = Z.ma ? ` · ${maName(Z.win.ma_info, "fast")} ${f(c.ma_fast)} · ${maName(Z.win.ma_info, "slow")} ${f(c.ma_slow)}` : "";
    tip.innerHTML = `<b>${fmt.esc(c.t)}</b>${bars}<br>`
      + `O ${f(c.o)} · H ${f(c.h)} · L ${f(c.l)} · C ${f(c.c)} <span class="${chg >= 0 ? "pos" : "neg"}">${chg >= 0 ? "+" : ""}${chg.toFixed(1)} %</span><br>`
      + `${c.g ? sq(c.g) + " " + c.g[0].toUpperCase() + c.g.slice(1) : ""}${ma}`;
    tip.hidden = false; cross.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = Math.min(Math.max(8, x + 12), cardW - tw - 8) + "px";
    tip.style.top = (ch.offsetTop + 8) + "px";
  }

  function wireChart() {
    const ch = $("chart");
    ch.addEventListener("wheel", (e) => {
      if (!Z.win) return;
      e.preventDefault();
      zoomAt(fracOf(e), e.deltaY > 0 ? 1.25 : 0.8);
    }, { passive: false });
    ch.addEventListener("mousedown", (e) => {
      if (!Z.win || e.button !== 0) return;
      const [s, en] = current_view();
      Z.drag = { x: e.clientX, start: s, end: en, w: ch.getBoundingClientRect().width };
      ch.classList.add("dragging");
      hideHover();
    });
    window.addEventListener("mousemove", (e) => {
      if (!Z.drag) return;
      const d = Z.drag, span = d.end - d.start;
      const shift = -Math.round((e.clientX - d.x) / d.w * span);
      setView(d.start + shift, d.end + shift);
    });
    window.addEventListener("mouseup", () => { if (Z.drag) { Z.drag = null; ch.classList.remove("dragging"); } });
    ch.addEventListener("mousemove", hover);
    ch.addEventListener("mouseleave", hideHover);
    ch.addEventListener("dblclick", () => showRange(0));
    document.querySelectorAll(".zbtn[data-days]").forEach((b) => b.addEventListener("click", () => showRange(Number(b.dataset.days))));
    document.querySelectorAll(".zbtn[data-hours]").forEach((b) => b.addEventListener("click", () => showHours(b.dataset.hours)));
    document.querySelectorAll(".zbtn[data-size]").forEach((b) => b.addEventListener("click", () => pickSize(b.dataset.size)));
    $("zoom-in").addEventListener("click", () => zoomAt(1, 0.5));
    $("zoom-out").addEventListener("click", () => zoomAt(1, 2));
    $("show-ma").checked = Z.ma;
    $("show-ma").addEventListener("change", (e) => { Z.ma = e.target.checked; nav.remember("market.ma", Z.ma); drawChart(); });
  }

  async function showSymbol(sym) {
    if (!current) return;
    $("sym-title").textContent = sym;
    // another symbol of the same market keeps the visible window
    const keep = Z.win && Z.mid === current.id ? [Z.win.start, Z.win.end] : null;
    Z.sym = sym;
    Z.mid = current.id;
    Z.target = null;
    const ch = keep ? await loadWindow(keep[0], keep[1]) : await loadWindow();
    renderChecks(sym);
    if (ch) renderRegimes(ch.summary || {});
  }

  function renderChecks(sym) {
    const checks = (current.realism || {})[sym] || [];
    $("checks").innerHTML = checks.map((c) => {
      const v = c.value === null ? "–" : c.key === "annual_vol" ? (c.value * 100).toFixed(1) + " %" : Number(c.value).toFixed(2);
      const tip = (c.hint || "") + (c.note ? " " + c.note : "");
      return `<tr><td data-tip="${fmt.esc(tip)}">${fmt.esc(c.name)}</td><td class="num">${v}</td><td class="num" style="color:var(--muted)">${fmt.esc(c.target)}</td>
              <td class="${c.status === "N/A" ? "na" : c.status}">${c.status}</td></tr>`;
    }).join("");
  }

  function renderRegimes(rg) {
    /* true regimes of the selected symbol (what its price did; see docs/knowledge.md section 7) */
    rg = rg || {};
    const name = (k) => k[0].toUpperCase() + k.slice(1);
    const short = !!rg.too_short;
    $("strip").hidden = $("strip-lbl").hidden = short;            // too short: no strip (like forex)
    $("regimes-title").dataset.tip = short || !rg.windows ? "" : `Labelled with MA ${rg.windows.fast}/${rg.windows.slow} days, scaled to ${rg.days} trading days of history.`;
    const rows = short ? [] : ORDER.filter((k) => rg[k] && rg[k].episodes);
    const sw = (k) => `<span class="sq" style="background:${SVGCharts.REGIME[k]}"></span> `;
    $("regimes").innerHTML = rows.map((k) => `<tr><td>${sw(k)}${name(k)}</td>
      <td class="num">${Math.round(rg[k].share * 100)} %</td><td class="num">${rg[k].episodes}</td>
      <td class="num">${Math.round(rg[k].mean_len_days)} days</td></tr>`).join("")
      || `<tr><td colspan="4" class="sub">${short ? `Too short for regimes: needs 60+ trading days (has ${rg.days}).` : "No regimes."}</td></tr>`;
    const p = current.personality || {};
    const sh = current.shocks || {};
    const bits = [];
    if (p.vol_level) bits.push(`character: volatility ×${p.vol_level.toFixed(2)}`);
    if (p.bull) bits.push(`bull drift ${fmt.pct(p.bull.drift * 100, 0)}`);
    if (sh.halts || sh.crunch_days) bits.push(`${sh.halts || 0} halts · ${sh.crunch_days || 0} thin-liquidity days`);
    $("character").textContent = bits.join(" · ");
  }


  async function generate() {
    const real = isReal(), fx = isFx(), t = stop();
    const body = { preset: real ? $("real-preset").value : $("preset").value, symbols: parseInt($("syms").value, 10),
                   seed: Math.floor(Math.random() * 2 ** 31), years: t.y || 1, options: {}, shocks: [] };
    if (fx) body.hours = t.h;
    else if (t.d) body.days = t.d;
    else if (!real) { body.options = $("rnd-shocks").checked ? {} : { shocks: false }; }
    if (real && (fx || t.d)) { body.day = $("day").value; nav.remember("market.day", body.day); }
    const bar = $("gen-progress"), err = $("gen-err");
    err.hidden = true;
    bar.hidden = false;
    $("gen").textContent = "Building...";
    await busy($("gen"), async () => {
      try {
        const res = await runJob("/api/markets", body, (j) => { bar.firstElementChild.style.width = (j.progress * 100) + "%"; });
        toast("Market built.");
        current = null;
        await loadSaved(res.market_id);
      } catch (e) {
        err.textContent = `Could not build: ${e.message}.`; err.hidden = false;
        toast(`Could not build: ${e.message}.`, true);
        throw e;
      }
    }).catch(() => {}).finally(() => { bar.hidden = true; bar.firstElementChild.style.width = "0"; genState(); });
  }

  async function exportCsv() {
    if (!current) return toast("No market selected", true);
    await busy($("export"), async () => {
      const r = await api.post(`/api/markets/${encodeURIComponent(current.id)}/export`, {});
      toast(`Exported ${r.files.length} CSV file(s) to ${r.folder}`);
    });
  }

  let seg_asset, seg_src;
  function onAsset() {
    saveState();
    fillPresets();
    $("syms").value = isFx() ? 7 : 10;
    drawSlider(true);
    $("gen-err").hidden = true;
    panelState();
    loadDays(); loadTicks();
  }

  document.addEventListener("DOMContentLoaded", async () => {
    seg_asset = seg($("seg-asset"), (v) => { if (v !== ST.asset) { ST.asset = v; onAsset(); } });
    seg_src = seg($("seg-src"), (v) => { ST.source = v; saveState(); panelState(); });
    wireTabs();
    setTab(ST.tab === "data" ? "data" : "build");
    $("len").addEventListener("input", () => { drawSlider(false); realInfo(); drawDays(); genState(); });
    $("gen").addEventListener("click", generate);
    $("export").addEventListener("click", exportCsv);
    $("sym").addEventListener("change", (e) => showSymbol(e.target.value));
    $("day-go").addEventListener("click", () => { setTab("data", true); $("tick-day").focus({ preventScroll: true }); });
    $("real-preset").addEventListener("change", () => { panelState(); loadDays(); loadTicks(); });
    $("day").addEventListener("change", () => { nav.remember("market.day", $("day").value); drawDays(); });
    $("day-retry").addEventListener("click", loadDays);
    $("tick-day").addEventListener("change", tickEstimate);
    $("tick-quotes").addEventListener("change", tickEstimate);
    $("edit-stocks").addEventListener("click", editStocks);
    $("stock-add").addEventListener("click", addStock);
    $("stock-new").addEventListener("keydown", (e) => { if (e.key === "Enter") addStock(); });
    $("stock-save").addEventListener("click", saveStocks);
    $("stock-cancel").addEventListener("click", () => { $("stocks-edit").hidden = true; });
    $("tick-dl").addEventListener("click", downloadTicks);
    $("tick-del-all").addEventListener("click", async () => {
      if (!window.confirm("Delete all tick data? Bar data stays.")) return;
      try { await api.del(`/api/data/fine?asset=${isFx() ? "forex" : "stocks"}`); } catch (e) { toast(e.message, true); }
      loadTicks(); loadDays();
    });
    $("depth-line").addEventListener("click", (e) => { if (e.target.id === "depth-how") toast("Run in a terminal: stm collect depth --source ctrader --symbols EURUSD"); });
    wireFetch();
    loadingState();
    seg_asset.set(ST.asset); seg_src.set(ST.source);
    drawSlider(true);
    wireChart();
    try { await loadPresets(); await Promise.all([loadDays(), loadTicks()]); await loadSaved(); } catch (e) { toast(e.message, true); }
  });
})();
