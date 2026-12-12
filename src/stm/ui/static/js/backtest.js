/* Screen 3 · Backtest */
(function () {
  "use strict";
  const { api, runJob, busy, toast, fmt, nav } = STM;
  const $ = (id) => document.getElementById(id);
  const S = { spec: null, presets: [], baseValues: {}, profile: null, last: null, pinned: null, runToken: 0, timer: null,
              instr: nav.recall("instrument", "shares"), mkt: null, fineDays: 0 };
  let segInstr;
  const forex = () => !!S.mkt && S.mkt.asset === "forex";
  const instrument = () => (forex() ? "fx" : S.instr);
  const EXIT = { stop: "Stop", target: "Target", trail: "Trail", exit_signal: "Exit signal", end_of_data: "End of data" };

  /* ---------- loading ---------- */
  async function loadMarkets() {
    const ms = await api.get("/api/markets");
    const want = nav.param("market") || nav.recall("market", null);
    $("mkt").innerHTML = ms.filter((m) => !m.unsupported).map((m) => `<option value="${fmt.esc(m.id)}">${fmt.esc(m.label)} · ${m.symbols} sym · ${m.mode === "intraday" ? (m.n_days > 1 ? m.n_days + " sessions" : "1 session") : m.years + "y"}${m.timeframe !== "1Day" ? " · " + m.timeframe : ""}</option>`).join("")
      || `<option value="">(no markets: generate one on the Market screen)</option>`;
    if (want && ms.some((m) => m.id === want)) $("mkt").value = want;
  }

  async function loadStrategies() {
    const ss = await api.get("/api/strategies");
    const mine = ss.filter((s) => s.source === "mine"), lib = ss.filter((s) => s.source === "library");
    const opt = (s) => `<option value="${fmt.esc(s.id)}">${fmt.esc(s.id)}</option>`;
    $("strat").innerHTML = (mine.length ? `<optgroup label="Mine">${mine.map(opt).join("")}</optgroup>` : "") +
      `<optgroup label="Library">${lib.map(opt).join("")}</optgroup>`;
    const want = (nav.param("strategy") || nav.recall("strategy", null) || "").split("@")[0];
    if (want && ss.some((s) => s.id === want)) $("strat").value = want;
  }

  async function loadProfiles() {
    const ps = await api.get("/api/risk/profiles");
    $("rprof").innerHTML = ps.map((p) => `<option value="${fmt.esc(p.name)}">${fmt.esc(p.name)} @${fmt.esc(p.version)}</option>`).join("");
    const want = nav.param("profile") || nav.recall("profile", "Normal");
    if (ps.some((p) => p.name === want)) $("rprof").value = want;
  }

  async function onStrategy() {
    const id = $("strat").value;
    nav.remember("strategy", id);
    const d = await api.get(`/api/strategies/${encodeURIComponent(id)}`);
    S.spec = d;
    S.baseValues = Object.assign({}, d.values);
    S.presets = await api.get(`/api/strategies/${encodeURIComponent(id)}/presets`);
    $("pre").innerHTML = `<option value="">defaults</option>` + S.presets.map((p) => `<option value="${fmt.esc(p.label)}">@${fmt.esc(p.label)}</option>`).join("");
    const wantPreset = (nav.param("strategy") || "").split("@")[1];
    if (wantPreset && S.presets.some((p) => p.label === wantPreset)) $("pre").value = wantPreset;
    $("params-title").textContent = `Parameters · ${id}`;
    renderParams(currentPresetValues());
    tickRules();
  }

  /* ---------- instrument: Shares | CFD (forex markets always use spread and swap) ---------- */
  const baseComm = () => (instrument() === "cfd" && S.profile.cfd ? S.profile.cfd.commission_pct : S.profile.rules.commission.pct);

  function instrState() {
    const fx = forex();
    segInstr.set(fx ? "shares" : S.instr);
    document.querySelectorAll("#instr [role=radio]").forEach((b) => { b.disabled = fx; });
    $("instr").title = fx ? "Forex always uses spread and swap." : "";
    $("instr-sub").textContent = fx ? "Forex: spread and swap per night. Lots in pips." : S.instr === "cfd" ? "Spread, optional commission, overnight financing, margin." : "Commission per trade; full cash needed.";
    $("cfd-link").hidden = fx || S.instr !== "cfd";
    $("comm").disabled = fx;
    $("comm").title = fx ? "Forex commission is per lot: Risk management, FX costs" : "";
    if (S.profile) { $("comm").value = baseComm(); costLabels(); }
  }

  async function onMarket() {
    nav.remember("market", $("mkt").value);
    S.mkt = null;
    if ($("mkt").value) { try { S.mkt = await api.get(`/api/markets/${encodeURIComponent($("mkt").value)}`); } catch (e) { /* none */ } }
    instrState();
    tickRules();
  }

  /* tick UI only for intraday strategies on intraday markets (or markets covered by downloaded ticks) */
  function tickRules() {
    if (!S.spec) return;
    const needs = !!S.spec.needs_intraday, m = S.mkt;
    const realUs = !!m && (m.real_sources || []).includes("alpaca");
    const hasTicks = !!m && (m.intraday || (realUs && S.fineDays > 0));
    const ui = needs && hasTicks;
    $("ft-open").hidden = !ui;
    $("dmode-box").hidden = !$("intrabar").checked || !ui;
    const why = needs && m && !m.intraday ? (realUs && S.fineDays > 0 ? "" : "Needs an intraday market.")
      : !needs && hasTicks ? "Ticks are not used: this strategy is not intraday." : "";
    $("tick-reason").textContent = why;
    $("tick-reason").hidden = !why;
  }

  function currentPresetValues() {
    const label = $("pre").value;
    const p = S.presets.find((x) => x.label === label);
    return Object.assign({}, S.baseValues, p ? p.values : {});
  }

  /* ---------- parameter controls, built from the spec ---------- */
  function renderParams(values) {
    const box = $("params");
    box.innerHTML = "";
    (S.spec.params || []).forEach((p) => {
      const v = values[p.name] !== undefined ? values[p.name] : p.default;
      const id = "p_" + p.name;
      const wrap = document.createElement("div");
      if (p.type === "bool") {
        wrap.innerHTML = `<label class="chk" for="${id}"><input id="${id}" data-param="${p.name}" type="checkbox"${v ? " checked" : ""}>${fmt.esc(p.label || p.name)}</label>`;
      } else if (p.type === "choice") {
        wrap.innerHTML = `<label class="lbl" for="${id}">${fmt.esc(p.label || p.name)}</label><select id="${id}" data-param="${p.name}" class="fld">` +
          p.options.map((o) => `<option${String(o) === String(v) ? " selected" : ""}>${fmt.esc(o)}</option>`).join("") + `</select>`;
      } else {
        const step = p.step || (p.type === "int" ? 1 : niceStep(p.min, p.max));
        const min = p.min !== null && p.min !== undefined ? p.min : 0;
        const max = p.max !== null && p.max !== undefined ? p.max : Math.max(1, v * 3);
        wrap.innerHTML = `<div class="ctl-head"><label class="lbl" for="${id}">${fmt.esc(p.label || p.name)}</label><span class="num val" id="${id}_v"></span></div>
          <input id="${id}" data-param="${p.name}" data-type="${p.type}" type="range" class="rng" min="${min}" max="${max}" step="${step}" value="${v}">`;
      }
      wrap.title = p.help || fallbackHelp(p);
      box.appendChild(wrap);
    });
    box.querySelectorAll("[data-param]").forEach((el) => {
      showVal(el);
      el.addEventListener("input", () => { showVal(el); markModified(); scheduleLive(); });
      el.addEventListener("change", () => { markModified(); scheduleLive(); });
    });
    markModified();
  }

  /* no help from the strategy: say so, so the missing text is not mistaken for a real hint */
  function fallbackHelp(p) {
    const d = p.type === "bool" ? (p.default ? "on" : "off") : p.default;
    const kind = { bool: "Yes/No", int: "Whole number", float: "Number" }[p.type];
    const what = !kind ? `One of ${(p.options || []).join(", ")}`
      : kind + (p.type !== "bool" && p.min != null && p.max != null ? ` ${p.min} to ${p.max}` : "");
    return `No description from the strategy. ${what} · default ${d}.`;
  }

  function niceStep(min, max) {
    const span = (max || 1) - (min || 0);
    return span <= 1 ? 0.01 : span <= 10 ? 0.05 : span <= 100 ? 0.5 : 1;
  }

  function showVal(el) {
    if (el.type !== "range") return;
    const out = document.getElementById(el.id + "_v");
    if (out) out.textContent = el.dataset.type === "int" ? String(parseInt(el.value, 10)) : trimNum(parseFloat(el.value));
  }
  function trimNum(x) { return Math.abs(x) >= 10 ? x.toFixed(1) : x.toFixed(2).replace(/0$/, ""); }

  function paramValues() {
    const out = {};
    $("params").querySelectorAll("[data-param]").forEach((el) => {
      const k = el.dataset.param;
      if (el.type === "checkbox") out[k] = el.checked;
      else if (el.tagName === "SELECT") out[k] = el.value;
      else out[k] = el.dataset.type === "int" ? parseInt(el.value, 10) : parseFloat(el.value);
    });
    return out;
  }

  function markModified() {
    const want = currentPresetValues(), now = paramValues();
    const mod = Object.keys(now).some((k) => want[k] !== undefined && String(want[k]) !== String(now[k]) &&
      !(typeof now[k] === "number" && Math.abs(now[k] - Number(want[k])) < 1e-9));
    $("pre-mod").hidden = !mod;
  }

  /* ---------- costs & sizing (per-run overrides of the profile) ---------- */
  async function onProfile() {
    nav.remember("profile", $("rprof").value);
    S.profile = await api.get(`/api/risk/profiles/${encodeURIComponent($("rprof").value)}`);
    const r = S.profile.rules;
    $("sizing").value = r.sizing_method.method;
    $("risk").value = r.risk_per_trade.pct;
    $("comm").value = baseComm();
    $("slip").value = r.slippage.bps;
    costLabels();
  }

  function overrides() {
    if (!S.profile) return {};
    const r = S.profile.rules, o = {};
    if ($("sizing").value !== r.sizing_method.method) o.sizing_method = $("sizing").value;
    if (Math.abs(parseFloat($("risk").value) - r.risk_per_trade.pct) > 1e-9) o.risk_per_trade = parseFloat($("risk").value);
    if (Math.abs(parseFloat($("comm").value) - baseComm()) > 1e-9) o.commission = parseFloat($("comm").value);
    if (Math.abs(parseFloat($("slip").value) - r.slippage.bps) > 1e-9) o.slippage = parseFloat($("slip").value);
    return o;
  }

  function costLabels() {
    $("risk-v").textContent = parseFloat($("risk").value).toFixed(2).replace(/0$/, "");
    $("comm-v").textContent = parseFloat($("comm").value).toFixed(2);
    $("slip-v").textContent = String(parseInt($("slip").value, 10));
    $("cost-mod").hidden = Object.keys(overrides()).length === 0;
  }

  async function saveToProfile() {
    const o = overrides(), ch = {};
    if (o.sizing_method) ch["sizing_method.method"] = o.sizing_method;
    if (o.risk_per_trade !== undefined) ch["risk_per_trade.pct"] = o.risk_per_trade;
    if (o.commission !== undefined) ch[instrument() === "cfd" ? "cfd.commission_pct" : "commission.pct"] = o.commission;
    if (o.slippage !== undefined) ch["slippage.bps"] = o.slippage;
    const r = await api.patch(`/api/risk/profiles/${encodeURIComponent($("rprof").value)}`, { changes: ch, message: "from Backtest · Costs & sizing" });
    toast(`Saved ${r.label}`);
    await loadProfiles(); await onProfile();
  }

  async function savePreset() {
    const label = (window.prompt("Preset name (letters, digits, _ -):", "my_preset") || "").trim();
    if (!label) return;
    const id = $("strat").value;
    await api.post(`/api/strategies/${encodeURIComponent(id)}/presets`, { label, values: paramValues() });
    toast(`Saved ${id}@${label}`);
    S.presets = await api.get(`/api/strategies/${encodeURIComponent(id)}/presets`);
    $("pre").innerHTML = `<option value="">defaults</option>` + S.presets.map((p) => `<option value="${fmt.esc(p.label)}">@${fmt.esc(p.label)}</option>`).join("");
    $("pre").value = label;
    markModified();
  }

  /* ---------- running ---------- */
  function body(save) {
    return { strategy: $("strat").value, market_id: $("mkt").value, params: paramValues(), profile: $("rprof").value,
             overrides: overrides(), instrument: instrument(), intrabar: $("intrabar").checked, decision_mode: $("dmode").value, save, baseline: save, notes: $("pre").value ? `preset @${$("pre").value}` : "" };
  }

  async function run(save) {
    if (!$("mkt").value) return toast("Generate a market on the Market screen first", true);
    const token = ++S.runToken;
    const btn = save ? $("run") : null;
    const work = async () => {
      const res = await runJob("/api/backtest", body(save), (j) => { $("run-info").textContent = j.message || ""; });
      if (token !== S.runToken) return;          // a newer live run superseded this one
      S.last = res;
      render(res);
      $("run-info").textContent = res.run_id ? `saved ${res.run_id}` : "live preview (not saved) · Run saves";
    };
    if (btn) await busy(btn, work); else await work().catch((e) => toast(e.message, true));
  }

  function scheduleLive() {
    costLabels();
    if (!$("live").checked || !S.last) return;
    clearTimeout(S.timer);
    S.timer = setTimeout(() => run(false), 600);
  }

  /* ---------- rendering ---------- */
  function render(res) {
    const s = res.summary, k = s.kpi, rm = s.risk_metrics, pk = S.pinned && S.pinned.summary.kpi;
    const tile = (label, value, cls, pinnedValue) => `<div class="kpi"><div class="l">${label}</div><div class="v num ${cls || ""}">${value}</div>${pk ? `<div class="cmp num">pinned ${pinnedValue}</div>` : ""}</div>`;
    $("kpis").innerHTML = [
      tile("Net profit", fmt.money(k.net_profit), fmt.cls(k.net_profit), pk && fmt.money(pk.net_profit)),
      tile("CAGR", fmt.upct(k.cagr_pct), "", pk && fmt.upct(pk.cagr_pct)),
      tile("Max drawdown", fmt.upct(k.max_drawdown_pct), "neg", pk && fmt.upct(pk.max_drawdown_pct)),
      tile("Sharpe", fmt.num(k.sharpe), "", pk && fmt.num(pk.sharpe)),
      tile("Trades", String(k.trades), "", pk && String(pk.trades)),
      tile("Win rate", Math.round(k.win_rate_pct) + " %", "", pk && Math.round(pk.win_rate_pct) + " %"),
    ].join("");
    const sh = rm.shown || {}, items = [];
    const b = (label, v) => `<span>${label} <b class="num">${v}</b></span>`;
    if (sh.calmar) items.push(b("Calmar", fmt.num(rm.calmar)));
    if (sh.ulcer) items.push(b("Ulcer", fmt.num(rm.ulcer, 1)));
    if (sh.cvar95) items.push(b("CVaR 95 %", fmt.upct(rm.cvar95_pct)));
    if (sh.longest_dd) items.push(b("Longest DD", `${rm.longest_dd_bars} bars`));
    if (sh.max_losing_streak) items.push(b("Max losing streak", rm.max_losing_streak));
    if (sh.risk_of_ruin) items.push(b("Risk of ruin", rm.risk_of_ruin_pct === null ? "–" : rm.risk_of_ruin_pct.toFixed(1) + " %"));
    if (sh.heat) items.push(b("Avg / max heat", `${fmt.num(rm.avg_heat_pct, 1)} / ${fmt.num(rm.max_heat_pct, 1)} %`));
    if (sh.time_in_market) items.push(b("Time in market", Math.round(rm.time_in_market_pct) + " %"));
    // MAE / MFE are shown per trade in the Trades table (design), not in this strip
    const blockedHref = res.run_id ? `/robustness/risk?run=${res.run_id}&profile=${encodeURIComponent($("rprof").value)}` : "#";
    if (sh.blocked !== false) items.push(`<a href="${blockedHref}" style="margin-left:auto;font-size:12px" title="${res.run_id ? "Open the blocked-trade log" : "Run (saved) to open the log"}">Blocked: <span class="num">${rm.blocked}</span> ›</a>`);
    $("riskstrip").innerHTML = items.join("");

    const c = res.chart, series = [{ values: c.buy_hold || [], color: "#71717a", width: 1.5 }, { values: c.equity, color: "#60a5fa", width: 2 }];
    if (S.pinned) series.splice(1, 0, { values: S.pinned.chart.equity, color: "#a78bfa", width: 1.5 });
    SVGCharts.lines($("equity"), series, { baseline: c.start, height: "100%" });
    const lbl = !c.true_ref || c.true_ref === "INDEX" ? "Index regime" : `${c.true_ref} regime`;
    $("true-lbl").textContent = lbl;
    const rg = (res.summary && res.summary.market && res.summary.market.regimes) || {};
    SVGCharts.regimeStrip($("true-strip"), rg.too_short ? [] : c.true || [], { label: `${lbl} strip` });
    $("true-lbl").hidden = !!rg.too_short;

    const tr = (res.trades || []).slice().sort((a, b2) => String(a.entry_time).localeCompare(String(b2.entry_time)));
    ftState();
    tickRules();
    $("trades-n").textContent = `${k.trades} trades${tr.length < k.trades ? " · first " + tr.length : ""}`;
    $("trades").innerHTML = tr.map((t) => `<tr><td class="num">${String(t.entry_time).slice(0, 10)}</td><td>${fmt.esc(t.symbol)}</td>
      <td class="num ${fmt.cls(t.r)}">${fmt.r(t.r)}</td><td class="num ${fmt.cls(t.pnl)}">${t.pnl >= 0 ? "+" : "−"}${Math.abs(Math.round(t.pnl))}</td>
      <td class="num muted">${t.mae_r === null ? "–" : t.mae_r.toFixed(1)}</td><td class="num muted">${t.mfe_r === null ? "–" : (t.mfe_r >= 0 ? "+" : "") + t.mfe_r.toFixed(1)}</td>
      <td class="muted">${EXIT[t.exit_reason] || fmt.esc(t.exit_reason)}</td></tr>`).join("") || `<tr><td colspan="7" class="muted">No trades.</td></tr>`;
    const by = (s.detailed.by_true_regime || []);
    const order = ["bull", "range", "bear", "crash"];
    by.sort((a, b2) => order.indexOf(a.key) - order.indexOf(b2.key));
    $("byregime").innerHTML = rg.too_short ? `<tr><td colspan="3" class="muted">Too short for regimes: needs 60+ trading days (has ${rg.days}).</td></tr>` : by.map((g) => `<tr><td>${g.key[0].toUpperCase() + g.key.slice(1)}</td><td class="num">${g.trades}</td>
      <td class="num ${fmt.cls(g.avg_r)}">${g.avg_r === null ? "–" : (g.avg_r >= 0 ? "+" : "−") + Math.abs(g.avg_r).toFixed(2)}</td></tr>`).join("")
      || `<tr><td colspan="3" class="muted">No trades.</td></tr>`;
  }

  function pin() {
    if (!S.last) return toast("Run first, then pin the result", true);
    S.pinned = S.pinned ? null : S.last;
    $("pin").textContent = S.pinned ? "Unpin" : "Pin";
    $("pin-legend").hidden = !S.pinned;
    render(S.last);
  }

  /* ---------- fine-tune last 5 days (tick replay of the result's last 5 sessions) ---------- */
  const FT = { jobId: null, run: null, real: false };
  const show = (id, on) => { $(id).hidden = !on; };

  async function ftState() {
    const id = S.last && S.last.run_id;
    let real = false;
    real = !!S.mkt && (S.mkt.real_sources || []).includes("alpaca");
    FT.real = real;
    const b = $("ft-open");
    b.disabled = !id || !real;
    $("ft-wrap").title = !id ? "Run a backtest first" : !real ? "Needs real US data" : "";
  }

  async function ftOpen() {
    const id = S.last.run_id;
    FT.run = id;
    show("ft-card", true); show("eq-card", false); show("bottom", false);
    show("ft-result", false); show("ft-prog", false); show("ft-err", false); show("ft-start-row", true);
    let syms = [], last = "";
    try {
      const d = await api.get(`/api/runs/${encodeURIComponent(id)}`);
      syms = (d.config.symbols || []).filter((x) => x !== "INDEX");
      last = String((d.summary.meta || {}).last_bar || "").slice(0, 10);
    } catch (e) { /* shown below */ }
    let have = 0;
    try { have = (await api.get("/api/data/fine")).reduce((a, r) => a + r.symbol_list.filter((x) => syms.includes(x)).length, 0); } catch (e) { /* none */ }
    const need = Math.max(0, syms.length * 5 - have);
    $("ft-info").textContent = `${syms.length} symbol(s), last 5 sessions up to ${last || "the last bar"}. ` +
      `${need} symbol-days to download (estimate: ${need * 10}-${need * 30} MB, about ${need} min).`;
    if (nav.recall("ft." + id, false)) ftShow(await api.get(`/api/runs/${encodeURIComponent(id)}/fine-tune`).catch(() => null));
  }

  function ftClose() { show("ft-card", false); show("eq-card", true); show("bottom", true); }

  function ftShow(r) {
    if (!r) return;
    show("ft-start-row", false); show("ft-result", true);
    const c = r.chart;
    $("ft-charts").innerHTML = Object.keys(c.series).map((sym, i) =>
      `<div class="sub">${fmt.esc(sym)}</div><div id="ft-ch${i}"></div>`).join("");
    Object.keys(c.series).forEach((sym, i) =>
      SVGCharts.priceMarkers($(`ft-ch${i}`), c.series[sym], c.markers.filter((m) => m.symbol === sym), { label: `${sym} price with bar-level and fine-tuned trades` }));
    const px = (v) => (v === null || v === undefined ? "–" : fmt.num(v, 2));
    $("ft-rows").innerHTML = r.rows.map((t) => `<tr><td class="num">${fmt.esc(String(t.entry_time).slice(0, 16))}</td><td>${fmt.esc(t.symbol)}</td>
      <td class="num">${px(t.entry_price)} <span class="muted">(${px(t.bar_entry_price)})</span></td>
      <td class="num ${fmt.cls(t.r)}">${t.r === null ? "–" : fmt.r(t.r)}</td><td class="num ${fmt.cls(t.pnl)}">${t.pnl === null ? "–" : (t.pnl >= 0 ? "+" : "−") + Math.abs(Math.round(t.pnl))}</td>
      <td class="muted">${t.status === "new" ? "new" : t.status === "dropped" ? "dropped" : ""}</td></tr>`).join("") || `<tr><td colspan="6" class="muted">No trades in the window.</td></tr>`;
    $("ft-csv").href = `/api/runs/${encodeURIComponent(r.run_id)}/fine-tune/trades.csv`;
    $("ft-html").href = `/api/runs/${encodeURIComponent(r.run_id)}/fine-tune/chart.html`;
    $("ft-info").textContent = `${r.window.from} .. ${r.window.to} · ${r.counts.paired} paired, ${r.counts.new} new, ${r.counts.dropped} dropped` +
      (r.used_ticks ? "" : " · no tick data covered these days (download trades, then run again)");
  }

  async function ftStart() {
    const prog = $("ft-prog"), bar = prog.querySelector(".progress"), err = $("ft-err");
    show("ft-start-row", false); show("ft-result", false); show("ft-err", false); show("ft-prog", true);
    $("ft-msg").textContent = "Calculating...";
    try {
      const r = await runJob(`/api/runs/${encodeURIComponent(FT.run)}/fine-tune`, { decision_mode: $("dmode").value }, (j) => {
        FT.jobId = j.id;
        bar.firstElementChild.style.width = (j.progress * 100).toFixed(0) + "%";
        bar.setAttribute("aria-valuenow", (j.progress * 100).toFixed(0));
        $("ft-msg").textContent = j.message || "";
      });
      show("ft-prog", false);
      nav.remember("ft." + FT.run, true);
      ftShow(r);
    } catch (e) {
      show("ft-prog", false); show("ft-start-row", true);
      if (/cancel/i.test(e.message)) { err.style.color = ""; err.textContent = "Cancelled. Downloaded trades are kept."; }
      else { err.style.color = "#f87171"; err.textContent = /Alpaca keys|rejected/i.test(e.message) ? "Check APCA_API_KEY_ID / APCA_API_SECRET_KEY" : `Fine-tune failed (${e.message}). Retry resumes where it stopped.`; }
      show("ft-err", true);
    }
  }

  function dmodeState() { tickRules(); }

  /* ---------- wiring ---------- */
  document.addEventListener("DOMContentLoaded", async () => {
    try {
      await Promise.all([loadMarkets(), loadStrategies(), loadProfiles()]);
      await Promise.all([onStrategy(), onProfile()]);
    } catch (e) { toast(e.message, true); return; }
    segInstr = STM.seg($("instr"), (v) => { S.instr = v; nav.remember("instrument", v); instrState(); scheduleLive(); });
    $("mkt").addEventListener("change", async () => { await onMarket(); scheduleLive(); });
    try { S.fineDays = (await api.get("/api/data/fine")).length; } catch (e) { S.fineDays = 0; }
    await onMarket();
    $("strat").addEventListener("change", async () => { await onStrategy(); S.last = null; showLatest().catch(() => {}); });
    $("pre").addEventListener("change", () => { renderParams(currentPresetValues()); scheduleLive(); });
    $("rprof").addEventListener("change", async () => { await onProfile(); scheduleLive(); });
    ["sizing", "risk", "comm", "slip"].forEach((id) => $(id).addEventListener("input", scheduleLive));
    $("run").addEventListener("click", () => run(true));
    $("intrabar").checked = nav.recall("intrabar", false);
    $("dmode").value = nav.recall("dmode", "per_second");
    dmodeState();
    $("intrabar").addEventListener("change", () => { nav.remember("intrabar", $("intrabar").checked); dmodeState(); tickRules(); scheduleLive(); });
    $("dmode").addEventListener("change", () => { nav.remember("dmode", $("dmode").value); scheduleLive(); });
    $("ft-open").addEventListener("click", () => ftOpen().catch((e) => toast(e.message, true)));
    $("ft-close").addEventListener("click", ftClose);
    $("ft-start").addEventListener("click", ftStart);
    $("ft-again").addEventListener("click", () => { nav.remember("ft." + FT.run, false); ftStart(); });
    $("ft-cancel").addEventListener("click", () => { if (FT.jobId) api.del(`/api/jobs/${FT.jobId}`).catch(() => {}); });
    $("pin").addEventListener("click", pin);
    $("save-preset").addEventListener("click", () => savePreset().catch((e) => toast(e.message, true)));
    $("save-profile").addEventListener("click", () => saveToProfile().catch((e) => toast(e.message, true)));
    if (nav.param("run") === "1") run(true);
    else showLatest().catch(() => {});
  });

  /* Show the newest saved run of this strategy on this market (instead of an empty screen). */
  async function showLatest() {
    const id = $("strat").value, mkt = $("mkt").value;
    const rows = (await api.get("/api/runs")).reverse();
    const explicit = !!(nav.param("market") || nav.recall("market", null));
    const options = new Set(Array.from($("mkt").options).map((o) => o.value));
    for (const r of rows.filter((x) => x.strategy.split("@")[0] === id).slice(0, 8)) {
      const d = await api.get(`/api/runs/${encodeURIComponent(r.run_id)}`);
      if (!d.chart) continue;
      if (d.config.market_id !== mkt) {
        if (explicit || !options.has(d.config.market_id)) continue;
        $("mkt").value = d.config.market_id;            // no market chosen yet: follow the newest run
      }
      S.last = { run_id: r.run_id, summary: d.summary, chart: d.chart, trades: d.trades || [] };
      render(S.last);
      $("run-info").textContent = `showing saved run ${r.run_id} · Run to re-run`;
      return;
    }
  }
})();
