/* Screen 4b · Risk management (sub-screen of Robustness) */
(function () {
  "use strict";
  const { api, busy, toast, fmt, nav } = STM;
  const $ = (id) => document.getElementById(id);
  const S = { schema: null, profiles: [], name: null, saved: null, work: null };

  const UNITS = {
    "risk_per_trade.pct": "% of equity", "max_stop_distance.pct": "% from entry", "min_reward_risk.r": "R",
    "max_position.pct": "% of equity", "leverage_cap.x": "× equity", "max_heat.pct": "% of equity",
    "max_open_positions.n": "positions", "max_per_symbol.pct": "% of equity", "gross_net.gross_pct": "% gross",
    "gross_net.net_pct": "% net", "correlation_cap.threshold": "corr >", "correlation_cap.lookback": "bars",
    "daily_loss.pct": "%", "weekly_loss.pct": "%", "monthly_loss.pct": "%", "cooldown.losses": "losses →",
    "cooldown.bars": "bars pause", "max_trades.n": "per", "vol_targeting.target_pct": "% over",
    "vol_targeting.lookback": "bars", "commission.pct": "%", "commission.per_share": "$ / share", "spread.bps": "bps",
    "slippage.bps": "bps", "liquidity_cap.pct": "% of bar volume", "financing.pct": "% per year",
    "kelly.fraction": "×", "kelly.cap_pct": "% cap", "kelly.min_trades": "trades first",
    "default_stop.atr_mult": "× ATR", "default_stop.pct": "%", "drawdown_tiers.tier1_dd": "% →",
    "drawdown_tiers.tier1_mult": "×,", "drawdown_tiers.tier2_dd": "% →", "drawdown_tiers.tier2_mult": "×,",
    "drawdown_tiers.kill_dd": "% → stop", "drawdown_tiers.resume_dd": "% resume (0 = manual)",
    "sizing_method.notional": "$ notional",
  };
  const PREFIX = new Set(["correlation_cap.threshold"]);
  const CHOICE_LABELS = {
    fixed_fractional: "Fixed fractional", volatility_target: "Volatility target", fixed_notional: "Fixed notional",
    fractional_kelly: "Fractional Kelly", atr: "ATR multiple", fixed_pct: "Fixed %", structure: "Structure (swing low/high)",
    pct: "% of value", per_share: "$ per share", day: "day", week: "week",
  };
  // which numeric settings to show per rule (others stay in the profile but off-screen to keep rows compact)
  const SHOW = {
    sizing_method: ["method"], default_stop: ["type", "atr_mult"], commission: ["mode", "pct"],
    max_trades: ["n", "period"], drawdown_tiers: ["tier1_dd", "tier1_mult", "tier2_dd", "tier2_mult", "kill_dd"],
  };

  async function init() {
    S.schema = await api.get("/api/risk/schema");
    $("pipeline").textContent = `Order: ${S.schema.pipeline}. Every block or shrink is logged with its reason.`;
    await loadProfiles(nav.param("profile") || nav.recall("profile", "Normal"));
    const run = nav.param("run");
    if (run) await loadBlocked(run);
    const g = nav.param("group");                       // "CFD costs ›" on Backtest / Robustness lands on that group
    if (g && document.getElementById("grp_" + g)) {
      const el = document.getElementById("grp_" + g);
      el.scrollIntoView({ block: "start" });
      const first = el.querySelector("input"); if (first) first.focus();
    }
  }

  async function loadProfiles(select) {
    S.profiles = await api.get("/api/risk/profiles");
    renderList();
    const pick = S.profiles.find((p) => p.name === select) || S.profiles.find((p) => p.name === "Normal") || S.profiles[0];
    await openProfile(pick.name);
  }

  function renderList() {
    $("profiles").innerHTML = S.profiles.map((p) => `<a class="list-item${p.name === S.name ? " active" : ""}" data-name="${fmt.esc(p.name)}">
      <span class="name">${fmt.esc(p.name)}</span><span class="meta">@${fmt.esc(p.version)}</span></a>`).join("");
    $("profiles").querySelectorAll(".list-item").forEach((a) => a.addEventListener("click", () => switchTo(a.dataset.name)));
  }

  async function switchTo(name) {
    if (isModified() && !window.confirm("Discard the unsaved changes to " + S.name + "?")) return;
    await openProfile(name);
  }

  async function openProfile(name) {
    S.saved = await api.get(`/api/risk/profiles/${encodeURIComponent(name)}`);
    S.name = name;
    S.work = snap(S.saved);
    nav.remember("profile", name);
    renderList();
    renderGroups();
    renderHeader();
    $("hist").textContent = S.saved.history && S.saved.history.length ? "versions: " + S.saved.history.join(", ") : "";
  }

  const snap = (p) => JSON.parse(JSON.stringify({ rules: p.rules, metrics: p.metrics, cfd: p.cfd, fx: p.fx }));
  function isModified() { return S.work && JSON.stringify(S.work) !== JSON.stringify(snap(S.saved)); }

  function rulesOn() {
    return S.schema.rules.filter((r) => r.always_on || S.work.rules[r.key].on).length;
  }

  function renderHeader() {
    $("title").textContent = `Risk management · ${S.name}`;
    $("subtitle").textContent = `@${S.saved.version} · ${rulesOn()} of ${S.schema.rules.length} rules on${isModified() ? " · modified" : ""}`;
    S.schema.groups.forEach((g) => {
      const el = document.getElementById("cnt_" + g.key);
      if (el) el.textContent = `${g.rules.filter((k) => { const r = S.schema.rules.find((x) => x.key === k); return r.always_on || S.work.rules[k].on; }).length} of ${g.rules.length} on`;
    });
    const mc = document.getElementById("cnt_metrics");
    if (mc) mc.textContent = `${Object.values(S.work.metrics).filter(Boolean).length} of ${S.schema.metrics.length} shown`;
  }

  function control(rule, p) {
    const val = S.work.rules[rule.key][p.name];
    const key = `${rule.key}.${p.name}`;
    const unit = UNITS[key] || "";
    const pre = PREFIX.has(key) ? `<span class="unit">${unit}</span>` : "";
    const post = PREFIX.has(key) ? "" : (unit ? `<span class="unit">${unit}</span>` : "");
    if (p.type === "choice") {
      return `<select class="fld" style="width:${p.name === "method" || p.name === "type" ? 220 : 110}px" data-rule="${rule.key}" data-p="${p.name}" aria-label="${fmt.esc(p.label || p.name)}">` +
        p.options.map((o) => `<option value="${o}"${o === val ? " selected" : ""}>${fmt.esc(CHOICE_LABELS[o] || o)}</option>`).join("") + `</select>`;
    }
    if (p.type === "bool") {
      return `<label class="chk"><input type="checkbox" data-rule="${rule.key}" data-p="${p.name}"${val ? " checked" : ""}>${fmt.esc(p.label || p.name)}</label>`;
    }
    const shown = p.type === "float" && Number.isInteger(Number(val)) ? Number(val).toFixed(1) : val;
    return `${pre}<input class="fld num" data-rule="${rule.key}" data-p="${p.name}" data-type="${p.type}" value="${shown}" aria-label="${fmt.esc(p.label || p.name)}"
      ${p.min !== null && p.min !== undefined ? `data-min="${p.min}"` : ""} ${p.max !== null && p.max !== undefined ? `data-max="${p.max}"` : ""}>${post}`;
  }

  function renderGroups() {
    const box = $("groups");
    box.innerHTML = "";
    S.schema.groups.forEach((g) => {
      const d = document.createElement("details");
      d.className = "group"; d.open = true;
      let html = `<summary><span class="gt">${fmt.esc(g.label)}</span><span class="num sub" id="cnt_${g.key}"></span></summary>`;
      g.rules.forEach((k) => {
        const r = S.schema.rules.find((x) => x.key === k);
        const on = r.always_on || S.work.rules[k].on;
        const shown = (SHOW[k] ? r.params.filter((p) => SHOW[k].includes(p.name)) : r.params);
        html += `<div class="rule${on ? "" : " off"}" data-row="${k}" data-tip="${fmt.esc(r.hint)}">
          <input type="checkbox" role="switch" class="sw" aria-label="Enable ${fmt.esc(r.label)}" data-toggle="${k}"${on ? " checked" : ""}${r.always_on ? " disabled" : ""}>
          <span class="rl">${fmt.esc(r.label)}</span>
          <div class="ctl">${shown.map((p) => control(r, p)).join("")}</div></div>`;
      });
      d.innerHTML = html;
      box.appendChild(d);
    });
    costGroup(box, "cfd", "CFD costs", "Used when the Backtest instrument is CFD: underlying spread (from quotes when the market has them), optional commission, overnight financing on positions held over a session close, margin.");
    costGroup(box, "fx", "FX costs", "Used on forex markets: commission per lot and side, swap in points per lot per night at 17:00 New York (x3 on Wednesday), margin.");
    const m = document.createElement("details");
    m.className = "group"; m.open = true;
    m.innerHTML = `<summary><span class="gt">Risk metrics in results</span><span class="num sub" id="cnt_metrics"></span></summary>` +
      S.schema.metrics.map((x) => `<div class="rule${S.work.metrics[x.key] ? "" : " off"}" data-mrow="${x.key}" data-tip="${fmt.esc(x.hint)}">
        <input type="checkbox" role="switch" class="sw" aria-label="Show ${fmt.esc(x.label)}" data-metric="${x.key}"${S.work.metrics[x.key] ? " checked" : ""}>
        <span class="rl">${fmt.esc(x.label)}</span></div>`).join("");
    box.appendChild(m);
    wire();
    syncDisabled();
  }

  const UNIT_X = { spread_bps: "bps", commission_pct: "%", benchmark_pct: "% p.a.", markup_pct: "% p.a.", borrow_pct: "% p.a.",
                   margin_pct: "% of notional", commission_per_lot: "$ / lot / side" };
  /* CFD / FX cost settings: numbers, no on/off switch (swap points: {pair: points}, written as EURUSD=-5.2, USDJPY=1) */
  function costGroup(box, kind, title, hint) {
    const labels = S.schema[kind].labels, vals = S.work[kind];
    const d = document.createElement("details");
    d.className = "group"; d.open = true; d.id = "grp_" + kind;
    d.innerHTML = `<summary data-tip="${fmt.esc(hint)}"><span class="gt">${fmt.esc(title)}</span><span class="num sub">${fmt.esc(hint.split(":")[0])}</span></summary>` +
      Object.keys(labels).map((k) => {
        const swap = typeof vals[k] === "object";
        const v = swap ? Object.entries(vals[k]).map(([a, b]) => `${a}=${b}`).join(", ") : vals[k];
        return `<div class="rule" data-tip="${fmt.esc(hint)}"><span class="rl" style="width:260px">${fmt.esc(labels[k])}</span>
          <div class="ctl"><input class="fld ${swap ? "" : "num"}" data-x="${kind}.${k}" ${swap ? 'data-swap="1" style="width:300px" placeholder="EURUSD=-5.2, USDJPY=1"' : ""} value="${fmt.esc(v)}" aria-label="${fmt.esc(labels[k])}">${UNIT_X[k] ? `<span class="unit">${UNIT_X[k]}</span>` : ""}</div></div>`;
      }).join("") + `<div class="sub" style="padding:4px 0">${fmt.esc(hint)}</div>`;
    box.appendChild(d);
  }

  function wire() {
    const box = $("groups");
    box.querySelectorAll("[data-x]").forEach((el) => el.addEventListener("change", () => {
      const [kind, k] = el.dataset.x.split(".");
      if (el.dataset.swap) {
        const out = {};
        for (const part of el.value.split(",").map((x) => x.trim()).filter(Boolean)) {
          const [a, b] = part.split("=").map((x) => x.trim());
          if (!/^[A-Z]{6}$/.test(a || "") || !Number.isFinite(parseFloat(b))) { toast(`${part}: write PAIR=points, e.g. EURUSD=-5.2`, true); el.value = Object.entries(S.work[kind][k]).map(([x, y]) => `${x}=${y}`).join(", "); return; }
          out[a] = parseFloat(b);
        }
        S.work[kind][k] = out;
      } else {
        const v = parseFloat(el.value);
        if (!Number.isFinite(v) || v < 0 || v > 1000) { toast(`${k}: must be between 0 and 1000`, true); el.value = S.work[kind][k]; return; }
        S.work[kind][k] = v;
      }
      renderHeader();
    }));
    box.querySelectorAll("[data-toggle]").forEach((i) => i.addEventListener("change", () => {
      S.work.rules[i.dataset.toggle].on = i.checked;
      syncDisabled(); renderHeader();
    }));
    box.querySelectorAll("[data-metric]").forEach((i) => i.addEventListener("change", () => {
      S.work.metrics[i.dataset.metric] = i.checked;
      i.closest(".rule").classList.toggle("off", !i.checked); renderHeader();
    }));
    box.querySelectorAll("[data-p]").forEach((el) => el.addEventListener("change", () => {
      const rule = el.dataset.rule, p = el.dataset.p;
      let v;
      if (el.type === "checkbox") v = el.checked;
      else if (el.tagName === "SELECT") v = el.value;
      else {
        v = el.dataset.type === "int" ? parseInt(el.value, 10) : parseFloat(el.value);
        const lo = el.dataset.min !== undefined ? parseFloat(el.dataset.min) : -Infinity, hi = el.dataset.max !== undefined ? parseFloat(el.dataset.max) : Infinity;
        if (!Number.isFinite(v) || v < lo || v > hi) { toast(`${p}: must be between ${lo} and ${hi}`, true); el.value = S.work.rules[rule][p]; return; }
      }
      S.work.rules[rule][p] = v;
      renderHeader();
    }));
  }

  function syncDisabled() {
    $("groups").querySelectorAll("[data-row]").forEach((row) => {
      const k = row.dataset.row, r = S.schema.rules.find((x) => x.key === k);
      const on = r.always_on || S.work.rules[k].on;
      row.classList.toggle("off", !on);
      row.querySelectorAll("[data-p]").forEach((el) => { el.disabled = !on; });   // disabled rules grey out their inputs
    });
  }

  async function save() {
    if (!isModified()) { toast("No changes to save"); return null; }
    const r = await api.put(`/api/risk/profiles/${encodeURIComponent(S.name)}`, { rules: S.work.rules, metrics: S.work.metrics, cfd: S.work.cfd, fx: S.work.fx });
    toast(`Saved ${r.label}`);
    await loadProfiles(S.name);
    return r;
  }

  async function newProfile() {
    const name = (window.prompt("New risk profile name (from the Normal defaults):", "my_profile") || "").trim();
    if (!name) return;
    if (S.profiles.some((p) => p.name === name)) return toast(`${name} already exists`, true);
    await api.put(`/api/risk/profiles/${encodeURIComponent(name)}`, { rules: {}, metrics: {}, description: "New profile", message: "created" });
    await loadProfiles(name);
  }

  async function duplicate() {
    const name = (window.prompt(`Duplicate ${S.name} as:`, S.name + "_copy") || "").trim();
    if (!name) return;
    await api.post(`/api/risk/profiles/${encodeURIComponent(S.name)}/duplicate`, { new_name: name });
    await loadProfiles(name);
  }

  async function loadBlocked(runId) {
    const rows = await api.get(`/api/runs/${encodeURIComponent(runId)}/blocked`);
    $("blocked-card").hidden = false;
    $("blocked-title").innerHTML = `Blocked / shrunk trades · <span style="text-transform:none">${fmt.esc(runId)}</span>`;
    const byRule = {};
    rows.forEach((r) => { if (r.action === "blocked") byRule[r.rule] = (byRule[r.rule] || 0) + 1; });
    $("blocked-sum").textContent = `${rows.filter((r) => r.action === "blocked").length} blocked · ${rows.filter((r) => r.action === "shrunk").length} shrunk · ` +
      Object.entries(byRule).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([k, n]) => `${k} ${n}`).join(", ");
    $("blocked").innerHTML = rows.slice(0, 500).map((r) => `<tr><td class="num">${String(r.time).slice(0, 16).replace("T", " ").replace(" 00:00", "")}</td>
      <td>${fmt.esc(r.symbol)}</td><td>${fmt.esc(r.signal)}</td><td class="${r.action === "blocked" ? "neg" : "warn"}">${r.action}</td>
      <td>${fmt.esc(r.rule)}</td><td class="muted" style="white-space:normal">${fmt.esc(r.reason)}</td>
      <td class="num">${r.requested_qty === null ? "–" : Math.round(r.requested_qty)}</td><td class="num">${r.final_qty === null ? "–" : Math.round(r.final_qty)}</td></tr>`).join("")
      || `<tr><td colspan="8" class="muted">Nothing was blocked or shrunk.</td></tr>`;
  }

  document.addEventListener("DOMContentLoaded", async () => {
    try { await init(); } catch (e) { toast(e.message, true); }
    $("save").addEventListener("click", () => busy($("save"), save));
    $("reset").addEventListener("click", () => { S.work = snap(S.saved); renderGroups(); renderHeader(); });
    $("apply").addEventListener("click", () => busy($("apply"), async () => {
      if (isModified()) await save();
      nav.remember("profile", S.name);
      nav.go("backtest", { profile: S.name, run: "1" });       // re-run the current backtest with this profile
    }));
    $("new").addEventListener("click", () => newProfile().catch((e) => toast(e.message, true)));
    $("dup").addEventListener("click", () => duplicate().catch((e) => toast(e.message, true)));
    window.addEventListener("beforeunload", (e) => { if (isModified()) e.preventDefault(); });
  });
})();
