/* Screen 4 · Robustness */
(function () {
  "use strict";
  const { api, runJob, busy, toast, fmt, nav } = STM;
  const $ = (id) => document.getElementById(id);
  let instr = nav.recall("instrument", "shares"), segInstr, needsIntraday = false;
  const SHOWN = ["multiverse", "null", "lookahead", "sweep", "walkforward", "montecarlo", "costs", "stats", "risk_sweep", "adversarial"];

  async function init() {
    const [ss, ps, profiles, tests] = await Promise.all([api.get("/api/strategies"), api.get("/api/presets"),
      api.get("/api/risk/profiles"), api.get("/api/robustness/tests")]);
    const opt = (s) => `<option value="${fmt.esc(s.id)}">${fmt.esc(s.id)}@${fmt.esc(s.version)}</option>`;
    const mine = ss.filter((s) => s.source === "mine"), lib = ss.filter((s) => s.source === "library");
    $("rs").innerHTML = (mine.length ? `<optgroup label="Mine">${mine.map(opt).join("")}</optgroup>` : "") + `<optgroup label="Library">${lib.map(opt).join("")}</optgroup>`;
    const want = (nav.param("strategy") || nav.recall("strategy", "") || "").split("@")[0];
    if (ss.some((s) => s.id === want)) $("rs").value = want;
    $("rp").innerHTML = ps.filter((p) => p.session !== "fx" && p.class !== "forex").map((p) => `<option>${fmt.esc(p.name)}</option>`).join("") + `<option value="__all">all presets</option>`;
    $("rp").value = "realistic";
    $("rprof").innerHTML = profiles.map((p) => `<option value="${fmt.esc(p.name)}" data-on="${p.rules_on}" data-total="${p.rules_total}">${fmt.esc(p.name)}</option>`).join("");
    const wp = nav.recall("profile", "Normal");
    if (profiles.some((p) => p.name === wp)) $("rprof").value = wp;
    const byKey = Object.fromEntries(tests.tests.map((t) => [t.key, t]));
    $("tests").innerHTML = SHOWN.filter((k) => byKey[k]).map((k) => `<label for="t_${k}" class="chk"><input id="t_${k}" type="checkbox" data-test="${k}"${byKey[k].default ? " checked" : ""}>${fmt.esc(byKey[k].label)}</label>`).join("");
    onProfile();
    await Promise.all([loadLatest(), loadVault()]);
  }

  function instrState() {
    segInstr.set(instr);
    $("instr-sub").textContent = instr === "cfd" ? "Spread, optional commission, overnight financing, margin." : "Commission per trade; full cash needed.";
    $("cfd-link").hidden = instr !== "cfd";
  }

  /* the dmode tick note shows only for intraday strategies; they need an intraday market (these runs use daily presets) */
  async function tickRules() {
    try { needsIntraday = !!(await api.get(`/api/strategies/${encodeURIComponent($("rs").value)}`)).needs_intraday; } catch (e) { needsIntraday = false; }
    $("dmode-box").hidden = !$("intrabar").checked || !needsIntraday;
    $("tick-reason").textContent = needsIntraday ? "Needs an intraday market." : "";
    $("tick-reason").hidden = !needsIntraday;
  }

  function onProfile() {
    const o = $("rprof").selectedOptions[0];
    if (!o) return;
    nav.remember("profile", o.value);
    $("rules-on").textContent = `${o.dataset.on} of ${o.dataset.total} on ›`;
    $("risk-link").href = `/robustness/risk?profile=${encodeURIComponent(o.value)}`;
  }

  async function loadLatest() {
    const id = $("rs").value;
    nav.remember("strategy", id);
    const all = await api.get("/api/robustness");
    const mine = all.filter((r) => r.strategy.split("@")[0] === id);
    if (!mine.length) { renderEmpty(); } else { render(await api.get(`/api/robustness/${mine[mine.length - 1].id}`)); }
    const t = await api.get(`/api/trials/${encodeURIComponent(id)}`);
    $("attempts").textContent = `Attempts: ${t.count} → used by Deflated Sharpe`;
  }

  async function loadVault() {
    const v = await api.get("/api/vault");
    const preset = $("rp").value === "__all" ? "realistic" : $("rp").value;
    const vv = v.vaults[preset];
    const fam = $("rs").value, opened = (v.openings || {})[fam] || 0;
    $("vault-info").textContent = vv ? `Vault: ${vv.seeds} locked seeds · opened ${opened}×` : `No vault for ${preset} yet`;
    $("vault").textContent = vv ? "Final verdict on vault" : "Create vault (20 locked seeds)";
    $("vault").dataset.mode = vv ? "evaluate" : "init";
  }

  function renderEmpty() {
    $("v").className = "v"; $("v").textContent = "–";
    $("reason").textContent = "No robustness run for this strategy yet. Choose tests and press Run tests.";
    $("counts").innerHTML = ""; $("score").innerHTML = ""; $("rb-meta").textContent = "";
    $("adv-card").hidden = true;
  }

  function dot(st) { return `<span class="k ${st}"><span class="st-dot ${st}"></span>${st}</span>`; }

  function render(s) {
    const v = s.verdict;
    $("v").className = "v " + v.verdict; $("v").textContent = v.verdict;
    $("reason").textContent = v.reason;
    $("counts").innerHTML = `${dot("Pass")} ${v.pass} ${dot("Watch")} ${v.watch} ${dot("Fail")} ${v.fail}`;
    $("score").innerHTML = s.results.map((r) => `<tr><td style="font-weight:500">${fmt.esc(r.name)}</td>
      <td class="num" style="color:#d4d4d8;white-space:normal">${fmt.esc(r.result)}</td><td>${dot(r.status)}</td></tr>`).join("");
    const id = s.id || (s.meta && s.meta.id);
    $("rb-meta").innerHTML = `${fmt.esc(id || "")} · ${fmt.esc(s.meta.created)} · ${s.meta.backtests} backtests` +
      (id ? ` · <a href="/api/robustness/${id}/report" target="_blank">Open report</a>` : "");
    const adv = s.results.find((r) => r.key === "adversarial");
    const worst = adv && adv.details && adv.details.worst;
    $("adv-card").hidden = !(worst && worst.length);
    if (worst) $("adv").innerHTML = worst.map((w) => `<tr><td>${fmt.esc(w.preset)}</td><td class="num ${fmt.cls(w.cagr_pct)}">${fmt.upct(w.cagr_pct)}</td>
      <td class="num neg">${fmt.upct(w.max_dd_pct)}</td><td>${w.market_id ? `<a href="/market?market=${encodeURIComponent(w.market_id)}">Open in Market</a>` : fmt.esc(w.error || "")}</td></tr>`).join("");
  }

  function selected() { return Array.from(document.querySelectorAll("[data-test]")).filter((i) => i.checked).map((i) => i.dataset.test); }

  async function runTests() {
    const tests = selected();
    if (!tests.length) return toast("Select at least one test", true);
    const all = $("rp").value === "__all";
    if (all && !tests.includes("scenarios")) tests.push("scenarios");
    const body = { strategy: $("rs").value, markets: parseInt($("univ").value, 10) || 20,
                   preset: all ? "realistic" : $("rp").value, profile: $("rprof").value, tests,
                   instrument: instr, intrabar: $("intrabar").checked, decision_mode: $("dmode").value };
    const prog = $("prog");
    prog.hidden = false;
    await busy($("run"), async () => {
      const res = await runJob("/api/robustness", body, (j) => {
        prog.querySelector(".progress > div").style.width = (j.progress * 100).toFixed(0) + "%";
        $("prog-msg").textContent = j.message || "running ...";
      });
      render(res);
      toast(`${res.verdict.verdict} · saved ${res.id}`);
      await loadLatest();
    }).finally(() => { prog.hidden = true; });
  }

  async function vault() {
    const btn = $("vault");
    const preset = $("rp").value === "__all" ? "realistic" : $("rp").value;
    if (btn.dataset.mode === "init") {
      await busy(btn, async () => { await api.post("/api/vault", { preset, seeds: 20 }); toast("Vault created: 20 seeds locked"); await loadVault(); });
      return;
    }
    if (!window.confirm("Open the holdout vault for the final verdict?\n\nEvery opening is recorded and counted as an attempt; opening it again for the same strategy downgrades the result.")) return;
    const prog = $("prog");
    prog.hidden = false;
    await busy(btn, async () => {
      const r = await runJob("/api/vault/evaluate", { strategy: $("rs").value, preset, profile: $("rprof").value, confirm: true }, (j) => {
        prog.querySelector(".progress > div").style.width = (j.progress * 100).toFixed(0) + "%";
        $("prog-msg").textContent = j.message || "";
      });
      $("vault-card").hidden = false;
      $("vault-result").innerHTML = `<div>${dot(r.vault.status)} ${fmt.esc(r.vault.result)}</div><div class="sub" style="margin-top:6px">Development multiverse: ${fmt.esc(r.development.result)}</div>`;
      await Promise.all([loadVault(), loadLatest()]);
    }).finally(() => { prog.hidden = true; });
  }

  document.addEventListener("DOMContentLoaded", async () => {
    try { await init(); } catch (e) { toast(e.message, true); }
    segInstr = STM.seg($("instr"), (v) => { instr = v; nav.remember("instrument", v); instrState(); });
    instrState();
    tickRules();
    $("rs").addEventListener("change", () => { tickRules(); Promise.all([loadLatest(), loadVault()]).catch((e) => toast(e.message, true)); });
    $("rp").addEventListener("change", () => loadVault());
    $("rprof").addEventListener("change", onProfile);
    $("intrabar").checked = nav.recall("intrabar", false);
    $("dmode").value = nav.recall("dmode", "per_second");
    $("intrabar").addEventListener("change", () => { nav.remember("intrabar", $("intrabar").checked); tickRules(); });
    $("dmode").addEventListener("change", () => nav.remember("dmode", $("dmode").value));
    $("run").addEventListener("click", () => runTests().catch(() => {}));
    $("vault").addEventListener("click", () => vault().catch(() => {}));
  });
})();
