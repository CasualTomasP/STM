/* Help clouds: one tooltip layer for every screen.
   Hover (when the Hints pill is on) or Ctrl held (always) shows the hint of the element under the pointer.
   Text source: data-tip, else title (moved into data-tip so the native tooltip never doubles), else the HINTS table below.
   One delegated listener per event type on document; mouseover only fires when the pointer enters a new element. */
(function () {
  "use strict";
  const KEY = "stm.hints";
  const own = (el) => [...el.childNodes].filter((n) => n.nodeType === 3).map((n) => n.data).join("").trim() || el.textContent.trim();

  /* [selector, text | {own text: text}] - first match walking up from the pointer wins; data-tip/title beat this table.
     Not covered on purpose: dynamic cells (KPI values, saved-market rows, table cells).
     Disabled #ft-open and #instr buttons: CSS pointer-events:none hands the hover to the parent, which carries the data-tip. */
  const COST = [
    ["#instr .zbtn", { Shares: "Trade shares: pay commission, full cash needed.", CFD: "Trade CFDs: pay spread and overnight financing, use margin." }],
    ["#cfd-link", "Edit CFD cost settings."],
    ["#rprof", "Risk profile: rules that block or shrink trades."],
    ["#intrabar", "Decide on the forming bar, sub-bar by sub-bar, as a live bot does."],
    ["#dmode", "per_second: one decision per second. fast: one per price change."],
  ];
  const HINTS = {
    all: [
      [".tab", { Strategy: "Write, validate and export strategies.", Market: "Build or download the markets your strategies trade on.",
        Backtest: "Run a strategy on a market and read profit, drawdown and trades.", Robustness: "Stress-test a strategy to see if the edge is real or luck.",
        Runs: "Compare, export or delete saved backtest runs." }],
      ["#hints-pill", "Hints on: help clouds show on hover. Hints off: hold Ctrl over anything to see its hint."],
    ],
    strategy: [
      ["#new", "Create a new strategy from a template."], ["#search", "Filter the lists by name."],
      ["#mine", "Your strategies. Select one to edit; Delete removes it."],
      ["#library", "Built-in strategies. Read-only; use Save as to make an editable copy."],
      ["#saveas", "Copy this strategy under a new name so you can edit it."],
      ["#validate", "Check parameters, constraints, warm-up and code without running a backtest."],
      ["#probe", "Re-run on shortened data to catch code that peeks at future bars."],
      ["#to-backtest", "Open this strategy in Backtest."], [".editor-tab", "Switch between the strategy's files."],
      ["#code", "Edit the strategy code. Saves by itself 2.5 s after you stop typing; built-in strategies are read-only."],
      ["#copy-cfg", "Copy the config to paste into Claude Desktop's settings file."],
      ["#restart, #restart2", "Restart the MCP server so Claude Desktop picks up changes."],
      ["#read-only", "Hide the tools that edit code or settings; Claude can only read and run."],
      ["#tools .chip", "Allow or block this tool for Claude. Applies after a restart."],
      ["#activity", "The latest actions Claude took through MCP."],
      ["#fmt", "Zip is for the Perun bot; the bundle re-imports into this app."],
      ["#freeze", "Pin the exported parameters to a saved preset or the current values."],
      ["#inclrisk", "Add the risk profile and sizing rules to the export."],
      ["#inclrep", "Add the latest robustness report to the export."], ["#incllog", "Add the trade log of the latest run."],
      ["#export", "Build the file with the options above."],
    ],
    market: [
      ["#tab-build", "Generate a market or reuse a saved one."], ["#tab-data", "Download real bar and tick data."],
      ["#seg-asset .zbtn", { Stocks: "Pick the asset class: US stocks.", Forex: "Pick the asset class: currency pairs." }],
      ["#seg-src .zbtn", { Real: "Use downloaded real prices.", Synthetic: "Generate artificial prices with chosen market behaviour." }],
      ["#len", "How much history to use. Longer gives more regimes and slower runs."],
      ["#real-preset", "Set of real symbols and dates."], ["#real-info", "Download status of the bars for this set."],
      ["#day", "Last session of the replay window. Only days with tick data are listed."],
      ["#day-go", "Go to Data to download tick days."], ["#day-retry", "Try loading the days again."],
      ["#preset", "Scenario that shapes the artificial market, such as calm, bull or crash-prone."],
      ["#syms", "How many symbols to generate. More is slower but a better test."],
      ["#rnd-shocks", "Add random sudden drops and spikes on top of the scenario."],
      ["#gen", "Create the market with these settings."], ["#use", "Send the current market to Backtest."],
      ["#saved .saved-row", "A saved market. Click to load it."], ["#data-info", "What is downloaded and what is missing."],
      ["#fetch-data", "Download daily bars for this symbol set."], ["#edit-stocks", "Change which tickers belong to the real stock set."],
      ["#stock-new", "Ticker to add, for example AAPL."], ["#stock-add", "Add the ticker to the list."],
      ["#stock-save", "Keep the changed list."], ["#stock-cancel", "Discard the changes."],
      ["#tick-day", "Day to download tick-by-tick trades for."], ["#tick-dl", "Download that day. Large files; see the size estimate."],
      ["#tick-cancel", "Stop the download."], ["#tick-quotes", "Also fetch bid/ask quotes so fills use real spreads."],
      ["#tick-del-all", "Delete every downloaded tick day."], ["#sym", "Symbol shown in the chart."],
      ["#export", "Save the displayed prices as a CSV file."],
      ["[data-hours]", { All: "Show all loaded ticks.", "3H": "Show the last 3 hours of ticks.", "1H": "Show the last hour of ticks.",
        "15m": "Show the last 15 minutes of ticks.", "5m": "Show the last 5 minutes of ticks." }],
      ["[data-days]", { "1M": "Show the last month.", "3M": "Show the last 3 months.", "6M": "Show the last 6 months.", "1Y": "Show the last year.",
        "5Y": "Show the last 5 years.", All: "Show all data.", "1D": "Show the last day of ticks." }],
      ["#zoom-out", "Zoom out."], ["#zoom-in", "Zoom in."], ["#show-ma", "Show the fast and slow moving averages. Their length scales with the history: 50/200 days for 400+ days, shorter for less."],
      ["[data-size]", { Auto: "The finest size that fits the visible range.", "1W": "Candle size: one candle covers 1 week.",
        "1D": "Candle size: one candle covers 1 day.", "1H": "Candle size: one candle covers 1 hour.", "30m": "Candle size: one candle covers 30 minutes.",
        "10m": "Candle size: one candle covers 10 minutes.", "5m": "Candle size: one candle covers 5 minutes.", "1m": "Candle size: one candle covers 1 minute." }],
      ["#zoom-info", "Scroll to zoom, drag to move, double-click for everything."],
      ["#strip, #strip-lbl", "Colour bar showing the market regime over time."],
      ["th", { Check: "A realism measure of the generated market.", Value: "What this market shows.", Target: "The range seen in real markets.",
        Status: "Whether the value is inside the real-market range.", Regime: "Market state: bull, range, bear or crash.",
        Share: "Share of time spent in this regime.", Episodes: "How many separate stretches of this regime.", "Mean length": "Average length of one stretch." }],
    ],
    backtest: [
      ["#mkt", "Market to run on."], ["#strat", "Strategy to run."], ["#pre", "Saved set of parameter values."],
      ["#save-preset", "Save the current values as a named preset."], ["#save-profile", "Save these cost and sizing values into the risk profile."],
      ...COST,
      ["#sizing", "How trade size is chosen. Fixed fractional: risk a fixed % of equity per trade. Volatility target: smaller size when the stock is volatile. Fixed notional: same money every trade. Fractional Kelly: risk a scaled-down Kelly fraction from your past trades."],
      ["#risk", "Share of equity you lose if the stop is hit. Used by Fixed fractional, and by Kelly until it has enough trades."],
      ["#comm", "Commission as % of trade value."], ["#slip", "Extra cost per fill in basis points (0.01 %), for market impact."],
      ["#live", "Re-run automatically when you change a setting."], ["#run", "Run the backtest."],
      ["#pin", "Keep this result as a ghost line to compare the next run."],
      [".kpi .l", { "Net profit": "Total profit after costs.", CAGR: "Compound yearly growth rate.", "Max drawdown": "Largest fall from a peak to a low. Your worst losing stretch.",
        Sharpe: "Return per unit of volatility. Above 1 is decent.", Trades: "Number of closed trades. Few trades means unreliable stats.", "Win rate": "Share of trades that made money." }],
      ["#riskstrip > span", { Calmar: "CAGR divided by max drawdown.", Ulcer: "How deep and how long drawdowns last. Lower is calmer.",
        "CVaR 95 %": "Average loss in the worst 5 % of days.", "Longest DD": "Longest time spent below a previous peak.",
        "Max losing streak": "Most losing trades in a row.", "Risk of ruin": "Chance of losing the account, estimated from these trades.",
        "Avg / max heat": "Share of equity at risk across open trades.", "Time in market": "Share of time with an open position." }],
      ["#ft-open", "Replay the last 5 days trade by trade."], ["#ft-close", "Close the fine-tune panel."], ["#ft-start", "Start the tick replay."],
      ["#ft-cancel", "Stop the replay."], ["#ft-csv", "Download the fine-tuned trades as CSV."], ["#ft-html", "Download the chart as a web page."],
      ["#ft-again", "Replay again."],
      [".legend > span", { "Bar-level entry": "Entry price from bar data.", "Fine-tuned entry": "Price from the tick replay.", "Fine-tuned exit": "Price from the tick replay.",
        Strategy: "Your equity.", "Buy & hold": "Holding the market from the start.", Pinned: "Your pinned earlier run." }],
      ["th", { Entry: "Date the trade opened.", Symbol: "Stock traded.", "Price (bar-level)": "Entry price from bar data.", R: "Result in units of the initial risk. 2 R means twice what you risked.",
        "P&L": "Profit or loss in money.", "MAE R": "Worst loss during the trade, in R.", "MFE R": "Best open profit during the trade, in R.",
        "Exit reason": "Why the trade closed: stop, trail, signal, time.", Regime: "Market state at entry.", Trades: "Trades in it.",
        "Avg R": "Average R per trade. Tells you where the edge lives." }],
    ],
    robustness: [
      ["#rs", "Strategy to test."], ["#univ", "How many generated markets each test uses. More is slower and steadier."],
      ["#rp", "Market scenario for the tests, or all presets."], ["#risk-link", "Open the risk rules. The number shows rules on."], ...COST,
      ["#t_multiverse", "Run on many different generated markets. Edge should survive most of them."],
      ["#t_null", "Run on random markets with no pattern. A good strategy should fail there."],
      ["#t_lookahead", "Check the code does not use future data."], ["#t_sweep", "Vary parameters around yours. Results should stay similar."],
      ["#t_walkforward", "Tune on one period, test on the next, repeatedly."], ["#t_montecarlo", "Reshuffle the trades to see the range of possible outcomes."],
      ["#t_costs", "Raise costs to see when the edge disappears."], ["#t_stats", "Sharpe corrected for how many things you tried."],
      ["#t_risk_sweep", "Vary risk settings to see how sensitive results are."], ["#t_adversarial", "Search for the worst realistic market for this strategy."],
      ["#run", "Run the ticked tests."], ["#vault-info", "Data kept hidden from all tuning, for one final check."],
      ["#vault", "One-shot final test. Each attempt is counted, so use it last."], ["#attempts", "How many times the vault was opened."],
      ["#counts", "Number of tests passed, on watch and failed."], ["#verdict", "Pass, Watch or Fail overall."],
      ["th", { Test: "A robustness test.", Result: "What the test measured.", Status: "Pass / Watch / Fail rating.",
        Market: "A generated market where the strategy did worst.", CAGR: "Yearly growth in that market.", "Max DD": "Largest fall from a peak in that market." }],
    ],
    runs: [
      ["#q", "Filter runs by strategy, market or note."], ["#export-log", "Download the trade log of the selected runs as CSV."],
      ["#export-run", "Export the selected run with its settings."], ["#open", "Open the full report of the selected run."],
      ["#delete", "Delete the selected runs. Asks first."], ["#compare", "Compare the selected runs side by side. Select 2 or more."],
      ["[data-sel]", "Select this run."],
      ["th", { Select: "Tick runs to compare, export or delete.", Run: "Run id.", Strategy: "Strategy and version tested.", Market: "Market it ran on.",
        CAGR: "Compound yearly growth rate.", "Max DD": "Largest fall from a peak to a low.", Sharpe: "Return per unit of volatility.",
        Trades: "Number of closed trades.", Verdict: "Robustness verdict, if tested.", Export: "Download this run's files." }],
    ],
    risk: [
      ['a[href="/robustness"]', "Return to Robustness."], ["#profiles .list-item", "A risk profile. Select it to edit."],
      ["#new", "Start a new profile from defaults."], ["#dup", "Copy the selected profile."], ["#save", "Save as a new version."],
      ["#hist", "Version history of this profile."], ["#reset", "Undo edits and return to the saved profile."],
      ["#apply", "Use these rules and run the backtest."], ["#pipeline", "Order rules are applied in."],
      ["#blocked-card", "Trades the rules blocked or shrunk, with the reason."], ["summary", "Click to collapse or expand this group."],
    ],
  };

  const screen = (document.getElementById("frame") || document.body).dataset.screen;
  const tables = [HINTS.all, HINTS[screen] || []];
  const cloud = document.createElement("div");
  cloud.className = "tipcloud"; cloud.id = "tipcloud"; cloud.setAttribute("role", "tooltip");
  document.body.appendChild(cloud);
  const pill = document.getElementById("hints-pill");
  let on = localStorage.getItem(KEY) !== "0", ctrl = false, cur = null, shown = null, byHover = false, timer = 0;

  function setOn(v) {
    on = v; localStorage.setItem(KEY, v ? "1" : "0");
    if (pill) { pill.classList.toggle("on", v); pill.setAttribute("aria-pressed", String(v)); }
  }

  /* the nearest element (itself, its ancestors, a label's control) with a hint: {el, text} */
  function find(t) {
    if (!(t instanceof Element) || t.closest(".chart-tip, #tipcloud")) return null;
    for (let a = t; a && a !== document.body; a = a.parentElement) {
      if (a.dataset.tip) return { el: a, text: a.dataset.tip };
      for (const n of a.control ? [a, a.control] : [a]) {
        for (const tbl of tables) for (const [sel, txt] of tbl) {
          if (!n.matches(sel)) continue;
          const s = typeof txt === "string" ? txt : txt[own(n)];
          if (s) return { el: a, text: s };
        }
      }
    }
    return null;
  }

  function hide() {
    clearTimeout(timer);
    if (shown) shown.removeAttribute("aria-describedby");
    shown = null; byHover = false;
    cloud.classList.remove("show");
  }

  function show(h, hover) {
    clearTimeout(timer);
    if (shown && shown !== h.el) shown.removeAttribute("aria-describedby");
    shown = h.el; byHover = hover;
    cloud.textContent = h.text;
    h.el.setAttribute("aria-describedby", "tipcloud");
    const r = h.el.getBoundingClientRect(), c = cloud.getBoundingClientRect(), W = innerWidth, H = innerHeight;
    let top = r.bottom + 6;
    if (top + c.height > H - 8) top = Math.max(8, r.top - 6 - c.height);        // flip above
    cloud.style.left = Math.max(8, Math.min(r.left, W - c.width - 8)) + "px";
    cloud.style.top = top + "px";
    cloud.classList.add("show");
  }

  /* hover / focus entry point: Ctrl shows at once, hints-on waits 400 ms */
  function enter(t, focus) {
    const h = find(t);
    if (h && shown === h.el) return;
    hide();
    if (!h) return;
    if (ctrl || focus) { if (on || ctrl) show(h, false); }
    else if (on) timer = setTimeout(() => show(h, true), 400);
  }

  /* title -> data-tip, so the native tooltip never doubles the cloud (an emptied title clears the tip) */
  function untitle(el) {
    const t = el.getAttribute("title");
    if (t === null) return;
    el.removeAttribute("title");
    if (t) el.dataset.tip = t; else delete el.dataset.tip;
  }
  const sweep = (root) => { if (root.nodeType === 1) { untitle(root); root.querySelectorAll("[title]").forEach(untitle); } };

  document.addEventListener("mouseover", (e) => { cur = e.target; enter(cur, false); });
  document.addEventListener("mouseout", (e) => { if (!e.relatedTarget) { cur = null; hide(); } });
  document.addEventListener("focusin", (e) => enter(e.target, true));
  document.addEventListener("focusout", hide);
  document.addEventListener("keydown", (e) => {
    if (e.key === "Control" && !ctrl) { ctrl = true; if (cur) { const h = find(cur); if (h && !shown) show(h, false); } }
    else if (e.key === "Escape") hide();
  });
  document.addEventListener("keyup", (e) => { if (e.key === "Control") { ctrl = false; if (!(on && byHover)) hide(); } });
  addEventListener("blur", () => { ctrl = false; hide(); });
  document.addEventListener("scroll", hide, true);
  document.addEventListener("click", (e) => {
    if (pill && pill.contains(e.target)) setOn(!on);
    hide();                                    // a click usually re-renders the target
  });

  new MutationObserver((recs) => {
    for (const r of recs) { if (r.type === "attributes") untitle(r.target); else r.addedNodes.forEach(sweep); }
  }).observe(document.documentElement, { subtree: true, childList: true, attributes: true, attributeFilter: ["title"] });
  sweep(document.body);
  setOn(on);
})();
