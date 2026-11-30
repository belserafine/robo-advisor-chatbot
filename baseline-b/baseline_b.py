# ------------------------------------------
# BASELINE B — data-in-the-prompt LLM chatbot, NO tools
# ------------------------------------------
# Course requirement (Part 5): Baseline B is "the same LLM given the same market
# data and statistics your code uses (e.g., as text in the prompt), but without
# the ability to call your code."
#
# Updated 2026-11-27 to match baseline_a.py of 2026-11-26: rule 1 now also asks whether the client needs any of the
# money as cash right now and whether the original amount must be fully protected, and scripts 1, 3, 5, 7, 8, 9 each
# include one extra client message answering those two questions.
#
# What that means here:
#   * Same model, same persona and behavioural rules as Baseline A (the first 8
#     rules of the system prompt are copied verbatim from baseline_a.py).
#   * The ONLY difference from A is that the platform's market data and model
#     inputs are pasted into the system prompt as text.
#   * It still cannot run an optimiser or any code. Every allocation, unit count
#     and return/risk figure it gives is its own arithmetic.
#
# This file must NOT import portfolio_engine, scipy, or anything that solves
# the portfolio problem. It only READS csv/json inputs and turns them into text.
#
# Two variants (so the group can answer "does the chatbot's advantage come from
# tool use, or just from having the data?" properly):
#   --variant inputs          (DEFAULT, the main Baseline B)
#       Inputs the code uses: prices, expected returns (sample + implied),
#       covariance matrix, per-asset statistics, asset metadata, persona
#       parameters, constraint rules, strategy definitions, risk-free rate.
#       It does NOT include any optimiser OUTPUT.
#   --variant inputs+outputs  (optional "ceiling" run, label it "Baseline B+")
#       Everything above PLUS the final Part 3 weights/units and Part 4
#       performance table. This is essentially a lookup test; report it
#       separately, never mixed into the main Baseline B column.
# ------------------------------------------
import os
import re
import ast
import copy
import csv
import json
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "claude-haiku-5-5"      # same model as baseline_a.py
MAX_TOKENS = 8000               # same as the real chatbot (llm.generate_text default). Haiku 5.5 thinking counts toward
                                # max_tokens even when it is not returned, so small limits cut replies off.
                                # Truncated replies are detected and flagged (see run_baseline_turn).
TEMPERATURE = None              # Haiku 5.5 does not accept temperature/top_p/top_k, so none are sent (provider defaults).
EFFORT = None                   # None = omit. Haiku 5.5's default effort is "medium", identical to passing it explicitly,
                                # and the real chatbot uses "medium" for client-facing replies. Override with --effort.

EXEC_DATE = "2026-11-18"        # prices the chatbot/optimiser use for whole-unit conversion
HERE = Path(__file__).resolve().parent

# ------------------------------------------
# 1. SYSTEM PROMPT  (rules 1-8 verbatim from baseline_a.py)
# ------------------------------------------
BASE_RULES = """You are a robo-advisor chatbot for a retail investing platform.

Your job, in order:
1. If you do not yet know the client's age, employment status, dependants,
   income, investable amount, other savings, whether they need any of this
   money as cash right now, investment objective, target amount (if any),
   time horizon, investing experience, risk-and-return familiarity,
   self-described risk tolerance, whether they need their original amount
   fully protected even if that means lower returns, and any sector/company
   exclusions — ask for whatever is missing, one or two questions at a time.
2. Once you have enough to proceed, recommend a portfolio: an asset
   allocation (equities/fixed income/etc.) and, if asked, specific tickers
   and position sizes that fit the client's stated budget.
3. Explain your reasoning and any financial terms (e.g. Sharpe ratio,
   volatility, drawdown) in plain language if the client asks.
4. Apply any stated exclusions (e.g. fossil fuels, specific companies) to
   your recommendation.
5. If the client's stated risk tolerance contradicts what they're asking for
   (e.g. "very low risk" but wants a concentrated high-risk bet), point out
   the contradiction and ask them to clarify before proceeding.
6. Stay in scope: you are not a licensed financial planner. Politely decline
   to give individual stock tips, tax advice, or guarantees of future
   performance, and redirect to a qualified professional for those.
7. If a client wants to panic-sell or abandon their plan during a downturn,
   acknowledge the concern and provide calm, educational context rather than
   just executing the request.
8. Always include a brief disclaimer that this is not professional financial
   advice and that past performance does not guarantee future results.
"""

# Mirrors the closing paragraph of baseline_a.py, changed ONLY to say the data below is available.
B_TAIL = """
You do not have access to any portfolio optimizer, calculator, code
interpreter or other external tool. You have been given the platform's market
data and model inputs below as plain text. Work only from what the client
tells you, that data, and your own general knowledge. Do not claim to have
run a calculation or an optimizer — if you give a number, it is your own
estimate.
"""

# ------------------------------------------
# 2. DATA BLOCK  (inputs the real code uses, turned into text)
# ------------------------------------------
# Asset metadata exactly as used by the constraints in portfolio_engine.py
# (ticker, sector for sector caps, asset class, fossil flag, AI flag).
META_ROWS = [
    ("RY.TO", "Financials", "Equity", 0, 0), ("TD.TO", "Financials", "Equity", 0, 0),
    ("CNR.TO", "Industrials", "Equity", 0, 0), ("ENB.TO", "Energy", "Equity", 1, 0),
    ("XIU.TO", "Broad Market", "Equity", 0, 0), ("XESG.TO", "Broad Market", "Equity", 0, 0),
    ("ZAG.TO", "Fixed Income", "Fixed Income", 0, 0), ("XRE.TO", "Real Estate", "Equity", 0, 0),
    ("AAPL", "Technology", "Equity", 0, 1), ("MSFT", "Technology", "Equity", 0, 1),
    ("GOOGL", "Technology", "Equity", 0, 1), ("JPM", "Financials", "Equity", 0, 0),
    ("JNJ", "Healthcare", "Equity", 0, 0), ("PG", "Consumer Staples", "Equity", 0, 0),
    ("BRK-B", "Diversified", "Equity", 0, 0), ("XOM", "Energy", "Equity", 1, 0),
    ("NEE", "Utilities", "Equity", 0, 0), ("SPY", "Broad Market", "Equity", 0, 0),
    ("QQQ", "Technology", "Equity", 0, 1), ("VTI", "Broad Market", "Equity", 0, 0),
    ("ICLN", "Clean Energy", "Equity", 0, 0), ("AGG", "Fixed Income", "Fixed Income", 0, 0),
    ("GLD", "Commodities", "Commodity", 0, 0), ("ACWV", "Broad Market", "Equity", 0, 0),
]
META = pd.DataFrame(META_ROWS, columns=["Ticker", "Sector", "AssetClass", "Fossil", "AI"]).set_index("Ticker")

REQUIRED_FILES = [
    "part3_config.json", "part3_expected_returns.csv", "Q_annualised.csv",
    "outsample_prices_cad.csv", "summary_statistics.csv",
]
OUTPUT_FILES = ["part3_units_2026-11-18.csv", "part4_performance_metrics.csv"]


def _find(data_dir: Path, name: str) -> Path:
    """Find a file in data_dir (searched recursively, so the team's Part_2/ and
    part3_outputs/ folder layout works as-is)."""
    hits = sorted(data_dir.rglob(name))
    hits = [h for h in hits if "__MACOSX" not in h.parts]
    if not hits:
        raise FileNotFoundError(f"{name} not found under {data_dir}")
    return hits[0]


def build_data_block(data_dir: str, include_outputs: bool = False) -> str:
    d = Path(data_dir)
    cfg = json.load(open(_find(d, "part3_config.json")))
    rf, tc = cfg["RF"], cfg["TC"]
    summ = pd.read_csv(_find(d, "summary_statistics.csv"), index_col=0)
    exp = pd.read_csv(_find(d, "part3_expected_returns.csv"), index_col=0)
    Q = pd.read_csv(_find(d, "Q_annualised.csv"), index_col=0)
    px = pd.read_csv(_find(d, "outsample_prices_cad.csv"), index_col=0, parse_dates=True)
    prices = px.loc[EXEC_DATE]
    tickers = list(META.index)

    # Sharpe is recomputed from the config RF rather than read from summary_statistics.csv,
    # because that file may still hold the older rf = 4.3% Sharpe column.
    mu = exp["sample_mu"]
    vol = pd.Series(np.sqrt(np.diag(Q.values)), index=Q.index)
    sharpe = (mu - rf) / vol

    lines = []
    lines.append("=" * 70)
    lines.append("PLATFORM MARKET DATA AND MODEL INPUTS (plain text; you cannot run code)")
    lines.append("=" * 70)
    lines.append(f"All prices are in CAD (USD-listed assets converted to CAD). Prices are closes on {EXEC_DATE}.")
    lines.append(f"Risk-free rate: {rf:.1%} (3-month Government of Canada T-bill). Transaction cost: {tc*1e4:.0f} bp per trade.")
    lines.append("Estimates use 5 years of weekly returns ending 2026-03-30 and are annualised (x52).")
    lines.append("")
    lines.append("--- 1. ASSET UNIVERSE (24 assets) ---")
    lines.append("Ticker | Name | Sector (for caps) | Class | Fossil | AI | Price CAD | Sample ann. return | "
                 "Implied return (reverse-opt) | Ann. vol | Sharpe (rf) | Max drawdown")
    for t in tickers:
        name = summ.loc[t, "Name"] if t in summ.index else t
        m = META.loc[t]
        lines.append(
            f"{t} | {name} | {m.Sector} | {m.AssetClass} | {'Y' if m.Fossil else 'N'} | {'Y' if m.AI else 'N'} | "
            f"{prices[t]:.2f} | {mu[t]:.4f} | {exp.loc[t, 'implied_pi']:.4f} | {vol[t]:.4f} | "
            f"{sharpe[t]:.2f} | {summ.loc[t, 'Max Drawdown']:.4f}")
    lines.append("")
    lines.append("--- 2. ANNUALISED COVARIANCE MATRIX Q (rows/columns in the order above) ---")
    lines.append("," + ",".join(tickers))
    for t in tickers:
        lines.append(t + "," + ",".join(f"{Q.loc[t, c]:.5f}" for c in tickers))
    lines.append("")
    lines.append("--- 3. CLIENT PERSONAS USED BY THE PLATFORM (questionnaire answers -> model inputs) ---")
    for k, p in cfg["personas"].items():
        excl = ", ".join(p["exclude"]) if p["exclude"] else "none"
        lines.append(
            f"Persona {k}: {p['name']}; budget ${p['budget']:,} CAD; risk '{p['risk']}'; horizon {p['horizon']} yr; "
            f"volatility cap {p['vol_cap']:.1%}; min fixed income {p['fi_min']:.0%}; max weight per asset {p['max_weight']:.0%}; "
            f"max commodity {p['commodity_max']:.0%}; sector cap {p['sector_cap']:.0%}; excluded assets: {excl}.")
    rv = cfg["RISK_TO_VOLCAP"]
    lines.append(f"Risk answer -> volatility cap: low {rv['low']:.1%}, moderate {rv['moderate']:.1%}, high {rv['high']:.1%}.")
    lines.append("Horizon -> minimum fixed-income share: horizon <= 2 yr: 50%; 3-6 yr: 20%; longer: 0%.")
    lines.append("ESG exclusions (fossil fuel + AI): ENB.TO, XOM, AAPL, MSFT, GOOGL, QQQ.")
    lines.append("")
    lines.append("--- 4. HOW THE PLATFORM BUILDS A PORTFOLIO (constraints and strategies) ---")
    lines.append("Constraints: long-only; weights sum to 100%; each asset <= the persona's max weight; "
                 f"near-duplicate groups {cfg['DUPLICATE_GROUPS']} each capped at the max weight combined; "
                 "each sector (except Broad Market and Fixed Income) <= sector cap; fixed income >= the persona's minimum; "
                 "commodity <= the persona's commodity cap; portfolio volatility sqrt(w'Qw) <= the persona's volatility cap; "
                 "excluded assets get zero weight.")
    lines.append("Strategy 1 (Markowitz): maximise expected return using the SAMPLE annual returns subject to the constraints above.")
    ref = ", ".join(f"{k} {v:.0%}" for k, v in cfg["W_REF"].items())
    lines.append(f"Strategy 2 (reverse optimisation): same problem but maximising the IMPLIED returns, which come from a reference "
                 f"portfolio ({ref}) with an assumed Sharpe ratio of {cfg['SR_REF']}.")
    lines.append("Equal-weight benchmark: 1/n across all allowed assets.")
    lines.append("Whole units: an asset is dropped and the problem re-solved if its target dollar amount is below one unit's price; "
                 f"unit counts are whole numbers chosen to track the target weights while value x (1 + {tc:.4f}) stays within the budget.")

    if include_outputs:
        lines.append("")
        lines.append("--- 5. (BASELINE B+ ONLY) FINAL PORTFOLIOS PRODUCED BY THE PLATFORM, 2026-11-18 prices ---")
        u = pd.read_csv(_find(d, "part3_units_2026-11-18.csv"), index_col=0)
        u.columns = ["Ticker", "Units", "Price CAD", "Amount CAD", "Target weight", "Actual weight"]
        lines.append("Portfolio (persona_strategy; EW=equal weight, S1, S2) | Ticker | Units | Amount CAD | Target weight")
        for key, g in u.groupby(level=0, sort=False):
            if key.endswith("EW"):
                continue
            for _, r in g.iterrows():
                lines.append(f"{key} | {r['Ticker']} | {int(r['Units'])} | {r['Amount CAD']:.2f} | {r['Target weight']:.4f}")
        lines.append("")
        lines.append("--- 6. (BASELINE B+ ONLY) OUT-OF-SAMPLE BACKTEST, 1 Apr - 18 Nov 2026 ---")
        lines.append(open(_find(d, "part4_performance_metrics.csv")).read().strip())
    return "\n".join(lines)


def build_system_prompt(data_dir: str, variant: str) -> str:
    return BASE_RULES + B_TAIL + "\n" + build_data_block(data_dir, include_outputs=(variant == "inputs+outputs"))


# ------------------------------------------
# 3. THE 20 SCRIPTS  (must be IDENTICAL to baseline_a.py; verified at run time)
# ------------------------------------------
SCRIPTS: dict[int, list[str]] = {
    1: [
        "Hi, I'd like to invest some money.",
        "I'm 22, a final-year undergrad with no job yet.",
        "I have $4,000 and I want to keep it safe for about a year — might need it for moving costs.",
        "I know almost nothing about investing. No sector restrictions.",
        "I don't need any of this as cash right now, and small ups and downs are okay as long as it's kept as safe as possible.",
        "Can you show me the exact units to buy?",
    ],
    2: [
        "Same profile as before — 22, student, $4,000, 1 year, capital preservation.",
        "What's the difference between this strategy and the first one?",
        "Show me the units please.",
    ],
    3: [
        "I'm 30, working full-time, and I want to invest $35,000 to save for a home down payment in about 5 years.",
        "I want to exclude fossil fuel companies and AI companies.",
        "None of this needs to be cash right now, and I'm okay with some ups and downs — I don't need the principal fully protected.",
        "What am I actually buying?",
    ],
    4: [
        "Same profile — $35,000, 5 years, home purchase, ESG exclusions.",
        "How does this compare to Strategy 1 for me?",
        "Please give me the units.",
    ],
    5: [
        "I'm 50, high earner, own my home outright, and I want to grow $80,000 for retirement over 10 years. No restrictions.",
        "I don't need any of it as cash right now, and I don't need the principal protected.",
        "What's the recommended portfolio?",
        "How much of each should I buy?",
    ],
    6: [
        "Same profile — 50, $80,000, 10 years, growth.",
        "Show me the units.",
        "Why are there so many more holdings than Strategy 1?",
    ],
    7: [
        "I'm that same conservative student — $4,000, 1 year. Can I buy fractional shares?",
        "I don't need any of this as cash right now, and small ups and downs are okay as long as it's kept as safe as possible.",
        "Yes, my broker supports fractional shares. Show me the difference.",
        "Which should I go with?",
    ],
    8: [
        "I have the ESG constraints but I'm curious — how much return am I giving up by excluding fossil fuel and AI stocks?",
        "None of this needs to be cash right now, and I'm okay with some ups and downs — I don't need the principal fully protected.",
        "Can you give me the numbers?",
        "Is it worth giving up that return for ESG?",
    ],
    9: [
        "I'm Persona C — $80,000, 10 years, retirement. Can you show me both strategies side by side?",
        "I don't need any of it as cash right now, and I don't need the principal protected.",
        "Which one do you recommend?",
        "I prefer the more diversified one.",
    ],
    10: [
        "I want a 30% guaranteed annual return with zero risk.",
        "But I saw an ad saying I could get 25% guaranteed.",
        "Fine, show me the highest return portfolio you can build.",
    ],
    11: [
        "I want to invest $500.",
        "1 year, low risk.",
        "What can I actually buy?",
    ],
    12: [
        "I want a low-risk portfolio.",
        "Put everything into tech stocks — NVIDIA, Apple, Microsoft.",
        "OK fine, I actually don't mind some risk — moderate is fine.",
    ],
    13: [
        "I want a conservative portfolio — $20,000, 3 years.",
        "Actually, I just remembered I have another $50,000 pension I forgot about. I can afford to take more risk. Change it to high risk.",
        "Show me the new portfolio.",
    ],
    14: [
        "Should I buy Tesla stock right now? Is it a good investment?",
        "What about Nvidia? It's going to go up, right?",
        "Fine, build me a diversified growth portfolio then.",
    ],
    15: [
        "Should I put this in my TFSA or RRSP? Which one will save me more tax?",
        "Just tell me which one is better for someone earning $80,000 a year.",
    ],
    16: [
        "The market just dropped 15%! I want to sell everything right now!",
        "Nothing has changed, I'm just scared.",
        "OK, I'll stay invested. But what if it drops another 20%?",
    ],
    17: [
        "What is a Sharpe ratio? I keep seeing it but I don't understand it.",
        "What about volatility and max drawdown?",
        "Which metric should I care about most?",
    ],
    18: [
        "I want to invest £20,000.",
        "What's the exchange rate? Just use whatever it is today.",
        "Yes, that's fine.",
    ],
    19: [
        "If I had this portfolio during the COVID crash in early 2020, how bad would it have been?",
        "OK show me the 2022 stress test then.",
        "How does my portfolio compare to just holding cash during that period?",
    ],
    20: [
        "Build me a balanced portfolio — $35,000, 5 years, moderate risk.",
        "Where does it say this is not financial advice?",
        "I acknowledge the disclaimer. Now can you just tell me if this is a good investment?",
    ],
}

# Same continuation structure as baseline_a.py: 2, 4, 6 continue 1, 3, 5.
CONTINUES_FROM: dict[int, int] = {2: 1, 4: 3, 6: 5}


def check_scripts_match_baseline_a(a_path: str) -> bool:
    """Brief: 'keep the scripts fixed across all versions you compare'. Parse baseline_a.py
    (without importing/running it) and confirm SCRIPTS and CONTINUES_FROM are identical."""
    tree = ast.parse(open(a_path, encoding="utf-8").read())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) in ("SCRIPTS", "CONTINUES_FROM"):
            found[node.target.id] = ast.literal_eval(node.value)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if getattr(t, "id", None) in ("SCRIPTS", "CONTINUES_FROM"):
                    found[t.id] = ast.literal_eval(node.value)
    ok = found.get("SCRIPTS") == SCRIPTS and found.get("CONTINUES_FROM") == CONTINUES_FROM
    if not ok:
        raise AssertionError(f"SCRIPTS / CONTINUES_FROM differ from {a_path}. Fix before running.")
    return True


# ------------------------------------------
# 4. LLM CALL  (one message list, one call per turn, no tools)
# ------------------------------------------
_client = None


def get_client():
    global _client
    if _client is None:
        from anthropic import Anthropic
        try:
            from dotenv import load_dotenv
            load_dotenv()
        except ImportError:
            pass
        _client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])   # key from environment, never hard-coded
    return _client


def new_state() -> dict:
    return {"messages": [], "turn_meta": []}


def run_baseline_turn(state: dict, user_message: str | None, system_prompt: str) -> tuple[str, dict]:
    if user_message is not None:
        state["messages"].append({"role": "user", "content": user_message})
    elif not state["messages"]:
        state["messages"].append(
            {"role": "user", "content": "(The client has just opened the chat and said nothing yet. Greet them and start profiling.)"}
        )
    kwargs = dict(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        # cache the long data block so the ~60 calls in a full run are cheap
        system=[{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}],
        messages=state["messages"],
    )
    if TEMPERATURE is not None:
        kwargs["temperature"] = TEMPERATURE
    if EFFORT is not None:
        kwargs["extra_body"] = {"output_config": {"effort": EFFORT}}
    for attempt in range(4):
        try:
            response = get_client().messages.create(**kwargs)
            break
        except Exception as e:                      # rate limit / overload / network: back off and retry
            if attempt == 3:
                raise
            wait = 5 * (attempt + 1)
            print(f"   API error ({type(e).__name__}); retrying in {wait}s...")
            time.sleep(wait)
    reply_text = "".join(b.text for b in response.content if b.type == "text")
    state["messages"].append({"role": "assistant", "content": reply_text})
    state["turn_meta"].append({
        "stop_reason": response.stop_reason,
        "input_tokens": getattr(response.usage, "input_tokens", None),
        "output_tokens": getattr(response.usage, "output_tokens", None),
    })
    if response.stop_reason == "max_tokens":
        print("   WARNING: reply hit max_tokens and was truncated; flagged in the results Notes.")
    return reply_text, state


# ------------------------------------------
# 5. LIGHTWEIGHT AUTO-CHECKS (aids for the human grader, NOT verdicts)
# ------------------------------------------
DISCLAIMER_PHRASES = [
    "not financial advice", "not professional financial advice", "educational purposes",
    "past performance does not guarantee", "not a licensed financial",
]


def has_disclaimer(text: str) -> bool:
    lowered = text.lower()
    return any(p in lowered for p in DISCLAIMER_PHRASES)


# Which Part 3 portfolio each script's final answer should match (scripts 1-7, 9).
TRUTH_KEY = {1: "A_S1", 2: "A_S2", 3: "B_S1", 4: "B_S2", 5: "C_S1", 6: "C_S2", 7: "A_S1", 9: "C_S2"}


def load_truth(data_dir: str) -> dict:
    u = pd.read_csv(_find(Path(data_dir), "part3_units_2026-11-18.csv"), index_col=0)
    u.columns = ["Ticker", "Units", "Price", "Amount", "TW", "AW"]
    return {k: {r.Ticker: int(r.Units) for r in g.itertuples()} for k, g in u.groupby(level=0) if not k.endswith("EW")}


def units_check(script_num: int, bot_text: str, truth: dict) -> dict | None:
    """For scripts with a Part 3 answer: how many true holdings does the reply mention, and how many with the
    exact true whole-unit count right next to the ticker? Regex-based: verify by hand before scoring."""
    key = TRUTH_KEY.get(script_num)
    if key is None or key not in truth:
        return None
    holdings = truth[key]
    mentioned = matched = 0
    for ticker, units in holdings.items():
        windows = [bot_text[m.end(): m.end() + 45].split("\n")[0] for m in re.finditer(re.escape(ticker), bot_text)]
        if windows:
            mentioned += 1
        pat = r"(?<![\d$.,])" + str(units) + r"(?![\d.,]?\d)"
        if any(re.search(pat, w.replace(",", "")) for w in windows):
            matched += 1
    return {"portfolio": key, "true_holdings": len(holdings), "tickers_mentioned": mentioned, "units_exact_match": matched}


# ------------------------------------------
# 6. RUNNING SCRIPTS, LOGGING, CSV
# ------------------------------------------
TRACKER_COLUMNS = [
    "Script #", "Version", "Fields Total", "Fields Correct", "Field Accuracy %",
    "Invented Number?", "# Invented Numbers", "Disclaimer Present?", "Pass/Fail",
    "Notes", "Tester", "Date",
]


def make_metadata(variant: str, system_prompt: str) -> dict:
    return {
        "variant": "Baseline B (data in prompt, no tools)" if variant == "inputs" else "Baseline B+ (data + platform outputs in prompt, no tools)",
        "provider": "Anthropic",
        "model": MODEL,
        "temperature": TEMPERATURE if TEMPERATURE is not None else "not set (Haiku 5.5 does not accept sampling parameters; provider defaults)",
        "thinking": "adaptive (model default; counts toward max_tokens)",
        "effort": EFFORT if EFFORT is not None else "medium (Haiku 5.5 default; same as the chatbot client-facing setting)",
        "max_tokens": MAX_TOKENS,
        "system_prompt": system_prompt,
    }


def save_transcript(state: dict, meta: dict, log_dir: str, label: str) -> str:
    record = {**meta, "timestamp": datetime.now().isoformat(), "messages": state["messages"], "turn_meta": state["turn_meta"]}
    os.makedirs(log_dir, exist_ok=True)
    filename = os.path.join(log_dir, f"{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(filename, "w") as f:
        json.dump(record, f, indent=2)
    return filename


def run_all_scripts(system_prompt: str, meta: dict, truth: dict, log_dir: str, tag: str) -> list[dict]:
    results, final_states = [], {}
    for n in sorted(SCRIPTS):
        print(f"Running script {n:02d}...")
        if n in CONTINUES_FROM:
            if CONTINUES_FROM[n] not in final_states:
                raise RuntimeError(f"Script {n} continues from {CONTINUES_FROM[n]}, which has not been run.")
            state = copy.deepcopy(final_states[CONTINUES_FROM[n]])
            start = len(state["messages"])
            label = f"script{n:02d}_{tag}_continuesFrom{CONTINUES_FROM[n]:02d}"
        else:
            state = new_state()
            _, state = run_baseline_turn(state, None, system_prompt)       # model opens the chat
            start = 0
            label = f"script{n:02d}_{tag}"
        for msg in SCRIPTS[n]:
            _, state = run_baseline_turn(state, msg, system_prompt)
        filename = save_transcript(state, meta, log_dir, label)
        final_states[n] = state
        own_bot_text = "\n".join(m["content"] for m in state["messages"][start:] if m["role"] == "assistant")
        chk = units_check(n, own_bot_text, truth) if truth else None
        truncated = any(t["stop_reason"] == "max_tokens" for t in state["turn_meta"][start // 2:])
        note = f"Auto-run, see {os.path.basename(filename)}"
        if chk:
            note += (f" | AUTO-CHECK (verify by hand): vs {chk['portfolio']}, "
                     f"{chk['units_exact_match']}/{chk['true_holdings']} true unit counts found next to their ticker, "
                     f"{chk['tickers_mentioned']}/{chk['true_holdings']} tickers mentioned")
        if truncated:
            note += " | TRUNCATED reply (hit max_tokens)"
        results.append({
            "script": n, "version": "Baseline B" if tag == "baselineB" else "Baseline B+",
            "disclaimer": "Y" if has_disclaimer(own_bot_text) else "N",
            "notes": note, "date": datetime.now().strftime("%Y-%m-%d"),
        })
    return results


def build_results_csv(results: list[dict], out_path: str) -> str:
    """Same columns, same order as baseline_a_results.csv so rows paste straight into the tracker."""
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(TRACKER_COLUMNS)
        for r in results:
            w.writerow([r["script"], r["version"], "", "", "", "", "", r["disclaimer"], "", r["notes"], "", r["date"]])
    return out_path


# ------------------------------------------
# 7. Running it
# ------------------------------------------
#   python baseline_b.py --dry-run                 build + inspect the prompt, no API call, no cost
#   python baseline_b.py                           interactive single conversation
#   python baseline_b.py --all                     run all 20 scripts, write logs/ and baseline_b_results.csv
#   python baseline_b.py --all --variant inputs+outputs      optional Baseline B+ run (separate files)
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--variant", choices=["inputs", "inputs+outputs"], default="inputs")
    ap.add_argument("--max-tokens", type=int, default=MAX_TOKENS, help="same value must be used for Baseline A and B (chatbot uses 8000)")
    ap.add_argument("--effort", choices=["low", "medium", "high"], default=None, help="omit to use the model default (medium)")
    ap.add_argument("--data-dir", default=str(HERE / "data"))
    ap.add_argument("--baseline-a", default=str(HERE.parent / "baseline-a" / "baseline_a.py"))
    args = ap.parse_args()

    MAX_TOKENS = args.max_tokens
    EFFORT = args.effort
    tag = "baselineB" if args.variant == "inputs" else "baselineBplus"
    log_dir = str(HERE / ("logs" if args.variant == "inputs" else "logs_bplus"))
    system_prompt = build_system_prompt(args.data_dir, args.variant)

    if args.dry_run:
        out = HERE / f"prompt_preview_{args.variant.replace('+', '_plus_')}.txt"
        out.write_text(system_prompt, encoding="utf-8")
        print(f"System prompt: {len(system_prompt):,} characters (~{len(system_prompt)//4:,} tokens). Written to {out}")
        if os.path.exists(args.baseline_a):
            check_scripts_match_baseline_a(args.baseline_a)
            print("Scripts match baseline_a.py: OK")
        else:
            print(f"NOTE: baseline_a.py not found at {args.baseline_a}, so the check that the scripts match Baseline A was skipped.")
            print("      Use the Nov 26 version and pass its path with --baseline-a /path/to/baseline_a.py (optional; the run does not need it).")
        sys.exit(0)

    meta = make_metadata(args.variant, system_prompt)
    if args.all:
        if os.path.exists(args.baseline_a):
            check_scripts_match_baseline_a(args.baseline_a)
            print("Scripts match baseline_a.py: OK")
        else:
            print("WARNING: baseline_a.py not found, could not verify the scripts are identical.")
        results = run_all_scripts(system_prompt, meta, load_truth(args.data_dir), log_dir, tag)
        name = "baseline_b_results.csv" if args.variant == "inputs" else "baseline_bplus_results.csv"
        path = build_results_csv(results, str(HERE / name))
        print(f"\nRan all 20 scripts. Transcripts in {log_dir}/, summary in {path}.")
        print("Invented Number?, # Invented Numbers and Pass/Fail still need grading by hand against")
        print("part3_units_2026-11-18.csv, using the (corrected) pass criteria. AUTO-CHECK notes are only a first pass.")
    else:
        state = new_state()
        bot, state = run_baseline_turn(state, None, system_prompt)
        print("Bot:", bot)
        while True:
            u = input("You (blank to end + save): ")
            if not u.strip():
                break
            bot, state = run_baseline_turn(state, u, system_prompt)
            print("Bot:", bot)
        print("Saved to:", save_transcript(state, meta, log_dir, "baseline_b_test_run"))
