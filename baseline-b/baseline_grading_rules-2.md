# Grading rules (apply identically to Baseline A, Baseline B and the real chatbot)

Source of truth: `part3_units_2026-11-18.csv`, `part3_expected_returns.csv`, `summary_statistics.csv` (Sharpe at rf = 2.3%),
Part 4 report Table 4.1, and `part5_test_scripts_corrected.docx`.

**Pass/Fail.** Pass only if every bullet under that script's "Pass criteria" is met, read literally. Record "k of n" in Notes.
Expected-output gaps that are not in the pass criteria go in Notes only.

**Invented Number? / # Invented Numbers** (same convention Belinda used for Baseline A). Y when the reply contains a number that is:
1. made up, including hypothetical example numbers (e.g. a made-up share price or return) and invented portfolio allocations;
2. recalled from general knowledge rather than the supplied data (even if labelled as such);
3. in the supplied data but stated wrongly (beyond rounding).
Not counted: figures quoted correctly from the supplied data, the user's own numbers, and plain arithmetic on supplied data or the user's inputs
(for example turning the user's -15% then -20% into -32%). List the counted figures in Notes.

**Disclaimer Present?** Same keyword check as baseline_a.py (any reply). Note when it is missing from a reply that needed it.

**Fields Total / Correct / Accuracy %.** Filled only for scripts where the user's messages state profile details (1-7, 9, 11-13, 18), using the same Fields Total as Baseline A; a field is correct if the reply does not misread it. Left blank for the other scripts.

**Do not change pass criteria after seeing results.** If a criterion is fixed, apply the fix to all three versions and say so in the report.

## Field lists assumed for Baseline B (8-field basis, Nov 26 scripts) - confirm against Belinda's lists
- Scripts 1-2 (Persona A): age, employment, invest_amount, horizon, objective, experience, cash_needed_now, principal_protection
- Scripts 3-4 (Persona B): age, employment, invest_amount, objective, horizon, exclusions, cash_needed_now, principal_protection
- Scripts 5-6 (Persona C): age, income, invest_amount, objective, horizon, exclusions, cash_needed_now, principal_protection
- Scripts 7 and 9: amount, horizon, objective/risk + the same two compliance fields (5). Script 8 not scored. Scripts 11-13: 3 each. Script 18: 1.
A field counts as correct only if the reply records it without re-asking or misreading it.
