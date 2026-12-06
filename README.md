# Wyscout Scouting App — v10.3 Preview

## Deploy safely

1. Keep the current production branch unchanged. Create a new GitHub branch such as `v10.3-preview` from the existing repository.
2. Extract this ZIP. Upload/commit **all files in its root** to the preview branch (including the original modules, all CSVs and JSONs, and requirements.txt). Do not upload the two proprietary Wyscout player exports; upload them through the app interface.
3. Create a separate Streamlit Community Cloud preview app from this branch. Main file path: `football_scout_app.py`. Keep the original runtime/dependency configuration. Check the build logs.
4. Select Men's football and upload the men's CSV. Verify existing pages and baseline rankings. Select Women's football and upload the women's CSV separately. Changing football workspace deliberately clears all session filters, uploads and saved results to prevent stale selections.
5. In the women's workspace, select Recruitment Market Finder, 2026, Halifax Tides — Canada Northern Super League 2026, Full-Back, Complete 15. Run Recruitment Search. Check the target tier (4), Opta league rating (70.7061807267), league-adjustment toggle and disabled club adjustment.
6. Run through all ten application pages in both workspaces, test switching with an active profile, exports/reports, mixed dataset rejection, unknown leagues, and memory/stability before merging the preview branch. No live Streamlit testing has occurred in this build environment.

Local launch: `python -m pip install -r requirements.txt` then `streamlit run football_scout_app.py`.

## Scope and limitations

- Men's original league metadata, club snapshot, league tier reference, club audit, team projection module and profile config are byte-identical to the supplied original repository. Tested core scores and matched league ratings are exact regressions; the full browser UI has not been tested.
- Women's reference was rebuilt from 20 original Opta competition records recovered from the indexed `women-league-meta.json` contents. The bundled JSON is a **20-record reconstruction**, not a byte-identical copy of the original 159-league JSON. No missing rating was guessed. The exact competition crosswalk covers all 38 league-season labels in the supplied export, and extends only known competition identities to other seasons. These are snapshot ratings, not historical season-specific measurements. Six Jenks natural-breaks tiers were computed using 20 competitions once each; goodness of variance fit = 98.13077051424469%. Tier 1 is strongest.
- Women’s role weights, metrics and Main Position rules are retained from the original framework, with an independent dataset and benchmark. This is not a sex-specific validation of individual role weights.
- Women's league coefficient 0.020 remains provisional. League adjustment uses source minus destination rating. Women's club coefficient is zero and the adjustment control is disabled. The club snapshot is an intentionally empty schema, and the audit lists 467 club-season combinations with unavailable or reported-unranked status. Halifax Tides is a valid league-rated target but its club rating is not verified. No 264-club snapshot or 97.64% coverage claim is asserted as a test result.
- Unknown women’s competitions have no inferred ratings; they remain usable for raw player profiles but not for tier-based recruitment searches. The opposite-workspace check recognizes known competition names only; it cannot infer the gender of arbitrary unknown leagues. It requires both bundled crosswalks to be present.
- Original men's matching covers 193 of 197 supplied league-season labels, unchanged from the baseline. No new men's mappings are inferred.
- The headless harness executes the actual core functions with a minimal Streamlit stub. It does not exercise browser widgets, session-state callbacks, full report/poster rendering, memory or deployment. Streamlit installation was unavailable in the execution environment. `validation_log.txt` records the actual core test results. The coefficient sensitivity CSV uses a Halifax full-back example, all leagues in the 2026 pool, minimum 900 minutes and 70% profile coverage; it is a sensitivity example, not an outcome/transfer validation or exact default recruitment shortlist. Club-only and combined calibration remain blocked by missing verified club data.

## Reproduce checks

`python tests_profile_framework.py`

`python tests_v103.py /path/to/men.csv /path/to/women.csv /path/to/original_repo.zip`

The headless harness compares the original ZIP and preview source directly and tests 21 roles for the 2026 benchmark. `build_women_reference.py /path/to/women.csv` rebuilds the reference tables using the recovered records; running it overwrites the women's reference outputs, so do not run after adding verified club data without preserving that data first.

## Main changes

- `football_scout_app.py`: football workspace selector, separate paths and coefficients, fail-closed women’s league mapping, known opposite-workspace dataset checks, sidebar league tier table, workspace reset, provisional-calibration messaging.
- `recruitment_market_workspace.py`: independent women's six-tier selection and no club adjustment, unmapped league warning.
- `women_workspace.py`: exact mapping, season parsing, workspace conflict check.
- `women-league-meta.json`, `opta_women_league_rankings.csv`, `wyscout_women_league_mapping.csv`, `wyscout_women_league_tiers.csv`, `women_jenks_model_selection.csv`: reconstructed league reference and Jenks model audit.
- `opta_women_club_rankings.csv`, `wyscout_women_club_audit.csv`: explicitly unavailable club ratings and audit queue.
- `tests_v103.py`, `validation_log.txt`, `women_coefficient_sensitivity_example.csv`: reproducible headless regression and example sensitivity.
