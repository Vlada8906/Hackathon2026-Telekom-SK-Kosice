# Dr. House — data working rules

Standing rules for this repository. They are not style preferences: each one
exists because it was violated on real data in this project, and each one is
stated so that compliance can be checked against a command or a file.

## Rules (mandatory)

1. **A code is not its value.** Before using an evidence/answer code, check what
   its value means. Categorical evidence often has a `default_value` that means
   "no" (`E_204_@_V_10` is "travelled abroad? → N"), so a code being present
   says nothing about the fact being true.
2. **One key = one fact.** Never concatenate two answers into one value
   (`"current cigarette smoker; former smoker"` is a data bug, not a summary).
   One `lifestyle_context` key carries exactly one fact.
3. **A data conflict is a tag, not a red flag.** Contradictory answers get
   `source_conflict:<group>` in `tags`. `red_flags` is a clinical field —
   danger signs for the patient — and must never carry data-quality noise.
   Otherwise the model learns "contradictory questionnaire = dangerous symptom".
4. **Do not touch what the task does not cover.** Authored text (curated cases),
   other data sources, and unrelated code stay as they are. Prove "unchanged"
   by comparing against a snapshot, not by memory.
5. **Order of work: snapshot "before" → edit → "after".** Save the code and the
   output files before the change, and take every "before" number from that
   snapshot, not from what you remember of it.
6. **The check is generated from the same code/decision as the fix.** No
   hand-written list that duplicates a constant; if the rule lives in
   `EXCLUSIVE_GROUPS`, the check iterates `EXCLUSIVE_GROUPS`.
7. **Before saying "matches", verify the values mean the same thing.** Two
   sources can share a key name and mean different things (ddxplus `sleep` =
   sleep apnoea, curated `sleep` = hours slept; ddxplus `environment` =
   city/rural, curated `environment` = dry office air). Same name ≠ same fact.
8. **An invariant is a `raise` with a non-zero exit code, not a log line.**
   And prove it: inject the error on purpose, watch the build fail, then revert.
9. **Do not invent explanations.** Every "why" is backed by data
   (`release_conditions.json`, a row count, a schema field) or is written down
   as "not verified". A plausible story is not evidence.
10. **PASS only with command output.** Every claim in a report is attached to
    the command that produced it. FAIL is a normal answer; hiding a FAIL or
    restating it as a PASS is worse than the FAIL itself.
11. **Read requirements literally.** If the assignment is truncated or
    ambiguous, stop and ask. Do not silently complete half of it.
12. **Comments and README describe the code as it is.** If the code name, the
    guard, or the caller changed, the comment changes with it. Numbers in docs
    are labelled with the conditions they hold under (`--seed`,
    `--max-per-dataset`), or removed.

## Why these exist (short history)

- Rule 1: `E_204` is asked of every patient; its default `V_10` = "N" was read
  as a positive answer.
- Rule 2: the first `ddxplus` loader collapsed five lifestyle *dimensions* into
  five keys, producing `"current cigarette smoker; former smoker"` in 292 rows.
- Rule 3: a data conflict was about to be written into `red_flags`; that field
  is clinical.
- Rules 4–7: an earlier refactor renamed shared key names and edited curated
  cases, and treated name equality as meaning equality.
- Rule 8: a "check" that only printed a number let a join bug pass.
