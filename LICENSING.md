# Third-Party Licence Audit

Every upstream artifact this project touches, verified against a **primary
source** (the LICENSE file itself or the dataset card), not inferred from
secondary summaries. Nothing upstream is redistributed until its row reads GO.

**Verified: 2026-08-15.** Re-verify before the camera-ready: licences change
(Semgrep's rule licence did), and an archived repo can move.

## Decision summary

| Artifact | Licence | Redistribute derivatives? | Verdict |
|---|---|---|---|
| BigCodeBench (repo + HF dataset) | Apache-2.0 | Yes (§2, §4) | **GO** |
| EvalPlus / HumanEval+ / MBPP+ | Apache-2.0 (+MIT subtree) | Yes | **GO** |
| OpenAI HumanEval | MIT | Yes | **GO** |
| MBPP | Apache-2.0 upstream / CC-BY-4.0 on HF | Yes, with attribution | **GO** (satisfy both) |
| ClassEval | MIT | Yes | **GO** (not used; excluded on quality grounds) |
| LiveCodeBench — harness code | MIT | Yes | GO (code only) |
| LiveCodeBench — problems/tests | `license: cc`, unspecified; content originates from LeetCode/AtCoder/Codeforces | **No** | **NO-GO** |
| pytest, Flake8, Radon | MIT | Yes | **GO** |
| Bandit | Apache-2.0 | Yes | **GO** |
| mutmut | BSD-3-Clause | Yes | **GO** |
| Semgrep CE engine | LGPL-2.1 | Yes (separate process) | **GO** — do not vendor |
| Semgrep Registry rule packs | Semgrep Rules License v1.0 (proprietary) | **No** | **CAUTION** — results only |

## Substrates selected, and why the licence supported the choice

**BigCodeBench-Hard** and **HumanEval+/MBPP+** are both Apache-2.0, which grants
derivative works explicitly. Apache-2.0 §2 grants a "perpetual … irrevocable"
right to "prepare Derivative Works of … and distribute", and §4 permits
redistribution "with or without modifications". Reorganising existing tests into
a public/hidden split is squarely a derivative work. Neither licence contains a
field-of-use, no-derivatives, or benchmark-integrity clause.

**BigCodeBench's GitHub repo is archived** (read-only). Archiving is not a
licence revocation, and the Apache grant is irrevocable by its own terms; the
HuggingFace dataset remains live and ungated as an independent primary source.
We pin the commit SHA and keep a copy of the LICENSE text under `LICENSES/`.

## Obligations we must satisfy

1. **Apache-2.0 §4(a)** — ship a copy of the licence with the artifact.
2. **Apache-2.0 §4(b)** — every file we modified must carry a prominent notice
   saying we changed it. Satisfied, but not the way this document previously
   claimed: it said the split generator writes such a header into every derived
   test file automatically. It does not, and no derived test *files* exist to
   carry one — `build_splits.py` emits JSON manifests holding test **method
   names** only, and the grading scripts are assembled in memory at run time.
   The obligation is met instead by `NOTICE.md`, which states what we derived
   and how it differs, plus the in-file notice on the one vendored source file
   (`substrates/evalplus_coercion.py`). If we ever ship derived test source, the
   header must be added and automated then.
3. **Apache-2.0 §4(c)** — retain all upstream copyright/attribution notices.
4. **Apache-2.0 §6 (trademarks)** — describe the artifact as *derived from*
   BigCodeBench; never present it as an official release of it.
5. **CC-BY-4.0 (MBPP)** — creator identification, copyright notice, licence URI,
   and an explicit indication that the material was modified.
6. **MIT (HumanEval, and the EvalPlus `evalplus/eval/` subtree)** — reproduce the
   copyright and permission notice.
7. **BSD-3-Clause (mutmut)** — retain the notice; do not use the project name to
   endorse our work.
8. **No blanket relicensing.** Our own code ships Apache-2.0; the derived dataset
   ships CC-BY-4.0 *with a per-source provenance table* recording that
   BigCodeBench/EvalPlus-derived rows remain Apache-2.0 and MBPP-derived rows
   remain CC-BY-4.0. Mixing is permitted; relicensing upstream material is not.

## Hard prohibitions (these would be licence violations)

- **Do not redistribute LiveCodeBench problem statements or test cases.** Its HF
  card declares only `license: cc` with no variant or version, and its content is
  collected from LeetCode/AtCoder/Codeforces — third-party material LiveCodeBench
  cannot sublicense. *We avoid this entirely by not using LiveCodeBench.* If it is
  ever added, ship task IDs and a fetch script only.
- **Do not ship Semgrep rule YAML** in the artifact or quote substantial rule
  bodies in the paper. The Semgrep Rules License v1.0 permits "internal business
  purposes" only and expressly forbids distributing the rules "or any portion" of
  them. Publishing *scan results* is unrestricted — the licence covers the rules,
  not their output — so we report finding counts, rule IDs, severities and
  locations, and name the ruleset used for reproducibility.
- **Do not vendor the Semgrep binary or wheel.** As a separate invoked process,
  LGPL-2.1 imposes nothing on us; bundling it would trigger §6 relinking and
  source-offer obligations. We pin a version and let users install it.
- **Do not "correct" the ClassEval copyright line.** It names a different
  university than the repo owner; that is what the file says, and a licence
  notice is reproduced verbatim or not at all.

## Open item

**MBPP has two conflicting primary sources**: the upstream Google repo carries a
root Apache-2.0 with no licence statement in the `mbpp/` directory, while the
HuggingFace mirror asserts CC-BY-4.0. Both are permissive and neither blocks us,
and no authoritative statement reconciles them. **Mitigation: satisfy both** —
we include the Apache-2.0 notice *and* full CC-BY-4.0 attribution for
MBPP-derived rows. Conservative, and costs one paragraph.

## Verification procedure (repeat before camera-ready)

For each artifact: fetch the raw LICENSE from the canonical repo and the HF card
frontmatter; record the exact licence name and version, the URL, and the date;
read the full text for field-of-use, no-derivative, or use-restriction clauses;
confirm HF `gated: false`. Record the result here with the date. Do not rely on
GitHub's auto-detected licence badge alone — it reports `NOASSERTION` for Flake8
purely because of a non-standard header line, and one BigCodeBench README badge
points at a stale path.
