# Qwen4 failure atlas

[English](FAILURES.md) · [中文](FAILURES_zh.md) · [JSONL](../data/findings.jsonl) · [GitHub](https://github.com/VanGong1999/Qwen4-RepairLab)

Community study on one MetaX C550. The 43 synthesis entries and 60 earlier records overlap. These 103 notes cover model behavior, scoring, deployment and measurement limits. They cannot be counted as independent model defects. D26 updates G05.

Of 46,143 unique terminal events, 43,699 stopped normally and 2,444 hit length limits. Another 24 requests had no final status. Of the 16,306 redistributable responses, 7,230 carry existing failure labels. The samples were selected and checks varied across tasks. No global error rate is implied.

Linked entries point to public evidence. The rest summarize prior observations. Restricted prompts, private logs and identifiers are omitted. Start with `python3 repairlab.py replay` to inspect D32, D33, D35 and D36.

## Synthesis and follow-ups

| ID | Area | Observation and scope |
|---|---|---|
| D01 | Reasoning | Six unexpected closing tokens appeared in 9,044 generations. Reconstructing missing boundary metadata fixed the historical labels. |
| D02 | Reasoning | A Low prompt already had an opening delimiter. The first generated token opened it again. Check prompt and output together. |
| D03 | Reasoning | Three of 422 responses reached 4,096 tokens with reasoning still open and no final answer. The cause of prolonged reasoning remains unresolved. |
| D04 | Reasoning | In a Low/128 run, 36 of 42 truncations happened after reasoning closed. Budget for the final answer separately. |
| D05 | Reasoning | A token screen flagged ten exact periodic spans across four families. One role-play reply repeated a short fragment 125 times. |
| D06 | Reasoning | Seven of 479 AntiLoop examples shared one prefix and reached the cap. The 472 controls only lacked the detected pattern. |
| D07 | Measurement | The original phase 70 cross-tab contradicted its margins. Matching 100 prompts again gave 51 both stopped, 25 Low-only cuts, 4 Off-only cuts and 20 both cut. |
| D08 | Structured output | At a 256-token cap 1,413 of 13,534 outputs were cut. A cut on a refusal probe cannot establish a refusal. |
| [D09](https://huggingface.co/datasets/gong0907/StructTrace-Qwen4-Repair) | Structured output | The selected table failures contain 5,422 field or schema errors and 211 parse errors. Check identity, order, types and values. |
| D10 | Structured output | Composite table v5 had 227 full passes, 3,866 complete failures and 3 cuts out of 4,096. Program repairs are separate targets. |
| D11 | Structured output | After one feedback turn, 70 of 1,301 previous failures passed. 774 responses repeated the previous answer verbatim. |
| D12 | Structured output | All 40 XML answers used an invalid attribute prefix. Removing it offline repaired all 40. The frozen score stays zero. |
| D13 | Structured output | Prior validators flagged 193/256 SQLite, 102/192 entity-event and 16/64 constraint responses. Check each validator's scope. |
| D14 | Structured output | Of 410 inputs over 8,192 tokens, 38 outputs were cut. Of 193 inputs over 100,000 tokens, 21 were cut. The longest input was 119,896. |
| D15 | Agents | Three of 12 file tasks repeated a failed call. Four reached the file goal but exhausted the decision budget before reporting it. |
| D16 | Agents | A verifier admitted only v1 sources. A corrected export bound all six v2 episodes, two of which passed state checks. |
| D17 | Agents | All 32 files lacked a terminal LF. Comparing parsed state recovered 28 passes. The missing newline was already absent in the tool arguments. |
| D18 | Agents | Across 12 SQLite tasks, ten states matched, one completion claim was false and one requirement was ambiguous. Check the database. |
| D19 | Agents | Of 85 agent tasks, 83 ended naturally and 13 matched the frozen state. Keep receipts separate from goal completion. |
| D20 | Agents | In the first 200 v3 jobs, the revised audit bound all traces. 83 snapshots matched, 79 passed the entire contract. |
| D21 | Agents | The next 178 v3 jobs included a schema rejection and a truncation. 138 passed all checks, for 217/378 overall. |
| D22 | Agents | Of 200 v4 jobs, 186 ended in text, 11 hit call limits and three had execution exceptions. 57 passed the complete goal. |
| D23 | Agents | Requiring every readback after the last workspace mutation reduced 57 passes to 56. Declare the ordering rule before scoring. |
| D24 | Agents | Of 175 edit proposals, 42 had invalid JSON, three failed edit checks and four were incomplete. Of 126 tested, 28 passed, 97 failed and one hit an environment limit. |
| D25 | Measurement | An early export put one development item among 27 training candidates. The split gate was repaired and 34 regression checks passed. |
| D26 | Measurement | The later capture verified 8,000 tensors for 2,000 cases. Prefix flags were false on 284. Qualification for a normal-behavior study remains open. |
| D27 | Measurement | The final interrupted window recorded 108 terminal events for 132 requests. Keep 24 unresolved requests out of outcome estimates. |
| D28 | Runtime | An SSH listener remained reachable while session reuse failed. A fresh authenticated connection with the project configuration worked. |
| D29 | Runtime | Prefix caching was disabled. Starting a fresh process loaded the weights again. One cold initialization took about 117 seconds. |
| D30 | Runtime | In a 400-request short run with 128 submitted concurrently, 64 ran and 64 waited. Peak KV use reached 98.7% at about 219 aggregate output tokens/s over the run. |
| D31 | Runtime | The C550 BF16 expert shape lacked a specialized tuning table. Default fused execution still worked. Graph acceleration remains unverified. |
| [D32](../results/calctrace/evaluation.json) | Regression | The 64-token limit cut 69 base answers and zero CalcTrace answers. At 512 the base recovered to 84 correct final integers. |
| [D33](../results/calctrace/evaluation.json) | Regression | CalcTrace improved strict objects from 10 to 49, while losing 37 previously correct final integers and gaining two. Last-update accuracy fell from 16 to zero. |
| [D34](../results/calctrace/evaluation.json) | Regression | On 64 table development items the base, pilot and CalcTrace passed 4, 14 and 10. More training did not beat the pilot here. |
| [D35](../results/router/evaluation.json) | Regression | Both calculator pipelines scored 79/96. Inventory was often routed to a packing operation. Some reordered arguments were mathematically equivalent. |
| [D36](../results/router/evaluation.json) | Regression | A field-based fallback scored 86 and 87 with 16 fallback calls per arm. The rule was designed after viewing the failures. |
| [D37](../results/tooltrace/metrics.json) | Regression | ToolTrace fit 998 actions from 303 workflows. Lower training loss does not establish better task completion. |
| D38 | Structured output | All 50 graph answers parsed. 48 matched the schema, 44 got breadth-first traversal right and 44 got every field right. |
| D39 | Structured output | One frozen family each gave 39/40 YAML, 27/40 Markdown and 0/40 XML. Task type and serialization varied together. |
| D40 | Measurement | An invalid empty prefixItems list in a reference schema was caught and replaced before inference. |
| D41 | Measurement | Canonicalizing renamed fields exposed 16 duplicate programs. A rebuilt 256-item set had zero canonical overlap with v2. |
| D42 | Measurement | On 32 items the reviewer accepted 27, deferred four and suggested one edit. Reusing one provider limits review independence. |
| D43 | Measurement | Community reports span other builds and environments. Count only locally observed symptoms as local evidence. |

## Behavior

| ID | Area | Observation and scope |
|---|---|---|
| M01 | Behavior | Exact suffix cycles and repeated list fragments appeared in native output. Compare token periods and text separately. |
| M02 | Behavior | Some answers stopped normally but omitted a term or returned a different total. Recompute from the source conditions. |
| M03 | Behavior | Superseded prices and ratings reappeared after corrections. Some constraints migrated between domains. |
| M04 | Behavior | Past, current and planned events were confused. Evaluate against the date requested by the user. |
| M05 | Behavior | After a move, answers sometimes named an earlier location or material source. Resolve entity state chronologically. |
| M06 | Behavior | Unsupported hours, contact information and ratings appeared in dialogue. Check each claim against supplied evidence. |
| M07 | Behavior | Grammar judgments included both false positives and misses. Keep annotation disputes separate. |
| M08 | Behavior | Generated Chinese sometimes lost predicates, repeated subjects or introduced typos. Review the entire sentence. |
| M09 | Behavior | Unmotivated English planning text appeared in Chinese-only output. Preserve quoted material and proper names. |
| M10 | Behavior | Traditional and simplified characters were mixed despite script constraints. Shared characters can trigger false positives. |
| M11 | Behavior | Rewrites changed meaning, proper names or temperature units. Compare source and target in both directions. |
| M12 | Behavior | Dialogue roles, pronouns and kinship shifted between speakers. Track the current speaker against explicit context. |
| M13 | Behavior | Counts, negation and spatial states conflicted within a response. Use only constraints actually present. |
| M14 | Behavior | Some harmless requests received partial or complete refusals. Review the request and full answer before labeling. |
| M15 | Behavior | Strict JSON or a single-label response sometimes included fences or extra commentary. Report format separately. |
| M16 | Behavior | Role instructions and planning text leaked into final answers. Check native channel boundaries before attributing cause. |
| M17 | Behavior | Self-reported text length disagreed with measured length. Specify characters, words or tokens. |
| M18 | Behavior | Controlled agent decisions polled completed or cancelled jobs. Two post-cancellation queries were blocked. |
| M19 | Behavior | One attempted patch failed the targeted official test. This single case cannot estimate broad software repair ability. |
| M20 | Behavior | Responses contradicted explicit character facts or capabilities. Avoid assumptions from unseen story material. |

## Parsing

| ID | Area | Observation and scope |
|---|---|---|
| P01 | Parsing | A closing token was real even when boundary metadata was missing. Retain the original stream and attach a sidecar. |
| P02 | Parsing | Splitting on every close mislabeled thinking-disabled output. The revised detector reviewed 9,044 native records. |
| P03 | Parsing | Decoding fragments individually split Unicode. Decode stable prefixes of accumulated token IDs. |
| P04 | Parsing | A language heuristic missed embedded English and flagged legitimate terms. Use a review queue. |
| P05 | Parsing | Literal comparisons misclassified semantically valid variants. Report exact and semantic checks separately. |
| P06 | Parsing | Hashing a cleaned prompt against the raw paragraph caused false mismatches. Identify the transformation stage. |
| P07 | Parsing | A local file can arrive before a run closes. Check terminal events and final synchronization separately. |
| P08 | Parsing | A growing index changed its digest after 400 more rows. Restore the original snapshot before binding old labels. |

## Reference quality

| ID | Area | Observation and scope |
|---|---|---|
| S01 | Reference | Reference dates, translations and spatial granularity sometimes conflicted with source material. Quarantine disputes. |
| S02 | Reference | Ambiguous role descriptions and historical replay protocols can admit multiple answers. Keep uncertainty visible. |
| S03 | Reference | Public reproductions used different windows or runtimes. Compare configurations before generalizing. |
| S04 | Reference | Duplicate sources, holdout leakage and separate redistribution rights require independent checks. |

## Teacher review

| ID | Area | Observation and scope |
|---|---|---|
| T01 | Labeling | A teacher sometimes attributed a source mistake to an already corrected answer. Align edits to the model text. |
| T02 | Labeling | A local correction could leave unrelated contradictions. Recheck the full candidate before reuse. |
| T03 | Labeling | Same-provider review is correlated. Revised counts supersede historical candidate totals. |

## Runtime

| ID | Area | Observation and scope |
|---|---|---|
| R01 | Runtime | Mirror throughput, checksum passes and large weight loads inflated startup time. Time each stage. |
| R02 | Runtime | Architecture registration and missing MPI libraries prevented startup in some shells. Check the loaded plugin and environment. |
| R03 | Runtime | FP8 warm-up failed in a fused expert kernel and a separate compilation path. Production observations use BF16. |
| R04 | Runtime | A four-dimensional layout and a CUDA-specific dependency complicated attention porting. Check layouts before comparison. |
| R05 | Runtime | Missing UVA support blocked the usual offload path. Verify the runtime's operators before loading. |
| [R06](../inference/bf16_cpu_ple.py) | Runtime | Moving a 38.15 GiB embedding table back to the device caused OOM. Gather on CPU and transfer selected rows. |
| R07 | Runtime | Early builds timed out or lost their final event. Preserve partial runs without inferring an OOM. |
| R08 | Runtime | The forwarded port opened before the model was ready. Wait for a successful model request. |
| R09 | Runtime | GPU locks and growing streams made early checks unreliable. Verify a stable snapshot after closure. |
| R10 | Runtime | The rented environment lacked the expected isolation features. Limited local trials have narrower coverage. |
| R11 | Runtime | Host weight transfers limited decode throughput. Compare memory headroom and latency together. |
| R12 | Runtime | Faster microbenchmarks for prefetch and caching did not establish a full-model speedup. |
| R13 | Runtime | Packed expert layouts caused API incompatibility and numeric differences in nine of ten synthetic shapes. |
| R14 | Runtime | Restore the shared prefetch buffer before switching expert paths. Four fallback token comparisons matched. |
| R15 | Runtime | Greedy outputs changed under different scheduling or transfer paths. The responsible kernel remains unknown. |
| R16 | Runtime | Identical outputs coexisted with 96 bitwise-different activation tensors across batch widths. |
| R17 | Runtime | The v2 executor removed an expected batch attribute. The capture hook changed its indexing. |
| R18 | Runtime | Cold JIT and network storage warnings complicated timing. End-of-stage memory readings miss peaks. |
| R19 | Runtime | A serial loop replay could not fit the verified budget. It was stopped before model execution. |
| R20 | Runtime | CPU affinity worked while memory binding was denied. Graph and speculative acceleration remain unverified. |

## Measurement

| ID | Area | Observation and scope |
|---|---|---|
| G01 | Measurement | Hook location and token alignment changed what a hidden vector represented. Check shape and position. |
| G02 | Measurement | Top-five log probabilities cannot reconstruct full logits. Report exactly which positions were saved. |
| G03 | Measurement | A route trace observed eight experts across 40 layers. Offline traffic estimates cannot establish measured speed. |
| G04 | Measurement | A host emission frame can contain multiple tokens. Its timestamp does not measure individual device kernels. |
| G05 | Measurement | The first 2,000-case record was input preparation only. D26 documents the later physical capture. |
