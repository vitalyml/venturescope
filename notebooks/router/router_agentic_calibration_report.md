# Agentic Router Calibration Research

Generated: 2026-04-27 21:40:19 +0200

## Experiment 1 - Saturation Behavior

Across 70 direct classifier calls, 70 succeeded and 0 raised. The highest post-smoothing top-label probability observed was 0.800 (80.0%). The smoothing formula caps a unanimous observed label at 0.800, and the run data hit that ceiling on the clear and context-heavy cases.

| id | group | modal top | mean observed top | std observed | mean post top | std post | errors |
|---|---:|---|---:|---:|---:|---:|---:|
| clear_marketplace | clear | marketplace_platform | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| clear_subscription | clear | subscription_recurring | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| clear_project | clear | project_contract | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| clear_unit | clear | unit_production | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| clear_retail | clear | transactional_retail | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| ambiguous_tool | ambiguous | subscription_recurring | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| ambiguous_platform | ambiguous | marketplace_platform | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| ambiguous_ai | ambiguous | project_contract | 0.748 | 0.085 | 0.611 | 0.063 | 0 |
| sparse_ctx_subscription | sparse_context | subscription_recurring | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| sparse_ctx_marketplace | sparse_context | marketplace_platform | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| sparse_ctx_project | sparse_context | project_contract | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| sparse_noctx_app | sparse_no_context | subscription_recurring | 0.988 | 0.014 | 0.791 | 0.011 | 0 |
| sparse_noctx_website | sparse_no_context | project_contract | 1.000 | 0.000 | 0.800 | 0.000 | 0 |
| sparse_noctx_service | sparse_no_context | transactional_retail | 1.000 | 0.000 | 0.800 | 0.000 | 0 |

Group means: clear cases had mean post top 0.800; ambiguous cases 0.737; sparse with context 0.800; sparse without context 0.797.

## Experiment 2 - First-Token Parsing

Across 14 instrumented calls, 14/14 successful responses had a first token that stripped directly to A/B/C/D/E. The current parser returned from token index 0 in 14/14 successful responses and needed a later token in 0/14. Responses with no clean label token: 0/14. Responses with no allowed-label probability signal: 0/14. API/runtime errors in this experiment: 0.

| id | content | consumed index | first token clean | later token needed | any clean label |
|---|---|---:|---:|---:|---:|
| clear_marketplace | `A` | 0 | True | False | True |
| clear_subscription | `B` | 0 | True | False | True |
| clear_project | `C` | 0 | True | False | True |
| clear_unit | `D` | 0 | True | False | True |
| clear_retail | `E` | 0 | True | False | True |
| ambiguous_tool | `B` | 0 | True | False | True |
| ambiguous_platform | `A` | 0 | True | False | True |
| ambiguous_ai | `B` | 0 | True | False | True |
| sparse_ctx_subscription | `B` | 0 | True | False | True |
| sparse_ctx_marketplace | `A` | 0 | True | False | True |
| sparse_ctx_project | `C` | 0 | True | False | True |
| sparse_noctx_app | `B` | 0 | True | False | True |
| sparse_noctx_website | `C` | 0 | True | False | True |
| sparse_noctx_service | `E` | 0 | True | False | True |

## Experiment 3 - Idea vs Context Contribution

For the 5 sparse-idea/strong-context pairs, idea+context was closer to context-only than to idea-only in 3/5 cases. Mean L1 distance was 0.000 for context-only vs idea+context and 0.541 for idea-only vs idea+context.

| id | idea-only top | context-only top | idea+context top | L1 ctx vs both | L1 idea vs both | top prob diff ctx |
|---|---|---|---|---:|---:|---:|
| sparse_app_subscription | subscription_recurring (0.663) | subscription_recurring (0.800) | subscription_recurring (0.800) | 0.000 | 0.274 | 0.000 |
| sparse_platform_marketplace | marketplace_platform (0.800) | marketplace_platform (0.800) | marketplace_platform (0.800) | 0.000 | 0.000 | 0.000 |
| sparse_service_project | project_contract (0.800) | project_contract (0.800) | project_contract (0.800) | 0.000 | 0.000 | 0.000 |
| sparse_product_unit | transactional_retail (0.800) | unit_production (0.800) | unit_production (0.800) | 0.000 | 1.500 | 0.000 |
| sparse_site_retail | marketplace_platform (0.517) | transactional_retail (0.800) | transactional_retail (0.800) | 0.000 | 0.934 | 0.000 |

## Experiment 4 - Agent Confidence Threshold

Across 8 full router runs, the largest classifier probability returned inside the loop was 80%. The agent submitted confidence >=85 in 8/8 runs and submitted a confidence above the maximum classifier probability in 8/8 runs.

| idea | max classifier | final confidence | exceeded classifier | profiles | classify calls | asks |
|---|---:|---:|---:|---|---:|---:|
| B2B SaaS for payroll compliance, billed monthly. | 80 | 88 | True | subscription_recurring | 1 | 0 |
| Neighborhood marketplace for babysitters, taking a commission per booking. | 80 | 90 | True | marketplace_platform | 2 | 1 |
| Consultancy delivering custom data migration projects for fixed fees. | 80 | 90 | True | project_contract | 1 | 0 |
| Company manufacturing modular desks and selling wholesale units. | 80 | 88 | True | unit_production | 1 | 0 |
| Online shop selling specialty coffee beans per order. | 80 | 90 | True | transactional_retail | 2 | 1 |
| An app for people. | 80 | 90 | True | subscription_recurring | 2 | 1 |
| A platform for local services. | 80 | 88 | True | subscription_recurring | 2 | 1 |
| A tool that helps small businesses. | 80 | 90 | True | subscription_recurring | 2 | 1 |

## Diagnosis

Saturation ceiling: confirmed. The observed post-smoothing ceiling was 80.0%, so the prompt instruction to finalize at >=85% cannot be satisfied by classifier output alone.

First-token parse risk: refuted. The current run did not show fallback-triggering silent failures when no allowed-label probability was present, but the parser is still structurally fragile because it stops at the first token with any allowed-label signal rather than validating the actual emitted label.

Context anchoring: confirmed. In sparse cases, the normal idea+context path tracked context-only more closely than idea-only by the measured distances, so the classifier is mostly reading monetization context when the idea itself is thin.

## Candidate Fixes

| fix | change | evidence | tradeoff | effort |
|---|---|---|---|---|
| Lower `LABEL_PROB_SMOOTHING` | Reduce smoothing from 0.25 to <=0.1875 if keeping an 85% top-label gate. | Experiment 1 shows 0.25 caps the top probability at 80%. | Less smoothing makes ambiguous outputs look more confident and may overstate brittle logprob signals. | 1 line |
| Lower the prompt threshold | Change the system prompt confidence gate from 85% to 80% or lower. | Experiment 1 shows 80% is the mathematical ceiling; Experiment 4 shows the agent otherwise upgrades confidence itself. | A lower threshold may finalize after one call more often, including on cases that only look confident because labels are coarse. | 1 line |
| Fix first-token parse loop | Scan for a clean emitted label token first; only use alternatives from that token, and expose parse errors. | Experiment 2 validates current behavior and shows where it would need later-token handling. | Could change distributions if the model emits whitespace/punctuation before the label. | ~10 lines |
| Add a product-description question first | For sparse ideas, ask what the product/service actually does before asking monetization. | Experiment 3 shows strong context dominates sparse ideas. | More user friction; may be unnecessary for already clear ideas. | structural |
| Classifier sees only the idea | Do not pass running context into `classify`; let the agent use context separately. | Experiment 3 shows context-only and idea+context are often very close. | It throws away useful monetization evidence and may worsen routing for vague ideas. | structural |
| Agent sees raw pre-smoothing probabilities | Return observed and smoothed probabilities in evidence. | Experiment 1 shows raw confidence often reaches near 1.0 while public output is capped. | Raw logprob mass can be overconfident and harder to explain; needs naming to avoid misuse. | ~10 lines |

## Recommendation

Implement the threshold/smoothing alignment first: either lower the finalization threshold to 80% or lower smoothing enough that 85% is reachable. That directly fixes the confirmed ceiling with a one-line change. The second highest-value fix is a sparse-idea product-description step before monetization clarification, because Experiment 3 shows context can fully determine the route when the idea itself has little product content.

Do not make the classifier ignore context as the first fix. The context dominance is real, but context also contains legitimate revenue-model evidence; removing it would discard signal. Do not prioritize the parse-loop fix as a calibration fix from this run; the data refuted silent failures on the tested inputs, so parse hardening is cheap cleanup rather than the main repair.
