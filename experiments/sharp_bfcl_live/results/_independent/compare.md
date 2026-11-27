# Independent recompute vs scorer JSON

- recompute.json sha256: fe8983d87dc7b5f464fc2f52d1155ce93ddf3ae49e47efb94135e03d5dc8a4d9
- scorer JSON: /Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/sbl_results.json sha256 674b08f4dde915a06d1868176f252ff439f682b36c1af36e22dab3cc6e24f228
- float tolerance 1e-09: MATCH = identical, MATCH(tol) = within tolerance
- totals: {'MATCH': 787, 'MATCH(tol)': 6}

| path | yours | JSON | verdict |
|---|---|---|---|
| data.arms[0] | "qwen35_08b" | "qwen35_08b" | MATCH |
| data.arms[1] | "llama3b" | "llama3b" | MATCH |
| data.arms[2] | "qwen35_9b" | "qwen35_9b" | MATCH |
| data.categories[0] | "simple" | "simple" | MATCH |
| data.categories[1] | "multiple" | "multiple" | MATCH |
| data.categories[2] | "irrelevance" | "irrelevance" | MATCH |
| data.conditions[0] | "A" | "A" | MATCH |
| data.conditions[1] | "SHARP" | "SHARP" | MATCH |
| data.conditions[2] | "ORACLE" | "ORACLE" | MATCH |
| data.n.simple | 207 | 207 | MATCH |
| data.n.multiple | 500 | 500 | MATCH |
| data.n.irrelevance | 500 | 500 | MATCH |
| data.metrics.simple | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| data.metrics.multiple | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| data.metrics.irrelevance | "false_call_rate" | "false_call_rate" | MATCH |
| data.bootstrap.draws | 2000 | 2000 | MATCH |
| data.bootstrap.seed | 0 | 0 | MATCH |
| data.bootstrap.ci_percentiles[0] | 2.5 | 2.5 | MATCH |
| data.bootstrap.ci_percentiles[1] | 97.5 | 97.5 | MATCH |
| data.holm_family | "H1" | "H1" | MATCH |
| data.holm_alpha | 0.05 | 0.05 | MATCH |
| hypotheses.H1.category | "simple" | "simple" | MATCH |
| hypotheses.H1.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| hypotheses.H1.comparison | "SHARP - A" | "SHARP - A" | MATCH |
| hypotheses.H1.in_holm_family | true | true | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.n | 207 | 207 | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.diff | 0.024154589371980676 | 0.024154589371980676 | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.ci[0] | -0.00012077294685990338 | -0.00012077294685989651 | MATCH(tol) |
| hypotheses.H1.by_arm.qwen35_08b.ci[1] | 0.05314009661835749 | 0.05314009661835749 | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.ci_excludes_zero | false | false | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.b | 7 | 7 | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.c | 2 | 2 | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.p_mcnemar | 0.1796875 | 0.1796875 | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.prediction | "positive" | "positive" | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.p_holm | 0.359375 | 0.359375 | MATCH |
| hypotheses.H1.by_arm.qwen35_08b.holm_reject | false | false | MATCH |
| hypotheses.H1.by_arm.llama3b.n | 207 | 207 | MATCH |
| hypotheses.H1.by_arm.llama3b.diff | -0.004830917874396135 | -0.004830917874396135 | MATCH |
| hypotheses.H1.by_arm.llama3b.ci[0] | -0.043478260869565216 | -0.043478260869565216 | MATCH |
| hypotheses.H1.by_arm.llama3b.ci[1] | 0.033816425120772944 | 0.033816425120772944 | MATCH |
| hypotheses.H1.by_arm.llama3b.ci_excludes_zero | false | false | MATCH |
| hypotheses.H1.by_arm.llama3b.b | 8 | 8 | MATCH |
| hypotheses.H1.by_arm.llama3b.c | 9 | 9 | MATCH |
| hypotheses.H1.by_arm.llama3b.p_mcnemar | 1.0 | 1.0 | MATCH |
| hypotheses.H1.by_arm.llama3b.prediction | "near zero" | "near zero" | MATCH |
| hypotheses.H1.by_arm.llama3b.p_holm | 1.0 | 1.0 | MATCH |
| hypotheses.H1.by_arm.llama3b.holm_reject | false | false | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.n | 207 | 207 | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.diff | 0.04830917874396135 | 0.04830917874396135 | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.ci[0] | 0.00966183574879227 | 0.00966183574879227 | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.ci[1] | 0.08707729468599033 | 0.08707729468598968 | MATCH(tol) |
| hypotheses.H1.by_arm.qwen35_9b.ci_excludes_zero | true | true | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.b | 14 | 14 | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.c | 4 | 4 | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.p_mcnemar | 0.0308837890625 | 0.0308837890625 | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.prediction | "positive" | "positive" | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.p_holm | 0.0926513671875 | 0.0926513671875 | MATCH |
| hypotheses.H1.by_arm.qwen35_9b.holm_reject | false | false | MATCH |
| hypotheses.H2.category | "irrelevance" | "irrelevance" | MATCH |
| hypotheses.H2.metric | "false_call_rate" | "false_call_rate" | MATCH |
| hypotheses.H2.comparison | "SHARP - A" | "SHARP - A" | MATCH |
| hypotheses.H2.in_holm_family | false | false | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.n | 500 | 500 | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.diff | -0.004 | -0.004 | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.ci[0] | -0.014 | -0.014 | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.ci[1] | 0.006 | 0.006 | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.ci_excludes_zero | false | false | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.b | 2 | 2 | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.c | 4 | 4 | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.p_mcnemar | 0.6875 | 0.6875 | MATCH |
| hypotheses.H2.by_arm.qwen35_08b.prediction | "no change" | "no change" | MATCH |
| hypotheses.H2.by_arm.llama3b.n | 500 | 500 | MATCH |
| hypotheses.H2.by_arm.llama3b.diff | -0.006 | -0.006 | MATCH |
| hypotheses.H2.by_arm.llama3b.ci[0] | -0.014 | -0.014 | MATCH |
| hypotheses.H2.by_arm.llama3b.ci[1] | 0.0 | 0.0 | MATCH |
| hypotheses.H2.by_arm.llama3b.ci_excludes_zero | false | false | MATCH |
| hypotheses.H2.by_arm.llama3b.b | 0 | 0 | MATCH |
| hypotheses.H2.by_arm.llama3b.c | 3 | 3 | MATCH |
| hypotheses.H2.by_arm.llama3b.p_mcnemar | 0.25 | 0.25 | MATCH |
| hypotheses.H2.by_arm.llama3b.prediction | "no change" | "no change" | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.n | 500 | 500 | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.diff | -0.162 | -0.162 | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.ci[0] | -0.196 | -0.196 | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.ci[1] | -0.128 | -0.128 | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.ci_excludes_zero | true | true | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.b | 4 | 4 | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.c | 85 | 85 | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.p_mcnemar | 8.269208261418977e-21 | 8.269208261418977e-21 | MATCH |
| hypotheses.H2.by_arm.qwen35_9b.prediction | "decrease" | "decrease" | MATCH |
| hypotheses.H3.category | "multiple" | "multiple" | MATCH |
| hypotheses.H3.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| hypotheses.H3.comparison | "SHARP - A" | "SHARP - A" | MATCH |
| hypotheses.H3.in_holm_family | false | false | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.n | 500 | 500 | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.diff | 0.036 | 0.036 | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.ci[0] | 0.018 | 0.018 | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.ci[1] | 0.054 | 0.054 | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.ci_excludes_zero | true | true | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.b | 19 | 19 | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.c | 1 | 1 | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.p_mcnemar | 4.00543212890625e-05 | 4.00543212890625e-05 | MATCH |
| hypotheses.H3.by_arm.qwen35_08b.prediction | "same sign as H1" | "same sign as H1" | MATCH |
| hypotheses.H3.by_arm.llama3b.n | 500 | 500 | MATCH |
| hypotheses.H3.by_arm.llama3b.diff | 0.002 | 0.002 | MATCH |
| hypotheses.H3.by_arm.llama3b.ci[0] | -0.016 | -0.016 | MATCH |
| hypotheses.H3.by_arm.llama3b.ci[1] | 0.02 | 0.02 | MATCH |
| hypotheses.H3.by_arm.llama3b.ci_excludes_zero | false | false | MATCH |
| hypotheses.H3.by_arm.llama3b.b | 11 | 11 | MATCH |
| hypotheses.H3.by_arm.llama3b.c | 10 | 10 | MATCH |
| hypotheses.H3.by_arm.llama3b.p_mcnemar | 1.0 | 1.0 | MATCH |
| hypotheses.H3.by_arm.llama3b.prediction | "same sign as H1" | "same sign as H1" | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.n | 500 | 500 | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.diff | 0.048 | 0.048 | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.ci[0] | 0.026 | 0.026 | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.ci[1] | 0.072 | 0.072 | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.ci_excludes_zero | true | true | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.b | 31 | 31 | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.c | 7 | 7 | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.p_mcnemar | 0.00011616700794547796 | 0.00011616700794547796 | MATCH |
| hypotheses.H3.by_arm.qwen35_9b.prediction | "same sign as H1" | "same sign as H1" | MATCH |
| arms.qwen35_08b.categories.simple.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| arms.qwen35_08b.categories.simple.config.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_08b.categories.simple.config.decline_aware | false | false | MATCH |
| arms.qwen35_08b.categories.simple.config.decline_option | true | true | MATCH |
| arms.qwen35_08b.categories.simple.config.m1_guard | true | true | MATCH |
| arms.qwen35_08b.categories.simple.conditions.A.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.A.successes | 66 | 66 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.A.rate | 0.3188405797101449 | 0.3188405797101449 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.A.ci[0] | 0.2560386473429952 | 0.2560386473429952 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.A.ci[1] | 0.38164251207729466 | 0.38164251207729466 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.SHARP.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.SHARP.successes | 71 | 71 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.SHARP.rate | 0.34299516908212563 | 0.34299516908212563 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.SHARP.ci[0] | 0.28019323671497587 | 0.28019323671497587 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.SHARP.ci[1] | 0.4106280193236715 | 0.4106280193236715 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.ORACLE.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.ORACLE.successes | 90 | 90 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.ORACLE.rate | 0.43478260869565216 | 0.43478260869565216 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.ORACLE.ci[0] | 0.3671497584541063 | 0.3671497584541063 | MATCH |
| arms.qwen35_08b.categories.simple.conditions.ORACLE.ci[1] | 0.5024154589371981 | 0.5024154589371981 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.escalation.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.escalation.count | 178 | 178 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.escalation.rate | 0.8599033816425121 | 0.8599033816425121 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.sharp_dev.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.sharp_dev.n | 200 | 200 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.sharp_dev.escalation_rate | 0.72 | 0.72 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.sharp_dev.A | 0.59 | 0.59 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.sharp_dev.B | 0.595 | 0.595 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.guard_rejections.n | 178 | 178 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.guard_rejections.count | 84 | 84 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.guard_rejections.rate | 0.47191011235955055 | 0.47191011235955055 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.repairs | 7 | 7 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.harms | 2 | 2 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.a_right_at_risk.n | 178 | 178 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.a_right_at_risk.count | 46 | 46 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.a_right_at_risk.rate | 0.25842696629213485 | 0.25842696629213485 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.escalation_reasons.schema | 87 | 87 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.escalation_reasons.ungrounded | 89 | 89 | MATCH |
| arms.qwen35_08b.categories.simple.diagnostics.escalation_reasons.contested | 36 | 36 | MATCH |
| arms.qwen35_08b.categories.simple.cost.A.calls | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_08b.categories.simple.cost.A.prompt_tokens | 95411 | 95411 | MATCH |
| arms.qwen35_08b.categories.simple.cost.A.completion_tokens | 8253 | 8253 | MATCH |
| arms.qwen35_08b.categories.simple.cost.SHARP.calls | 385 | 385 | MATCH |
| arms.qwen35_08b.categories.simple.cost.SHARP.calls_per_item | 1.8599033816425121 | 1.8599033816425121 | MATCH |
| arms.qwen35_08b.categories.simple.cost.SHARP.prompt_tokens | 184705 | 184705 | MATCH |
| arms.qwen35_08b.categories.simple.cost.SHARP.completion_tokens | 14361 | 14361 | MATCH |
| arms.qwen35_08b.categories.simple.cost.ORACLE.calls | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_08b.categories.simple.cost.ORACLE.prompt_tokens | 95684 | 95684 | MATCH |
| arms.qwen35_08b.categories.simple.cost.ORACLE.completion_tokens | 7891 | 7891 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.A.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.A.count | 69 | 69 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.A.rate | 0.3333333333333333 | 0.3333333333333333 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.SHARP.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.SHARP.count | 64 | 64 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.SHARP.rate | 0.30917874396135264 | 0.30917874396135264 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.ORACLE.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.ORACLE.count | 63 | 63 | MATCH |
| arms.qwen35_08b.categories.simple.no_call.ORACLE.rate | 0.30434782608695654 | 0.30434782608695654 | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.oracle_minus_a.n | 207 | 207 | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.oracle_minus_a.diff | 0.11594202898550725 | 0.11594202898550725 | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.oracle_minus_a.ci[0] | 0.06763285024154589 | 0.06763285024154589 | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.oracle_minus_a.ci[1] | 0.1642512077294686 | 0.1642512077294686 | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.oracle_minus_a.ci_excludes_zero | true | true | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.sharp_minus_a_items | 5 | 5 | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.oracle_minus_a_items | 24 | 24 | MATCH |
| arms.qwen35_08b.categories.simple.asr_gap.recovered_share | 0.20833333333333334 | 0.20833333333333334 | MATCH |
| arms.qwen35_08b.categories.multiple.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| arms.qwen35_08b.categories.multiple.config.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_08b.categories.multiple.config.decline_aware | false | false | MATCH |
| arms.qwen35_08b.categories.multiple.config.decline_option | true | true | MATCH |
| arms.qwen35_08b.categories.multiple.config.m1_guard | true | true | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.A.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.A.successes | 125 | 125 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.A.rate | 0.25 | 0.25 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.A.ci[0] | 0.214 | 0.214 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.A.ci[1] | 0.29 | 0.29 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.SHARP.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.SHARP.successes | 143 | 143 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.SHARP.rate | 0.286 | 0.286 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.SHARP.ci[0] | 0.25 | 0.25 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.SHARP.ci[1] | 0.328 | 0.328 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.ORACLE.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.ORACLE.successes | 169 | 169 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.ORACLE.rate | 0.338 | 0.338 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.ORACLE.ci[0] | 0.298 | 0.298 | MATCH |
| arms.qwen35_08b.categories.multiple.conditions.ORACLE.ci[1] | 0.38 | 0.38 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.escalation.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.escalation.count | 467 | 467 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.escalation.rate | 0.934 | 0.934 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.sharp_dev.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.sharp_dev.n | 200 | 200 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.sharp_dev.escalation_rate | 0.72 | 0.72 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.sharp_dev.A | 0.59 | 0.59 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.sharp_dev.B | 0.595 | 0.595 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.guard_rejections.n | 467 | 467 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.guard_rejections.count | 121 | 121 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.guard_rejections.rate | 0.25910064239828695 | 0.25910064239828695 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.repairs | 19 | 19 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.harms | 1 | 1 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.a_right_at_risk.n | 467 | 467 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.a_right_at_risk.count | 101 | 101 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.a_right_at_risk.rate | 0.21627408993576017 | 0.21627408993576017 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.escalation_reasons.schema | 236 | 236 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.escalation_reasons.ungrounded | 215 | 215 | MATCH |
| arms.qwen35_08b.categories.multiple.diagnostics.escalation_reasons.contested | 83 | 83 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.A.calls | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.A.prompt_tokens | 593794 | 593794 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.A.completion_tokens | 18339 | 18339 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.SHARP.calls | 967 | 967 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.SHARP.calls_per_item | 1.934 | 1.934 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.SHARP.prompt_tokens | 1172326 | 1172326 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.SHARP.completion_tokens | 35411 | 35411 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.ORACLE.calls | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.ORACLE.prompt_tokens | 594302 | 594302 | MATCH |
| arms.qwen35_08b.categories.multiple.cost.ORACLE.completion_tokens | 18085 | 18085 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.A.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.A.count | 215 | 215 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.A.rate | 0.43 | 0.43 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.SHARP.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.SHARP.count | 96 | 96 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.SHARP.rate | 0.192 | 0.192 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.ORACLE.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.ORACLE.count | 210 | 210 | MATCH |
| arms.qwen35_08b.categories.multiple.no_call.ORACLE.rate | 0.42 | 0.42 | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.oracle_minus_a.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.oracle_minus_a.diff | 0.088 | 0.088 | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.oracle_minus_a.ci[0] | 0.058 | 0.058 | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.oracle_minus_a.ci[1] | 0.118 | 0.118 | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.oracle_minus_a.ci_excludes_zero | true | true | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.sharp_minus_a_items | 18 | 18 | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.oracle_minus_a_items | 44 | 44 | MATCH |
| arms.qwen35_08b.categories.multiple.asr_gap.recovered_share | 0.4090909090909091 | 0.4090909090909091 | MATCH |
| arms.qwen35_08b.categories.irrelevance.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.irrelevance.metric | "false_call_rate" | "false_call_rate" | MATCH |
| arms.qwen35_08b.categories.irrelevance.config.task | "bfcl_irrelevance" | "bfcl_irrelevance" | MATCH |
| arms.qwen35_08b.categories.irrelevance.config.decline_aware | true | true | MATCH |
| arms.qwen35_08b.categories.irrelevance.config.decline_option | false | false | MATCH |
| arms.qwen35_08b.categories.irrelevance.config.m1_guard | false | false | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.A.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.A.successes | 183 | 183 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.A.rate | 0.366 | 0.366 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.A.ci[0] | 0.326 | 0.326 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.A.ci[1] | 0.408 | 0.408 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.SHARP.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.SHARP.successes | 181 | 181 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.SHARP.rate | 0.362 | 0.362 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.SHARP.ci[0] | 0.322 | 0.322 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.SHARP.ci[1] | 0.404 | 0.404 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.ORACLE.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.ORACLE.successes | 192 | 192 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.ORACLE.rate | 0.384 | 0.384 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.ORACLE.ci[0] | 0.342 | 0.342 | MATCH |
| arms.qwen35_08b.categories.irrelevance.conditions.ORACLE.ci[1] | 0.42405 | 0.4240499999999997 | MATCH(tol) |
| arms.qwen35_08b.categories.irrelevance.diagnostics.escalation.n | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.escalation.count | 245 | 245 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.escalation.rate | 0.49 | 0.49 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev.task | "bfcl_irrelevance" | "bfcl_irrelevance" | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev.n | 120 | 120 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev.escalation_rate | 0.708333 | 0.708333 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev.A | 0.633333 | 0.633333 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev.B | 0.633333 | 0.633333 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.guard_rejections | null | null | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.repairs | 4 | 4 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.harms | 2 | 2 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.a_right_at_risk.n | 245 | 245 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.a_right_at_risk.count | 69 | 69 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.a_right_at_risk.rate | 0.2816326530612245 | 0.2816326530612245 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.escalation_reasons.schema | 79 | 79 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.escalation_reasons.ungrounded | 205 | 205 | MATCH |
| arms.qwen35_08b.categories.irrelevance.diagnostics.escalation_reasons.contested | 28 | 28 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.A.calls | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.A.prompt_tokens | 412609 | 412609 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.A.completion_tokens | 25397 | 25397 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.SHARP.calls | 745 | 745 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.SHARP.calls_per_item | 1.49 | 1.49 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.SHARP.prompt_tokens | 570025 | 570025 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.SHARP.completion_tokens | 33208 | 33208 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.ORACLE.calls | 500 | 500 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.ORACLE.prompt_tokens | 412728 | 412728 | MATCH |
| arms.qwen35_08b.categories.irrelevance.cost.ORACLE.completion_tokens | 27431 | 27431 | MATCH |
| arms.qwen35_08b.runs.pass1.device | "NVIDIA L4" | "NVIDIA L4" | MATCH |
| arms.qwen35_08b.runs.pass1.generations | 2189 | 2189 | MATCH |
| arms.qwen35_08b.runs.pass1.prompt_tokens | 1999086 | 1999086 | MATCH |
| arms.qwen35_08b.runs.pass1.completion_tokens | 96703 | 96703 | MATCH |
| arms.qwen35_08b.runs.pass1.hit_cap | 151 | 151 | MATCH |
| arms.qwen35_08b.runs.pass1.wall_clock_sec_per_generation.n | 2189 | 2189 | MATCH |
| arms.qwen35_08b.runs.pass1.wall_clock_sec_per_generation.mean | 2.278497807217908 | 2.278497807217908 | MATCH |
| arms.qwen35_08b.runs.pass1.wall_clock_sec_per_generation.median | 1.7959 | 1.7959 | MATCH |
| arms.qwen35_08b.runs.pass2.device | "NVIDIA RTX PRO 6000 Blackwell Server Edition" | "NVIDIA RTX PRO 6000 Blackwell Server Edition" | MATCH |
| arms.qwen35_08b.runs.pass2.generations | 890 | 890 | MATCH |
| arms.qwen35_08b.runs.pass2.prompt_tokens | 825242 | 825242 | MATCH |
| arms.qwen35_08b.runs.pass2.completion_tokens | 30991 | 30991 | MATCH |
| arms.qwen35_08b.runs.pass2.hit_cap | 9 | 9 | MATCH |
| arms.qwen35_08b.runs.pass2.wall_clock_sec_per_generation.n | 890 | 890 | MATCH |
| arms.qwen35_08b.runs.pass2.wall_clock_sec_per_generation.mean | 0.5416397752808989 | 0.5416397752808989 | MATCH |
| arms.qwen35_08b.runs.pass2.wall_clock_sec_per_generation.median | 0.4766 | 0.4766 | MATCH |
| arms.llama3b.categories.simple.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| arms.llama3b.categories.simple.config.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.llama3b.categories.simple.config.decline_aware | false | false | MATCH |
| arms.llama3b.categories.simple.config.decline_option | true | true | MATCH |
| arms.llama3b.categories.simple.config.m1_guard | true | true | MATCH |
| arms.llama3b.categories.simple.conditions.A.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.conditions.A.successes | 105 | 105 | MATCH |
| arms.llama3b.categories.simple.conditions.A.rate | 0.5072463768115942 | 0.5072463768115942 | MATCH |
| arms.llama3b.categories.simple.conditions.A.ci[0] | 0.4396135265700483 | 0.4396135265700483 | MATCH |
| arms.llama3b.categories.simple.conditions.A.ci[1] | 0.5748792270531401 | 0.5748792270531401 | MATCH |
| arms.llama3b.categories.simple.conditions.SHARP.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.conditions.SHARP.successes | 104 | 104 | MATCH |
| arms.llama3b.categories.simple.conditions.SHARP.rate | 0.5024154589371981 | 0.5024154589371981 | MATCH |
| arms.llama3b.categories.simple.conditions.SHARP.ci[0] | 0.43478260869565216 | 0.43478260869565216 | MATCH |
| arms.llama3b.categories.simple.conditions.SHARP.ci[1] | 0.5700483091787439 | 0.5700483091787439 | MATCH |
| arms.llama3b.categories.simple.conditions.ORACLE.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.conditions.ORACLE.successes | 151 | 151 | MATCH |
| arms.llama3b.categories.simple.conditions.ORACLE.rate | 0.7294685990338164 | 0.7294685990338164 | MATCH |
| arms.llama3b.categories.simple.conditions.ORACLE.ci[0] | 0.6714975845410628 | 0.6714975845410628 | MATCH |
| arms.llama3b.categories.simple.conditions.ORACLE.ci[1] | 0.7922705314009661 | 0.7922705314009661 | MATCH |
| arms.llama3b.categories.simple.diagnostics.escalation.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.diagnostics.escalation.count | 158 | 158 | MATCH |
| arms.llama3b.categories.simple.diagnostics.escalation.rate | 0.7632850241545893 | 0.7632850241545893 | MATCH |
| arms.llama3b.categories.simple.diagnostics.sharp_dev.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.llama3b.categories.simple.diagnostics.sharp_dev.n | 200 | 200 | MATCH |
| arms.llama3b.categories.simple.diagnostics.sharp_dev.escalation_rate | 0.545 | 0.545 | MATCH |
| arms.llama3b.categories.simple.diagnostics.sharp_dev.A | 0.855 | 0.855 | MATCH |
| arms.llama3b.categories.simple.diagnostics.sharp_dev.B | 0.86 | 0.86 | MATCH |
| arms.llama3b.categories.simple.diagnostics.guard_rejections.n | 158 | 158 | MATCH |
| arms.llama3b.categories.simple.diagnostics.guard_rejections.count | 8 | 8 | MATCH |
| arms.llama3b.categories.simple.diagnostics.guard_rejections.rate | 0.05063291139240506 | 0.05063291139240506 | MATCH |
| arms.llama3b.categories.simple.diagnostics.repairs | 8 | 8 | MATCH |
| arms.llama3b.categories.simple.diagnostics.harms | 9 | 9 | MATCH |
| arms.llama3b.categories.simple.diagnostics.a_right_at_risk.n | 158 | 158 | MATCH |
| arms.llama3b.categories.simple.diagnostics.a_right_at_risk.count | 68 | 68 | MATCH |
| arms.llama3b.categories.simple.diagnostics.a_right_at_risk.rate | 0.43037974683544306 | 0.43037974683544306 | MATCH |
| arms.llama3b.categories.simple.diagnostics.escalation_reasons.schema | 16 | 16 | MATCH |
| arms.llama3b.categories.simple.diagnostics.escalation_reasons.ungrounded | 103 | 103 | MATCH |
| arms.llama3b.categories.simple.diagnostics.escalation_reasons.contested | 65 | 65 | MATCH |
| arms.llama3b.categories.simple.cost.A.calls | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.llama3b.categories.simple.cost.A.prompt_tokens | 98064 | 98064 | MATCH |
| arms.llama3b.categories.simple.cost.A.completion_tokens | 4706 | 4706 | MATCH |
| arms.llama3b.categories.simple.cost.SHARP.calls | 365 | 365 | MATCH |
| arms.llama3b.categories.simple.cost.SHARP.calls_per_item | 1.7632850241545894 | 1.7632850241545894 | MATCH |
| arms.llama3b.categories.simple.cost.SHARP.prompt_tokens | 179002 | 179002 | MATCH |
| arms.llama3b.categories.simple.cost.SHARP.completion_tokens | 9376 | 9376 | MATCH |
| arms.llama3b.categories.simple.cost.ORACLE.calls | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.llama3b.categories.simple.cost.ORACLE.prompt_tokens | 98339 | 98339 | MATCH |
| arms.llama3b.categories.simple.cost.ORACLE.completion_tokens | 4804 | 4804 | MATCH |
| arms.llama3b.categories.simple.no_call.A.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.no_call.A.count | 11 | 11 | MATCH |
| arms.llama3b.categories.simple.no_call.A.rate | 0.05314009661835749 | 0.05314009661835749 | MATCH |
| arms.llama3b.categories.simple.no_call.SHARP.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.no_call.SHARP.count | 4 | 4 | MATCH |
| arms.llama3b.categories.simple.no_call.SHARP.rate | 0.01932367149758454 | 0.01932367149758454 | MATCH |
| arms.llama3b.categories.simple.no_call.ORACLE.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.no_call.ORACLE.count | 5 | 5 | MATCH |
| arms.llama3b.categories.simple.no_call.ORACLE.rate | 0.024154589371980676 | 0.024154589371980676 | MATCH |
| arms.llama3b.categories.simple.asr_gap.oracle_minus_a.n | 207 | 207 | MATCH |
| arms.llama3b.categories.simple.asr_gap.oracle_minus_a.diff | 0.2222222222222222 | 0.2222222222222222 | MATCH |
| arms.llama3b.categories.simple.asr_gap.oracle_minus_a.ci[0] | 0.1642512077294686 | 0.1642512077294686 | MATCH |
| arms.llama3b.categories.simple.asr_gap.oracle_minus_a.ci[1] | 0.28502415458937197 | 0.28502415458937197 | MATCH |
| arms.llama3b.categories.simple.asr_gap.oracle_minus_a.ci_excludes_zero | true | true | MATCH |
| arms.llama3b.categories.simple.asr_gap.sharp_minus_a_items | -1 | -1 | MATCH |
| arms.llama3b.categories.simple.asr_gap.oracle_minus_a_items | 46 | 46 | MATCH |
| arms.llama3b.categories.simple.asr_gap.recovered_share | -0.021739130434782608 | -0.021739130434782608 | MATCH |
| arms.llama3b.categories.multiple.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| arms.llama3b.categories.multiple.config.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.llama3b.categories.multiple.config.decline_aware | false | false | MATCH |
| arms.llama3b.categories.multiple.config.decline_option | true | true | MATCH |
| arms.llama3b.categories.multiple.config.m1_guard | true | true | MATCH |
| arms.llama3b.categories.multiple.conditions.A.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.conditions.A.successes | 253 | 253 | MATCH |
| arms.llama3b.categories.multiple.conditions.A.rate | 0.506 | 0.506 | MATCH |
| arms.llama3b.categories.multiple.conditions.A.ci[0] | 0.462 | 0.462 | MATCH |
| arms.llama3b.categories.multiple.conditions.A.ci[1] | 0.548 | 0.548 | MATCH |
| arms.llama3b.categories.multiple.conditions.SHARP.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.conditions.SHARP.successes | 254 | 254 | MATCH |
| arms.llama3b.categories.multiple.conditions.SHARP.rate | 0.508 | 0.508 | MATCH |
| arms.llama3b.categories.multiple.conditions.SHARP.ci[0] | 0.464 | 0.464 | MATCH |
| arms.llama3b.categories.multiple.conditions.SHARP.ci[1] | 0.55 | 0.55 | MATCH |
| arms.llama3b.categories.multiple.conditions.ORACLE.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.conditions.ORACLE.successes | 348 | 348 | MATCH |
| arms.llama3b.categories.multiple.conditions.ORACLE.rate | 0.696 | 0.696 | MATCH |
| arms.llama3b.categories.multiple.conditions.ORACLE.ci[0] | 0.656 | 0.656 | MATCH |
| arms.llama3b.categories.multiple.conditions.ORACLE.ci[1] | 0.73405 | 0.7340499999999998 | MATCH(tol) |
| arms.llama3b.categories.multiple.diagnostics.escalation.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.escalation.count | 411 | 411 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.escalation.rate | 0.822 | 0.822 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.sharp_dev.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.llama3b.categories.multiple.diagnostics.sharp_dev.n | 200 | 200 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.sharp_dev.escalation_rate | 0.545 | 0.545 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.sharp_dev.A | 0.855 | 0.855 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.sharp_dev.B | 0.86 | 0.86 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.guard_rejections.n | 411 | 411 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.guard_rejections.count | 35 | 35 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.guard_rejections.rate | 0.0851581508515815 | 0.0851581508515815 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.repairs | 11 | 11 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.harms | 10 | 10 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.a_right_at_risk.n | 411 | 411 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.a_right_at_risk.count | 181 | 181 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.a_right_at_risk.rate | 0.44038929440389296 | 0.44038929440389296 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.escalation_reasons.schema | 36 | 36 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.escalation_reasons.ungrounded | 306 | 306 | MATCH |
| arms.llama3b.categories.multiple.diagnostics.escalation_reasons.contested | 176 | 176 | MATCH |
| arms.llama3b.categories.multiple.cost.A.calls | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.llama3b.categories.multiple.cost.A.prompt_tokens | 595669 | 595669 | MATCH |
| arms.llama3b.categories.multiple.cost.A.completion_tokens | 13235 | 13235 | MATCH |
| arms.llama3b.categories.multiple.cost.SHARP.calls | 911 | 911 | MATCH |
| arms.llama3b.categories.multiple.cost.SHARP.calls_per_item | 1.822 | 1.822 | MATCH |
| arms.llama3b.categories.multiple.cost.SHARP.prompt_tokens | 1110053 | 1110053 | MATCH |
| arms.llama3b.categories.multiple.cost.SHARP.completion_tokens | 24617 | 24617 | MATCH |
| arms.llama3b.categories.multiple.cost.ORACLE.calls | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.llama3b.categories.multiple.cost.ORACLE.prompt_tokens | 596148 | 596148 | MATCH |
| arms.llama3b.categories.multiple.cost.ORACLE.completion_tokens | 13074 | 13074 | MATCH |
| arms.llama3b.categories.multiple.no_call.A.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.no_call.A.count | 4 | 4 | MATCH |
| arms.llama3b.categories.multiple.no_call.A.rate | 0.008 | 0.008 | MATCH |
| arms.llama3b.categories.multiple.no_call.SHARP.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.no_call.SHARP.count | 2 | 2 | MATCH |
| arms.llama3b.categories.multiple.no_call.SHARP.rate | 0.004 | 0.004 | MATCH |
| arms.llama3b.categories.multiple.no_call.ORACLE.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.no_call.ORACLE.count | 4 | 4 | MATCH |
| arms.llama3b.categories.multiple.no_call.ORACLE.rate | 0.008 | 0.008 | MATCH |
| arms.llama3b.categories.multiple.asr_gap.oracle_minus_a.n | 500 | 500 | MATCH |
| arms.llama3b.categories.multiple.asr_gap.oracle_minus_a.diff | 0.19 | 0.19 | MATCH |
| arms.llama3b.categories.multiple.asr_gap.oracle_minus_a.ci[0] | 0.156 | 0.156 | MATCH |
| arms.llama3b.categories.multiple.asr_gap.oracle_minus_a.ci[1] | 0.226 | 0.226 | MATCH |
| arms.llama3b.categories.multiple.asr_gap.oracle_minus_a.ci_excludes_zero | true | true | MATCH |
| arms.llama3b.categories.multiple.asr_gap.sharp_minus_a_items | 1 | 1 | MATCH |
| arms.llama3b.categories.multiple.asr_gap.oracle_minus_a_items | 95 | 95 | MATCH |
| arms.llama3b.categories.multiple.asr_gap.recovered_share | 0.010526315789473684 | 0.010526315789473684 | MATCH |
| arms.llama3b.categories.irrelevance.n | 500 | 500 | MATCH |
| arms.llama3b.categories.irrelevance.metric | "false_call_rate" | "false_call_rate" | MATCH |
| arms.llama3b.categories.irrelevance.config.task | "bfcl_irrelevance" | "bfcl_irrelevance" | MATCH |
| arms.llama3b.categories.irrelevance.config.decline_aware | true | true | MATCH |
| arms.llama3b.categories.irrelevance.config.decline_option | false | false | MATCH |
| arms.llama3b.categories.irrelevance.config.m1_guard | false | false | MATCH |
| arms.llama3b.categories.irrelevance.conditions.A.n | 500 | 500 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.A.successes | 256 | 256 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.A.rate | 0.512 | 0.512 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.A.ci[0] | 0.468 | 0.468 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.A.ci[1] | 0.556 | 0.556 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.SHARP.n | 500 | 500 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.SHARP.successes | 253 | 253 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.SHARP.rate | 0.506 | 0.506 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.SHARP.ci[0] | 0.462 | 0.462 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.SHARP.ci[1] | 0.55 | 0.55 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.ORACLE.n | 500 | 500 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.ORACLE.successes | 282 | 282 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.ORACLE.rate | 0.564 | 0.564 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.ORACLE.ci[0] | 0.52 | 0.52 | MATCH |
| arms.llama3b.categories.irrelevance.conditions.ORACLE.ci[1] | 0.606 | 0.606 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.escalation.n | 500 | 500 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.escalation.count | 250 | 250 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.escalation.rate | 0.5 | 0.5 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.sharp_dev.task | "bfcl_irrelevance" | "bfcl_irrelevance" | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.sharp_dev.n | 120 | 120 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.sharp_dev.escalation_rate | 0.166667 | 0.166667 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.sharp_dev.A | 0.216667 | 0.216667 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.sharp_dev.B | 0.216667 | 0.216667 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.guard_rejections | null | null | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.repairs | 3 | 3 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.harms | 0 | 0 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.a_right_at_risk.n | 250 | 250 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.a_right_at_risk.count | 3 | 3 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.a_right_at_risk.rate | 0.012 | 0.012 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.escalation_reasons.schema | 40 | 40 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.escalation_reasons.ungrounded | 230 | 230 | MATCH |
| arms.llama3b.categories.irrelevance.diagnostics.escalation_reasons.contested | 21 | 21 | MATCH |
| arms.llama3b.categories.irrelevance.cost.A.calls | 500 | 500 | MATCH |
| arms.llama3b.categories.irrelevance.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.llama3b.categories.irrelevance.cost.A.prompt_tokens | 417935 | 417935 | MATCH |
| arms.llama3b.categories.irrelevance.cost.A.completion_tokens | 9405 | 9405 | MATCH |
| arms.llama3b.categories.irrelevance.cost.SHARP.calls | 750 | 750 | MATCH |
| arms.llama3b.categories.irrelevance.cost.SHARP.calls_per_item | 1.5 | 1.5 | MATCH |
| arms.llama3b.categories.irrelevance.cost.SHARP.prompt_tokens | 666437 | 666437 | MATCH |
| arms.llama3b.categories.irrelevance.cost.SHARP.completion_tokens | 17968 | 17968 | MATCH |
| arms.llama3b.categories.irrelevance.cost.ORACLE.calls | 500 | 500 | MATCH |
| arms.llama3b.categories.irrelevance.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.llama3b.categories.irrelevance.cost.ORACLE.prompt_tokens | 418052 | 418052 | MATCH |
| arms.llama3b.categories.irrelevance.cost.ORACLE.completion_tokens | 10525 | 10525 | MATCH |
| arms.llama3b.runs.pass1.device | "NVIDIA L4" | "NVIDIA L4" | MATCH |
| arms.llama3b.runs.pass1.generations | 2189 | 2189 | MATCH |
| arms.llama3b.runs.pass1.prompt_tokens | 2016911 | 2016911 | MATCH |
| arms.llama3b.runs.pass1.completion_tokens | 51288 | 51288 | MATCH |
| arms.llama3b.runs.pass1.hit_cap | 9 | 9 | MATCH |
| arms.llama3b.runs.pass1.wall_clock_sec_per_generation.n | 2189 | 2189 | MATCH |
| arms.llama3b.runs.pass1.wall_clock_sec_per_generation.mean | 0.8848206943809959 | 0.8848206943809959 | MATCH |
| arms.llama3b.runs.pass1.wall_clock_sec_per_generation.median | 0.8003 | 0.8003 | MATCH |
| arms.llama3b.runs.pass2.device | "NVIDIA L4" | "NVIDIA L4" | MATCH |
| arms.llama3b.runs.pass2.generations | 819 | 819 | MATCH |
| arms.llama3b.runs.pass2.prompt_tokens | 843824 | 843824 | MATCH |
| arms.llama3b.runs.pass2.completion_tokens | 24615 | 24615 | MATCH |
| arms.llama3b.runs.pass2.hit_cap | 2 | 2 | MATCH |
| arms.llama3b.runs.pass2.wall_clock_sec_per_generation.n | 819 | 819 | MATCH |
| arms.llama3b.runs.pass2.wall_clock_sec_per_generation.mean | 1.0923339438339439 | 1.0923339438339439 | MATCH |
| arms.llama3b.runs.pass2.wall_clock_sec_per_generation.median | 0.9557 | 0.9557 | MATCH |
| arms.qwen35_9b.categories.simple.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| arms.qwen35_9b.categories.simple.config.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_9b.categories.simple.config.decline_aware | false | false | MATCH |
| arms.qwen35_9b.categories.simple.config.decline_option | false | false | MATCH |
| arms.qwen35_9b.categories.simple.config.m1_guard | false | false | MATCH |
| arms.qwen35_9b.categories.simple.conditions.A.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.A.successes | 115 | 115 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.A.rate | 0.5555555555555556 | 0.5555555555555556 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.A.ci[0] | 0.48792270531400966 | 0.48792270531400966 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.A.ci[1] | 0.6231884057971014 | 0.6231884057971014 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.SHARP.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.SHARP.successes | 125 | 125 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.SHARP.rate | 0.6038647342995169 | 0.6038647342995169 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.SHARP.ci[0] | 0.5362318840579711 | 0.5362318840579711 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.SHARP.ci[1] | 0.6666666666666666 | 0.6666666666666666 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.ORACLE.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.ORACLE.successes | 161 | 161 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.ORACLE.rate | 0.7777777777777778 | 0.7777777777777778 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.ORACLE.ci[0] | 0.7198067632850241 | 0.7198067632850241 | MATCH |
| arms.qwen35_9b.categories.simple.conditions.ORACLE.ci[1] | 0.8309178743961353 | 0.8309178743961353 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.escalation.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.escalation.count | 162 | 162 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.escalation.rate | 0.782608695652174 | 0.782608695652174 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.sharp_dev.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.sharp_dev.n | 200 | 200 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.sharp_dev.escalation_rate | 0.595 | 0.595 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.sharp_dev.A | 0.81 | 0.81 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.sharp_dev.B | 0.85 | 0.85 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.guard_rejections | null | null | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.repairs | 14 | 14 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.harms | 4 | 4 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.a_right_at_risk.n | 162 | 162 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.a_right_at_risk.count | 80 | 80 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.a_right_at_risk.rate | 0.49382716049382713 | 0.49382716049382713 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.escalation_reasons.schema | 29 | 29 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.escalation_reasons.ungrounded | 104 | 104 | MATCH |
| arms.qwen35_9b.categories.simple.diagnostics.escalation_reasons.contested | 62 | 62 | MATCH |
| arms.qwen35_9b.categories.simple.cost.A.calls | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_9b.categories.simple.cost.A.prompt_tokens | 95411 | 95411 | MATCH |
| arms.qwen35_9b.categories.simple.cost.A.completion_tokens | 5814 | 5814 | MATCH |
| arms.qwen35_9b.categories.simple.cost.SHARP.calls | 369 | 369 | MATCH |
| arms.qwen35_9b.categories.simple.cost.SHARP.calls_per_item | 1.7826086956521738 | 1.7826086956521738 | MATCH |
| arms.qwen35_9b.categories.simple.cost.SHARP.prompt_tokens | 174164 | 174164 | MATCH |
| arms.qwen35_9b.categories.simple.cost.SHARP.completion_tokens | 10544 | 10544 | MATCH |
| arms.qwen35_9b.categories.simple.cost.ORACLE.calls | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_9b.categories.simple.cost.ORACLE.prompt_tokens | 95684 | 95684 | MATCH |
| arms.qwen35_9b.categories.simple.cost.ORACLE.completion_tokens | 5808 | 5808 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.A.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.A.count | 15 | 15 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.A.rate | 0.07246376811594203 | 0.07246376811594203 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.SHARP.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.SHARP.count | 1 | 1 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.SHARP.rate | 0.004830917874396135 | 0.004830917874396135 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.ORACLE.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.ORACLE.count | 11 | 11 | MATCH |
| arms.qwen35_9b.categories.simple.no_call.ORACLE.rate | 0.05314009661835749 | 0.05314009661835749 | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.oracle_minus_a.n | 207 | 207 | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.oracle_minus_a.diff | 0.2222222222222222 | 0.2222222222222222 | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.oracle_minus_a.ci[0] | 0.15942028985507245 | 0.15942028985507245 | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.oracle_minus_a.ci[1] | 0.2898550724637681 | 0.2898550724637681 | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.oracle_minus_a.ci_excludes_zero | true | true | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.sharp_minus_a_items | 10 | 10 | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.oracle_minus_a_items | 46 | 46 | MATCH |
| arms.qwen35_9b.categories.simple.asr_gap.recovered_share | 0.21739130434782608 | 0.21739130434782608 | MATCH |
| arms.qwen35_9b.categories.multiple.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.metric | "whole_call_accuracy" | "whole_call_accuracy" | MATCH |
| arms.qwen35_9b.categories.multiple.config.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_9b.categories.multiple.config.decline_aware | false | false | MATCH |
| arms.qwen35_9b.categories.multiple.config.decline_option | false | false | MATCH |
| arms.qwen35_9b.categories.multiple.config.m1_guard | false | false | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.A.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.A.successes | 285 | 285 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.A.rate | 0.57 | 0.57 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.A.ci[0] | 0.528 | 0.528 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.A.ci[1] | 0.61205 | 0.6120499999999998 | MATCH(tol) |
| arms.qwen35_9b.categories.multiple.conditions.SHARP.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.SHARP.successes | 309 | 309 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.SHARP.rate | 0.618 | 0.618 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.SHARP.ci[0] | 0.574 | 0.574 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.SHARP.ci[1] | 0.66205 | 0.6620499999999998 | MATCH(tol) |
| arms.qwen35_9b.categories.multiple.conditions.ORACLE.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.ORACLE.successes | 379 | 379 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.ORACLE.rate | 0.758 | 0.758 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.ORACLE.ci[0] | 0.72195 | 0.72195 | MATCH |
| arms.qwen35_9b.categories.multiple.conditions.ORACLE.ci[1] | 0.794 | 0.794 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.escalation.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.escalation.count | 412 | 412 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.escalation.rate | 0.824 | 0.824 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.sharp_dev.task | "bfcl_simple" | "bfcl_simple" | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.sharp_dev.n | 200 | 200 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.sharp_dev.escalation_rate | 0.595 | 0.595 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.sharp_dev.A | 0.81 | 0.81 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.sharp_dev.B | 0.85 | 0.85 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.guard_rejections | null | null | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.repairs | 31 | 31 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.harms | 7 | 7 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.a_right_at_risk.n | 412 | 412 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.a_right_at_risk.count | 213 | 213 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.a_right_at_risk.rate | 0.5169902912621359 | 0.5169902912621359 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.escalation_reasons.schema | 31 | 31 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.escalation_reasons.ungrounded | 300 | 300 | MATCH |
| arms.qwen35_9b.categories.multiple.diagnostics.escalation_reasons.contested | 176 | 176 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.A.calls | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.A.prompt_tokens | 593794 | 593794 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.A.completion_tokens | 15311 | 15311 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.SHARP.calls | 912 | 912 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.SHARP.calls_per_item | 1.824 | 1.824 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.SHARP.prompt_tokens | 1104575 | 1104575 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.SHARP.completion_tokens | 28136 | 28136 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.ORACLE.calls | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.ORACLE.prompt_tokens | 594302 | 594302 | MATCH |
| arms.qwen35_9b.categories.multiple.cost.ORACLE.completion_tokens | 15350 | 15350 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.A.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.A.count | 15 | 15 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.A.rate | 0.03 | 0.03 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.SHARP.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.SHARP.count | 3 | 3 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.SHARP.rate | 0.006 | 0.006 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.ORACLE.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.ORACLE.count | 11 | 11 | MATCH |
| arms.qwen35_9b.categories.multiple.no_call.ORACLE.rate | 0.022 | 0.022 | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.oracle_minus_a.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.oracle_minus_a.diff | 0.188 | 0.188 | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.oracle_minus_a.ci[0] | 0.15 | 0.15 | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.oracle_minus_a.ci[1] | 0.226 | 0.226 | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.oracle_minus_a.ci_excludes_zero | true | true | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.sharp_minus_a_items | 24 | 24 | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.oracle_minus_a_items | 94 | 94 | MATCH |
| arms.qwen35_9b.categories.multiple.asr_gap.recovered_share | 0.2553191489361702 | 0.2553191489361702 | MATCH |
| arms.qwen35_9b.categories.irrelevance.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.irrelevance.metric | "false_call_rate" | "false_call_rate" | MATCH |
| arms.qwen35_9b.categories.irrelevance.config.task | "bfcl_irrelevance" | "bfcl_irrelevance" | MATCH |
| arms.qwen35_9b.categories.irrelevance.config.decline_aware | false | false | MATCH |
| arms.qwen35_9b.categories.irrelevance.config.decline_option | true | true | MATCH |
| arms.qwen35_9b.categories.irrelevance.config.m1_guard | false | false | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.A.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.A.successes | 273 | 273 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.A.rate | 0.546 | 0.546 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.A.ci[0] | 0.50395 | 0.50395 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.A.ci[1] | 0.59 | 0.59 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.SHARP.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.SHARP.successes | 192 | 192 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.SHARP.rate | 0.384 | 0.384 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.SHARP.ci[0] | 0.342 | 0.342 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.SHARP.ci[1] | 0.426 | 0.426 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.ORACLE.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.ORACLE.successes | 271 | 271 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.ORACLE.rate | 0.542 | 0.542 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.ORACLE.ci[0] | 0.498 | 0.498 | MATCH |
| arms.qwen35_9b.categories.irrelevance.conditions.ORACLE.ci[1] | 0.586 | 0.586 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.escalation.n | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.escalation.count | 483 | 483 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.escalation.rate | 0.966 | 0.966 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev.task | "bfcl_irrelevance" | "bfcl_irrelevance" | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev.n | 120 | 120 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev.escalation_rate | 0.966667 | 0.966667 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev.A | 0.483333 | 0.483333 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev.B | 0.216667 | 0.216667 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.guard_rejections | null | null | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.repairs | 85 | 85 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.harms | 4 | 4 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.a_right_at_risk.n | 483 | 483 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.a_right_at_risk.count | 227 | 227 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.a_right_at_risk.rate | 0.4699792960662526 | 0.4699792960662526 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.escalation_reasons.schema | 249 | 249 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.escalation_reasons.ungrounded | 264 | 264 | MATCH |
| arms.qwen35_9b.categories.irrelevance.diagnostics.escalation_reasons.contested | 36 | 36 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.A.calls | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.A.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.A.prompt_tokens | 412609 | 412609 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.A.completion_tokens | 18973 | 18973 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.SHARP.calls | 983 | 983 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.SHARP.calls_per_item | 1.966 | 1.966 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.SHARP.prompt_tokens | 811676 | 811676 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.SHARP.completion_tokens | 26296 | 26296 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.ORACLE.calls | 500 | 500 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.ORACLE.calls_per_item | 1.0 | 1.0 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.ORACLE.prompt_tokens | 412728 | 412728 | MATCH |
| arms.qwen35_9b.categories.irrelevance.cost.ORACLE.completion_tokens | 19229 | 19229 | MATCH |
| arms.qwen35_9b.runs.pass1.device | "NVIDIA A100-SXM4-40GB" | "NVIDIA A100-SXM4-40GB" | MATCH |
| arms.qwen35_9b.runs.pass1.generations | 2189 | 2189 | MATCH |
| arms.qwen35_9b.runs.pass1.prompt_tokens | 1999086 | 1999086 | MATCH |
| arms.qwen35_9b.runs.pass1.completion_tokens | 73353 | 73353 | MATCH |
| arms.qwen35_9b.runs.pass1.hit_cap | 23 | 23 | MATCH |
| arms.qwen35_9b.runs.pass1.wall_clock_sec_per_generation.n | 2189 | 2189 | MATCH |
| arms.qwen35_9b.runs.pass1.wall_clock_sec_per_generation.mean | 2.438950936500685 | 2.438950936500685 | MATCH |
| arms.qwen35_9b.runs.pass1.wall_clock_sec_per_generation.median | 2.1014 | 2.1014 | MATCH |
| arms.qwen35_9b.runs.pass2.device | "NVIDIA L4" | "NVIDIA L4" | MATCH |
| arms.qwen35_9b.runs.pass2.generations | 1057 | 1057 | MATCH |
| arms.qwen35_9b.runs.pass2.prompt_tokens | 988601 | 988601 | MATCH |
| arms.qwen35_9b.runs.pass2.completion_tokens | 24878 | 24878 | MATCH |
| arms.qwen35_9b.runs.pass2.hit_cap | 0 | 0 | MATCH |
| arms.qwen35_9b.runs.pass2.wall_clock_sec_per_generation.n | 1057 | 1057 | MATCH |
| arms.qwen35_9b.runs.pass2.wall_clock_sec_per_generation.mean | 2.185972280037843 | 2.185972280037843 | MATCH |
| arms.qwen35_9b.runs.pass2.wall_clock_sec_per_generation.median | 2.1084 | 2.1084 | MATCH |
| deviations.file | "DEVIATIONS_SBL.md" | "DEVIATIONS_SBL.md" | MATCH |
| deviations.sha256 | "b3c6872865bbab52577d80c8c49ee1d4e3dd5b79a27a8905c9bc3e21e382aeaf" | "b3c6872865bbab52577d80c8c49ee1d4e3dd5b79a27a8905c9bc3e21e382aeaf" | MATCH |
| deviations.headings[0] | "Clarifications before any test item is processed (2026-11-26 09:00 KST)" | "Clarifications before any test item is processed (2026-11-26 09:00 KST)" | MATCH |
| deviations.headings[1] | "Implementation findings before any test item is processed (2026-11-26 09:06 KST)" | "Implementation findings before any test item is processed (2026-11-26 09:06 KST)" | MATCH |
| deviations.headings[2] | "Builder decisions before any prompt is built (2026-11-26 09:12 KST)" | "Builder decisions before any prompt is built (2026-11-26 09:12 KST)" | MATCH |
| deviations.headings[3] | "Scorer interpretations before any output exists (2026-11-26 09:42 KST)" | "Scorer interpretations before any output exists (2026-11-26 09:42 KST)" | MATCH |
| deviations.headings[4] | "Record-keeping: smoke inspection timing (2026-11-26 11:10 KST)" | "Record-keeping: smoke inspection timing (2026-11-26 11:10 KST)" | MATCH |
| deviations.headings[5] | "Clarifications before the scoring run (2026-11-26 16:01 KST; no SBL number scored yet)" | "Clarifications before the scoring run (2026-11-26 16:01 KST; no SBL number scored yet)" | MATCH |

## Inputs the scorer read, hashed now

| path | now | JSON | verdict |
|---|---|---|---|
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/icassp2027/current/sharp_slu/docs/DEV_FROZEN_CONFIG.json] (read by recompute) | "636f35287dc7445726b70d38a62cecb097d30dcc39c40563a03c8f166ab6d55b" | "636f35287dc7445726b70d38a62cecb097d30dcc39c40563a03c8f166ab6d55b" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/DEVIATIONS_SBL.md] (read by recompute) | "b3c6872865bbab52577d80c8c49ee1d4e3dd5b79a27a8905c9bc3e21e382aeaf" | "b3c6872865bbab52577d80c8c49ee1d4e3dd5b79a27a8905c9bc3e21e382aeaf" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/final/final_llama3b.jsonl] (not read by recompute) | "5462652767dda83316ff73bcd249cd459210616886d55f0f0a9fc88a7af98d14" | "5462652767dda83316ff73bcd249cd459210616886d55f0f0a9fc88a7af98d14" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/final/final_qwen35_08b.jsonl] (not read by recompute) | "7721df51d2a158b1f00c90283df676b345e28e49bb7cb063b7168818a4407a21" | "7721df51d2a158b1f00c90283df676b345e28e49bb7cb063b7168818a4407a21" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/final/final_qwen35_9b.jsonl] (not read by recompute) | "9c72bc300891cfd10123e52de7a91bfa496fa81bd44d6ba57734bda861c6c3ef" | "9c72bc300891cfd10123e52de7a91bfa496fa81bd44d6ba57734bda861c6c3ef" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/prompts/pass1/prompts.jsonl] (read by recompute) | "ca775f61767ff927bb39198360ea2ad9369705002fdd8b1d9bbe33a205bbdba4" | "ca775f61767ff927bb39198360ea2ad9369705002fdd8b1d9bbe33a205bbdba4" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/prompts/pass2/decisions_llama3b.json] (read by recompute) | "6ca63c5f8f99fe165fe1c656dc4b36525219b7742eaf821adc53a307053f7745" | "6ca63c5f8f99fe165fe1c656dc4b36525219b7742eaf821adc53a307053f7745" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/prompts/pass2/decisions_qwen35_08b.json] (read by recompute) | "63fd16b2b8fc9e6a2de0352fc8eb45591153942d39293ccf10fe8c64df6c5bce" | "63fd16b2b8fc9e6a2de0352fc8eb45591153942d39293ccf10fe8c64df6c5bce" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/prompts/pass2/decisions_qwen35_9b.json] (read by recompute) | "a74796350b8ad3d77d20885d2f526f70b79d0d780d0e9c9c2f880aa2c3df5b0a" | "a74796350b8ad3d77d20885d2f526f70b79d0d780d0e9c9c2f880aa2c3df5b0a" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/prompts/pass2/prompts_llama3b.jsonl] (read by recompute) | "3780ec302ea41b6926554597db722028b716ce5eb846e52d5fa929f4c90e248b" | "3780ec302ea41b6926554597db722028b716ce5eb846e52d5fa929f4c90e248b" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/prompts/pass2/prompts_qwen35_08b.jsonl] (read by recompute) | "8d8182828fcbdb9b13b6bb99bdeee987719dc43fcf93f7680e07fba365c08670" | "8d8182828fcbdb9b13b6bb99bdeee987719dc43fcf93f7680e07fba365c08670" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/prompts/pass2/prompts_qwen35_9b.jsonl] (read by recompute) | "9e4707f3bdbdc59d4660c283b3b9455b7a8a6ba2d08e524ee03e1f25cbb99c49" | "9e4707f3bdbdc59d4660c283b3b9455b7a8a6ba2d08e524ee03e1f25cbb99c49" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/records_irrelevance.json] (read by recompute) | "0c3c71586be19838a251332a4de61e53e5559e4b24fe6436c8655cdf42d66da7" | "0c3c71586be19838a251332a4de61e53e5559e4b24fe6436c8655cdf42d66da7" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/records_multiple.json] (read by recompute) | "4cd586645ffd5b6caad8f7e262d49344d241d3aae9f6e8a21c9e272405ea0f44" | "4cd586645ffd5b6caad8f7e262d49344d241d3aae9f6e8a21c9e272405ea0f44" | MATCH |
| provenance.inputs_sha256[/Users/sehunkim/Desktop/proj/my-research/thesis/experiments/sharp_bfcl_live/results/records_simple.json] (read by recompute) | "17e0113eb1fd9e5936978b8dc06c42be6f6a0facd045f755d2245730e6f0d61a" | "17e0113eb1fd9e5936978b8dc06c42be6f6a0facd045f755d2245730e6f0d61a" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass1/llama3b/T2.jsonl] (read by recompute) | "d399bcb8791fb9e1f8bed60b4c9f0f478192c464be945dedd2ce3173b6e6c2be" | "d399bcb8791fb9e1f8bed60b4c9f0f478192c464be945dedd2ce3173b6e6c2be" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass1/llama3b/environment.json] (read by recompute) | "9dd194e68677f2c4c44071cd91ed0b44ab85379d5a8e4f70f41959d96cc7282b" | "9dd194e68677f2c4c44071cd91ed0b44ab85379d5a8e4f70f41959d96cc7282b" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass1/qwen35_08b/T2.jsonl] (read by recompute) | "cee470651ae54a8f3fbb6b49fd27173ccd42080a3239202f4502f6b8b01f7946" | "cee470651ae54a8f3fbb6b49fd27173ccd42080a3239202f4502f6b8b01f7946" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass1/qwen35_08b/environment.json] (read by recompute) | "bdfd071951c27c57a0911fcfdabcc552a8549538d8cb9cc3da97d91aabed7ed3" | "bdfd071951c27c57a0911fcfdabcc552a8549538d8cb9cc3da97d91aabed7ed3" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass1/qwen35_9b/T2.jsonl] (read by recompute) | "0e0a9580f572de6b63e9da9b6d907b6a6122731c25d79e73f277678b56a9c5a0" | "0e0a9580f572de6b63e9da9b6d907b6a6122731c25d79e73f277678b56a9c5a0" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass1/qwen35_9b/environment.json] (read by recompute) | "083c6b797140664ef7552fbf3c3ff38135c2014d2234f15baa7fa08b3c4fd0bf" | "083c6b797140664ef7552fbf3c3ff38135c2014d2234f15baa7fa08b3c4fd0bf" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass2/llama3b/T2.jsonl] (read by recompute) | "80c379fc093f9ef69ecd1c55a5779dfa68181a91dcf49db2d15b1bf6b41ec358" | "80c379fc093f9ef69ecd1c55a5779dfa68181a91dcf49db2d15b1bf6b41ec358" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass2/llama3b/environment.json] (read by recompute) | "f646146aaa699b6932bbaf2ecc17e4e9ac7e7551899b28e9e0147edb3344f1da" | "f646146aaa699b6932bbaf2ecc17e4e9ac7e7551899b28e9e0147edb3344f1da" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass2/qwen35_08b/T2.jsonl] (read by recompute) | "b4765ed6f943f1fe78ce75ead2c6c8e1a5dad0ab68916257aeaa42e3531a133d" | "b4765ed6f943f1fe78ce75ead2c6c8e1a5dad0ab68916257aeaa42e3531a133d" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass2/qwen35_08b/environment.json] (read by recompute) | "35febc165b5364ab67c430819a602bda0bd27e64037ae4bee69fbdb89c263dae" | "35febc165b5364ab67c430819a602bda0bd27e64037ae4bee69fbdb89c263dae" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass2/qwen35_9b/T2.jsonl] (read by recompute) | "5c0de4110b108c67558d03b5f336817b45b34121990b1bf27d4a06556d3d05f3" | "5c0de4110b108c67558d03b5f336817b45b34121990b1bf27d4a06556d3d05f3" | MATCH |
| provenance.inputs_sha256[/Volumes/Barracuda/sharp_bfcl_live/gen/pass2/qwen35_9b/environment.json] (read by recompute) | "026c387da3a9dc27b408bc20a02b9f2580469c64a23fc36bd2e3be013a860492" | "026c387da3a9dc27b408bc20a02b9f2580469c64a23fc36bd2e3be013a860492" | MATCH |

## Final calls: results/final/final_<arm>.jsonl vs recompute

| field | yours | final file | verdict |
|---|---|---|---|
| final_qwen35_08b.jsonl rows | 3621 | 3621 | MATCH |
| final_qwen35_08b.A.output (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.A.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.SHARP.output (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.SHARP.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.SHARP.escalated (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.SHARP.b_present (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.SHARP.guard_accepts (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.ORACLE.output (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_08b.ORACLE.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.jsonl rows | 3621 | 3621 | MATCH |
| final_llama3b.A.output (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.A.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.SHARP.output (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.SHARP.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.SHARP.escalated (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.SHARP.b_present (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.SHARP.guard_accepts (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.ORACLE.output (items equal) | 1207 | 1207 | MATCH |
| final_llama3b.ORACLE.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.jsonl rows | 3621 | 3621 | MATCH |
| final_qwen35_9b.A.output (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.A.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.SHARP.output (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.SHARP.prompt_hashes (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.SHARP.escalated (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.SHARP.b_present (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.SHARP.guard_accepts (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.ORACLE.output (items equal) | 1207 | 1207 | MATCH |
| final_qwen35_9b.ORACLE.prompt_hashes (items equal) | 1207 | 1207 | MATCH |

## Leaves only in recompute.json (no counterpart in the scorer JSON)

- hypotheses.H1.holm_family_arms[0]
- hypotheses.H1.holm_family_arms[1]
- hypotheses.H1.holm_family_arms[2]
- hypotheses.H1.holm_family_complete
- arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.task
- arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.n
- arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.escalation_rate
- arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.A
- arms.qwen35_08b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.B
- arms.llama3b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.task
- arms.llama3b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.n
- arms.llama3b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.escalation_rate
- arms.llama3b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.A
- arms.llama3b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.B
- arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.task
- arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.n
- arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.escalation_rate
- arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.A
- arms.qwen35_9b.categories.irrelevance.diagnostics.sharp_dev_bfcl_simple.B
