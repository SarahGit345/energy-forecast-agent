**rules_only_hard**: median runtime 5.2 s per file, p95 7.9 s; good cells damaged: 3,484

| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |
|---|---:|---:|---:|---:|---:|---:|
| missing_block | 5 | 5 | 0 | 100% | 100% | 100% |
| spike | 12 | 12 | 136 | 100% | 8% | 100% |
| duplicate | 5 | 5 | 0 | 100% | 100% | 100% |
| unit_error | 3 | 3 | 123 | 100% | 2% | 67% |
| stuck | 8 | 8 | 125 | 100% | 6% | 100% |
| negative | 0 | 0 | 0 | – | – | – |
| **All** | 33 | 33 | 384 | 100% | 8% | 97% |

**agent_groq_openai_gpt-oss-120b_hard**: median runtime 218.8 s per file, p95 230.3 s; good cells damaged: 696

| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |
|---|---:|---:|---:|---:|---:|---:|
| missing_block | 5 | 5 | 0 | 100% | 100% | 100% |
| spike | 12 | 11 | 20 | 92% | 35% | 92% |
| duplicate | 5 | 5 | 0 | 100% | 100% | 100% |
| unit_error | 3 | 2 | 49 | 67% | 4% | 67% |
| stuck | 8 | 8 | 8 | 100% | 50% | 100% |
| negative | 0 | 0 | 0 | – | – | – |
| **All** | 33 | 31 | 77 | 94% | 29% | 94% |

LLM tool calls: 5 requested, 5 valid; coverage guard added 95 checks. LLM steps that fell back to rules: 0.
