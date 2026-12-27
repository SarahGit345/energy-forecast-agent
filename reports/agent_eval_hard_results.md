**rules_only_hard**: median runtime 8.4 s per file, p95 16.9 s; good cells damaged: 6,963

| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |
|---|---:|---:|---:|---:|---:|---:|
| missing_block | 10 | 10 | 0 | 100% | 100% | 100% |
| spike | 24 | 24 | 269 | 100% | 8% | 100% |
| duplicate | 10 | 10 | 0 | 100% | 100% | 100% |
| unit_error | 6 | 6 | 246 | 100% | 2% | 50% |
| stuck | 14 | 14 | 250 | 100% | 5% | 100% |
| negative | 0 | 0 | 0 | – | – | – |
| **All** | 64 | 64 | 765 | 100% | 8% | 95% |

**agent_groq_openai_gpt-oss-120b_hard**: median runtime 218.4 s per file, p95 231.5 s; good cells damaged: 2,195

| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |
|---|---:|---:|---:|---:|---:|---:|
| missing_block | 10 | 10 | 0 | 100% | 100% | 100% |
| spike | 24 | 22 | 26 | 92% | 46% | 92% |
| duplicate | 10 | 10 | 0 | 100% | 100% | 100% |
| unit_error | 6 | 5 | 121 | 83% | 4% | 50% |
| stuck | 14 | 14 | 66 | 100% | 18% | 100% |
| negative | 0 | 0 | 0 | – | – | – |
| **All** | 64 | 61 | 213 | 95% | 22% | 92% |

LLM tool calls: 10 requested, 10 valid; coverage guard added 190 checks. LLM steps that fell back to rules: 0.
