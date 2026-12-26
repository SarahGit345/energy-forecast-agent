**rules_only**: median runtime 2.2 s per file, p95 7.3 s

| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |
|---|---:|---:|---:|---:|---:|---:|
| missing_block | 17 | 17 | 0 | 100% | 100% | 100% |
| spike | 22 | 22 | 0 | 100% | 100% | 100% |
| duplicate | 10 | 10 | 0 | 100% | 100% | 100% |
| unit_error | 7 | 7 | 0 | 100% | 100% | 100% |
| stuck | 17 | 17 | 0 | 100% | 100% | 100% |
| negative | 11 | 11 | 0 | 100% | 100% | 100% |
| **All** | 84 | 84 | 0 | 100% | 100% | 100% |

**agent_ollama_qwen3_8b**: median runtime 648.8 s per file, p95 748.7 s

| Issue type | In truth | Detected | False alarms | Recall | Precision | Fixed correctly |
|---|---:|---:|---:|---:|---:|---:|
| missing_block | 17 | 17 | 0 | 100% | 100% | 94% |
| spike | 22 | 22 | 0 | 100% | 100% | 100% |
| duplicate | 10 | 10 | 0 | 100% | 100% | 100% |
| unit_error | 7 | 7 | 0 | 100% | 100% | 100% |
| stuck | 17 | 16 | 0 | 94% | 100% | 94% |
| negative | 11 | 11 | 0 | 100% | 100% | 100% |
| **All** | 84 | 83 | 0 | 99% | 100% | 98% |

LLM tool calls: 140 requested, 140 valid; coverage guard added 20 checks (of 160 possible). LLM steps that fell back to rules: 1.
