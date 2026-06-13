# LLM Provider Comparison

| Provider | Available | Requested Model | Used Model | Fallback | Output Length | Notes |
|---|---:|---|---|---:|---:|---|
| ollama | True | gemma3:12b | gemma3:12b | False | 296 | Local provider: best privacy and low marginal cost, but depends on local model availability and hardware latency. |
| anthropic | True | claude-sonnet-4-6 | claude-sonnet-4-6 | False | 443 | Hosted provider: useful for critical review and report drafting; requires API key and sends prompts to an external service. |
| gemini | True | gemini-3.1-pro-preview | gemini-2.5-pro | True | 197 | Hosted provider: useful for long-context synthesis; supports fallback model configuration for transient failures. |

The deterministic Validator remains final authority; provider output is advisory only.