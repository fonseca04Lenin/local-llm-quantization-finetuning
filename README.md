# Local LLM Quantization, Fine-Tuning & Evaluation

Many organizations want to use AI on private records, but sending that data to a paid cloud service costs money every time and may not be allowed. This project tests whether a smaller AI model running on the organization's own computers can do the job instead. Our team of four shrank open AI models so they fit on ordinary hardware, gave them extra training on the task, and scored them against a paid cloud AI. After training, our best small model beat the paid one on three of the four tests (safety, using tools correctly, and answering factual questions) with no per-use cost. I led the training and testing.


**AIML 4970 AI & Machine Learning Capstone, University of Nebraska at Omaha, Fall 2026**
Sponsored by AI-CCORE (UNO). Team "The Harness": Cade Preister, Mohamed Ismail, Elvin Fonseca, Krisha Gurung.

**My role: fine-tuning and evaluation lead.** I ran the LoRA / QLoRA fine-tuning experiments and the evaluation of the fine-tuned models.

> This is a write-up of the project. The source code and the evaluation data belong to the sponsor and live in a private repository, so they are not published here.

![Fine-tuned local 7B vs. hosted API](images/local-llm-results.png)

## The problem

AI-CCORE builds AI workflows for Nebraska partners whose housing and client records can't leave university servers. Commercial LLM APIs also bill for every token. Open-weight models can run on local GPUs instead, but engineers needed evidence of how much quality, memory and speed they give up when a model is compressed, and whether fine-tuning wins that quality back.

We built a config-driven harness that answers this for any model:

1. **Compression.** How do 8-bit, 4-bit NF4 and 4-bit AWQ quantization trade quality, memory and speed against 16-bit baselines?
2. **Fine-tuning.** Can LoRA and QLoRA fine-tuning recover what compression loses, and match or beat a hosted commercial API?
3. **Automation.** Can an unattended, YAML-driven harness benchmark new models quickly and repeatably?

## Results (held-out test set, 3,233 records)

| Configuration | Where it runs | Peak VRAM | Safety gate | Tool exact match | Lot QA | Summary correct | Cost for 3,233 records |
|---|---|---|---|---|---|---|---|
| Claude Sonnet 5.5 | Hosted API | n/a | 65.2% | 60.1% | 86.2% | **90.9%** | $15.78 |
| Qwen2.5-7B, untuned, 16-bit | Local RTX 4090 | 17.8 GB | 43.4% | 28.0% | 80.0% | 89.4% | $0 |
| Qwen2.5-7B, 4-bit AWQ | Local RTX 4090 | 8.8 GB | 58.3% | 26.2% | 77.4% | **95.5%** | $0 |
| Qwen2.5-3B + LoRA v2 | Local RTX 4090 | 7.9 GB | 68.7% | 62.9% | 96.8% | 78.8% | $0 |
| **Qwen2.5-7B + QLoRA v2** | Local RTX 4090 | 17.8 GB | **74.2%** | **71.5%** | **98.9%** | 74.2% | $0 |

- **The fine-tuned local 7B model beat the hosted API** on safety (+9.0 pts), tool-call exact match (+11.4 pts) and factual lot QA (+12.7 pts). The hosted model still wins on long-form summaries.
- **Fine-tuning lifted tool-call exact match from 28.0% to 71.5%** on Qwen2.5-7B, and from 15.2% to 62.9% on Qwen2.5-3B.
- **4-bit quantization cut model weights by 63–67%**, enough for a standard workstation GPU. Activation-aware AWQ kept long summaries intact (95.5%), while weight-only NF4 dropped them to 45.5%.
- **Recommendation to the sponsor:** use Qwen2.5-3B + LoRA v2 on 8–12 GB workstations, and Qwen2.5-7B + QLoRA v2 on 16 GB+ server GPUs.

Every output was graded by deterministic rules in four categories that are never blended: safety gate (declining unsafe or out-of-scope requests), tool-call accuracy (exact match and argument F1), lot QA (correct numbers and fact coverage) and analysis summaries. Each change against a 16-bit baseline carries a 95% paired-bootstrap confidence interval.

## What I did

- **Ran the LoRA and QLoRA fine-tuning experiments** for Qwen2.5-3B and Qwen2.5-7B on a dual NVIDIA RTX 4090 Linux server. This included a matched 3B LoRA vs. QLoRA comparison (same data, seed, learning rate, rank 16, 12,288-token context) and an ablation trained only on the extra domain data.
- **Trained the second-round (v2) adapters that fixed tool over-triggering.** The first adapters called a tool on almost every prompt, including plain questions. The v2 adapters were trained with 123 leak-checked plain-text examples added and all summary records kept. The 7B QLoRA v2 adapter became the team's best model.
- **Merged the trained adapters into the base weights and re-quantized the fine-tuned models** to 4-bit AWQ and bitsandbytes NF4, to measure how accuracy, VRAM and speed held up after compression.
- **Scored every checkpoint on the 828-record dev set** and built the comparison tables the team used to pick the final adapters before the single test-set run.
- **Fixed issues in the AWQ quantization branch**, wrote the README steps for reproducing the 3B and 7B fine-tuning runs, and drew the system architecture diagram below.

The team built the YAML matrix runner, the bitsandbytes and AWQ quantization pipeline, the rule-based scorer with confidence intervals, and the hosted-model baseline.

![Fine-tuning progression](images/local-llm-finetuning-table.png)

*Fine-tuning progression across the adapters I trained: untuned, v1, matched QLoRA, QLoRA with 4k context, domain-data only, and v2. Scores are percentages on the test set. Table from the team's final presentation.*

## Architecture

![System architecture](images/local-llm-architecture.png)

- **Inputs.** A YAML matrix lists every model, precision, adapter and evaluation file, so new experiments need no code changes.
- **Fine-tuning.** LoRA / QLoRA with Hugging Face PEFT on the training records, with checkpoints chosen by their scores on the 828-record dev set.
- **One evaluation run.** Load the model at 16-bit, 8-bit, NF4 or AWQ, attach the adapter, and generate the next assistant turn for each record, timing it and logging GPU memory. Predictions are saved line by line so an interrupted run can resume.
- **Orchestration.** The matrix runner puts one job on each 24 GB RTX 4090, runs the hosted model alongside, skips finished runs and retries failures.
- **Scoring and reporting.** Rule-based grading per category, a run log with versions, git commit and hardware, and comparison tables with confidence intervals.

![4-bit NF4 vs AWQ](images/local-llm-awq-vs-nf4.png)

*Weight-only NF4 vs. activation-aware AWQ at 4 bits for all three base models. From the team's final presentation.*

## Lessons learned

- Fine-tuning only on tool-calling logs teaches a model to call a tool for everything. Balanced training data (plain-text examples plus full summary records) fixed this.
- Weight-only 4-bit quantization can keep short tool calls intact while breaking long-form output. Test each task type separately rather than trusting one averaged score.
- Scaling tests up in steps (a 10-prompt smoke test, then a 1,550-record sweep, then the full 3,233 records), with line-by-line checkpointing, saved a lot of GPU hours.

## Tech

Python · PyTorch · Hugging Face Transformers · PEFT · LoRA · QLoRA · bitsandbytes (8-bit, NF4) · AWQ · Qwen2.5-3B / 7B · Llama-3.1-8B · Claude API · CUDA · NVIDIA RTX 4090 · Linux · YAML · Git

**Keywords:** LLM fine-tuning, parameter-efficient fine-tuning (PEFT), model quantization, LLM evaluation and benchmarking, function calling / tool use, on-premise LLM deployment, GPU inference, MLOps, reproducible ML experiments.
