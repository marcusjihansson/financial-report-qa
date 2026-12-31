# Marcus Johansson

**Applied AI Engineer** · Financial AI and NLP · Mariehamn, Finland · Open to relocation across Europe

[GitHub](https://github.com/marcusjihansson) · [LinkedIn](https://www.linkedin.com/in/marcus-frid-johansson/) · [Hugging Face](https://huggingface.co/marcusfridjohansson)

## Profile

Former financial analyst building AI tools that let readers verify financial calculations. I trained and published a retrieval model in PyTorch that improved answer F1 by **13.1 points** on 300 financial questions.

## Independent AI engineering · 2025–present

**Financial Report QA** · 2026 · [Source code](https://github.com/marcusjihansson/financial-report-qa) · [Model](https://huggingface.co/marcusfridjohansson/bge-small-finance-matryoshka) · [Release](https://github.com/marcusjihansson/financial-report-qa/releases/tag/v0.2.0)

- Built a financial report assistant that searches **15,910 passages**, links figures to source cells, checks calculations in Python and withholds answers when evidence is missing.
- Fine-tuned BGE-small on 17,643 question–passage pairs. In 12 GPU runs on Modal, training with hard negatives performed best on development data. On 1,663 TAT-QA test questions, **Recall@5 rose from 33.2% to 51.1–51.3%** across three seeds.
- Compared retrievers with the same LLM answer program, running each question three times per model. Answer F1 rose from **27.1% to 40.3%** with full-precision search (paired 95% confidence interval for the gain: +8.9 to +17.5 points).
- Audited citations separately from answer quality. Found that 41.3% of answered runs cited evidence outside the intended context and proposed restricting search to the filing the user selects.
- Built a C++17 search engine using INT8 vectors and full-precision rescoring. Median search was **8.24–8.90× faster** than optimized NumPy on 100,000 synthetic vectors. On TAT-QA, Recall@5 fell 0.27 percentage points.
- Published the encoder on Hugging Face and packaged the FastAPI app with Docker Compose, automatic model verification and spending limits for API calls. All 97 tests passed on a clean installation.

## Professional experience

**Financial Analyst · VF Investment** · Barcelona, Spain · Full-time · January–May 2022

- Developed and delivered investment strategies for equity and cryptocurrency clients using company fundamentals, technical analysis and macroeconomic research.
- Explained downside risks in Terra/LUNA and Bitcoin to first-time crypto investors and advised on limiting exposure.
- Reviewed investment performance, adjusted recommendations as markets changed and presented findings in management reports. Wrote an article on blockchain regulation.

## Selected AI systems and open source

- **Semantic Memory OS** · Rust, private. Built a search engine that combines keyword, vector and graph retrieval across PostgreSQL, Slack and other sources. It denies access when permissions cannot be verified.
- **[Financial Analysis MCP](https://github.com/marcusjihansson/dspy-mcp-tools)** · Combined a Python service and a Go API gateway to run market analysis tools in parallel and search regulatory filings using PostgreSQL and local embeddings.
- **[DSPy Loops](https://github.com/marcusjihansson/loops/tree/main/study)** · Designed a 50-run study across two model families. Using a held-out accuracy check to skip unnecessary verification loops cut runtime by **44–62%** and token use by **33–41%** on GSM8K.
- **[DSPy REFRAG](https://github.com/marcusjihansson/dspy-refrag)** · Built a retrieval and context compression library that attracted 35 GitHub stars and 7 forks. A DSPy collaborator [recommended publishing it as an extension](https://github.com/stanfordnlp/dspy/issues/8979#issuecomment-4373497405).
- **[wt-tui](https://github.com/marcusjihansson/worktrunk-tui)** · Cut search time from 296 ms to 76 ms across six Git worktrees by skipping duplicate file trees. Worktrunk accepted my [documentation contribution](https://github.com/max-sixty/worktrunk/pull/4386) listing the Rust dashboard in its official extension guide.

## Technical skills

**ML and evaluation** · PyTorch, Transformers, retrieval-augmented generation (RAG), DSPy, GEPA, paired bootstrapping

**Engineering** · Python, SQL, Rust, C++17, Go, FastAPI, PostgreSQL, pgvector, Docker, Modal, Git, GitHub Actions

## Education and independent study

**MSc in Blockchain and Digital Currency** · University of Nicosia · 2023

**Independent study** · 2023–present · Personal investment analysis and self-directed study of AI and machine learning
