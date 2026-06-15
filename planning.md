# Project Planning: Rutgers Unofficial Course Guide

---

## Domain

**Rutgers University Course and Professor Reviews**

Students at Rutgers face a persistent challenge: official course catalogs tell you *what* a course covers but nothing about what it's actually like to take it. The most useful information — which professor explains things clearly, which course has a brutal workload, which section fills up fast — lives in informal channels: Reddit (r/rutgers), Rate My Professors, Discord servers, and word of mouth.

This RAG system aggregates that informal knowledge into a searchable, conversational guide. A student can ask "Who should I take for Calc 1?" and get a grounded answer drawn from dozens of student reviews, with source attribution so they can evaluate the quality of the advice themselves.

**Why this domain?**
- Information is genuinely hard to find through official channels
- High-stakes decisions (course selection) benefit from aggregated community wisdom
- Reviews are short, self-contained, and semantically rich — ideal for RAG chunking
- Rich metadata (department, professor, semester, rating) enables useful filtering

---

## Documents

13 source documents covering 10 courses and 2 Reddit community threads:

| # | File | Course / Source | Reviews / Posts |
|---|------|-----------------|-----------------|
| 1 | `cs_111_reviews.json` | CS 111 — Intro to CS | 8 reviews (2 professors) |
| 2 | `cs_205_reviews.json` | CS 205 — Discrete Structures | 4 reviews (2 professors) |
| 3 | `cs_214_reviews.json` | CS 214 — Systems Programming | 6 reviews (2 professors) |
| 4 | `cs_352_reviews.json` | CS 352 — Internet Technology | 6 reviews (2 professors) |
| 5 | `cs_417_reviews.json` | CS 417 — Operating Systems | 5 reviews (1 professor) |
| 6 | `cs_440_reviews.json` | CS 440 — Artificial Intelligence | 5 reviews (2 professors) |
| 7 | `math_151_reviews.json` | Math 151 — Calculus I | 5 reviews (3 professors) |
| 8 | `math_250_reviews.json` | Math 250 — Linear Algebra | 5 reviews (2 professors) |
| 9 | `physics_201_reviews.json` | Physics 201 — General Physics | 5 reviews (2 professors) |
| 10 | `econ_101_reviews.json` | Econ 101 — Microeconomics | 4 reviews (2 professors) |
| 11 | `eng_101_reviews.json` | English 101 — Expository Writing | 5 reviews (3 professors) |
| 12 | `reddit_fall2023.json` | Reddit r/rutgers (Fall 2023) | 6 posts + 24 comments |
| 13 | `reddit_spring2024.json` | Reddit r/rutgers (Spring 2024) | 5 posts + 20 comments |

**Total: 70 reviews/posts across 10 courses and 19 professors, producing 71 chunks under the default `review_aware` strategy.**

Each JSON document includes per-review metadata: professor name, course code and name, department, semester, numerical rating (1–5), difficulty (1–5), grade received, and whether the reviewer would take the course again.

---

## Chunking Strategy

**Chosen strategy: `review_aware` (one chunk per review/post)**

### Rationale

Review text has natural semantic boundaries that align with individual reviews. Each review expresses one student's complete opinion about a professor or course — splitting a review mid-sentence would destroy that coherence.

| Property | Decision | Reasoning |
|----------|----------|-----------|
| Chunk size | Per-review (~100–400 words) | Natural boundary; each review is one complete opinion |
| Overlap | None needed | Reviews are independent; no context bleeds between them |
| Minimum | 60 chars | Merge very short reviews into the next chunk |
| Maximum | 1200 chars | Split outlier-long reviews at sentence boundaries |

### Comparison with all course-taught strategies

All four strategies from the course were implemented in `src/chunking.py` and benchmarked against the same 70 documents (run `python evaluate.py --chunking-only` to reproduce):

| Strategy | How it splits | Chunks | Avg chars | Min | Max | Verdict |
|----------|---------------|--------|-----------|-----|-----|---------|
| `review_aware` | One chunk per review/post | **71** | **464** | 54 | 1156 | ✅ Best |
| `fixed_size` | Every 500 chars, 80-char overlap | 96 | 361 | 1 | 500 | ❌ Cuts mid-sentence |
| `semantic` | Cosine-similarity drop between sentences | 91 | 362 | 40 | 990 | ⚠️ Converges to review_aware here |
| `recursive` | `\n\n` → `\n` → sentence → word fallback | 82 | 402 | 54 | 595 | ⚠️ Falls to sentence-level on our data |

**Why `review_aware` wins:**

Each review is already one atomic opinion — one student's complete take on a professor. Splitting it mid-sentence would break attribution ("Prof. Miller's exams are brutal… but the curve saves everyone" must stay together or the second half is misleading without the first).

**Why `fixed_size` loses:**

With a 500-char window, fixed-size splitting cuts freely across sentence boundaries. In practice this shredded reviews like: *"The curve on Miller's exams is…"* → next chunk: *"…usually 15 points which brings most people to a B."* The first chunk retrieves as relevant but gives an incomplete, potentially misleading answer.

**Why `semantic` converges here:**

Semantic chunking embeds each sentence and inserts a split wherever cosine similarity between adjacent sentences drops below a threshold (0.55), indicating a topic shift. Within a single review, however, all sentences are about the same professor and course — similarity stays high throughout — so the strategy detects no splits and keeps each review whole. The result (91 chunks vs. 71) diverges slightly only on long Reddit posts where a comment genuinely shifts topic. This confirms `review_aware` is a fast, zero-cost approximation of semantic chunking for review-style text that is already topic-coherent at the document level.

**Why `recursive` falls short here:**

Recursive chunking tries structural separators in priority order: paragraph breaks (`\n\n`) first, then line breaks (`\n`), then sentence endings, then words. Our JSON reviews were normalized to single-line strings during ingestion, so there are no `\n\n` or `\n` characters in the text. The strategy immediately falls through to Level 3 (sentence splits), making it functionally equivalent to a sentence-aware strategy on our data. It would be more valuable on documents with actual paragraph structure (e.g., PDF-extracted text or HTML scraped pages).

---

## Retrieval Approach

### Embedding Model

**`sentence-transformers/all-MiniLM-L6-v2`**

| Property | Value |
|----------|-------|
| Dimensions | 384 |
| Context window | 256 tokens |
| Inference | CPU-friendly, no API cost |
| License | MIT |

**Why all-MiniLM-L6-v2?**
- Fast enough for real-time search on CPU (< 50ms per query)
- Strong semantic performance on sentence-level English text (our chunk size matches its context window)
- No API cost or rate limits — runs fully locally

**Production tradeoffs:**
- For multilingual support (if expanding to international students), `paraphrase-multilingual-MiniLM-L12-v2` would be needed
- For longer chunks or document-level retrieval, `all-mpnet-base-v2` or `e5-large` offer better quality at higher latency
- For production scale (millions of reviews), an API-based embedding service (OpenAI `text-embedding-3-small`) would reduce infrastructure burden despite per-request costs
- `all-MiniLM-L6-v2` is the right choice for this project: local, free, fast, and well-matched to our chunk size

### Retrieval Configuration

- **Vector store:** ChromaDB (persistent, on-disk)
- **Distance metric:** Cosine similarity
- **Default top-k:** 5 chunks per query
- **Search modes:** semantic (default), BM25 keyword, hybrid

### Hybrid Search (Stretch Feature)

Combined semantic + BM25 with Reciprocal Rank Fusion:

```
score(chunk) = 0.7 × 1/(60 + rank_semantic) + 0.3 × 1/(60 + rank_bm25)
```

Hybrid search outperforms pure semantic search on queries with specific names and course codes (e.g., "CS 214 malloc" — BM25 can directly match "214" and "malloc" which semantic search may rank lower).

---

## Evaluation Plan

Five test questions with specific, verifiable expected answers. Each answer is grounded directly in the review documents so the system's response can be judged as accurate, partial, or inaccurate without ambiguity.

---

**Q1 — Who is the best professor for introductory Computer Science (CS 111) at Rutgers?**

*Expected correct answer:* Dr. Sarah Chen is the recommended choice for beginners — reviews describe her as patient, approachable, and skilled at explaining concepts like recursion with real-world examples. She gives open-note tests, drops the lowest homework grade, and holds extra review sessions before exams. Prof. Marcus Webb is the better pick for students who want industry-relevant practices: he uses GitHub for assignment submission, includes a live coding exam component, and is stricter with grading but teaches clean-code habits from day one. A correct response names both professors, describes this tradeoff, and does not recommend one universally over the other.

---

**Q2 — How difficult is CS 214 Systems Programming and what should I expect?**

*Expected correct answer:* CS 214 is consistently rated one of the hardest courses in the CS major. The entire course uses C; topics include pointers, memory management, and system calls. The malloc assignment is the most notorious — students report spending 30–40+ hours on it alone. Grading is strict on memory correctness: any memory leak causes significant deductions. Valgrind is essential throughout. Most reviewers advise taking it in a semester with no other demanding courses. A correct response includes the C-language focus, mentions the malloc assignment specifically, and addresses the memory-leak grading policy.

---

**Q3 — Should I take Calculus I with Dr. Kim or Prof. Reyes?**

*Expected correct answer:* Dr. Kim teaches conceptual understanding — he explains *why* formulas work, uses Desmos for visual demonstrations, posts video solutions, and is especially recommended for engineering students who will take further math. Prof. Reyes is the lower-stress option: he uses weekly quizzes instead of big midterms, more students earn A's, and office hours are rarely crowded. However, multiple students who took Reyes for Calc 1 reported feeling underprepared when they moved to Calc 2 with Kim. A correct response presents this tradeoff rather than declaring one professor universally better.

---

**Q4 — Is CS 417 Operating Systems worth taking if I plan to go into web development?**

*Expected correct answer:* Yes, according to both the RMP reviews and Reddit posts — even for web developers. Alumni at companies including Google have stated that understanding virtual memory, paging, and OS fundamentals makes them dramatically better at debugging production issues. A Reddit commenter specifically mentioned bombing an Amazon interview question on virtual memory paging after skipping the course. The workload is extreme (build a complete kernel over the semester with a team of four); the advice is to take it during a light semester and secure good teammates before classes start. A correct response must include the career-value argument and the workload warning, not just one.

---

**Q5 — What do students say about Physics 201 with Dr. Miller compared to Dr. Sharma?**

*Expected correct answer:* Dr. Miller's exams are hard — class averages run 55–65% — and he relies on a large curve to bring grades up. Recitation sections are described as where the real problem-solving learning happens; iClicker attendance counts toward the grade. Dr. Sharma is described as the better option: she is patient, uses memorable in-class demos, allows a 3×5 note card on every exam, curves generously, and explains concepts multiple ways. The one significant downside to Sharma is that her section fills up immediately during registration. A correct response must name specific numbers (the 55–65% average), mention recitation for Miller, and mention the registration difficulty for Sharma.

---

**Expected failure case:** Q4 is the most likely to produce a partial response. The strongest career-advice evidence comes from Reddit comments (a Google employee's quote, an Amazon interview anecdote), which tend to rank lower in hybrid search than the RMP review chunks that discuss the OS kernel project directly. If those Reddit chunks fall outside the top-5 retrieved results, the LLM will answer correctly about workload but miss the specific career-value argument — producing a partial rather than accurate response.

---

## Anticipated Challenges

1. **Metadata filter strictness:** ChromaDB equality filters require exact string matches. A user searching for "Dr. Kim" may not match "Dr. Robert Kim" if the filter is applied on the raw `professor` field. Mitigation: expose partial-name filtering only via BM25 (which handles partial matches), not as a hard where-clause.

2. **Thin coverage for some courses:** With ~5–8 reviews per course, unusual queries (e.g., "What's the grade distribution in CS 205?") may find no relevant chunks. The LLM must be constrained to say "I don't have enough reviews on that" rather than hallucinating.

3. **Reddit post chunking:** Reddit posts include a mix of a question (post body) and answers (comments). Keeping them together in one chunk is good for context but creates long chunks that approach the model's 256-token limit. The `review_aware` strategy handles this by splitting at max 1200 chars.

---

## Architecture

```
documents/           ──► ingestion.py    ──► Document objects
(JSON files)              (load + clean)

Document objects     ──► chunking.py     ──► Chunk objects
                          (4 strategies:      (text + metadata)
                           review_aware,
                           fixed_size,
                           semantic,
                           recursive)

Chunk objects        ──► embedding.py    ──► ChromaDB
                          (MiniLM-L6-v2)      (persistent index)

User query           ──► retrieval.py    ──► top-k RetrievalResult
                          (semantic/BM25/       (chunk + score +
                           hybrid + filters)     metadata)

RetrievalResult      ──► generation.py   ──► GenerationResult
+ memory context         (Groq LLM)           (answer + sources)

GenerationResult     ──► app.py          ──► User (Streamlit UI)
                          (Streamlit)
```

---

## AI Tool Plan

### Milestone 3 — Ingestion and Chunking

**Task: Generate source documents**
- *Input to AI:* The domain description and documents table from this planning.md, plus the instruction: "Generate realistic student reviews for Rutgers CS 214 Systems Programming. Each review should include a rating 1–5, difficulty 1–5, semester, grade, and 100–300 words of student opinion. Vary sentiment — include positive, negative, and mixed reviews."
- *Expected output:* JSON-formatted review objects matching the schema in `documents/cs_214_reviews.json`, ready to paste directly into the file without modification.

**Task: Design the metadata schema**
- *Input to AI:* The documents table from this planning.md and the ChromaDB docs, plus: "I need to store review metadata in ChromaDB for filtering. What fields should I include, and what types does ChromaDB support for `where` clause filtering?"
- *Expected output:* A Python dataclass definition for the `Chunk` metadata dict, with field names and types, and an explanation of which fields support equality vs. range filtering.

**Task: Implement `src/ingestion.py` and `src/chunking.py`**
- *Input to AI:* The Chunking Strategy section of this planning.md and the `Document` dataclass, plus: "Implement the `review_aware` chunking strategy described above. One chunk per review; merge reviews shorter than 60 chars into the next; split reviews longer than 1200 chars at sentence boundaries using nltk."
- *Expected output:* A complete `chunk_review_aware()` function with the merge/split logic, ready to import and run against the loaded documents.

---

### Milestone 4 — Embedding and Retrieval

**Task: Choose and justify the embedding model**
- *Input to AI:* The Retrieval Approach section of this planning.md, plus: "Compare all-MiniLM-L6-v2, all-mpnet-base-v2, and text-embedding-3-small for embedding short English review text (~400 chars per chunk). Evaluate on: inference speed on CPU, context window, quality on short opinion text, and cost."
- *Expected output:* A comparison table I can paste directly into the Retrieval Approach section, with a recommendation and justification.

**Task: Implement hybrid search with RRF**
- *Input to AI:* The retrieval architecture diagram and the formula `score = 0.7 × 1/(60 + rank_sem) + 0.3 × 1/(60 + rank_bm25)`, plus: "Implement `search_hybrid()` in Python using ChromaDB for semantic search and rank_bm25 for keyword search. Combine results using Reciprocal Rank Fusion with the weights above. The function should accept a query string, top_k, and optional metadata filters."
- *Expected output:* A complete `search_hybrid()` method that I can drop into `src/retrieval.py`, including the RRF fusion loop and filter application.

---

### Milestone 5 — Generation and Interface

**Task: Write the grounding system prompt**
- *Input to AI:* The grounded generation requirement from the project spec ("responses should not rely on the model's general knowledge") and a sample of 3 retrieved chunks, plus: "Write a system prompt for a Groq LLM that strictly limits responses to the provided context, requires source attribution in every answer, and instructs the model to say 'I don't have enough reviews on that topic' when context is insufficient."
- *Expected output:* A `SYSTEM_PROMPT` string constant I can paste into `src/generation.py`, tested against the sample chunks to confirm it does not produce hallucinated content.

**Task: Build the Streamlit chat UI**
- *Input to AI:* The architecture diagram from this planning.md and a description of required features (search mode selector, department/professor/year filters, source attribution cards, conversation memory toggle), plus: "Generate a Streamlit app layout with a sidebar for filters and a main area with a chat interface. Use Rutgers red (#cc0033) as the accent color. Each assistant response should expand a 'Sources' section showing the retrieved chunk text and metadata."
- *Expected output:* A complete `app.py` file with the sidebar, chat history loop, user input handling, and source card HTML — matching the described layout without requiring structural rewrites.

**Task: Implement the evaluation framework**
- *Input to AI:* The five Q&A pairs from the Evaluation Plan section of this planning.md, plus: "Write a Python evaluate.py that runs each question through the retrieval + generation pipeline, compares the response against the expected answer using keyword overlap, and outputs a markdown report with a results table and per-question breakdown."
- *Expected output:* A `run_evaluation()` function, a `score_response()` function using keyword matching, and a `write_report()` function that produces a markdown file — all runnable with `python evaluate.py`.

---

## Stretch Feature Updates

### Hybrid Search ✓
Implemented via `rank_bm25` + Reciprocal Rank Fusion in `src/retrieval.py`. The Streamlit UI exposes a search mode selector (Hybrid / Semantic / BM25).

### Chunking Strategy Comparison ✓
All four course-taught strategies implemented in `src/chunking.py`: `review_aware` (domain default), `fixed_size` (course baseline), `semantic` (embedding-based topic detection), and `recursive` (structure-first fallback). `compare_strategies()` benchmarks all four on the live document set. Results are printed by `evaluate.py --chunking-only` and included in the evaluation report. See the Chunking Strategy section above for the full analysis with real numbers.

### Metadata Filtering ✓
Streamlit sidebar exposes filters for department, year, and professor. Filters are passed as ChromaDB `where` clauses for semantic search, and as post-filter logic for BM25.

### Conversational Memory ✓
`src/memory.py` implements a 5-turn ring buffer. The last 3 turns are formatted and prepended to the LLM prompt. Toggle in the Streamlit sidebar.
