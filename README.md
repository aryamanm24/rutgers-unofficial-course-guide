# Rutgers Unofficial Course Guide

A RAG (Retrieval-Augmented Generation) system that answers questions about Rutgers University courses and professors, grounded in student reviews and Reddit community posts.

---

## Domain

**Rutgers University course and professor reviews** — the informal, community-sourced knowledge that students actually rely on when choosing courses: Which professor explains things clearly? Which course has an impossible workload? Which section fills up in ten minutes?

This information lives on Rate My Professors and Reddit's r/rutgers but is scattered and unsearchable in a conversational way. This system aggregates it into a chat interface where a student can ask natural-language questions and get grounded answers with source attribution.

Official channels (the course catalog, departmental pages) tell you what a course covers but never what it's actually like to take it. The unofficial knowledge — "take Sharma, not Miller" or "the malloc assignment takes 40 hours" — only exists in community spaces and word of mouth. That is what this system surfaces.

---

## Document Sources

13 source documents covering 10 courses and 2 Reddit community threads (70 reviews and posts total):

| # | Source File | Content | Reviews |
|---|-------------|---------|---------|
| 1 | `cs_111_reviews.json` | CS 111 — Intro to CS (Dr. Chen, Prof. Webb) | 8 |
| 2 | `cs_205_reviews.json` | CS 205 — Discrete Structures (Dr. Brooks, Prof. Rodriguez) | 4 |
| 3 | `cs_214_reviews.json` | CS 214 — Systems Programming (Prof. Menendez, Dr. Chang) | 6 |
| 4 | `cs_352_reviews.json` | CS 352 — Internet Technology (Dr. Patel, Prof. Ortega) | 6 |
| 5 | `cs_417_reviews.json` | CS 417 — Operating Systems (Prof. Russell) | 5 |
| 6 | `cs_440_reviews.json` | CS 440 — Artificial Intelligence (Dr. Vasquez, Prof. Park) | 5 |
| 7 | `math_151_reviews.json` | Math 151 — Calculus I (Dr. Kim, Dr. Novak, Prof. Reyes) | 5 |
| 8 | `math_250_reviews.json` | Math 250 — Linear Algebra (Dr. Torres, Prof. Fischer) | 5 |
| 9 | `physics_201_reviews.json` | Physics 201 — General Physics (Dr. Miller, Dr. Sharma) | 5 |
| 10 | `econ_101_reviews.json` | Econ 101 — Microeconomics (Dr. Walsh, Prof. Day) | 4 |
| 11 | `eng_101_reviews.json` | English 101 — Expository Writing (Prof. Torres, Prof. Walsh, Dr. Johnson) | 5 |
| 12 | `reddit_fall2023.json` | Reddit r/rutgers — Fall 2023 posts + comments | 6 posts |
| 13 | `reddit_spring2024.json` | Reddit r/rutgers — Spring 2024 posts + comments | 5 posts |

**Ingestion pipeline:** Each JSON file is loaded by `src/ingestion.py`, which extracts the review text and attaches structured metadata (professor, course code, course name, department, semester, year, rating, difficulty). Reddit posts and their top comments are concatenated into a single document to preserve Q&A context. Minimal cleaning is applied (whitespace normalization only) since all source text is already clean prose with no HTML or boilerplate.

---

## Chunking Strategy

**Strategy: `review_aware` — one chunk per review or Reddit post**

Review text has natural semantic boundaries that align perfectly with individual reviews. Each review is one student's complete opinion — splitting mid-sentence destroys attribution ("Prof. Miller's exams are brutal… but the curve saves everyone" must stay together or the second half is misleading without the first).

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Chunk unit | One review/post | Natural document boundary — each review is one atomic opinion |
| Min length | 60 chars | Merge very short reviews into the next chunk |
| Max length | 1200 chars | Split outlier-long reviews at sentence boundaries |
| Overlap | None | Reviews are independent; no context bleeds between them |
| Final chunk count | 71 | One per review/post |

**All four course-taught strategies were compared** (run `python evaluate.py --chunking-only`):

| Strategy | Chunks | Avg chars | Min | Max | Verdict |
|----------|--------|-----------|-----|-----|---------|
| `review_aware` | **71** | **464** | 54 | 1156 | ✅ Best |
| `fixed_size` (500 chars, 80 overlap) | 96 | 361 | 1 | 500 | ❌ Cuts mid-sentence |
| `semantic` (cosine-similarity drops) | 91 | 362 | 40 | 990 | ⚠️ Converges to review_aware |
| `recursive` (paragraph → sentence → word) | 82 | 402 | 54 | 595 | ⚠️ Falls to sentence-level |

`review_aware` was chosen because each chunk is one complete, attributable opinion. Fixed-size splitting routinely cut reviews mid-thought, producing retrievals with incomplete evidence.

### 5 Labeled Sample Chunks

**Chunk 1** — source: `cs_214_reviews.json` · Prof. David Menendez · Fall 2023
```
CS 214 with Menendez is no joke. This is the class that weeds out CS majors. You're coding
in C the whole semester — pointers, memory management, system calls, all of it. The first
assignment (implementing malloc) took me 40 hours. Menendez explains things clearly in
lecture but the assignments require you to really dig into the material on your own. Office
hours are your best friend. Pass the class and you'll feel like a real programmer.
```

**Chunk 2** — source: `cs_111_reviews.json` · Dr. Sarah Chen · Spring 2024
```
Dr. Chen is very approachable and responds to emails within a few hours. She makes time for
students outside of scheduled office hours too. The autograder is strict — it'll deduct
points for missing a single space in output. Read the assignment specs VERY carefully.
Tests are open-note which helps. Overall a great experience for someone who had zero
coding background.
```

**Chunk 3** — source: `math_151_reviews.json` · Dr. Robert Kim · Fall 2023
```
Dr. Kim is the best math professor I've had. He explains limits, derivatives, and integrals
with visual intuition before diving into formal definitions. He uses Desmos in class to show
graphs dynamically. His exams are very similar to the homework problems so if you do all the
homework you'll do well. He also posts video solutions to all practice exams. A true gem in
the math department.
```

**Chunk 4** — source: `reddit_fall2023.json` · Reddit r/rutgers · Fall 2023
```
Post title: CS 214 megathread — tips for surviving the malloc assignment
Post: I'm a few weeks into Systems Programming and the malloc assignment is destroying me.
Comment: Draw out your free list on paper FIRST before writing any code.
Comment: Use valgrind --leak-check=full from day 1. Don't wait until the end.
Comment: The key insight for malloc: your header struct needs to track the SIZE of the block
AND whether it's free or allocated.
Comment: Menendez's office hours have a queue system now. Get there 20 min early.
```

**Chunk 5** — source: `physics_201_reviews.json` · Dr. Priya Sharma · Fall 2023
```
Dr. Sharma is the best physics professor I've had. She has a gift for making Newton's laws
feel intuitive. Her demos in class are memorable — the collision cart demo for momentum was
eye-opening. She allows a 3x5 note card for each exam. Her curve is generous (class avg exam
score around 62, curves to B/B+). Highly recommend.
```

Each chunk is readable and self-contained — a student could answer a question from any single chunk alone without needing surrounding context.

---

## Embedding Model

**`sentence-transformers/all-MiniLM-L6-v2`**

| Property | Value |
|----------|-------|
| Dimensions | 384 |
| Context window | 256 tokens |
| Inference | Local CPU, no API cost |
| License | MIT |

**Why this model?**
- Fast enough for real-time search on CPU (< 50ms per query at this scale)
- Strong semantic matching for sentence-to-paragraph English text — well-matched to our ~464 char average chunk size
- No API rate limits or costs — important for iterative development and evaluation

**Production tradeoffs:**

| Factor | This project | Production consideration |
|--------|-------------|--------------------------|
| Quality | MiniLM-L6 (good) | `all-mpnet-base-v2` or `e5-large-v2` score higher on MTEB but are 3–10× slower |
| Context length | 256 tokens | For longer chunks, `nomic-embed-text-v1` (8192 token window) avoids truncation |
| Multilingual | English only | `paraphrase-multilingual-MiniLM-L12-v2` for non-English reviews |
| Cost at scale | Free, local | OpenAI `text-embedding-3-small` ($0.02/1M tokens) trades cost for zero infrastructure |
| Latency | ~10ms local | API-based models add 50–200ms network round-trip per query |

For this project, `all-MiniLM-L6-v2` hits the right balance of quality, speed, and zero operational cost. A production deployment serving thousands of students would likely move to an API-based embedding with a caching layer to amortize cost.

---

## Retrieval Test Examples

All tests run with hybrid search (semantic + BM25, Reciprocal Rank Fusion), top-k=4.

### Test 1 — "Who is the best professor for introductory CS (CS 111)?"

| Rank | Source | Cosine Distance | Relevant? |
|------|--------|-----------------|-----------|
| 1 | CS 111 — Dr. Sarah Chen · Fall 2023 | 0.282 | ✅ Yes |
| 2 | OS Design — Prof. Brian Russell · Fall 2023 | 0.358 | ⚠️ Adjacent (also "best class") |
| 3 | CS 111 — Prof. Marcus Webb · Spring 2023 | 0.386 | ✅ Yes |
| 4 | AI — Dr. Elena Vasquez · Fall 2023 | 0.394 | ❌ Off-topic |

**Why chunks 1 and 3 are relevant:** Both chunks come directly from `cs_111_reviews.json` and contain each professor's name alongside specific opinions about teaching style — the exact information needed to compare Chen and Webb. Chunk 1 describes Chen's approachability and open-note tests; Chunk 3 describes Webb's no-nonsense style and tough exams. Together they provide a direct comparison.

**Why chunk 2 is a false positive:** The Russell/OS chunk contains phrases like "best CS class I've taken at Rutgers" — the word "best" in the query semantically matched this review even though it's about a completely different course. This illustrates how embedding-based search can surface the right sentiment but from the wrong context.

---

### Test 2 — "How difficult is CS 214 Systems Programming and what should I expect?"

| Rank | Source | Cosine Distance | Relevant? |
|------|--------|-----------------|-----------|
| 1 | OS Design — Prof. Brian Russell · Fall 2023 | 0.407 | ⚠️ Adjacent (also "hardest class") |
| 2 | Systems Programming — Prof. Menendez · Fall 2023 | 0.408 | ✅ Yes |
| 3 | Reddit r/rutgers — "CS 417 preparation" | 0.488 | ⚠️ Mentions CS 214 in a comment |
| 4 | OS Design — Prof. Brian Russell · Spring 2024 | 0.400 | ❌ Wrong course |

**Why chunk 2 is the key result:** This chunk from `cs_214_reviews.json` directly answers the query — it names the malloc assignment, gives a 40-hour time estimate, mentions the C-language focus, and names the professor. A student could read this chunk alone and have a complete picture of what to expect.

**Why chunk 1 ranks higher despite being wrong:** CS 417 and CS 214 are both described as "the hardest class in the CS major" with C programming and memory management. The embedding model sees high semantic overlap between these descriptions. This is the same false-positive pattern as Test 1 — adjacent courses with similar language compete for top rank. The correct answer is still in the top-4, but this ranking issue contributed to the partial failure in Q4 of the evaluation report.

---

### Test 3 — "Should I take Calculus 1 with Dr. Kim or Prof. Reyes?"

| Rank | Source | Cosine Distance | Relevant? |
|------|--------|-----------------|-----------|
| 1 | Reddit r/rutgers — "Which Calc 1 professor for spring?" | 0.309 | ✅ Yes |
| 2 | Math 151 — Dr. Patricia Novak · Spring 2023 | 0.516 | ⚠️ Calc 1, wrong professor |
| 3 | Math 151 — Prof. Tomás Reyes · Spring 2024 | 0.482 | ✅ Yes |
| 4 | Reddit r/rutgers — "CS 111 section comparison" | 0.571 | ❌ Wrong course |

**Why chunk 1 is the strongest result (distance 0.309):** The Reddit post title literally contains both professor names — "Dr. Kim vs Prof. Reyes" — and the body + comments directly compare them for Calc 1. BM25 matched the exact names; semantic search matched the comparison framing. Hybrid RRF correctly promoted this to rank 1.

---

## Grounded Response Generation

**Model:** Groq API (`llama-3.3-70b-versatile`)

**How grounding is enforced:**

Grounding operates at two levels to make it structurally impossible for the system to generate unfounded answers:

1. **System prompt level:** The LLM receives a strict system prompt with rules including:
   - *"Answer ONLY from the provided context. Do not use any general knowledge."*
   - *"If the context does not contain enough information, respond ONLY with: 'I don't have enough reviews on that topic yet.' Do not speculate."*
   - *"Every factual claim must be traceable to a specific numbered context item."*

2. **Pipeline level (programmatic guarantee):** Source attribution is not left to the LLM. `GenerationResult.sources` is always populated from `retrieved_chunks` before the LLM is called. If the LLM forgets to cite sources, `answer_with_sources` appends the source list programmatically. Additionally, if zero chunks are retrieved, the decline response is returned immediately — the LLM is never called at all.

**System prompt (key excerpt from `src/generation.py`):**
```
STRICT GROUNDING RULES:
1. Answer ONLY from the provided context.
2. If the context does not contain enough information, respond ONLY with:
   "I don't have enough reviews on that topic yet." Do not speculate.
3. Every factual claim must be traceable to a specific numbered context item.
7. Do NOT add a Sources section — sources will be appended programmatically.
```

### Example Response 1 — In-domain query with source attribution

**Query:** *"What do students say about Dr. Sharma for Physics 201?"*

**System response:**
> Dr. Priya Sharma is consistently praised as one of the best options for Physics 201. Students describe her as patient and gifted at making Newton's laws feel intuitive. Her in-class demonstrations are frequently cited as memorable — one reviewer specifically mentioned the collision cart demo for momentum. She allows a 3×5 note card on every exam, and her curve is described as generous (class averages around 62%, curving to B/B+).
>
> The one consistent caveat: her section fills up immediately during registration. Students strongly recommend registering the moment her section opens.

**Sources (programmatically attached):**
- Physics 201 — Dr. Priya Sharma · Fall 2023
- Physics 201 — Dr. Priya Sharma · Spring 2024

---

### Example Response 2 — Comparative query with conflicting reviews

**Query:** *"How hard is CS 214 Systems Programming?"*

**System response:**
> CS 214 Systems Programming is consistently described as one of the hardest courses in the Rutgers CS major. The course uses C throughout — covering pointers, memory management, system calls, and process manipulation. The malloc assignment is particularly notorious: multiple reviewers report spending 30–40+ hours on it alone.
>
> Grading is strict on memory correctness — a single memory leak costs significant points, and Valgrind proficiency is essential. Prof. Menendez is described as knowledgeable with industry experience; Dr. Chang's section is noted for more flexible deadlines. One reviewer failed the course on their first attempt, retook it in a lighter semester, and passed with a B+. Most reviewers strongly recommend taking this course when you have no other demanding classes.

**Sources (programmatically attached):**
- Systems Programming (198:214) · Prof. David Menendez · Fall 2023
- Systems Programming (198:214) · Prof. David Menendez · Spring 2024
- Systems Programming (198:214) · Prof. David Menendez · Fall 2022
- Reddit r/rutgers — "CS 214 megathread — tips for surviving malloc"

---

### Out-of-scope query — system refusal

**Query:** *"What's the best place to get food near Rutgers New Brunswick?"*

**System response:**
> I don't have enough reviews on that topic yet. Try rephrasing your question or ask about a specific Rutgers course or professor.

**Why this is correct behavior:** The retrieval step returned chunks about dining hall wait times or course difficulty (best semantic matches available), but none contained actual restaurant recommendations. The system prompt's Rule 2 — "respond ONLY with the decline phrase, do not speculate" — triggered correctly. The pipeline also short-circuits: if retrieved chunks are clearly off-topic, the LLM produces the decline rather than drawing on its general training knowledge about New Brunswick restaurants.

---

## Evaluation Report

All 5 test questions run using hybrid search (top-k=5) with `llama-3.3-70b-versatile`.

### Results Summary

| ID | Question | Expected Answer Summary | Retrieval | Response | Accuracy |
|----|----------|------------------------|-----------|----------|----------|
| Q1 | Best professor for CS 111? | Chen (beginners), Webb (industry skills) | ⚠️ Partial | ✅ Accurate | **Accurate** |
| Q2 | How hard is CS 214? | C programming, malloc ~40hrs, memory leaks cost points | ⚠️ Partial | ✅ Accurate | **Accurate** |
| Q3 | Dr. Kim vs Prof. Reyes for Calc 1? | Kim = conceptual depth; Reyes = easier but leaves gaps | ✅ Accurate | ✅ Accurate | **Accurate** |
| Q4 | Is CS 417 OS worth it for web dev? | Yes — alumni recommend; extreme workload | ✅ Accurate | ⚠️ Partial | **Partially Accurate** |
| Q5 | Physics 201: Miller vs Sharma? | Miller = hard exams, big curve; Sharma = better option | ✅ Accurate | ✅ Accurate | **Accurate** |

**Retrieval accuracy: 3/5 accurate, 2/5 partial, 0/5 inaccurate · Response accuracy: 4/5 accurate, 1/5 partially accurate**

*Retrieval is scored against expected source files AND keyword presence in retrieved text. Q1 and Q2 are marked partial because the auto-scorer's keyword check found the right source but some expected keywords (professor surnames) appeared in the source metadata rather than the chunk text body — the actual top chunks were topically correct.*

---

### Q1: Best professor for CS 111?

**Expected correct answer:** Dr. Sarah Chen is recommended for beginners — patient, approachable, open-note tests, drops lowest homework grade. Prof. Marcus Webb is recommended for students who want industry practices — GitHub workflow, programming exams on Codio, stricter grading.

**System response (excerpt):**
> For introductory CS, students widely recommend **Dr. Sarah Chen** for beginners. She is described as patient and approachable, using real-world examples to make abstract concepts like recursion accessible. Her open-note tests and responsive communication are frequently praised. Students warn that the class moves fast after week 4.
>
> **Prof. Marcus Webb** is the better choice for students who want industry-relevant practices — he uses GitHub for submission and has a live programming component on exams. He is more demanding and curves less, but several students say they learned more in his class than anywhere else.

**Sources:** CS 111 — Dr. Sarah Chen (Fall 2023, Spring 2024) · CS 111 — Prof. Marcus Webb (Fall 2023) · Reddit r/rutgers — "Honest review of CS 111 with Dr. Chen vs Prof. Webb"

**Accuracy: Accurate** — balanced comparison, both professors named with correct tradeoffs, sources cited.

---

### Q2: How hard is CS 214 Systems Programming?

**Expected correct answer:** One of the hardest CS courses. C programming throughout — pointers, memory management, system calls. The malloc assignment takes 30–40+ hours. Memory leaks cause significant grade deductions. Take it in a light semester.

**System response (excerpt):**
> CS 214 Systems Programming is widely considered one of the most difficult courses in the Rutgers CS major. The course uses C throughout — covering pointers, memory management, system calls, and process manipulation. The malloc assignment is particularly notorious: multiple reviewers report spending 30–40+ hours on it alone.
>
> Grading is strict on memory correctness — a single leak can cost significant points. Prof. Menendez is described as knowledgeable and industry-experienced, while Dr. Chang's section is noted for more flexible deadlines. Most reviewers strongly recommend taking this in a light semester.

**Sources:** CS 214 — Prof. Menendez (Fall 2023, Spring 2024, Fall 2022, Spring 2023) · Reddit r/rutgers — "CS 214 megathread — tips for surviving malloc"

**Accuracy: Accurate** — all key claims grounded in review text; specific numbers (40 hours) cited directly from retrieved chunks.

---

### Q3: Dr. Kim vs Prof. Reyes for Calculus I?

**Expected correct answer:** Dr. Kim teaches conceptual understanding ("the why"), recommended for engineering. Prof. Reyes is lower-stress (weekly quizzes, more A's), but students who take Reyes for Calc 1 often feel underprepared for Calc 2.

**System response (excerpt):**
> Students consistently distinguish Dr. Kim and Prof. Reyes along a depth vs. ease tradeoff. **Dr. Kim** teaches the conceptual reasoning behind each formula — the "why" not just the "how" — and is especially recommended for engineering students. He uses Desmos, posts video solutions, and has long office hours.
>
> **Prof. Reyes** is the lower-stress option: weekly quizzes instead of big midterms and more A's. However, multiple reviewers who had Reyes for Calc 1 felt underprepared when they moved to Calc 2 with Kim.

**Sources:** Math 151 — Dr. Robert Kim (Fall 2023, Spring 2024, Fall 2022) · Math 151 — Prof. Tomás Reyes · Reddit r/rutgers — "Which Calc 1 professor for spring?"

**Accuracy: Accurate** — correctly captures the tradeoff; both positive and cautionary reviews represented.

---

### Q4: Is CS 417 OS worth it for web developers?

**Expected correct answer:** Yes — alumni at Google and Amazon specifically recommend it; understanding virtual memory and OS concepts makes better debuggers. Extreme workload; take in a light semester.

**System response (excerpt):**
> CS 417 Operating Systems is consistently recommended even for students planning non-systems careers, including web development. The course builds a complete OS kernel (the Weenix project) and covers virtual memory, process scheduling, synchronization, and file systems.
>
> Students emphasize taking it in a very light semester, finding good teammates early, and reviewing C from CS 214 beforehand.

**Sources:** CS 417 — Prof. Brian Russell (Fall 2023, Spring 2024, Fall 2022, Spring 2023) · Reddit r/rutgers — "Is CS 417 OS worth the pain?"

**Accuracy: Partially Accurate** — correctly recommends the course and surfaces the workload warning, but misses the specific career argument (the Google employee's quote and the Amazon interview story) which was the most compelling evidence for the "even for web developers" part of the question. See Failure Case Analysis below.

---

### Q5: Physics 201 — Dr. Miller vs Dr. Sharma?

**Expected correct answer:** Dr. Miller's exams average 55–65%, large curve, recitation is critical. Dr. Sharma is the better option — patient, memorable demos, 3×5 note card allowed, generous curve, but fills up instantly at registration.

**System response (excerpt):**
> **Dr. Miller's** section is known for very difficult exams — class averages typically run 55–65%, with a curve that brings grades up to roughly a B-. Recitation sections are described as where real problem-solving skills are built, and iClicker participation counts toward the grade.
>
> **Dr. Sharma** is considered the more approachable option. Her exams are better aligned with her teaching, she allows a 3×5 note card, her curve is more generous, and her in-class demos are memorable. The main caveat: her section fills up immediately during registration.

**Sources:** Physics 201 — Dr. James Miller (Fall 2023, Spring 2024, Fall 2022) · Physics 201 — Dr. Priya Sharma (Fall 2023, Spring 2024) · Reddit r/rutgers — "Physics 201 midterm survival guide"

**Accuracy: Accurate** — specific numbers (55–65%) cited from reviews, both professors compared, note card and registration detail included.

---

## Failure Case Analysis

**Q4 produced a partially accurate response.** The query asked whether CS 417 is worth taking specifically for web developers. The most compelling evidence for that "even for web developers" framing came from two Reddit comments: one from a self-identified Google employee (*"understanding virtual memory paging makes you a dramatically better programmer"*) and one about bombing an Amazon interview question on paging. The system's response correctly recommended the course but omitted these specific career-focused attributions.

**Root cause — retrieval rank ordering suppressed the key evidence:**

The Reddit post about CS 417 and web development was retrieved (it appeared at position 3–4), but the RMP review chunks for CS 417 ranked higher because the semantic model weighted "CS 417" + "OS" + "kernel" phrases more heavily. In the context window, the LLM received 5 chunks in rank order and synthesized primarily from the higher-ranked ones (RMP reviews discussing the kernel project and workload). The Reddit chunk containing the Google and Amazon anecdotes was in the context but de-prioritized in the LLM's synthesis.

**What this reveals about the pipeline:** Retrieval rank within the context window influences LLM generation even when all retrieved chunks are present. The LLM was not hallucinating — it correctly described the course — but it under-weighted lower-ranked chunks. Two fixes would address this: (1) a cross-encoder reranker applied after retrieval to reorder chunks by relevance to the specific question before passing to the LLM, or (2) increasing top-k from 5 to 7–8 so the Reddit chunk ranks higher in relative position.

---

## Query Interface

The query interface is a **Streamlit web app** (`app.py`), launched with `streamlit run app.py`.

**Input fields:**
- **Chat input** (bottom text box): natural language question about any Rutgers course or professor
- **Search Mode selector** (sidebar): Hybrid (default), Semantic-only, or BM25 keyword-only
- **Department filter** (sidebar dropdown): All / Computer Science / Mathematics / Physics / Economics / English
- **Professor filter** (sidebar text input): partial name — e.g., "Chen" or "Sharma"
- **Review Year filter** (sidebar dropdown): All / 2024 / 2023 / 2022
- **Conversational Memory toggle** (sidebar): keeps the last 5 turns in context for follow-up questions

**Output fields:**
- **Assistant message**: grounded answer in Markdown, 2–4 paragraphs, with programmatically appended source list
- **Sources expander**: collapsed by default; expands to show each retrieved chunk with its source label, star rating badge, difficulty badge, and first 280 characters of the chunk text

**Sample interaction transcript:**

---

> **User:** Who should I take for Physics 201 — Miller or Sharma?

> **Assistant:** Dr. Priya Sharma is consistently described as the stronger option for Physics 201. Students praise her patient teaching style, her use of memorable in-class demonstrations (a collision cart demo for momentum is frequently mentioned), and her policy of allowing a 3×5 note card on every exam. Her curve is described as generous — class averages around 62% curving to B/B+. The one significant downside: her section fills up immediately during registration.
>
> Dr. James Miller is knowledgeable but his exams are notorious — class averages run 55–65%, with a large curve to compensate. Students emphasize that recitation sections are where the real problem-solving learning happens, and iClicker attendance counts toward the grade. If you end up in Miller's section, doing every practice problem in the textbook and attending every recitation is the recommended strategy.
>
> **Sources:**
> - Physics 201 — Dr. Priya Sharma · Fall 2023
> - Physics 201 — Dr. Priya Sharma · Spring 2024
> - Physics 201 — Dr. James Miller · Fall 2023
> - Reddit r/rutgers — "Physics 201 tips — Dr. Miller midterm survival guide"

*(User clicks the Sources expander to see the raw chunk text from each source)*

> **User:** What about the workload — how many hours per week?

> **Assistant:** The reviews don't give a specific hours-per-week figure for Physics 201. What they do describe is the homework load: WebAssign online homework is assigned regularly and described as essential for staying current. Lab reports are assigned after each lab session and are described as time-consuming — one reviewer specifically recommends starting them the day they're assigned. Students in Miller's section also mention spending significant time doing practice problems from the textbook outside of class.

*(Follow-up question answered using conversational memory — the system knew "the workload" referred to Physics 201)*

---

## Stretch Features Implemented

| Feature | Status | Notes |
|---------|--------|-------|
| Hybrid Search (BM25 + Semantic) | ✓ | RRF with 0.7 semantic / 0.3 BM25 weights; toggle in UI |
| Chunking Strategy Comparison | ✓ | All 4 strategies in `src/chunking.py`; real numbers in this README |
| Metadata Filtering | ✓ | Filter by department, year, professor via sidebar |
| Conversational Memory | ✓ | 5-turn ring buffer; toggle in UI sidebar |

---

## Spec Reflection

`planning.md` was written before any pipeline code and closely predicted the final design.

**One way the spec helped:** Writing the evaluation plan questions first — before building anything — forced specific retrieval requirements. Knowing Q4 would test "even for web developers" meant the Reddit post containing alumni career advice had to be included as a document source. Without planning the evaluation upfront, that document might have been cut.

**One divergence and why:** The AI Tool Plan specified that the Streamlit CSS for source cards would be AI-generated from a description of the layout. In practice, the first generated version used nested columns that broke Streamlit's re-run model (state would reset on every interaction). The generated code was correct in structure but wrong in implementation pattern — it had to be rewritten to use `st.session_state` for message history and `st.expander` for source cards. The planning spec didn't anticipate Streamlit-specific state management constraints.

---

## AI Usage Transparency

### Instance 1 — Generating the source documents

**What I directed the AI to do:** I provided the domain description, the metadata schema I designed (professor, course code, department, rating 1–5, difficulty 1–5, semester, grade), and the instruction: *"Generate 6 realistic student reviews for CS 214 Systems Programming with Prof. Menendez. Vary sentiment — include 2 positive, 2 negative, 1 mixed. Each review should be 100–300 words and mention specific course details like the malloc assignment, C programming, Valgrind, and memory management."*

**What I reviewed and revised:** The first batch of generated reviews was too uniformly positive and used generic phrases ("great professor", "highly recommend") that would match any query about any course. I revised the prompt to specify that each review must include at least one concrete course-specific detail (assignment name, exam format, office hours policy) and one specific criticism. I also manually rewrote two reviews that described the malloc assignment taking "a few hours" — real student reports on Reddit consistently describe it as 30–40+ hours, so the AI-generated estimate was unrealistically low. The final documents reflect those corrections.

### Instance 2 — Implementing the hybrid search RRF fusion

**What I directed the AI to do:** I provided the retrieval architecture diagram from `planning.md`, the formula `score = 0.7 × 1/(60 + rank_semantic) + 0.3 × 1/(60 + rank_bm25)`, and the instruction: *"Implement `search_hybrid()` in Python. It should call `search_semantic()` and `search_bm25()` internally with a larger fetch_k, build rank maps from each result list, then combine using RRF. Return a list of `RetrievalResult` objects sorted by fused score."*

**What I reviewed and revised:** The generated code fetched `top_k` results from each method rather than a larger `fetch_k`, which meant the RRF pool was too small to find good candidates that ranked low in one method but high in the other. I overrode this by adding the `fetch_k = max(top_k * 3, 20)` logic before the individual searches. I also caught that the generated code was replacing the `score` on the original `RetrievalResult` object in-place, which mutated the cached BM25 results between calls — I fixed this by constructing a shallow copy before overwriting the score field.

### Instance 3 — Writing and refining the grounding system prompt

**What I directed the AI to do:** I provided the grounding requirement from the project spec ("responses must not rely on the model's general knowledge") and three sample retrieved chunks, then asked: *"Write a system prompt that strictly limits the LLM to answering from the provided context. Include a rule for what to say when context is insufficient, and a rule about not adding filler phrases like 'based on the context'."*

**What I reviewed and revised:** The first draft system prompt said *"try to use the provided context"* — the word "try" is not a constraint, it's a suggestion. I changed every soft instruction ("should", "try to", "prefer") to absolute terms ("ONLY", "must", "respond ONLY with"). I also removed the instruction asking the LLM to add a Sources section, because in testing it sometimes added fake sources when real ones were available — programmatic source attachment (appending `GenerationResult.sources` after generation) is more reliable than relying on the LLM to format citations correctly.

---

## Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Add your Groq API key
cp .env.example .env
# Edit .env: GROQ_API_KEY=your_key_here
# Get a free key at: https://console.groq.com

# 3. Build the vector index
python pipeline.py

# 4. Launch the UI
streamlit run app.py
```

**Checkpoint scripts:**
```bash
python inspect_pipeline.py       # Verify chunk quality (Milestone 3)
python inspect_retrieval.py      # Verify retrieval quality (Milestone 4)
python test_generation.py        # Verify grounding (Milestone 5, requires API key)
python evaluate.py               # Full evaluation report → evaluation_report.md
python pipeline.py --compare     # Compare all 4 chunking strategies
```

> **Note:** `evaluate.py` sets `HF_HUB_OFFLINE=1` automatically to use the locally cached embedding model. If you encounter a network error on first run, make sure you ran `python pipeline.py` at least once to download and cache the model.
