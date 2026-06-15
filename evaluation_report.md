# Evaluation Report — Rutgers Unofficial Course Guide

Search mode: hybrid | Top-k: 5


## Results Summary

| ID | Question | Retrieval | Response |
|---|---|---|---|
| Q1 | Who is the best professor for introductory Computer Science … | partial | partial |
| Q2 | How difficult is CS 214 Systems Programming and what should … | partial | partial |
| Q3 | Should I take Calculus I with Dr. Kim or Prof. Reyes? | accurate | partial |
| Q4 | Is CS 417 Operating Systems worth taking if I want to go int… | accurate | partial |
| Q5 | What do students say about Physics 201 with Dr. Miller vs Dr… | accurate | partial |

**Retrieval accuracy:** 60% accurate (3/5)

**Response accuracy:** 0% accurate (0/5)


## Detailed Results

### Q1: Who is the best professor for introductory Computer Science (CS 111) at Rutgers?

**Ground truth:** Students generally recommend Dr. Sarah Chen for beginners due to her patience, supportive teaching style, and clear explanations. Prof. Marcus Webb is recommended for students who want more industry-style practices (GitHub, code reviews) but is stricter and harder.

**Retrieval:** partial — Sources found: {'cs_111_reviews'}. Missing: set(). KW ratio: 25%

**Retrieved sources:**
  - Introduction to Computer Science (198:111) · Dr. Sarah Chen · Fall 2023
  - Operating Systems Design (198:417) · Prof. Brian Russell · Fall 2023
  - Internet Technology (198:352) · Dr. Anita Patel · Fall 2023
  - Systems Programming (198:214) · Prof. David Menendez · Spring 2024
  - Introduction to Artificial Intelligence (198:440) · Dr. Elena Vasquez · Fall 2023

**Response:** partial — Some key terms present (75%). ⚠️ Sources NOT cited in response.

```
Dr. Sarah Chen is considered the best intro CS professor by one student, with a 5.0/5.0 rating for her Introduction to Computer Science (198:111) class in Fall 2023. The student praises her use of real-world examples to explain abstract concepts and notes that her grading is fair.

No other reviews are provided for alternative professors teaching the same course, so Dr. Chen is the only professor mentioned for CS 111. 

The student's positive experience with Dr. Chen is highlighted by her ability to make complex concepts click, and the challenging yet manageable labs.
```

**Latency:** 1.9s

---

### Q2: How difficult is CS 214 Systems Programming and what should I expect?

**Ground truth:** CS 214 is considered one of the hardest courses in the CS major. It uses C programming throughout, covering pointers, memory management, and system calls. The malloc assignment is notorious — students report spending 40+ hours on it. Memory leaks cause significant grade deductions. Many students recommend taking it in a light semester.

**Retrieval:** partial — Sources found: {'cs_214_reviews'}. Missing: {'reddit_fall2023'}. KW ratio: 100%

**Retrieved sources:**
  - Operating Systems Design (198:417) · Prof. Brian Russell · Fall 2023
  - Systems Programming (198:214) · Prof. David Menendez · Fall 2023
  - Reddit r/rutgers — What's the best way to prepare for OS (CS 417) before the se…
  - Operating Systems Design (198:417) · Prof. Brian Russell · Spring 2024
  - Introduction to Computer Science (198:111) · Dr. Sarah Chen · Fall 2022

**Response:** partial — Some key terms present (83%). ⚠️ Sources NOT cited in response.

```
CS 214 Systems Programming is considered very difficult, with a rating of 5.0/5.0 in terms of difficulty. According to one review, the class is "no joke" and is the one that "weeds out CS majors" [2]. The assignments are challenging, with the first assignment (implementing malloc) taking one student 40 hours to complete [2].

You can expect to be coding in C for the entire semester, covering topics such as pointers, memory management, system calls, and more [2]. The professor, Menendez, explains concepts clearly in lectures, but the assignments require significant independent effort to master the material [2]. Office hours are highly recommended to help with the coursework [2]. 

To prepare for the class, it's suggested to review C concepts from previous classes, such as CS 111, and be flu
```

**Latency:** 1.4s

---

### Q3: Should I take Calculus I with Dr. Kim or Prof. Reyes?

**Ground truth:** Dr. Kim is recommended for students who want a deeper conceptual understanding — he teaches the 'why' behind formulas and is especially valuable for engineering students. Prof. Reyes is easier (weekly quizzes instead of midterms, less demanding) and more students get A's, but some feel underprepared for Calc 2 afterward.

**Retrieval:** accurate — All expected sources found. Keywords: ['kim', 'reyes', 'calc', '151']

**Retrieved sources:**
  - Reddit r/rutgers — Which Calc 1 professor should I pick for spring? Dr. Kim vs …
  - Calculus I for the Mathematical and Physical Sciences (640:151) · Prof. Tomás Reyes · Spring 2024
  - Calculus I for the Mathematical and Physical Sciences (640:151) · Dr. Patricia Novak · Spring 2023
  - Introduction to Microeconomics (220:101) · Prof. Christopher Day · Spring 2023
  - Introduction to Discrete Structures I (198:205) · Prof. Vanessa Rodriguez · Spring 2023

**Response:** partial — Some key terms present (75%). ⚠️ Sources NOT cited in response.

```
If you're an engineering student, Dr. Kim is recommended because he teaches conceptual understanding better, which is important for application-heavy engineering calculus at Rutgers. His explanations are clearer, and he cares if you understand the material (1). However, some students note that Prof. Reyes is easier, with more students getting A's, and his exams are similar to the WebAssign homework (1, 2).

Prof. Reyes' teaching style is straightforward, and he gives weekly quizzes instead of big midterms, which can relieve pressure (2). On the other hand, Dr. Kim's WeBWorK assignments may have some issues, but he fixes them quickly when you email him (1).

Ultimately, if you prioritize actually learning calculus for engineering, Dr. Kim might be the better choice (1). But if you prefer a 
```

**Latency:** 0.9s

---

### Q4: Is CS 417 Operating Systems worth taking if I want to go into web development?

**Ground truth:** Despite being aimed at systems engineering, students and alumni on Reddit strongly recommend CS 417 even for web developers. Alumni at companies like Google report that understanding virtual memory, paging, and OS concepts makes them better debuggers. However, the workload is extreme — take it in a light semester.

**Retrieval:** accurate — All expected sources found. Keywords: ['417', 'os', 'worth', 'web', 'memory']

**Retrieved sources:**
  - Reddit r/rutgers — Is CS 417 OS worth the pain? Thinking of skipping for intern…
  - Operating Systems Design (198:417) · Prof. Brian Russell · Fall 2023
  - Reddit r/rutgers — What's the best way to prepare for OS (CS 417) before the se…
  - Introduction to Artificial Intelligence (198:440) · Dr. Elena Vasquez · Spring 2023
  - Operating Systems Design (198:417) · Prof. Brian Russell · Spring 2024

**Response:** partial — Some key terms present (67%). ⚠️ Sources NOT cited in response.

```
Some students believe that CS 417 is worth taking even if you want to go into web development. As one commenter noted, the mental model of how computers work at a low level makes you a dramatically better programmer, and you'll debug production issues faster (1). 

However, others might argue that it seems like overkill for a web development career path (1). On the other hand, another student regretted skipping it during Amazon interviews, as they were asked a question about virtual memory paging, which is covered in CS 417 (1).

It's also worth considering that the course is extremely challenging, with a difficulty rating of 5.0/5.0, and requires a significant time commitment (2, 5). If you do decide to take it, it's recommended to take it during a light semester and not pair it with othe
```

**Latency:** 0.8s

---

### Q5: What do students say about Physics 201 with Dr. Miller vs Dr. Sharma?

**Ground truth:** Dr. Miller is knowledgeable but his exams are notoriously hard (class averages of 55-65%), relying on a big curve to bring grades up. Recitation sections are crucial. Dr. Sharma is described as the better option — more patient, memorable demos, generous curve, and allows a note card. Her section fills up quickly during registration.

**Retrieval:** accurate — All expected sources found. Keywords: ['miller', 'sharma', 'physics', '201', 'exam', 'curve']

**Retrieved sources:**
  - General Physics (750:201) · Dr. James Miller · Fall 2023
  - Reddit r/rutgers — Physics 201 tips — Dr. Miller midterm survival guide
  - General Physics (750:201) · Dr. James Miller · Fall 2022
  - General Physics (750:201) · Dr. Priya Sharma · Fall 2023
  - General Physics (750:201) · Dr. Priya Sharma · Spring 2024

**Response:** partial — Some key terms present (100%). ⚠️ Sources NOT cited in response.

```
Students have mixed reviews about Physics 201 with Dr. Miller and Dr. Sharma. For Dr. Miller, students say that his lectures make sense, but his exam questions can feel like completely different problems (2). They recommend doing every single practice exam on Sakai and attending recitation to learn how to solve problems like those on his exams (2). Some students find his exams very challenging, but note that the curve usually brings a low score to a B- (2).

In contrast, students praise Dr. Sharma, saying she has a gift for making complex concepts feel intuitive (4) and is very patient, explaining concepts multiple ways (5). Her exams are still hard, but feel more connected to what she teaches (2), and she allows a 3x5 note card for each exam (4). Students also appreciate her generous curv
```

**Latency:** 1.2s

---


## Chunking Strategy Comparison

| Strategy | Chunks | Avg chars | Min | Max |
|---|---|---|---|---|
| review_aware | 71 | 464 | 54 | 1156 |
| fixed_size | 96 | 361 | 1 | 500 |
| semantic | 91 | 362 | 40 | 990 |
| recursive | 82 | 402 | 54 | 595 |

**Winner: `review_aware`** — best preserves semantic coherence for review text. Each review is already one atomic opinion so the semantic strategy (which splits at embedding-similarity drops) converges to the same result — making `review_aware` a fast, zero-cost approximation of semantic chunking for this domain. Fixed-size chunks split mid-thought, degrading retrieval quality. Recursive chunks fall through to sentence-level (no newlines in our JSON text).
