# 🎯 AI-Powered Resume Analyzer & Career Recommendation System

An offline-first NLP & Machine Learning web application built with **Streamlit**, **spaCy**, **Sentence Transformers**, **scikit-learn**, and **Plotly** that analyzes student and early-career resumes, benchmarks them against target job descriptions, diagnoses ATS/bullet weaknesses, and recommends best-fit career paths and learning roadmaps.

---

## ✨ Key Features

- **Robust PDF Extraction & Validation**: Primary extraction via `pdfplumber` (with automatic two-column layout handling plus table/image detection) and `PyPDF2` fallback. Enforces `.pdf` type, `<= 5 MB` size limit, non-empty check, and scanned-image detection.
- **300+ Skill Taxonomy Matching**: Curated `data/skills.json` across 8 technical & soft-skill categories with alias resolution (e.g., `JS` → `JavaScript`, `ML` → `Machine Learning`, `k8s` → `Kubernetes`), case-insensitivity, plural handling, and boundary safety for short tokens (`C`, `R`, `Go`).
- **Experience, Education & Credential Parsing**: Overlapping date-range merging (`Jun 2022 – Aug 2023`, `Jan 2024 – Present`), job titles, organizations, project count, degrees, certifications, and contact links.
- **Weighted JD Match Score (0–100)**:
  - `40%` Skill Match (Required = `1.0x`, Preferred = `0.5x`)
  - `30%` Semantic Similarity (`sentence-transformers/all-MiniLM-L6-v2`)
  - `15%` Experience Relevance (years + role title similarity)
  - `15%` Keyword / TF-IDF Cosine Similarity (`1–2` n-grams)
- **Missing Skills & Category Radar Chart**: Color-coded matched (green), missing required (red), and missing preferred (amber) skills sorted by JD frequency & importance, plus a Plotly category coverage radar chart.
- **Top 5 Career Path Recommendations**: Evaluates the resume against all 12 curated roles in `data/jobs.json` and ranks the Top 5 best-fit roles with tailored *"why this fits"* explanations.
- **ATS & Resume Quality Audit (0–100) + Learning Roadmap**: Evaluates section completeness, action verbs, quantified metrics, length/formatting, and ATS layout hygiene, paired with a prioritized skill roadmap from `data/learning_resources.json`.
- **Offline-First + Optional Gemini AI**: Works 100% offline using the built-in rule-based engine, and seamlessly enhances bullet rewrites if `GEMINI_API_KEY` is provided in `.env`.
- **Downloadable Reports**: Export the complete analysis as **Markdown (`.md`)** or **PDF (`.pdf`)**.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[Uploaded Resume PDF] --> B[pdf_parser.py<br/>pdfplumber + PyPDF2 fallback]
    B --> C[text_cleaner.py<br/>Normalize & Strip Bullets]
    C --> D[section_detector.py<br/>Regex & Heading Heuristics]
    D --> E[skill_extractor.py<br/>300+ Taxonomy + Aliases]
    D --> F[experience_extractor.py<br/>Date Ranges, Edu, Projects]

    G[Predefined Role or Custom JD] --> H[jd_analyzer.py<br/>Required vs Preferred Skills]

    E & F & H --> I[matcher.py<br/>40% Skill + 30% Semantic<br/>+ 15% Exp + 15% TF-IDF]
    E & F --> J[career_recommender.py<br/>Top 5 Roles in jobs.json]
    C & D & E & F --> K[resume_scorer.py<br/>0-100 ATS & Quality Audit]
    I & K --> L[suggestions.py<br/>Roadmap + Rule-Based / Gemini]
    I & J & K & L --> M[Streamlit Dashboard &<br/>PDF / Markdown Export]
```

---

## 📊 Scoring Methodology

### 1. JD Match Score (0–100)
$$\text{Match Score} = 100 \times \left(0.40 \cdot S_{\text{skill}} + 0.30 \cdot S_{\text{semantic}} + 0.15 \cdot S_{\text{exp}} + 0.15 \cdot S_{\text{tfidf}}\right)$$

- **Skill Match (`40%`)**: $\frac{|\text{Matched Required}| + 0.5 \times |\text{Matched Preferred}|}{|\text{Total Required}| + 0.5 \times |\text{Total Preferred}|}$
- **Semantic Similarity (`30%`)**: Cosine similarity between `all-MiniLM-L6-v2` L2-normalized embeddings of the cleaned resume and target JD.
- **Experience Relevance (`15%`)**: `65%` years-of-experience vs. target role expectation (with student project credit) + `35%` job title token overlap.
- **TF-IDF Similarity (`15%`)**: Cosine similarity over English-stopword-filtered unigram and bigram TF-IDF vectors.
- **Score Labels**: **Poor** (`< 40`), **Fair** (`40–60`), **Good** (`60–80`), **Excellent** (`80+`).

### 2. Resume Quality & ATS Score (0–100)
- **Section Completeness (`25 pts`)**: Summary, Education, Experience, Projects, Skills, Certifications.
- **Bullet Impact & Metrics (`25 pts`)**: Ratio of bullet lines starting with strong action verbs and containing measurable numbers/percentages.
- **Length & Formatting (`20 pts`)**: Word count (`350–750` ideal), `1–2` page budget, and bullet usage.
- **ATS Friendliness (`30 pts`)**: Contact details, LinkedIn/GitHub links, technical keyword density, and absence of complex PDF tables or embedded images.

---

## 🚀 Setup & Running Locally

### 1. Create and Activate a Virtual Environment
```bash
cd resume-analyzer
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

### 2. Install Dependencies & Download spaCy Model
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 3. (Optional) Configure Gemini API Key
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=... (leave empty for 100% offline mode)
```

### 4. Run the Streamlit Application
```bash
streamlit run app.py
```

### 5. Run Unit Tests
```bash
python -m pytest tests/ -v
```

---

## 📁 Project Structure

```text
resume-analyzer/
├── app.py                        # Streamlit multi-tab UI & Plotly visualizations
├── requirements.txt
├── .env.example
├── README.md
├── data/
│   ├── skills.json               # 325+ curated skills across 8 categories with aliases
│   ├── jobs.json                 # 12 target roles with required & preferred skills
│   └── learning_resources.json   # Skill roadmap resources & estimated times
├── src/
│   ├── pdf_parser.py             # Validation, multi-column pdfplumber + PyPDF2 fallback
│   ├── text_cleaner.py           # Unicode/bullet/header/footer normalization
│   ├── section_detector.py       # Regex + heading heuristic section segmentation
│   ├── skill_extractor.py        # Taxonomy matcher (aliases, case, plurals)
│   ├── experience_extractor.py   # Date interval merging, titles, edu, projects, certs
│   ├── jd_analyzer.py            # Predefined & custom JD requirement parser
│   ├── matcher.py                # 0-100 weighted JD match & category radar data
│   ├── career_recommender.py     # Top 5 career path ranking across jobs.json
│   ├── resume_scorer.py          # 0-100 ATS & resume quality audit
│   ├── suggestions.py            # Skill roadmap + offline rule-based / Gemini engine
│   └── report_generator.py       # Markdown & PDF downloadable reports
├── tests/                        # pytest unit tests
└── sample_data/                  # Sample resume PDFs & sample JD texts
```

---

## 📸 Screenshots

> _Run `streamlit run app.py` and select a sample resume from the sidebar to explore:_
> - **Overview & Extracted Text Preview**: Executive KPIs, metadata, and downloadable PDF/Markdown reports.
> - **JD Match & Missing Skills**: Gauge score, component breakdown bar chart, green/red/amber skill chips, and category coverage radar chart.
> - **Career Paths & Improvements**: Top 5 ranked roles, ATS audit checklist, weak-bullet rewrite templates, and prioritized learning roadmap.
