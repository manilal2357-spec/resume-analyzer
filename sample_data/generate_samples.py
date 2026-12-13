"""Script to generate realistic sample resume PDFs in sample_data/ for testing."""

from __future__ import annotations

from pathlib import Path
from fpdf import FPDF, XPos, YPos

SAMPLE_DIR = Path(__file__).resolve().parent


def _make_single_column_pdf(out_path: Path, lines: list[tuple[str, str]]) -> None:
    """Create a clean single-column text-based PDF from (style, text) tuples."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    for style, text in lines:
        pdf.set_x(pdf.l_margin)
        if style == "title":
            pdf.set_font("Helvetica", "B", 16)
            pdf.cell(pdf.epw, 8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        elif style == "subtitle":
            pdf.set_font("Helvetica", "", 9.5)
            pdf.cell(pdf.epw, 5.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(2)
        elif style == "heading":
            pdf.ln(2)
            pdf.set_font("Helvetica", "B", 11.5)
            pdf.cell(pdf.epw, 6.5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
            pdf.ln(1.5)
        elif style == "bold":
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(pdf.epw, 5, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        else:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.multi_cell(pdf.epw, 4.8, text, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.output(str(out_path))


def _make_two_column_pdf(out_path: Path) -> None:
    """Create a realistic two-column resume PDF to test multi-column extraction."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=False)

    # Top header banner across page
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 12)
    pdf.cell(185, 8, "PRIYA SHARMA", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_xy(12, 20)
    pdf.cell(
        185,
        5,
        "priya.sharma@example.com | +1 (415) 555-0192 | linkedin.com/in/priyasharma | github.com/priyasharma",
    )

    # Left column (x=12..88): Skills, Education, Certifications
    left_blocks = [
        ("B", "SKILLS"),
        ("", "Languages: Python, JavaScript, TypeScript, SQL, HTML, CSS"),
        ("", "Frameworks: React, Next.js, Node.js, FastAPI, Tailwind CSS"),
        ("", "Databases: PostgreSQL, MongoDB, Redis"),
        ("", "Cloud & Tools: Docker, AWS, Git, GitHub Actions, Jest"),
        ("B", "EDUCATION"),
        ("", "B.S. in Computer Science"),
        ("", "State University of Technology, 2023"),
        ("", "GPA: 3.85 / 4.0"),
        ("B", "CERTIFICATIONS"),
        ("", "AWS Certified Cloud Practitioner"),
        ("", "Meta Front-End Developer Certificate"),
    ]
    y_left = 32
    for style, text in left_blocks:
        pdf.set_xy(12, y_left)
        pdf.set_font("Helvetica", style, 10 if style == "B" else 9)
        pdf.multi_cell(74, 4.8, text)
        y_left = pdf.get_y() + (2 if style == "B" else 1.5)

    # Right column (x=108..196): Summary, Experience, Projects
    right_blocks = [
        ("B", "SUMMARY"),
        ("", "Full Stack Developer with 2 years of experience shipping React, TypeScript, and Node.js applications backed by PostgreSQL and Docker."),
        ("B", "EXPERIENCE"),
        ("B", "Software Engineer | CloudScale Labs (Jul 2023 - Present)"),
        ("", "- Built 15+ responsive React and TypeScript dashboard views, cutting page load latency by 38%."),
        ("", "- Designed REST API microservices in Node.js and FastAPI serving 25,000+ daily requests with PostgreSQL and Redis caching."),
        ("", "- Automated CI/CD test and Docker build pipelines using GitHub Actions, reducing release defects by 45%."),
        ("B", "Full Stack Intern | BrightPath Tech (May 2022 - Aug 2022)"),
        ("", "- Implemented JWT authentication and role-based access control across 8 REST API endpoints."),
        ("", "- Wrote 40+ Jest and Playwright integration tests increasing code coverage from 54% to 88%."),
        ("B", "PROJECTS"),
        ("B", "DevPulse Issue Tracker | Next.js, TypeScript, PostgreSQL"),
        ("", "- Architected a real-time Kanban board supporting 300+ active student teams with WebSocket updates."),
        ("B", "SnapDeploy CLI | Docker, AWS, Python"),
        ("", "- Created a zero-config deployment CLI packaging containerized web apps to AWS ECS in under 90 seconds."),
    ]
    y_right = 32
    for style, text in right_blocks:
        pdf.set_xy(108, y_right)
        pdf.set_font("Helvetica", style, 10 if style == "B" else 9)
        pdf.multi_cell(88, 4.8, text)
        y_right = pdf.get_y() + (1.8 if style == "B" else 1.2)

    pdf.output(str(out_path))


def generate_all() -> None:
    """Generate 3 sample resume PDFs."""
    # 1. Strong ML / AI Student Resume
    ml_resume = [
        ("title", "AARAV PATEL"),
        ("subtitle", "aarav.patel@example.edu | +1 (650) 555-0147 | github.com/aaravpatel | linkedin.com/in/aaravpatel"),
        ("heading", "PROFESSIONAL SUMMARY"),
        ("body", "Computer Science graduate student specializing in Machine Learning, NLP, and LLM applications. Built and deployed production FastAPI inference services with PyTorch, scikit-learn, and Docker."),
        ("heading", "EDUCATION"),
        ("bold", "M.S. in Computer Science (AI Track) - Metro Institute of Technology, 2025"),
        ("body", "Relevant Coursework: Machine Learning, Natural Language Processing, Distributed Systems (GPA: 3.9/4.0)"),
        ("bold", "B.Tech in Computer Engineering - National Engineering College, 2023"),
        ("heading", "TECHNICAL SKILLS"),
        ("body", "Programming Languages: Python, SQL, C++, Bash"),
        ("body", "ML & NLP: Machine Learning, Deep Learning, PyTorch, scikit-learn, Hugging Face Transformers, spaCy, Pandas, NumPy, Sentence Transformers, NLP, RAG, LLM"),
        ("body", "Backend & MLOps: FastAPI, REST API, Docker, PostgreSQL, Git, GitHub Actions, AWS, MLflow, pytest"),
        ("heading", "EXPERIENCE"),
        ("bold", "Machine Learning Intern | NeuralCraft AI | Jun 2024 - Aug 2024"),
        ("body", "- Engineered a Retrieval-Augmented Generation (RAG) document Q&A service using Python, FastAPI, and Hugging Face embeddings, reducing search latency by 42% across 50,000+ PDF pages."),
        ("body", "- Fine-tuned a DistilBERT text classifier in PyTorch achieving 92.4% F1 score, improving ticket routing accuracy by 16%."),
        ("body", "- Containerized inference pipelines with Docker and automated pytest validation in GitHub Actions."),
        ("bold", "Data Science Research Assistant | Metro AI Lab | Jan 2024 - May 2024"),
        ("body", "- Processed 1.2M clinical text records with spaCy and Pandas, cutting preprocessing runtime by 55%."),
        ("body", "- Trained XGBoost and scikit-learn baseline models tracked with MLflow across 30+ experiments."),
        ("heading", "PROJECTS"),
        ("bold", "Semantic Resume Matcher | Python, spaCy, Sentence Transformers, Streamlit"),
        ("body", "- Built an ATS analyzer matching 300+ technical skills with 94% precision and interactive Plotly visualizations."),
        ("bold", "Real-Time Fraud Scoring API | FastAPI, scikit-learn, Docker, PostgreSQL"),
        ("body", "- Deployed a containerized REST API handling 400 requests/sec at 18ms p95 latency."),
        ("heading", "CERTIFICATIONS"),
        ("body", "- DeepLearning.AI Natural Language Processing Specialization (2024)"),
        ("body", "- AWS Certified Cloud Practitioner (2024)"),
    ]
    _make_single_column_pdf(SAMPLE_DIR / "sample_resume_ml_student.pdf", ml_resume)

    # 2. Two-Column Full Stack Developer Resume
    _make_two_column_pdf(SAMPLE_DIR / "sample_resume_fullstack_2col.pdf")

    # 3. Weak / Needs-Work Student Resume (missing summary, projects, metrics, links)
    weak_resume = [
        ("title", "JORDAN LEE"),
        ("subtitle", "jordan.lee@example.com"),
        ("heading", "EDUCATION"),
        ("body", "Bachelor of Science in Information Technology, Valley College, 2025"),
        ("heading", "EXPERIENCE"),
        ("bold", "IT Support Helper - Campus Helpdesk (May 2024 - Aug 2024)"),
        ("body", "- Responsible for helping students with laptop issues and password resets."),
        ("body", "- Worked on updating spreadsheets in Microsoft Excel."),
        ("body", "- Assisted senior technicians with network cables."),
        ("heading", "SKILLS"),
        ("body", "Python, HTML, CSS, Excel, Teamwork, Communication"),
    ]
    _make_single_column_pdf(SAMPLE_DIR / "sample_resume_needs_improvement.pdf", weak_resume)
    print("Generated 3 sample resume PDFs in", SAMPLE_DIR)


if __name__ == "__main__":
    generate_all()
