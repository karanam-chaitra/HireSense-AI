"""Local PDF/DOCX resume parsing. Parser output is evidence, not verified identity data."""
from pathlib import Path
import re

def extract_text(path_or_file):
    name = getattr(path_or_file, "name", str(path_or_file))
    suffix = Path(name).suffix.lower()
    if suffix not in {".pdf", ".docx"}:
        raise ValueError("Resume must be a PDF or DOCX file")
    try:
        if suffix == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(path_or_file)
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        else:
            from docx import Document
            doc = Document(path_or_file)
            text = "\n".join(p.text for p in doc.paragraphs)
            for table in doc.tables:
                text += "\n" + "\n".join(" | ".join(c.text for c in row.cells) for row in table.rows)
    except Exception as exc:
        raise ValueError(f"Could not read resume: {exc}") from exc
    return text.strip()

def parse_resume(path_or_file):
    text = extract_text(path_or_file)
    email = re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text)
    phone = re.search(r"(?:\+?\d[\d ().-]{7,}\d)", text)
    sections = {}
    for key, aliases in {"education": ["education", "academic background"], "experience": ["experience", "employment", "work history"], "projects": ["projects", "project experience"]}.items():
        match = re.search(r"(?im)^\s*(?:" + "|".join(map(re.escape, aliases)) + r")\s*:?\s*$", text)
        sections[key] = text[match.end():].strip()[:5000] if match else None
    return {"text": text, "email": email.group(0) if email else None, "phone": phone.group(0) if phone else None,
            "education": sections["education"], "experience_text": sections["experience"], "projects": sections["projects"]}
