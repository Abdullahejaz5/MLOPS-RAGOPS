import sys
from pathlib import Path
import fitz

if len(sys.argv) < 2:
    print("Usage: python evaluation/search_pdfs.py <keyword>")
    sys.exit(1)

kw = sys.argv[1].lower()
for pdf_path in sorted(Path("data/policies").glob("*.pdf")):
    doc = fitz.open(pdf_path)
    for idx, page in enumerate(doc):
        text = page.get_text("text")
        if kw in text.lower():
            print(f"\n--- {pdf_path.name} | Page {idx + 1} ---")
            for line in text.splitlines():
                if kw in line.lower():
                    print("  ", line.strip())