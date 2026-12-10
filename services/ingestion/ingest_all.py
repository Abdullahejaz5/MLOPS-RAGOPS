from pathlib import Path
import httpx

INGEST_URL = "http://localhost:8005/ingest"
POLICY_DIR = Path("data/policies")


def main():
    pdfs = sorted(POLICY_DIR.glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in data/policies/! Download them first.")
        return

    for pdf in pdfs:
        print(f"Uploading {pdf.name}...")
        with pdf.open("rb") as f:
            resp = httpx.post(
                INGEST_URL,
                files={"file": (pdf.name, f, "application/pdf")},
                timeout=300.0,
            )
        print(f"  HTTP {resp.status_code} -> {resp.json()}")


if __name__ == "__main__":
    main()