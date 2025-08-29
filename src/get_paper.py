import os
import json
import aiohttp
import asyncio
import urllib.parse
from pathlib import Path
from tqdm import tqdm

# File paths
jsonl_file = "litqa-v2-public.jsonl"
output_dir = Path("./litqa_pdfs")
manual_output_file = "manual_download_needed.json"

# Contact email for Unpaywall
email = "xc392@cam.ac.uk"

# Ensure output directory exists
output_dir.mkdir(parents=True, exist_ok=True)

# Extract all (question_id, doi) pairs from litqa-v2-public.jsonl
def load_question_doi_pairs(jsonl_file):
    pairs = []
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            qid = entry.get("id")
            for src in entry.get("sources", []):
                if "doi.org" in src:
                    doi = src.strip().split("doi.org/")[-1]
                    pairs.append((qid, doi))
    return pairs

# Use Unpaywall API to resolve PDF URLs
async def get_pdf_url_from_unpaywall(session, doi: str) -> str | None:
    api_url = f"https://api.unpaywall.org/v2/{doi}?email={email}"
    try:
        async with session.get(api_url, timeout=15) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
            pdf_info = data.get("best_oa_location", {})
            return pdf_info.get("url_for_pdf", None)
    except Exception:
        return None

# Download the PDF from resolved URL
async def download_pdf(session, url: str, save_path: Path) -> bool:
    try:
        async with session.get(url, timeout=30) as resp:
            if resp.status == 200 and "application/pdf" in resp.headers.get("Content-Type", ""):
                content = await resp.read()
                with open(save_path, "wb") as f:
                    f.write(content)
                return True
    except Exception:
        pass
    return False

# Batch download all DOIs
async def download_all(question_doi_pairs):
    results = []
    manual_entries = []
    async with aiohttp.ClientSession() as session:
        for qid, doi in tqdm(question_doi_pairs):
            filename = urllib.parse.quote_plus(doi) + ".pdf"
            save_path = output_dir / filename

            if save_path.exists() and save_path.stat().st_size > 10_000:
                results.append((qid, doi, "exists"))
                continue

            pdf_url = await get_pdf_url_from_unpaywall(session, doi)
            if not pdf_url:
                results.append((qid, doi, "no_pdf"))
                manual_entries.append({
                    "question_id": qid,
                    "doi": doi,
                    "download_url": None
                })
                continue

            success = await download_pdf(session, pdf_url, save_path)
            status = "downloaded" if success else "fail_download"
            results.append((qid, doi, status))

            if not success:
                manual_entries.append({
                    "question_id": qid,
                    "doi": doi,
                    "download_url": pdf_url
                })
    return results, manual_entries

def main():
    question_doi_pairs = load_question_doi_pairs(jsonl_file)
    results, manual_entries = asyncio.run(download_all(question_doi_pairs))

    with open(manual_output_file, "w", encoding="utf-8") as f:
        json.dump(manual_entries, f, indent=2, ensure_ascii=False)

    print(f"Total attempted: {len(results)}")
    print(f"Downloaded: {sum(1 for _, _, s in results if s == 'downloaded')}")
    print(f"Failed (manual): {len(manual_entries)}")

if __name__ == "__main__":
    main()
