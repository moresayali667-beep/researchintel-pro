import os, re, time, requests

HEADERS = {"User-Agent": "ResearchIntelPro/1.0 (student project)"}


def find_pdf_url(doi):
    """Open-access PDF link via OpenAlex (free). Returns None if no free PDF exists."""
    r = requests.get(f"https://api.openalex.org/works/doi:{doi}", headers=HEADERS, timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    data = r.json()
    locations = [data.get("best_oa_location")] + (data.get("locations") or [])
    for loc in locations:
        pdf = (loc or {}).get("pdf_url")
        if pdf and pdf.startswith("https://"):
            return pdf
    return None


def pdf_filename(doi):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", doi).strip("_")[:80] + ".pdf"


def download_doi_pdf(doi, folder="data/uploads"):
    """Download the free PDF for a DOI. Raises ValueError with a clear message if it is not available."""
    os.makedirs(folder, exist_ok=True)
    url = find_pdf_url(doi)
    if not url:
        raise ValueError("या paper चा मोफत PDF सापडला नाही (paid / closed access असू शकतो).")
    r = requests.get(url, headers=HEADERS, timeout=90, allow_redirects=True)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("PDF मिळाला नाही (publisher ने direct download बंद केला आहे).")
    path = os.path.join(folder, pdf_filename(doi))
    with open(path, "wb") as f:
        f.write(r.content)
    time.sleep(1)
    return path
