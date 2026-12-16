import os, re, time, requests
import xml.etree.ElementTree as ET

API = "https://export.arxiv.org/api/query"
NS = {"a":"http://www.w3.org/2005/Atom"}

def search_arxiv(query, max_results=5):
    response = requests.get(API, params={"search_query":f"all:{query}", "start":0,
                             "max_results":max(1,min(int(max_results),10))}, timeout=30)
    response.raise_for_status()
    root = ET.fromstring(response.text)
    papers = []
    for entry in root.findall("a:entry", NS):
        pid = entry.findtext("a:id", default="", namespaces=NS).rstrip("/").split("/")[-1]
        papers.append({"arxiv_id":pid, "title":" ".join(entry.findtext("a:title",default="",namespaces=NS).split()),
                       "authors":[a.findtext("a:name",default="",namespaces=NS) for a in entry.findall("a:author",NS)],
                       "date":entry.findtext("a:published",default="",namespaces=NS),
                       "summary":" ".join(entry.findtext("a:summary",default="",namespaces=NS).split()),
                       "pdf_url":f"https://arxiv.org/pdf/{pid}.pdf"})
    return papers

def pdf_filename(paper):
    title = re.sub(r"[^A-Za-z0-9_-]+", "_", paper["title"])[:60].strip("_")
    return f'{paper["arxiv_id"].replace("/","_")}_{title}.pdf'

def download_pdf(paper, folder="data/uploads"):
    os.makedirs(folder, exist_ok=True)
    url = paper["pdf_url"]
    if not url.startswith("https://arxiv.org/"): raise ValueError("Only arxiv.org PDF URLs allowed.")
    path = os.path.join(folder, pdf_filename(paper))
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"): raise ValueError("Downloaded content is not a PDF.")
    with open(path,"wb") as f: f.write(r.content)
    time.sleep(3)
    return path
