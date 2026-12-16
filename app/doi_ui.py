import re
import requests
import streamlit as st
from src.doi_fetch import download_doi_pdf

HEADERS = {"User-Agent": "ResearchIntelPro/1.0 (student project)"}
BAD = {"retraction", "withdrawal", "removal", "expression_of_concern"}
STYLES = [("APA", "apa"), ("IEEE", "ieee"), ("MLA", "modern-language-association")]


def clean_doi(text):
    m = re.search(r"10\.\d{4,9}/[^\s\"<>]+", text)
    return m.group(0).rstrip(".,;)") if m else None


def get_work(doi):
    r = requests.get(f"https://api.crossref.org/works/{doi}", headers=HEADERS, timeout=20)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()["message"]


def get_text(doi, accept):
    r = requests.get(f"https://doi.org/{doi}", headers={**HEADERS, "Accept": accept},
                     timeout=20, allow_redirects=True)
    r.raise_for_status()
    r.encoding = "utf-8"
    return r.text.strip()


def render_doi(index_file=None, upload_dir="data/uploads"):
    st.caption("Citation बनवा, retraction तपासा, आणि paper थेट Library मध्ये add करा (free).")
    doi_in = st.text_input("DOI किंवा DOI असलेली link टाका", placeholder="10.1038/nature14539",
                           key="doi_input")

    if st.button("तपासा", key="doi_check") and doi_in:
        doi = clean_doi(doi_in)
        if not doi:
            st.error("DOI सापडला नाही. 10. ने सुरू होणारा DOI टाका.")
            st.session_state.pop("doi_result", None)
        else:
            try:
                work = get_work(doi)
            except Exception as e:
                st.error(f"Crossref शी संपर्क झाला नाही. Internet तपासा. ({e})")
                work = None
            else:
                if not work:
                    st.warning("हा DOI Crossref मध्ये सापडला नाही.")
                    st.session_state.pop("doi_result", None)
                else:
                    cites = {}
                    for label, style in STYLES:
                        try: cites[label] = get_text(doi, f"text/x-bibliography; style={style}")
                        except Exception: cites[label] = None
                    try: cites["BibTeX"] = get_text(doi, "application/x-bibtex")
                    except Exception: cites["BibTeX"] = None
                    st.session_state.doi_result = {"doi": doi, "work": work, "cites": cites}

    res = st.session_state.get("doi_result")
    if not res:
        return
    doi, work, cites = res["doi"], res["work"], res["cites"]

    title = (work.get("title") or ["(no title)"])[0]
    journal = (work.get("container-title") or [""])[0]
    year = ((work.get("issued") or {}).get("date-parts") or [[None]])[0][0]
    st.subheader(title)
    st.write(f"{journal} • {year}")

    flags = [u for u in work.get("updated-by", []) if u.get("type") in BAD]
    if flags:
        st.error("⚠️ हा paper मागे घेतला / त्यावर इशारा आहे: " +
                 ", ".join(sorted({u["type"] for u in flags})))
    else:
        st.success("✅ Crossref मध्ये retraction ची नोंद दिसली नाही.")
        st.caption("टीप: नोंद नसणं म्हणजे 100% सुरक्षित नाही. महत्त्वाच्या paper साठी Retraction Watch वर पण तपासा.")

    if index_file is not None:
        if st.button("➕ Library मध्ये add करा", key="doi_add", type="primary"):
            try:
                with st.spinner("मोफत PDF शोधतोय आणि index करतोय..."):
                    path = download_doi_pdf(doi, upload_dir)
                    n = index_file(path)
                if n:
                    st.success(f"Library मध्ये add झाला: {n} chunks. आता Chat मध्ये प्रश्न विचारा.")
                else:
                    st.warning("PDF मिळाला पण त्यातून text काढता आला नाही.")
            except Exception as e:
                st.warning(str(e))

    st.markdown("### Citation")
    for label in ["APA", "IEEE", "MLA"]:
        st.markdown(f"**{label}**")
        if cites.get(label): st.code(cites[label], language=None)
        else: st.write("मिळालं नाही.")
    st.markdown("**BibTeX**")
    if cites.get("BibTeX"): st.code(cites["BibTeX"], language="bibtex")
    else: st.write("मिळालं नाही.")
