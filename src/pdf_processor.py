"""Read the PIB document and return clean text lines."""
import re

import pdfplumber

PIB_URL = "https://www.pib.gov.in/PressReleasePage.aspx?PRID=2269699&reg=48&lang=2"


def extract_lines_from_pdf(path: str) -> list[str]:
    """Extract text from every page of the PDF and return non-empty, cleaned lines."""
    with pdfplumber.open(path) as pdf:
        text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    return clean_lines(text)


def extract_lines_from_web(url: str = PIB_URL) -> list[str]:
    """Alternative: download the PIB web page itself and return its text lines."""
    import requests
    from bs4 import BeautifulSoup

    html = requests.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"}).text
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    main = soup.select_one("div.innner-page-main-about-us-content-right-part") or soup.body
    return clean_lines(main.get_text("\n"))


def clean_lines(text: str) -> list[str]:
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.splitlines()]
    return [line for line in lines if line]
