import requests
from bs4 import BeautifulSoup

def grab(url: str) -> dict:
    page = requests.get(url, timeout=10)
    soup = BeautifulSoup(page.text, "html.parser")
    return {
        "heading": soup.find("h1").get_text(strip=True) if soup.find("h1") else None,
        "links": [a["href"] for a in soup.find_all("a", href=True)],
    }
