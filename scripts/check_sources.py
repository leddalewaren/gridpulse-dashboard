"""Check availability of queue data sources."""
import httpx
import re

headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120"}

# EIA 860M page
r = httpx.get("https://www.eia.gov/electricity/data/eia860m/", headers=headers, timeout=20, follow_redirects=True)
print("EIA 860M page:", r.status_code, len(r.text), "bytes")
links = re.findall(r'href=["\'](/electricity/data/eia860m/xls/[^"\']+\.xlsx)', r.text, re.I)
print("Excel links:", links[:5])

# Try direct 860M xls path
for candidate in [
    "https://www.eia.gov/electricity/data/eia860m/xls/march_generator2026.xlsx",
    "https://www.eia.gov/electricity/data/eia860m/xls/february_generator2026.xlsx",
    "https://www.eia.gov/electricity/data/eia860m/xls/january_generator2026.xlsx",
]:
    try:
        rr = httpx.get(candidate, headers=headers, timeout=15, follow_redirects=True)
        print(candidate.split("/")[-1], "->", rr.status_code, len(rr.content), "bytes")
        if rr.status_code == 200 and len(rr.content) > 50000:
            print("  ^^^ THIS ONE WORKS")
            break
    except Exception as e:
        print(candidate.split("/")[-1], "-> ERROR", e)

# MISO
r2 = httpx.get("https://www.misoenergy.org/api/giqueue/getprojectDetailedReport", headers=headers, timeout=20, follow_redirects=True)
print("MISO API:", r2.status_code, r2.headers.get("content-type", "?")[:60], len(r2.content), "bytes")
