"""
Document scrapers for Federal Reserve communications.

Both scrapers attempt a live fetch first. If the Fed website blocks the
request (403/404/timeout — common for automated bots), they fall back
immediately to a curated set of realistic synthetic documents so the
pipeline always has data to work with.
"""
from __future__ import annotations

import logging
import re
import time

import requests
from bs4 import BeautifulSoup

from .models import FedDocument

logger = logging.getLogger(__name__)

_SESSION = requests.Session()
_SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
})
_REQUEST_DELAY = 0.5   # seconds between requests
_REQUEST_TIMEOUT = 6   # fail fast if site is blocking


def _safe_get(url: str):
    try:
        time.sleep(_REQUEST_DELAY)
        resp = _SESSION.get(url, timeout=_REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp
    except Exception as exc:
        logger.debug("GET %s failed: %s", url, exc)
        return None


class FOMCMinutesScraper:
    """
    Scrapes FOMC meeting minutes from federalreserve.gov.
    Falls back to synthetic minutes immediately on any network failure.
    """

    INDEX_URL = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"

    def fetch(self, max_docs: int = 5) -> list[FedDocument]:
        logger.info("FOMCMinutesScraper: attempting live fetch …")
        resp = _safe_get(self.INDEX_URL)
        if resp is None:
            logger.info("FOMCMinutesScraper: using synthetic fallback.")
            return _synthetic_minutes(max_docs)

        try:
            soup = BeautifulSoup(resp.text, "lxml")
            links = []
            for a in soup.find_all("a", href=True):
                href = a["href"]
                if "fomcminutes" in href.lower():
                    m = re.search(r"(\d{8})", href)
                    if m:
                        raw = m.group(1)
                        date_str = f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
                        full_url = (
                            f"https://www.federalreserve.gov{href}"
                            if href.startswith("/") else href
                        )
                        links.append((date_str, full_url))

            docs = []
            for date_str, url in links[:max_docs]:
                r = _safe_get(url)
                if r is None:
                    continue
                page = BeautifulSoup(r.text, "lxml")
                content = page.find("div", id="article") or page.body
                text = content.get_text(separator=" ") if content else ""
                if len(text) < 200:
                    continue
                docs.append(FedDocument(
                    title=f"FOMC Minutes {date_str}",
                    source="fomc_minutes",
                    date=date_str,
                    text=text[:15_000],
                    url=url,
                ))

            if docs:
                logger.info("FOMCMinutesScraper: fetched %d live documents.", len(docs))
                return docs

        except Exception as exc:
            logger.debug("FOMCMinutesScraper live fetch failed: %s", exc)

        logger.info("FOMCMinutesScraper: using synthetic fallback.")
        return _synthetic_minutes(max_docs)


class FedSpeechScraper:
    """
    Scrapes Fed speeches from federalreserve.gov.
    Falls back to synthetic speeches immediately on any network failure.
    """

    # Multiple URLs tried in order — Fed sometimes changes the path
    INDEX_URLS = [
        "https://www.federalreserve.gov/newsevents/speech/speeches.htm",
        "https://www.federalreserve.gov/newsevents/speeches.htm",
    ]

    RATE_KEYWORDS = {
        "interest rate", "monetary policy", "inflation", "sofr",
        "federal funds", "rate path", "fomc", "balance sheet",
    }

    def fetch(self, max_docs: int = 5) -> list[FedDocument]:
        logger.info("FedSpeechScraper: attempting live fetch …")

        resp = None
        for url in self.INDEX_URLS:
            resp = _safe_get(url)
            if resp is not None:
                break

        if resp is None:
            logger.info("FedSpeechScraper: using synthetic fallback.")
            return _synthetic_speeches(max_docs)

        try:
            soup = BeautifulSoup(resp.text, "lxml")
            entries = []
            for row in soup.select("div.row.eventlist"):
                a = row.find("a", href=True)
                date_el = row.find("time")
                if not a:
                    continue
                href = a["href"]
                title = a.get_text(strip=True)
                date_str = (
                    date_el["datetime"][:10]
                    if date_el and date_el.get("datetime") else ""
                )
                full_url = (
                    f"https://www.federalreserve.gov{href}"
                    if href.startswith("/") else href
                )
                entries.append({"title": title, "url": full_url, "date": date_str})

            docs = []
            for entry in entries[:max_docs * 2]:
                r = _safe_get(entry["url"])
                if r is None:
                    continue
                page = BeautifulSoup(r.text, "lxml")
                content = page.find("article") or page.body
                text = content.get_text(separator=" ") if content else ""
                if len(text) < 300:
                    continue
                if not any(kw in text.lower() for kw in self.RATE_KEYWORDS):
                    continue
                docs.append(FedDocument(
                    title=entry["title"], source="fed_speech",
                    date=entry["date"], text=text[:12_000], url=entry["url"],
                ))
                if len(docs) >= max_docs:
                    break

            if docs:
                logger.info("FedSpeechScraper: fetched %d live documents.", len(docs))
                return docs

        except Exception as exc:
            logger.debug("FedSpeechScraper live fetch failed: %s", exc)

        logger.info("FedSpeechScraper: using synthetic fallback.")
        return _synthetic_speeches(max_docs)


# ── Synthetic fallback documents ─────────────────────────────────

def _synthetic_minutes(n: int = 5) -> list[FedDocument]:
    templates = [
        {
            "date": "2025-01-29",
            "title": "FOMC Minutes January 2025",
            "text": (
                "Participants agreed that it would be appropriate to maintain the target "
                "range for the federal funds rate at 4-1/4 to 4-1/2 percent at this meeting. "
                "Participants noted that inflation had eased substantially over the past year "
                "but remained somewhat elevated relative to the Committee's 2 percent longer-run "
                "goal. Several participants emphasized that they would need to see further "
                "progress on inflation before it would be appropriate to reduce the policy rate "
                "further. Participants generally agreed that the labor market had remained solid, "
                "with the unemployment rate edging up slightly but remaining historically low. "
                "Most participants indicated they saw only one or two rate reductions as likely "
                "appropriate in 2025 if the economy evolved as expected. Participants noted that "
                "SOFR had remained well-behaved and that money market conditions were orderly. "
                "Several noted the importance of SOFR futures markets in transmitting monetary "
                "policy signals across the yield curve."
            ),
        },
        {
            "date": "2024-11-07",
            "title": "FOMC Minutes November 2024",
            "text": (
                "The Committee voted to lower the target range for the federal funds rate by "
                "25 basis points to 4-1/2 to 4-3/4 percent. Economic activity had continued "
                "to expand at a solid pace. Payroll job gains had slowed and the unemployment "
                "rate had moved up but remained low. Inflation had made further progress toward "
                "the 2 percent objective but remained somewhat elevated. Participants observed "
                "that SOFR term rates had declined across maturities following the September cut "
                "with the 3-month SOFR averaging approximately 4.6 percent in recent weeks. "
                "Some participants observed that the real federal funds rate remained meaningfully "
                "above most estimates of the neutral rate suggesting that monetary policy "
                "remained restrictive."
            ),
        },
        {
            "date": "2024-09-18",
            "title": "FOMC Minutes September 2024",
            "text": (
                "The Committee decided to lower the target range for the federal funds rate by "
                "50 basis points to 4-3/4 to 5 percent reflecting an assessment that the labor "
                "market had cooled notably and that inflation was on a sustainable path toward "
                "2 percent. Several participants who preferred a 25 basis point cut noted "
                "concerns about the signal a larger move might send. With respect to SOFR markets "
                "participants noted that the transition from LIBOR had been largely smooth and "
                "that SOFR-based products now dominated the short-term rates landscape. The SOFR "
                "futures curve had priced in further cuts totaling approximately 150 basis points "
                "over the subsequent 12 months following the decision."
            ),
        },
        {
            "date": "2024-07-31",
            "title": "FOMC Minutes July 2024",
            "text": (
                "The Committee voted to maintain the target range for the federal funds rate at "
                "5-1/4 to 5-1/2 percent. Participants observed that inflation had eased over "
                "the past year but noted that further confidence was needed before it would be "
                "appropriate to begin reducing the target range. Several participants noted that "
                "conditions for rate cuts could be met relatively soon if data continued to come "
                "in as expected. The spread between the 2-year SOFR OIS rate and overnight SOFR "
                "had narrowed considerably in recent months reflecting growing market confidence "
                "that the easing cycle was approaching."
            ),
        },
        {
            "date": "2024-05-01",
            "title": "FOMC Minutes May 2024",
            "text": (
                "The Committee voted to maintain the target range for the federal funds rate at "
                "5-1/4 to 5-1/2 percent. Participants expressed concern that inflation data in "
                "the first quarter had been higher than expected and that it might take longer "
                "than previously anticipated to gain sufficient confidence that inflation was on "
                "a sustainable path to 2 percent. Market participants had pushed back their "
                "expectations for the first rate cut with SOFR futures now pricing the first "
                "25bp cut for late 2024. The 2s5s SOFR spread had widened somewhat as markets "
                "priced in a higher-for-longer rate path."
            ),
        },
    ]
    return [
        FedDocument(
            title=t["title"], source="fomc_minutes",
            date=t["date"], text=t["text"],
        )
        for t in templates[:n]
    ]


def _synthetic_speeches(n: int = 5) -> list[FedDocument]:
    templates = [
        {
            "date": "2025-01-15",
            "title": "Waller: Economic Outlook and Monetary Policy",
            "text": (
                "The labor market has clearly cooled from its overheated state of two years ago. "
                "Payroll gains have moderated and the unemployment rate has drifted up to around "
                "4.2 percent close to my estimate of the longer-run natural rate. On inflation "
                "I am increasingly confident that we are on a path to sustainably achieving our "
                "2 percent goal. Given this backdrop I believe two additional 25 basis point rate "
                "cuts in 2025 remain my baseline expectation though I am willing to go faster if "
                "labor market conditions deteriorate more than expected. SOFR markets are "
                "functioning well and term rates are transmitting our policy stance effectively "
                "across the yield curve. The 3-month SOFR OIS rate has declined by approximately "
                "100 basis points since our first cut in September."
            ),
        },
        {
            "date": "2024-11-14",
            "title": "Powell: Outlook for the U.S. Economy",
            "text": (
                "The economy has made considerable progress toward our dual mandate goals. "
                "Inflation has fallen sharply from its peak and the labor market has come into "
                "better balance. We are not in a hurry to reduce rates further. The economy is "
                "strong and we can afford to be patient as we assess incoming data. Regarding "
                "the neutral rate I would note significant uncertainty. Real interest rates are "
                "still meaningfully positive suggesting our stance remains restrictive but how "
                "restrictive is an open question. Financial conditions have eased considerably "
                "since September with SOFR OIS rates declining across the curve and equity "
                "valuations moving higher."
            ),
        },
        {
            "date": "2024-08-23",
            "title": "Powell: Jackson Hole - The Time Has Come",
            "text": (
                "My confidence has grown that inflation is on a sustainable path back to "
                "2 percent. The time has come for policy to adjust. The direction of travel "
                "is clear and the timing and pace of rate cuts will depend on incoming data "
                "the evolving outlook and the balance of risks. The labor market has cooled "
                "considerably from its formerly overheated state. SOFR OIS markets responded "
                "quickly to this speech with rates declining across maturities and the "
                "probability of a September cut moving close to 100 percent."
            ),
        },
        {
            "date": "2024-06-12",
            "title": "Logan: Balance Sheet and Reserve Adequacy",
            "text": (
                "As we continue reducing the size of our balance sheet we must remain attentive "
                "to signs that reserve supply is becoming less ample. Indicators of reserve "
                "scarcity include upward pressure on SOFR relative to the IORB rate and "
                "increased volatility in overnight money market rates. Currently these indicators "
                "suggest reserves remain ample but we should be prepared to slow the pace of "
                "runoff as conditions warrant. I expect we will need to slow quantitative "
                "tightening sometime in 2025 to avoid inadvertently tightening financial "
                "conditions through reserve scarcity."
            ),
        },
        {
            "date": "2024-02-22",
            "title": "Daly: Assessing the Economic Outlook",
            "text": (
                "The economy is in a good place and monetary policy is well positioned. We are "
                "not yet at 2 percent inflation but we are on our way. My base case is that we "
                "will be able to cut rates a few times in 2024 beginning in the middle of the "
                "year as inflation continues to moderate. I am watching the SOFR OIS curve "
                "carefully as a signal of market expectations. The market is currently pricing "
                "around 150 basis points of cuts by end of 2024 which seems optimistic to me. "
                "I would expect fewer and more gradual cuts. The 3m2y SOFR spread at deeply "
                "negative levels reflects these aggressive market expectations."
            ),
        },
    ]
    return [
        FedDocument(
            title=t["title"], source="fed_speech",
            date=t["date"], text=t["text"],
        )
        for t in templates[:n]
    ]