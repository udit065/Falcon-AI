# Sources for foreign markets and news

What modules 13 and 14 read, and what each site's terms say. Terms were checked on 30 December 2026. Add a site to `ALLOWED_HOSTS` in `falcon/global_markets/web.py` only after its terms are checked and listed here.

| Source | Used for | Terms |
|---|---|---|
| Upstox, hourly and daily candles of its [global instruments](https://upstox.com/developer/api-documentation/announcements/global-instruments) | Foreign indices, USD/INR, Brent | Private use only, storage allowed ([usage policy](https://upstox.com/developer/api-documentation/api-usage-policy)) |
| Upstox [News](https://upstox.com/developer/api-documentation/get-news) | News about each stock, last seven days | As above. Only `category=instrument_keys`: the other categories read the account |
| [US Treasury](https://home.treasury.gov/treasury-daily-interest-rate-xml-feed) | US 10-year yield | The site offers this feed for automatic use; no separate reuse terms were found |
| [New York Fed](https://www.newyorkfed.org/privacy/termsofuse) | US policy rate range | Automatic access and storage allowed, with its notice shown |
| [US Bureau of Labor Statistics](https://www.bls.gov/developers/termsOfService.htm) | US consumer prices | Public API, with its notice shown |
| [European Central Bank](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html) | Euro deposit rate | Free reuse, source named, figures unchanged |
| [US Federal Reserve](https://federalreserve.gov/disclaimer.htm) | Its press releases | Public domain, source named |
| [GDELT](https://gdeltproject.org/about) [article list](https://blog.gdeltproject.org/announcing-the-gdelt-article-list-rss-feed/), files on data.gdeltproject.org | Headlines of the news sites listed in `config/news.yaml` | Unlimited use, with a citation and link |

## Not used

- **Reserve Bank of India**: its [policy](https://rbi.org.in/Scripts/Disclaimer.aspx) generally forbids caching its site and asks for permission to link to its pages. India's policy rate and inflation are therefore UNKNOWN here. RBI decision dates are in `config/regime.yaml`.
- **NSE**: its terms forbid automatic collection.
- **FRED** (St. Louis Fed): not needed, because the agencies above publish the same figures themselves.

## Checked on real data

On 30 December 2026 from a cloud session: US Treasury yields, the New York Fed's rate range, the European Central Bank's rate and the Federal Reserve's press releases were read correctly.

World news as well: twelve hours of GDELT files (about 67 MB) were read in half a minute, and one hour in five seconds. All 48 quarters of an hour had files. The files replace GDELT's search service, which refused requests from the cloud and from a home connection (HTTP 429). Only articles of the listed sites are kept, about 100 in twelve hours. The word lists still misjudge some headlines, such as opinion pieces, and most stories stay UNVERIFIED because only one listed site carries them in similar words.

When world news has not been looked up, the news answer is UNKNOWN even if company news is there, because the requirement document treats missing data as UNKNOWN and forbids a guessed confirmation. The company headlines are still shown.

Foreign closes on 2 January 2027, against the official figures from late August 2026 on. Upstox's daily candles carry wrong dates: the Nikkei's are a trading day early (moves agree with the official ones at 0.15 as dated, 0.98 a day later), Monday's Brent and USD/INR carry the weekend's date, and the Dow's Monday often has Friday's date and replaces it. Closes are therefore built from hourly prices. Built that way, the Nikkei's closes match (median gap 0.00%, agreement of moves 0.995) and the days left out are holidays only. Closes of the US indices can differ from the official ones by a few tenths of a percent, because Upstox sometimes stops before the closing auction. What Upstox calls US Tech 100 is the Nasdaq Composite.

Not yet:

- **US consumer prices.** The bureau refused, because its daily allowance without a key is shared by everyone behind one internet address, and the cloud's was used up. Until it answers, US inflation is UNKNOWN. It does not affect the score.
- **Last night's New York closes in the morning.** Upstox seems to give the hourly prices of a day only after that day, so until then the daily candle completes the session. On a weekday morning, check that `python -m falcon.global_markets show` gives last night's moves.
