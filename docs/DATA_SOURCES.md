# Sources for foreign markets and news

What modules 13 and 14 read, and what each site's terms say. Terms were checked on 30 December 2026. Add a site to `ALLOWED_HOSTS` in `falcon/global_markets/web.py` only after its terms are checked and listed here.

| Source | Used for | Terms |
|---|---|---|
| Upstox, daily candles of its [global instruments](https://upstox.com/developer/api-documentation/announcements/global-instruments) | Foreign indices, USD/INR, Brent | Private use only, storage allowed ([usage policy](https://upstox.com/developer/api-documentation/api-usage-policy)) |
| Upstox [News](https://upstox.com/developer/api-documentation/get-news) | News about each stock, last seven days | As above. Only `category=instrument_keys`: the other categories read the account |
| [US Treasury](https://home.treasury.gov/treasury-daily-interest-rate-xml-feed) | US 10-year yield | The site offers this feed for automatic use; no separate reuse terms were found |
| [New York Fed](https://www.newyorkfed.org/privacy/termsofuse) | US policy rate range | Automatic access and storage allowed, with its notice shown |
| [US Bureau of Labor Statistics](https://www.bls.gov/developers/termsOfService.htm) | US consumer prices | Public API, with its notice shown |
| [European Central Bank](https://www.ecb.europa.eu/stats/ecb_statistics/governance_and_quality_framework/html/usage_policy.en.html) | Euro deposit rate | Free reuse, source named, figures unchanged |
| [US Federal Reserve](https://federalreserve.gov/disclaimer.htm) | Its press releases | Public domain, source named |
| [GDELT](https://www.gdeltproject.org/about.html) | Headlines of news sites worldwide | Unlimited use, with a citation and link |

## Not used

- **Reserve Bank of India**: its [policy](https://rbi.org.in/Scripts/Disclaimer.aspx) generally forbids caching its site and asks for permission to link to its pages. India's policy rate and inflation are therefore UNKNOWN here. RBI decision dates are in `config/regime.yaml`.
- **NSE**: its terms forbid automatic collection.
- **FRED** (St. Louis Fed): not needed, because the agencies above publish the same figures themselves.

## Not checked on real data

No Upstox token was available, and the cloud environment did not allow the other sites. The parsers follow the published formats and were tested on made-up answers only. On the first real run, check:

1. That `python -m falcon.global_markets refresh` reports new closes for all ten instruments. Upstox does not document which day a foreign daily candle is stamped with; the code takes it as that market's own trading day.
2. That the closes match another source for two or three days.
3. That GDELT accepts all six searches in `config/news.yaml`.
