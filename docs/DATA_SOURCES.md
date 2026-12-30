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

## Checked on real data

On 30 December 2026 from a cloud session: US Treasury yields, the New York Fed's rate range, the European Central Bank's rate and the Federal Reserve's press releases were read correctly.

Not yet:

- **US consumer prices.** The bureau refused, because its daily allowance without a key is shared by everyone behind one internet address, and the cloud's was used up. Until it answers, US inflation is UNKNOWN. It does not affect the score.
- **GDELT.** It often refuses or drops the connection from the cloud ("limit requests to one every 5 seconds"), probably because its limit is shared by one internet address. Three of the six searches in `config/news.yaml` (war, Iran and the Red Sea, oil) answered on 30 December 2026, and headlines that were misread were fixed. The other three, and a whole `python -m falcon.news refresh`, have not succeeded yet. One failed search leaves world news, and so the whole news answer, UNKNOWN.
- **Upstox**, which needs the token. Check that `python -m falcon.global_markets refresh` reports new closes for all ten instruments and that they match another source for two or three days. Upstox does not document which day a foreign daily candle is stamped with; the code takes it as that market's own trading day.
