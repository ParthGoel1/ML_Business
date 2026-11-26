# Data sources and permissions

Four original datasets from the Kenneth French Data Library; September 2026 CRSP vintage acquired 25 November 2026. Raw archives and original CSV bytes are preserved. Research targets stop December 2025; earlier records provide lookbacks.

| archive | url | sha256 | download_utc |
| --- | --- | --- | --- |
| 49_Industry_Portfolios_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip | d1a3b0b9896e1e633ed2aa85e24ca144d7998f8ab2ff344e2379383ebeb7b836 | 2026-11-25T03:46:43.418540+00:00 |
| 49_Industry_Portfolios_daily_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip | b9d36d571e968d71f7b03207e7fed6398554f953719b8c1bf3ee3ad8d00e7520 | 2026-11-25T03:46:45.262250+00:00 |
| F-F_Research_Data_Factors_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip | b03d39e4bb253dda0f14893db3b78e64b40b8d6549a0fc0fd4111dae84c98618 | 2026-11-25T03:46:45.585002+00:00 |
| F-F_Research_Data_Factors_daily_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip | 96c23b88e651cbfff3740a53f8225e59ee39893371e96385a1d8125ec2cd9c89 | 2026-11-25T04:26:41.159166+00:00 |

| dataset | rows | csv_columns | data_columns | first_date | last_date | sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| industry_returns_monthly | 1203 | 50 | 49 | 1926-07-31 | 2026-09-30 | 4156b79d9830c63e41e5b1dd2e6ee286e52aa916c29c4098a9a34421c4f6cc4e |
| industry_returns_daily | 26338 | 50 | 49 | 1926-07-01 | 2026-09-30 | dd481e0f9cd65197221e379a2987497f3cbfc8ec970e429e3caff6cd0bbb8ad7 |
| market_factors_monthly | 1203 | 6 | 5 | 1926-07-31 | 2026-09-30 | 7a5971a6e24871e5c856773886f04cb931f861cc942fabb295970d3a414cba67 |
| market_factors_daily | 26338 | 6 | 5 | 1926-07-01 | 2026-09-30 | 3af5f2b1c5881c60caf81d7e1d1f4af5029babec998bf716b8612dd19e33b676 |
| industry_ml_panel | 21168 | 34 | 33 | 1990-01-31 | 2025-12-31 | 57bded98aa2050ff68b54f50a280701a1a5851df2e6cacc4e6d7082bd928bd81 |
| industry_ml_quarterly | 7056 | 34 | 33 | 1990-03-31 | 2025-12-31 | 6d53bcde0f586faad0ad55f976015c0a90de938794039d4c3851c3dcbd908a5c |

Companies are value weighted within each industry. The strategy equal weights five industry allocations at formation, then allows monthly drift. Source percentages become decimals; −99.99/−999 sentinels become missing before conversion. No imputation or clipping; extreme returns are retained and flagged. Dates are sorted and aligned; historical publication availability is not independently verified.

Copyright Eugene F. Fama and Kenneth R. French appears on the library. An explicit data redistribution licence was not established. Public downloading is not permission to redistribute. The clean submission omits raw and processed financial datasets; the team must confirm an approved university process for submitting the preserved vintage separately. Acquisition URLs and checksums are included. Updated online vintages may differ.

## Verified methodological references

- [French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): Four financial datasets; copyright notice; no explicit redistribution grant found.

- [49-industry definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes49.zip): Official identifiers and descriptions.

- [Fama and French (1993), Common risk factors in the returns on stocks and bonds](https://doi.org/10.1016/0304-405X(93)90023-5): Market, size and value factor interpretation.

- [Jegadeesh and Titman (1993), Returns to Buying Winners and Selling Losers](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x): Momentum context; our industry long-only rules differ.

- [Corsi (2009), A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001): HAR inspiration; our horizon and target are an adaptation.

- [Chen and Guestrin (2016), XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754): Tree boosting.

- [Künsch (1989), The Jackknife and the Bootstrap for General Stationary Observations](https://doi.org/10.1214/aos/1176347265): Dependent-observation block resampling.

- [IMF Global Financial Stability Report, October 2024, Chapter 3](https://www.imf.org/en/Publications/GFSR/Issues/2024/10/22/global-financial-stability-report-october-2024): AI uses and risks in capital markets.

References verified 25 November 2026 via official publisher/repository/library or IMF pages. Corsi DOI redirect was blocked in one tool; its publisher search record verified title, author, year and DOI. No Gu/Kelly/Xiu citation is needed for implemented methods. The original assignment brief was not found in the repository; the supplied Task 8 academic context is used.