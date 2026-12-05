# Markov certification evidence

## Certified engineering baseline

- Certified source commit: `cd36a830c2d4dfb35b51864ab2fc8f1d84ee7459`
- Original research base: `95e96385c4aa5f9b6b35908055f17fc31ed5638f` (Milestone3)
- Certification run: [47219527770](https://github.com/ryanrowe2/StockTradingAI-Project/actions/runs/47219527770), completed December 3, 2026.
- All five jobs succeeded: Linux Python 3.10, 3.11, 3.12; Windows Server 2025; macOS 15.
- 555 original tests per environment, 25 application tests, 90.3177004538578% branch-aware coverage (six module-specific floors).
- Three notebook checks, 33 bundled source files, 31 immutable upstream ticker CSVs, 93,612 source observations.
- Both full walk-forward studies, all ten exact fold fingerprints, original CPT/HMM/RL equivalence.
- Audited 99 installed packages: zero known vulnerabilities, zero skipped packages.
- All six full-engine views over real HTTP; CSP passed; twelve exact zero-overflow viewport checks.

The native NumPy 2.4.6 wheel hashes were independently certified on Windows and macOS. Each native environment passed 555 tests with six warnings, down from 650. No warning suppression was used. The Linux Python 3.12 research lock changes only Tornado 6.6 to 6.6.1. One original HMM/RL notebook Markdown sentence now accurately describes costs and slippage; code and saved outputs were unchanged. All original computational modules, regression tests, reference results, source data and MIT license were preserved.

## Evidence archives

| Archive | Artifact ID | SHA-256 |
| --- | --- | --- |
| Ubuntu full-engine | 15781985639 | `4ae2e1ab3b35002dbedaf1b9b52e3c100f53bf56954490e692cf4be21a5e6e29` |
| Windows native | 15782340341 | `35356a6b5080a67f80b1d4d5a18f1295eacbd3a992f87675415c7c1bfe268bb9` |
| macOS native | 15780284269 | `89b3753a8a75cdff8c6ccbd20d6a520397365d2838eb25b313e758af8792994c` |

The downloaded ZIP digests matched GitHub's recorded values. All 22 Ubuntu and three internal checksums per native archive independently matched. The full numeric research sections matched the preceding security-remediation evidence exactly. The archive links are time-limited by GitHub retention; selected machine-readable evidence is retained in [certification/evidence/](certification/evidence/).

## Application screenshots

Screenshots captured in Chromium during the December 4, 2026 presentation update ([run 47456372749](https://github.com/ryanrowe2/StockTradingAI-Project/actions/runs/47456372749), source commit `5e70c9e748ce27dd4d859088f73b0ff5ae59b805`).

| Screenshot | SHA-256 |
| --- | --- |
| [Market explorer](screenshots/markov-market-explorer.png) | `ab60be1ea4fdeb7d6da1455c9afb60ea3574ef24302116c1ff457b463e70e9ee` |
| [Bayesian prediction](screenshots/markov-bayesian.png) | `99e77f34890b0639e950ef9cfdbeb221fc672abff4ba0050276b371feec6bbab` |
| [Market regimes](screenshots/markov-regimes.png) | `debc609159d94f4003561ef68a92079dc587b22109d9a824c34a84a7beb5ad70` |
| [Strategy replay](screenshots/markov-strategy-replay.png) | `aec47763e4afce0437c5683551f7a4a8f08b1a960fe688c681413c7d19c43aa2` |
| [Walk-forward research](screenshots/markov-research-validation.png) | `cbee6a47083ada708071ac3cc543612c07a802239a99045e2b9d7e87fdf9b39c` |
| [Mobile strategy replay](screenshots/markov-mobile.png) | `6ffc2d16b26437ba1557a19765cb1ba5e91fe735c1ffb70b44a46731086b8420` |

## Presentation verification (December 4, 2026)

The full research engine was rerun using the existing hash-locked dependencies. All engine results and source hashes matched the original certification evidence, including both walk-forward studies and all ten prediction fingerprints. All 25 application tests and the six-view browser suite passed; all twelve viewport checks passed. The browser-test summary is byte-identical to the original. The original certification evidence above is retained.

- [Numerical equivalence](certification/evidence/presentation-numeric-equivalence.txt)
- [Application tests](certification/evidence/presentation-app-tests.txt)
- [Responsive geometry](certification/evidence/presentation-responsive-geometry.jsonl)
- Capture archive 15904718665: `68d449cbb9dda4d0feb3b64453520ce446f68070956a4c9b8d57ff5bdf848b6c`.

## Release integrity

The root [SHA-256 release manifest](../RELEASE-SHA256SUMS.txt) records all tracked file bytes except the manifest itself. Run `sha256sum -c RELEASE-SHA256SUMS.txt` from the root of the exact publication tree. The publication layer adds documentation and evidence to the certified engineering baseline. The presentation update changes interface copy and the matching browser assertions; research computations, original regression tests, security policy, dependency locks and the original license are unchanged.
