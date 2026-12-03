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

## Authentic screenshots

Each PNG is an unmodified Chromium capture from the certified application served over actual loopback HTTP. No mockups, reconstructed charts or edited screenshots were substituted.

| Screenshot | SHA-256 |
| --- | --- |
| [Market explorer](screenshots/markov-market-explorer.png) | `e8796811778513b9911c5901c4c68ab5b7dfb446f2361965c0a39b8345838a80` |
| [Bayesian prediction](screenshots/markov-bayesian.png) | `d0f624b9c2e4f6fc81d4f1b0f2764ecf4477abd86657a0c172803fe37a9ffca9` |
| [Market regimes](screenshots/markov-regimes.png) | `fabc5e89a6b13925e29ab195f7c24d9d83700f9756726c5f8e885e9f08e80b47` |
| [Strategy replay](screenshots/markov-strategy-replay.png) | `c4f89d9545177aee49b3479d21396946f02bf6261e068f41ceb4a6a26c1800f3` |
| [Walk-forward research](screenshots/markov-research-validation.png) | `968720dd45e17eac15dbbdfb3affea9f26353fb7b3013482f735acb0b2c96596` |
| [Mobile strategy replay](screenshots/markov-mobile.png) | `a03c3601e6e9436f7e99fffabf8650b4bf10bb867e645a69b984ac37f659ef03` |

## Release integrity

The root [SHA-256 release manifest](../RELEASE-SHA256SUMS.txt) records all tracked file bytes except the manifest itself. Run `sha256sum -c RELEASE-SHA256SUMS.txt` from the root of the exact publication tree. The publication layer adds documentation and authentic evidence to the certified engineering baseline; it does not change research or application source, tests, security policy, dependency locks, or the original license.
