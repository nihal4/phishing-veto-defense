# Robust phishing webpage detection under adaptive evasion

Code for "A Veto on Costly-to-Fake Features for Phishing Webpage Detection under Adaptive Evasion: Guarantees and Limits"
(S. M. Nihal Ahmed, Afrim Hossen Khan, Sabikun Nahar Sinthia; Daffodil International University).

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r code/requirements.txt
cd code && bash ../run_all.sh
```
Run scripts from inside `code/`. The Hannousse dataset is not included; download it from its original source into `data_external/`.
Scripts that group Hannousse pages by domain also need https://publicsuffix.org/list/public_suffix_list.dat saved as
`data_external/psl/public_suffix_list.dat` (not shipped; a later copy of the list can group a few hosts differently).

## Result files
Behind the paper's tables and figures (`code/make_paper_tables.py`, `code/make_paper_figures.py`):

- `code/v3`, `code/v3m`: headline results, domain age in whole years (`HSPLIT=v2 HAGE=years`, `sh run_v3.sh`).
- `code/v2`, `code/v2m`: analyses that code domain age in days (`HSPLIT=v2`).
- `code/results_*`: earlier analyses and the lookups quoted in the text.

Per-page scores and split indices of the headline run are in `code/v3/runs`; logs and the other raw scores are not shipped. The ordinary-site and web-archive lookups
(`r5_*.py`, `r7_*.py`) need an Open PageRank key and cached responses, which are not shipped.
