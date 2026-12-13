# Interactive website

Static site that summarises the results of both countries: data, method,
forecast explorer, leaderboard, driver tests and the LLM experiment.

- `index.html`, `assets/`: the page (plain HTML/CSS/JS, charts with Plotly from a CDN)
- `data/site_data.js`: every number shown, generated from `DE/` and `IT/`
- `scripts/export_data.py`: rebuilds `data/site_data.js`

## Update the data

After re-running the pipelines or the models, from the repository root:

```bash
.venv/bin/python docs/scripts/export_data.py
```

All the figures and sentences with numbers on the page are computed from this
file when the page loads, so nothing else needs editing.

## View locally

Open `docs/index.html` in a browser (an internet connection is needed for
Plotly), or serve the folder:

```bash
python3 -m http.server 8765 --directory docs
```

## Publish with GitHub Pages

Repository Settings → Pages → Source: *Deploy from a branch*, branch `main`,
folder `/docs`. The site is then served at
`https://<user>.github.io/web-ds_ev-project/`.
