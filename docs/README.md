# Interactive website

Live at **https://albertospezzapria.github.io/web-ds_ev-project/**

Static site to explore the results of both countries: the data, the method,
the forecasts, the model leaderboard, the feature tests and the LLM experiment.

- `index.html`, `assets/`: the page (plain HTML/CSS/JS, charts with Plotly from a CDN)
- `data/site_data.js`: every number shown, generated from `DE/` and `IT/`
- `scripts/export_data.py`: rebuilds `data/site_data.js`

## Update the data

After re-running the pipelines or the models, from the repository root:

```bash
.venv/bin/python docs/scripts/export_data.py
```

All the figures and sentences with numbers on the page are computed from this
file when the page loads, so nothing else needs editing. If browsers keep
showing old numbers, raise the `?v=` suffix of `style.css` and `site_data.js`
in `index.html`.

## View locally

Open `docs/index.html` in a browser (an internet connection is needed for
Plotly), or serve the folder:

```bash
python3 -m http.server 8765 --directory docs
```

## Publishing

GitHub Pages serves the `/docs` folder of `main` (Repository Settings → Pages →
*Deploy from a branch*). Every push to `main` republishes the site within a
couple of minutes.
