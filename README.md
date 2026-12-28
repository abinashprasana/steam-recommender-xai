<div align="center">

# 🧭 Waypoint · Steam Game Recommender

**Light the games you love on a foggy map, see which others rise, and why.**

![A printed relief map in fog, with lit beacons and beams crossing between mountains](frontend/public/share.jpg)

[![Live demo](https://img.shields.io/badge/Live%20demo-Open%20the%20map-e2401c?style=for-the-badge&logo=vercel&logoColor=white)](https://steam-recommender-xai-eta.vercel.app/)
[![Checks](https://img.shields.io/github/actions/workflow/status/abinashprasana/steam-recommender-xai/checks.yml?style=for-the-badge&branch=main&label=Checks&logo=githubactions&logoColor=white)](https://github.com/abinashprasana/steam-recommender-xai/actions/workflows/checks.yml)
[![Tests](https://img.shields.io/badge/Tests-105%20passing-2ea44f?style=for-the-badge)](https://github.com/abinashprasana/steam-recommender-xai/tree/main/tests)
[![Explanations](https://img.shields.io/badge/Explanations-95%25%20survive%20retraining-b8321a?style=for-the-badge)](https://steam-recommender-xai-eta.vercel.app/evidence)

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org)
[![Flask](https://img.shields.io/badge/API-Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com)
[![NumPy](https://img.shields.io/badge/Live%20model-EASE%20in%20NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org)
[![PyTorch](https://img.shields.io/badge/BPR-From%20scratch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)

[![TypeScript](https://img.shields.io/badge/UI-TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)](https://www.typescriptlang.org)
[![three.js](https://img.shields.io/badge/3D%20map-three.js-000000?style=for-the-badge&logo=threedotjs&logoColor=white)](https://threejs.org)
[![Vite](https://img.shields.io/badge/Build-Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)](https://vite.dev)
[![Playwright](https://img.shields.io/badge/Browser%20tests-Playwright-2EAD33?style=for-the-badge)](https://playwright.dev)

<br/>

*UCSD Steam reviews · 5,794 players · 2,610 games · full catalogue ranking · no sampled negatives*

</div>

---

## 🎬 Live Demo

[![Open Live App](https://img.shields.io/badge/Open%20Live%20App%20%F0%9F%9A%80-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://steam-recommender-xai-eta.vercel.app/)

The app is deployed on Vercel, running the same Flask API and Vite front end described below. Pick a few games you like and the recommendations and reasons are computed on that request.

---

## 🧾 At a Glance

<div align="center">

| | |
|:---|:---|
| **Summary** | Recommends Steam games, names the games in your library behind each pick, then checks whether that reason holds. |
| **Problem** | Recommenders say "because you played X" and nobody tests it. Their accuracy is often scored against 99 random games instead of the whole catalogue, which flatters them about threefold. |
| **Who it's for** | Players picking what to play next, and anyone deciding whether a recommender's numbers and reasons can be trusted. |
| **Existing approaches** | Store recommendations state a reason without verifying it. SHAP and LIME usually explain a side model, not the one doing the ranking. Popularity is rarely shown as a baseline. |
| **Insight** | A "because you played X" explanation is a causal claim, so you can test it: remove X and look again. Most of this project's original 0.52 score came from the evaluation protocol, not the model. |
| **Solution** | Seven models through one full-catalogue harness, exact counterfactual explanations (95% still hold after retraining), and a live app that computes them in milliseconds. |
| **Where to see it** | [Live demo](https://steam-recommender-xai-eta.vercel.app/) · source in this repo |

</div>

---

## 📖 What This Project Is

Waypoint recommends Steam games and tells you which games in your own library decide each recommendation. Seven models run through one evaluation harness, tuned the same way, so their numbers can be compared.

A recommender that says "you might like Rust because you played Counter-Strike" is making a causal claim, and the claim is testable: take those games away and see whether Rust is still recommended. Here that is computed exactly for every recommendation. When no small set of games decides it, the text says so.

On data this sparse, popularity is very hard to beat. The served model does it on a random split by a small, statistically clear margin. On a time-based split it is ahead, but not by enough to be sure.

---

## 🖥️ The Application

A Flask JSON API serves a Vite and TypeScript front end, with live inference. The same setup runs locally or on Vercel.

The whole catalogue is one 3D map in morning fog, one hexagon per game.

| On the map | What it is |
|:---|:---|
| Coloured regions | Genres. Distance means genre, nothing more |
| Mountains | The 41 most-liked games, visible to everyone |
| Beacon | A game you like |
| Beam | How strongly it supports a recommendation, from the model's own weight |
| Place that rises | A recommended game |

Put a beacon out and the map does the sum again: places sink, others rise, and one sentence says what changed. There are three ways in: your own games (`/`), a genre (`/new-player`) or a sample player (`/recommend`). "I like this too" on a card lights that game as well, and a short scroll below the map explains how it works. `/evidence` shows how well it works, with every number read from `results.json`.

The scene is three.js with everything repeated drawn in one call, 28 draw calls in all. Fog is a halftone screen in the shader rather than a volume, so it is cheap. Shaders are built in the background, so the text and buttons answer while the map gets ready. Smoke, birds, boats and drifting cloud stop with the pause button and the reduced-motion setting, and a list mirrors the map for keyboards and screen readers.

| Endpoint | Purpose |
|:---|:---|
| `GET /api/users` | Sample players |
| `GET /api/recommend/<id>?n=10` | Recommendations for a player in the data |
| `POST /api/recommend` | Recommendations from any 1 to 50 games: `{"items": [361, 2274], "n": 10}`. Optional: `"hidden"`, games never to suggest, and `"giants": "split"` to list the 41 most-liked apart |
| `GET /api/games?q=portal` | Find a game and its `item_idx` |
| `GET /api/cold-start?genre=RPG` | Best-reviewed games in the chosen genres |
| `GET /api/results` | The evaluation report |

---

## ⚡ Quick Stats

<div align="center">

|  | 🏆 Best NDCG@10 | 🔍 Explanations that survive retraining | ⚡ Recommend + explain | 🎮 Games | 👥 Players | ✅ Tests |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Value** | **0.1619** | **94.7% ±3.6%** | **7 ms** | **2,610** | **5,794** | **105** |

*EASE with a small popularity boost, random split. Popularity alone scores 0.1562. Response time is the median on a laptop.*

</div>

---

## 🗃️ Dataset

<div align="center">

| Detail | Value |
|:---|:---|
| 📚 Source | UCSD Steam review data |
| 👥 Players (3 or more positive reviews) | 5,794 |
| 🎮 Games | 2,610 |
| 🔗 Reviews kept | 28,233, of which 25,930 positive |
| 🕳️ Density | 0.19% |
| ✂️ Splits | Random and temporal, both evaluated |
| 👤 Evaluated players | All 5,794 (random), all 1,490 with a later review (temporal) |
| 🎲 Repeats | 3 random splits; 3 BPR seeds on the temporal split |

</div>

Repeat reviews of the same game are collapsed to the latest before splitting. Left in, the same pair could land in both train and test, where it could never be recommended. Only positive reviews are learned from or used as targets; games a player reviewed negatively are still hidden from their recommendations.

Steam stamps a posting date on every review (`Posted November 5, 2011.`), except for reviews written in the year the data was scraped, which drop the year (`Posted June 24.`). Those need a year before a temporal split means anything.

The year is 2016, and it is derived rather than guessed. Yearless reviews run from January to September and are exactly zero from October to December, while 2015 is populated in all twelve months. That gap places the scrape in September 2016. Picking 2015 instead would have scattered 17% of the data into the middle of the timeline and corrupted the temporal split without ever throwing an error.

---

## 🧠 How It Works

```mermaid
flowchart TD
    classDef data  fill:#1d4ed8,color:#fff,stroke:#1e40af,rx:8
    classDef split fill:#4f46e5,color:#fff,stroke:#4338ca,rx:8
    classDef model fill:#7c3aed,color:#fff,stroke:#6d28d9,rx:8
    classDef rank  fill:#9333ea,color:#fff,stroke:#7e22ce,rx:8
    classDef eval  fill:#065f46,color:#fff,stroke:#064e3b,rx:8
    classDef app   fill:#b45309,color:#fff,stroke:#92400e,rx:8

    A["🎮 Steam reviews, UCSD<br/>latest review per game, players with 3+ positive"]:::data
    B["📅 Yearless dates imputed to 2016<br/>derived from the Oct to Dec gap"]:::data
    A --> B

    S1["🎲 Random split"]:::split
    S2["⏳ Temporal split"]:::split
    B --> S1
    B --> S2

    subgraph MODELS["🧪 Seven models, one harness"]
        M1["Baselines<br/>Popularity · ItemKNN · EASE"]:::model
        M2["Matrix factorisation<br/>BPR in PyTorch,<br/>checked against NumPy"]:::model
        M3["Content and hybrid<br/>22 flags · BPR blend"]:::model
    end

    S1 --> MODELS
    S2 --> MODELS

    CAL["⚖️ Calibrated re-rank<br/>Steck 2018, swept over lambda"]:::rank
    MODELS --> CAL

    EV["📊 Evaluation harness<br/>NDCG · MAP · Recall · HitRate · Coverage · Gini<br/>full catalogue, training items masked"]:::eval
    MODELS --> EV
    CAL --> EV

    EX["🔍 Counterfactual explanation<br/>exact, from the item weights"]:::rank
    FA["✅ Retraining check<br/>does the claim survive a refit?"]:::eval
    MODELS --> EX
    EX --> FA

    API["🌐 Flask JSON API"]:::app
    UI["💻 Vite + TypeScript front end<br/>report · live recommendations · cold start"]:::app
    EV --> API
    FA --> API
    M1 -->|EASE + popularity| API
    API --> UI
```

<div align="center">

| Component | Detail |
|:---|:---|
| 🥇 Ranking protocol | Full catalogue with training items masked |
| 📏 Metrics | NDCG, MAP, Recall, HitRate at 10, plus Coverage and Gini |
| 🏅 Served model | EASE (Steck 2019) plus a small popularity term, 200 weights per game |
| 🎛️ Tuning | Every model searched on validation data, one setting each for both splits |
| 📐 Significance | Paired bootstrap over players, Holm-adjusted across models |
| 🧮 BPR | PyTorch, checked against a NumPy reference (`--parity`) |
| ⚖️ Calibration | Steck (2018) re-ranking with KL miscalibration, swept over five lambda values |
| 🔍 Explanation | Smallest set of up to 3 of the player's games that decides a recommendation, after ACCENT |

</div>

---

## 📊 Evaluation Results

Full catalogue ranking, every eligible player. Intervals are 95% across players. "vs popularity" is the paired difference, with ✓ where it is significant after correcting for multiple comparisons.

<div align="center">

| Model | NDCG@10 (random) | vs popularity | NDCG@10 (temporal) | vs popularity | Coverage |
|:---|:---:|:---:|:---:|:---:|:---:|
| 🥇 **EASE + popularity (served)** | **0.1619** ±0.0057 | +0.0057 ✓ | **0.0897** ±0.0107 | +0.0034 | 8.2% |
| ItemKNN + popularity | 0.1618 ±0.0058 | +0.0055 ✓ | 0.0894 ±0.0107 | +0.0032 ✓ | 5.0% |
| Popularity | 0.1562 ±0.0057 | | 0.0862 ±0.0103 | | 0.6% |
| Hybrid | 0.1423 ±0.0052 | −0.0139 ✓ | 0.0807 ±0.0100 | −0.0055 ✓ | 5.3% |
| BPR | 0.1333 ±0.0048 | −0.0230 ✓ | 0.0815 ±0.0098 | −0.0048 ✓ | 1.2% |
| Calibrated (λ=0.5) | 0.1255 ±0.0044 | −0.0308 ✓ | 0.0739 ±0.0086 | −0.0123 ✓ | 30.7% |
| Content only | 0.0132 ±0.0016 | −0.1431 ✓ | 0.0113 ±0.0038 | −0.0749 ✓ | 95.6% |

</div>

Coverage is from the random split.

**The gain is real but small.** The served model finds about 4% more than a popularity list and shows 13 times as many different games. EASE and ItemKNN are level on accuracy; EASE is served because it covers more of the catalogue.

**Tuning changed the story.** An earlier version concluded that popularity beats every personalised model. The baselines had never been tuned. The popularity term matters most: without it EASE scores 0.1539 and 0.0777, no better than popularity, though it shows 42% of the catalogue. The boost was chosen by a rule fixed in advance: the most varied setting that costs no accuracy on validation data.

**Most of any top ten is the same few games.** 95% of plain top-ten places go to the 41 most-liked games. With those left out, the picture is:

<div align="center">

| 41 most-liked left out | Popularity | Served model | Games shown |
|:---|:---:|:---:|:---:|
| NDCG@10 (random) | 0.0317 | **0.0483** ✓ | 13 / 631 |
| NDCG@10 (temporal) | 0.0328 | 0.0339 | 13 / 413 |

</div>

On the random split that is a clear gain of about 50%. On the temporal split the two are level. The site lists the 41 apart for this reason.

**BPR is a poor fit here.** Its best setting is so heavily regularised that it recommends 1% of the catalogue. Adding a popularity boost brings it level with popularity and no further.

**Where the original 0.5203 went.** Scoring one random split's players against 99 random games instead of the whole catalogue gives 0.4995 instead of 0.1631, about three times higher for the same model.

**Calibration trade-off**, swept over λ on 300 players, so not directly comparable to the table above:

<div align="center">

| λ | NDCG@10 | KL miscalibration |
|:---:|:---:|:---:|
| 0.00 | 0.1599 | 1.2251 |
| 0.25 | 0.1421 | 0.6338 |
| 0.50 | 0.1217 | 0.4091 |
| 0.75 | 0.1020 | 0.1997 |
| 1.00 | 0.0633 | 0.0397 |

</div>

---

## 🔍 What the Explanations Look Like

The served score is a sum: one weight for each game the player likes, plus popularity. Removing a game changes the score by exactly its weight, so the effect on the list is computed, not estimated. The explanation is the smallest set of the player's games whose removal drops the recommendation out of the top 10.

```
Dota 2 was recommended because you played Team Fortress 2 and Counter-Strike:
Global Offensive. Without them, No More Room in Hell would take its place.

Team Fortress 2 was recommended because you played PAYDAY 2.
Without it, PlanetSide 2 would take its place.

Garry's Mod is recommended because it is widely played,
not because of a particular game of yours.
```

Measured on 5,000 recommendations to 500 players:

<div align="center">

| Games removed | Chosen by the explanation | Most popular first | At random |
|:---:|:---:|:---:|:---:|
| 1 | **39.8%** | 24.1% | 12.7% |
| 2 | **53.6%** | 32.5% | 22.3% |
| 3 | **58.1%** | 32.4% | 25.9% |

*Share of recommendations that leave the top 10.*

</div>

- **61% of recommendations are decided by three or fewer of the player's games**, 1.4 on average. The rest say they are not.
- **94.7% ±3.6% of 150 claims also survive retraining** the whole model without the named games. The live calculation holds the item weights fixed; this checks that the shortcut does not change the answer.

An earlier version reported 52% faithfulness. That figure measured a different method, which refitted a separate player vector with random noise, so the two numbers are not directly comparable.

---

## 🧹 What This Replaced

The first version of this project had flaws worth naming, because fixing them is most of what the current version is.

**The headline metric measured the wrong model.** The evaluation loop scored plain BPR while the output was labelled "hybrid recommender", so the content blend and both fairness re-rankers were never measured for ranking accuracy at all. There were no baselines either, which left the number uninterpretable even on its own terms.

**The explanations explained a model that played no part in ranking.** SHAP and LIME were applied to a RandomForest trained on 22 item attributes with no user representation anywhere in it. It could not answer "why was this recommended to *me*", having no notion of a user. That analysis is still here, relabelled as what it actually is: a catalogue level attribute study.

**The next version explained a model that was not quite the one ranking.** It refitted the player for every explanation, so about a fifth of recommended games were not in the refitted top 10 to begin with. Ranking and explanation now use the same weights.

**The app claimed to be interactive and was not.** It read two numbers from a JSON file and displayed stored images. The cold start method the copy advertised was never called by anything.

---

## 📁 Project Structure

```
waypoint/
├── train.py                    train, evaluate, write results.json, static/ and artifacts/
├── app.py                      Flask routes, validation, caching
├── tuned.json                  settings chosen by core/tuning.py
├── results.json                the evaluation report
├── core/
│   ├── data.py                 download, clean, both splits
│   ├── baselines.py            Popularity, ItemKNN, EASE, popularity boost
│   ├── recommender.py          NumPy BPR reference, content, hybrid
│   ├── recommender_torch.py    batched PyTorch BPR
│   ├── tuning.py               validation search for every model
│   ├── evaluation.py           shared harness, bootstrap, Holm correction
│   ├── calibration.py          Steck 2018 calibrated re-ranking
│   ├── explain.py              exact counterfactuals and how they are measured
│   ├── persistence.py          model files, no pickle
│   ├── serving.py              what the API answers; needs only NumPy
│   ├── worldmap.py             lays the catalogue out as a hexagon map
│   ├── covers.py               checks which games have a Steam cover
│   └── xai.py, bias.py, plotstyle.py    catalogue figures
├── artifacts/                  model.npz and catalog.json, loaded by the server
├── frontend/
│   ├── src/world/              the 3D map: shaders, models, camera, fog
│   ├── src/app/                pages: map, story, evidence
│   ├── public/prints/          twelve prints, AI-generated for this project
│   ├── tests/                  wording, hexagon maths and colour contrast
│   └── e2e/                    drives the running site in a real browser
├── static/                     map.json for the site, and generated figures
└── tests/
```

---

## ⚙️ How to Run

**1. Clone and install**
```bash
git clone https://github.com/abinashprasana/steam-recommender-xai.git
cd steam-recommender-xai
pip install -r requirements.txt
```

`requirements.txt` is only what the server needs: Flask and NumPy. Training, figures and tests need more:

```bash
pip install -r requirements-train.txt
```

**2. Build the front end**
```bash
npm --prefix frontend install && npm --prefix frontend run build
```

This step is not optional. Flask serves a built bundle, so skipping it leaves `frontend/dist/` empty and `python app.py` answers 503 with a note saying exactly that, rather than failing silently.

**3. Train and evaluate**
```bash
python train.py
```

Downloads the data on first run, then writes `results.json`, `static/` and `artifacts/`. A trained model is already in the repository, so this step is optional. It refuses to publish if the served model does not beat BPR or falls below popularity.

**4. Serve**
```bash
python app.py
```

Then open `http://localhost:5000`.

<details>
<summary>⚙️ Useful flags and individual steps</summary>

```bash
# choose every model's settings again on validation data (slow)
python -m core.tuning

# also compare the NumPy and PyTorch BPR (slow; the published run includes it)
python train.py --parity

# tests
python -m pytest tests/ -q
npm --prefix frontend test

# the whole site in a real browser, with python app.py running in another terminal
npx --prefix frontend playwright install chromium
npm --prefix frontend run e2e
```
</details>

---

## ⚠️ Limitations

This is a portfolio project on a small dataset, and several results should be read with that in mind.

The matrix is 0.19% dense and half the players have only a handful of positive reviews. That leaves little to personalise with, which is why popularity is so strong and why the gains here are small.

A review is not a purchase or a playtime record, and all reviews come from one set of Australian users up to 2016. On the temporal split, 58 of the 1,490 players had no earlier history and simply get popular games.

The three random splits and the temporal split are cut from the same reviews, so a game held out for testing in one can appear in another's validation data. Only one or two settings per model were chosen that way, so the effect should be negligible, but it is not zero.

Explanations describe the model, not the player: they say which games drive a recommendation, not whether the player will enjoy it.

<div align="center">

| 🔧 Possible improvement | 📈 Expected effect |
|:---|:---|
| Text embeddings of game descriptions instead of 22 flags | Content component that carries real signal |
| Longer histories, then a sequence model (SASRec) | Uses interaction order; too little of it here |
| Playtime as signal | Separates enjoyed from merely reviewed |
| Larger catalogue and longer history | Weakens the popularity baseline's advantage |

</div>

---

## 🖼️ Artwork and names

The 3D models, shaders and map are drawn in code. The prints were generated with an image model. Fonts are National Park and Atkinson Hyperlegible Next, both under the SIL Open Font License. Game names and cover images belong to their owners and load from Steam; set `STEAM_COVERS` to `false` in `frontend/src/app/map-page.ts` to use the prints instead. This project is not affiliated with Valve or Steam.

---

## 📚 References

- Steck, *Calibrated Recommendations*, RecSys 2018
- Steck, *Embarrassingly Shallow Autoencoders for Sparse Data*, WWW 2019
- Tran et al., *Counterfactual Explanations for Neural Recommenders*, SIGIR 2021
- Baklanov et al., *Refining Fidelity Metrics for Explainable Recommendations*, SIGIR 2025
- Ferrari Dacrema et al., *A Troubling Analysis of Reproducibility and Progress in Recommender Systems Research*, arXiv 1911.07698
- Rendle et al., *Revisiting the Performance of iALS on Item Recommendation Benchmarks*, RecSys 2022
- Milogradskii et al., *Revisiting BPR*, RecSys 2024
- Gusak et al., *Time to Split*, RecSys 2025
- Ihemelandu and Ekstrand, *Inference at Scale*, SIGIR 2023
- Hidasi and Czapp, *Widespread Flaws in Offline Evaluation of Recommender Systems*, RecSys 2023

---

## 👤 Author

**Abinash Prasana Selvanathan**

*If you found this useful, feel free to ⭐ star the repo.*
