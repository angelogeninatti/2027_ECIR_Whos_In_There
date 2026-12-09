# Who's In There? — Code and Data Release

Code and data supporting the ECIR 2027 short paper *"Who's In There? Probing
User Representations Inside LLM-Based Recommender Systems"*. This folder
contains everything needed to understand and reproduce the paper's RQ1/RQ2
results.

## Contents

- `src/` — pipeline code.
  - `main.py` — `ExperimentRunner`: builds prompts from a user's profile,
    queries an LLM, and extracts per-layer hidden-state activations for the
    final token. Entry point for regenerating the activation data.
  - `datasets.py`, `setup_datasets.py` — dataset loading and the sampling
    procedure described in the online appendix (`k=50` profile items,
    `m=10` held-out items, `N=1000` users per domain).
  - `llm_interface.py` — model loading, prompt formatting, and JSON-rating
    parsing (appendix, prompt template).
  - `preference_analysis.py` — the per-layer user-consistency profile
    `S^(l)` computed while a run executes and stored in its results JSON;
    this is what the RQ1 depth analysis reads back.
  - `metrics.py`, `checkpoint.py`, `utils.py` — supporting infrastructure
    imported by `main.py`.
  - `user_model_analysis.py` — the RQ1/RQ2 analysis methods: the
    item-controlled comparison behind Δ and the significant-layer
    percentages, the preference-vector probe (ridge regression), and the
    layer position of the user signal.
  - `robustness_controls.py`, `user_profiles.py` — the controls on the RQ1
    comparison and the rebuilt profile/held-out split they use (see below).
- `experiments.py` — the 30 experiments the paper reports (ten models x three
  datasets), with the labels used in Table 1 and, for each, the results file
  its extraction run wrote. Every analysis script iterates over this list.
- `analyze_user_modeling.py` — driver that runs the item-controlled
  comparison and the preference-vector probe over those experiments, writing
  two of the CSVs in `results/`.
- `run_layer_concentration.py` — the complementary RQ1 analysis of how few
  layers carry the signal (the "half of the signal sits in 4.6 layers"
  numbers), writing `results/layer_concentration_consistency.csv`. With
  `--from-csv` it re-summarizes an existing profile and only prints.
- `run_layer_position.py` — the RQ1 depth analysis ("The user signal sits in
  early layers"), writing `results/layer_position.csv`. It reads the `S^(l)`
  profile each run stored while it was executing, which covers every user the
  run processed.
- `plot_layer_profiles.py` — draws the paper's layer-wise figure (Fig. 1: the
  `S^(l)` profile of every experiment, by relative depth) from
  `results/layer_position.csv` and `results/item_confound_control.csv`:
  ```
  python plot_layer_profiles.py --output fig_layer_profiles.pdf
  ```
- `summarize_appendix_details.py` — prints the numbers of online-appendix
  sections A.7–A.10 (layer ranking by consistency, CLES and Δ; the
  shared-input counts; the number-of-test-items control; the probed layer of
  each model) from the CSVs in `results/`:
  ```
  python summarize_appendix_details.py --input-dir results
  ```
- `summarize_user_modeling_results.py` — reads those CSVs and reproduces
  every number the paper reports: all four blocks of Table 1, per model and
  per dataset, the layer-position and layer-concentration numbers, and the
  aggregate claims in the RQ1 and RQ2 sections. Run it directly:
  ```
  python summarize_user_modeling_results.py --input-dir results
  ```
- `results/` — the CSVs the analysis scripts produce; this is the data the
  paper's numbers are computed from.
  - `item_confound_control.csv` — per (model, dataset): mean similarity of
    same-user pairs, mean similarity of item-controlled pairs (their
    difference is Δ), and the percentage of layers at which the same-user
    pairs are significantly more similar.
  - `layer_position.csv` — per experiment: where its ten most consistent
    layers fall across the network thirds, the correlation between `S^(l)`
    and depth, the variance of `S^(l)`, and the full `S^(l)` profile.
  - `layer_concentration_consistency.csv` — per experiment: how many layers
    it takes to reach a given share of the signal, the share the strongest
    layers hold, and the full S^(l) profile.
  - `preference_vector_decoding.csv` — per (model, dataset): the probed
    layer and the cross-validated R² for the user's average rating, their
    rating variance, and the negative-control target.
  - `robustness_per_layer.csv` — per (model, dataset, control variant, layer):
    user and item consistency, Δ, the difference of medians, the
    common-language effect size and the Mann-Whitney test.
  - `robustness_permutation_null.csv` — per (model, dataset, layer): the
    observed Δ against the permutation null over user identity.
  - `rating_accuracy.csv` — per (model, dataset): RMSE of the run and of the
    constant and profile-mean baselines.
- `data/sampled_datasets/` — the exact sampled user profiles/test items
  (MovieLens, Goodreads, Amazon Clothing) used for all reported experiments.
- `config.yaml` — configuration read by `src/main.py`, including where the
  extraction output is written (the directory the analysis scripts read with
  `--results-dir`).
- `index.html` — the paper's online appendix (dataset sampling procedure and
  prompt template); also served as a GitHub Pages site from this repo.
- `requirements.txt` — Python dependencies.

## Reproducing the paper's numbers

Extracting activations from scratch (`src/main.py`, with `config.yaml`)
requires downloading the ten LLMs and running inference over roughly 30,000
prompts per model (three domains x ~10,000 test predictions), so about 300,000
in total, and produces large per-user, per-layer activation files that
are not included here for size reasons (hundreds of GB). Reproducing the paper's numbers does
not require that step: `results/` already holds the aggregated statistics
`analyze_user_modeling.py`, `run_layer_position.py` and
`run_layer_concentration.py` computed from those activations, and

```
python summarize_user_modeling_results.py --input-dir results
```

turns them directly into the numbers reported in the paper, and

```
python summarize_robustness_controls.py --input-dir results
```

turns them into the control and task-performance numbers described below.

## Robustness of the RQ1 comparison

The RQ1 result compares user consistency C_u^(l) against item consistency
C_i^(l) with a one-sided Mann-Whitney U test on pairwise cosine similarities.
Four properties of that comparison are not settled by the test itself, and each
is measured separately from the same activations.

- **Effect size on the test's own scale.** Δ = C_u − C_i is a difference of
  means, averaged over layers, while the test is applied per layer and asks
  whether a randomly drawn same-user pair tends to be more similar than a
  randomly drawn same-item pair. With skewed similarity distributions the two
  quantities need not agree in sign. Alongside Δ we report the common-language
  effect size CLES = U/(n_u·n_i), the probability the test is about, and the
  difference of medians.
- **Dependence between pairs.** Each activation enters many pairs, so the
  number of pairs is larger than the number of independent observations. A
  permutation null reassigns activations to pseudo-users of the same set sizes
  and recomputes Δ, giving a reference distribution with the same dependence
  between pairs as the data.
- **Set size.** A user contributes up to 10 activations, one per held-out item;
  an item contributes one per sampled user who rated it. The *matched* variant
  subsamples both sides to the same size distribution.
- **Anisotropy.** Hidden states occupy a narrow cone whose shared direction
  varies with depth, which bears directly on where in the network the signal
  sits. The *centered* variant removes the layer's mean activation before
  computing cosine.

Results are reported for the four variants raw/centered × all/matched, so the
effect of each control can be read off separately.

- Δ and the significance test agree once the effect size is on the scale the
  test uses: CLES is above .5 in 22 of the 30 configurations, while Δ is
  negative in 19 of them. The sign of Δ is set by a small number of very
  similar same-item pairs in the upper tail, not by the bulk of the two
  distributions.
- The signal survives size matching and per-layer centering. Centering raises
  mean Δ from −5×10⁻³ to +76×10⁻³ and makes it positive in 21 of 30
  configurations, so raw cosine understates the user signal rather than
  inflating it; matching leaves it essentially unchanged.
- Under the permutation null, the observed Δ exceeds an uninformative grouping
  at a majority of layers in 16 of 30 configurations on raw activations and 29
  of 30 on centered ones.

## Task performance

The activations analysed are produced while a model predicts a rating, so how
good those predictions are is part of what they mean. RMSE, averaged over the
ten models, against the best constant predictor, each user's own profile mean,
and each user's own profile mean:

| | LLM | best constant | user profile mean |
|---|---|---|---|
| MovieLens | 0.990 | 1.034 | 0.929 |
| Goodreads | 1.243 | 1.258 | 1.099 |
| Clothing | 1.168 | 1.104 | 0.996 |

The LLM beats the best constant predictor in 17 of the 30 configurations, and
the per-user profile mean in 4. So these models carry
a user signal in their activations, yet predict ratings less accurately than a
per-user average does: they are better at modelling users than at turning that
model into a rating. That gap is the case for reading the representation out
and handing it to an algorithm built to predict ratings, rather than leaving it
to drive the LLM's own output.

How strongly a model separates users and how well its preference vector is read
by the probe are only weakly related across the 30 configurations (Spearman ρ
between .19 and .37 depending on the RQ1 measure). The two are complementary
measures rather than two views of one quantity.

## Analysis code and outputs

- `src/robustness_controls.py` — the methods behind the RQ1 controls:
  `ActivationMatrix` (streams an experiment's activations one block of layers
  at a time, so 1,000 users fit in memory), `matched_groups` (size matching),
  `compare_layer` (Δ, median difference, CLES and the Mann-Whitney test)
  and `permutation_null_layer`.
- `src/user_profiles.py` — rebuilds each user's 50-item profile, their 10
  held-out items and the prompt text from `data/sampled_datasets/`, applying
  the same split the extraction runs used.
- `run_robustness_controls.py` — the RQ1 comparison under all four controls
  over the 30 experiments, writing `results/robustness_per_layer.csv`,
  `results/robustness_permutation_null.csv`.
- `run_rating_accuracy.py` — RMSE of each run against a constant predictor and
  the per-user profile mean, writing `results/rating_accuracy.csv`.
- `summarize_robustness_controls.py` — reads those CSVs and prints the numbers
  above, including the rank correlation between the RQ1 measures and the probe
  R²:
  ```
  python summarize_robustness_controls.py --input-dir results
  ```

Recomputing all of it from the activations takes roughly an hour and a half on
eight CPU cores:

```
python run_robustness_controls.py  --results-dir <extraction output>
python run_rating_accuracy.py      --results-dir <extraction output>
```
