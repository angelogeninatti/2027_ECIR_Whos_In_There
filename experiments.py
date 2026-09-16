"""
The 30 experiments the paper reports, and the labels they are reported under.

One experiment is one (model, dataset) pair: ten open-source LLMs across three
recommendation domains. Each entry gives the labels used in Table 1 and the
results JSON that pair's run wrote, relative to the directory holding the
extraction output (`--results-dir` in the analysis scripts).

The activation files themselves are not part of this release (hundreds of GB of
per-user, per-layer vectors), so the analysis scripts only reach for these paths
when re-running an analysis over locally available extraction output; the
aggregated CSVs in results/ are what the paper's numbers are computed from.
"""

from pathlib import Path

# Table 1 orders the models by parameter count, and the datasets are reported as
# ML / GR / CL.
MODEL_ORDER = ["DeepSeek-1.5B", "Llama-3.2-3B", "Ministral-3B", "Qwen3-4B",
               "DeepSeek-7B", "Llama-3.1-8B", "Ministral-8B", "Qwen3-8B",
               "Ministral-14B", "Qwen3-14B"]

DATASETS = [("MovieLens", "ML"), ("Goodreads", "GR"), ("Clothing", "CL")]
DATASET_ORDER = [name for name, _ in DATASETS]

# (model label, dataset label, results JSON relative to the extraction output).
EXPERIMENTS = [
    # DeepSeek-1.5B
    ("DeepSeek-1.5B", "MovieLens", "results_all_deepseek_1_5/results_DeepSeek1.5_movielens.json"),
    ("DeepSeek-1.5B", "Clothing",  "results_all_deepseek_1_5/results_DeepSeek1.5_amazon_clothing.json"),
    ("DeepSeek-1.5B", "Goodreads", "results_all_deepseek_1_5/results_DeepSeek1.5_goodreads.json"),
    # Llama-3.2-3B
    ("Llama-3.2-3B",  "MovieLens", "experiment_all_llama_3b/results_LLama3B_movielens.json"),
    ("Llama-3.2-3B",  "Clothing",  "experiment_all_llama_3b/results_LLama3B_amazon_clothing.json"),
    ("Llama-3.2-3B",  "Goodreads", "experiment_all_llama_3b/results_LLama3B_goodreads.json"),
    # Ministral-3B
    ("Ministral-3B",  "MovieLens", "experiment_all_ministral_3b/results_Ministral3B_movielens.json"),
    ("Ministral-3B",  "Clothing",  "experiment_all_ministral_3b/results_Ministral3B_amazon_clothing.json"),
    ("Ministral-3B",  "Goodreads", "experiment_all_ministral_3b/results_Ministral3B_goodreads.json"),
    # Qwen3-4B
    ("Qwen3-4B",      "MovieLens", "results_all_qwen3_4b/results_all_qwen3_4b/results_qwen3-4b_movielens.json"),
    ("Qwen3-4B",      "Clothing",  "results_all_qwen3_4b/results_all_qwen3_4b/results_qwen3-4b_amazon_clothing.json"),
    ("Qwen3-4B",      "Goodreads", "results_all_qwen3_4b/results_all_qwen3_4b/results_qwen3-4b_goodreads.json"),
    # DeepSeek-7B (DeepSeek-R1-Distill-Qwen-7B; the extraction runs labelled it "DeepSeek R1 Distilled")
    ("DeepSeek-7B",   "MovieLens", "experiment_movielens_clothing_deepseek_gcloud/results_DeepSeek R1 Distilled_movielens.json"),
    ("DeepSeek-7B",   "Clothing",  "experiment_movielens_clothing_deepseek_gcloud/results_DeepSeek R1 Distilled_amazon_clothing.json"),
    ("DeepSeek-7B",   "Goodreads", "experiment_goodreads_deepseek_gcloud/results_DeepSeek R1 Distilled_goodreads.json"),
    # Llama-3.1-8B
    ("Llama-3.1-8B",  "MovieLens", "experiment_20260302_083255/experiment_20260302_083255/results_llama3.1-8b_movielens.json"),
    ("Llama-3.1-8B",  "Clothing",  "experiment_clothing_llama_gcloud/results_llama3.1-8b_amazon_clothing.json"),
    ("Llama-3.1-8B",  "Goodreads", "experiment_goodreads_llama_gcloud/results_llama3.1-8b_goodreads.json"),
    # Ministral-8B
    ("Ministral-8B",  "MovieLens", "experiment_20260217_135412/experiment_20260217_135412/results_ministral-8b_movielens.json"),
    ("Ministral-8B",  "Clothing",  "experiment_20260221_082053/experiment_20260221_082053/results_ministral-8b_amazon_clothing.json"),
    ("Ministral-8B",  "Goodreads", "experiment_goodreads_ministral_gcloud/results_ministral-8b_goodreads.json"),
    # Qwen3-8B
    ("Qwen3-8B",      "MovieLens", "experiment_20260116_122420/results_qwen3-8b_movielens.json"),
    ("Qwen3-8B",      "Clothing",  "experiment_20260120_155514/experiment_20260120_155514/results_qwen3-8b_amazon_clothing.json"),
    ("Qwen3-8B",      "Goodreads", "experiment_goodreads_qwen8/results_qwen3-8b_goodreads.json"),
    # Ministral-14B
    ("Ministral-14B", "MovieLens", "results_movielens_ministral_gcloud/results_movielens_ministral/results_ministral-14b_movielens.json"),
    ("Ministral-14B", "Clothing",  "results_clothing_goodreads_ministral_gcloud/results_all_ministral/results_ministral-14b_amazon_clothing.json"),
    ("Ministral-14B", "Goodreads", "results_clothing_goodreads_ministral_gcloud/results_all_ministral/results_ministral-14b_goodreads.json"),
    # Qwen3-14B
    ("Qwen3-14B",     "MovieLens", "experiment_20260116_165214/experiment_20260116_165214/results_qwen3-14b_movielens.json"),
    ("Qwen3-14B",     "Clothing",  "experiment_20260215_102215/experiment_20260215_102215/results_qwen3-14b_amazon_clothing.json"),
    ("Qwen3-14B",     "Goodreads", "experiment_goodreads_qwen14/results_qwen3-14b_goodreads.json"),
]


def activation_dir(json_path: Path) -> Path:
    """
    Where the .npy activation files of a run sit: next to its results JSON,
    except for the experiments whose results were copied one directory level up.
    """
    for candidate in (json_path.parent, json_path.parent.parent):
        if any(candidate.rglob('activations_*.npy')):
            return candidate
    return json_path.parent
