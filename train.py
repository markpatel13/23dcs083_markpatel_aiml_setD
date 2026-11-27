"""Train, evaluate, and serialize the SMS spam classifier."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from joblib import dump
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT / "dataset_1" / "SMSSpamCollection"
MODEL_PATH = ROOT / "artifacts" / "model.joblib"
FIGURES_DIR = ROOT / "figures"
REPORTS_DIR = ROOT / "reports"
LABEL_TO_ID = {"ham": 0, "spam": 1}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
RANDOM_STATE = 42


def load_records(dataset_path: Path) -> list[tuple[str, str]]:
    """Read label<TAB>message rows without interpreting quotes in message text."""
    records: list[tuple[str, str]] = []
    with dataset_path.open(encoding="utf-8-sig") as dataset_file:
        for line_number, raw_line in enumerate(dataset_file, start=1):
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            label, separator, message = line.partition("\t")
            if not separator:
                raise ValueError(f"Missing tab separator on line {line_number}.")
            if label not in LABEL_TO_ID:
                raise ValueError(
                    f"Unexpected label {label!r} on line {line_number}; "
                    f"expected one of {sorted(LABEL_TO_ID)}."
                )
            records.append((label, message))
    if not records:
        raise ValueError(f"No labeled messages found in {dataset_path}.")
    return records


def prepare_records(
    records: list[tuple[str, str]],
) -> tuple[list[tuple[str, int]], dict[str, Any]]:
    """Drop empty messages and collapse exact duplicate texts before splitting."""
    empty_count = sum(not text.strip() for _, text in records)
    nonempty_records = [(label, text) for label, text in records if text.strip()]

    labels_by_text: dict[str, list[str]] = defaultdict(list)
    for label, text in nonempty_records:
        labels_by_text[text].append(label)

    same_label_duplicate_groups = 0
    conflicting_duplicate_groups = 0
    clean_records: list[tuple[str, int]] = []
    for text, labels in labels_by_text.items():
        distinct_labels = set(labels)
        if len(labels) > 1 and len(distinct_labels) == 1:
            same_label_duplicate_groups += 1
        if len(distinct_labels) > 1:
            conflicting_duplicate_groups += 1
            continue
        clean_records.append((text, LABEL_TO_ID[labels[0]]))

    raw_label_counts = {
        label: sum(record_label == label for record_label, _ in records)
        for label in LABEL_TO_ID
    }
    clean_label_counts = {
        "ham": sum(label_id == LABEL_TO_ID["ham"] for _, label_id in clean_records),
        "spam": sum(label_id == LABEL_TO_ID["spam"] for _, label_id in clean_records),
    }

    def class_balance(counts: dict[str, int]) -> dict[str, float | bool | None]:
        total = sum(counts.values())
        minority_count = min(counts.values())
        majority_count = max(counts.values())
        return {
            "ham_percent": 100 * counts["ham"] / total,
            "spam_percent": 100 * counts["spam"] / total,
            "majority_to_minority_ratio": (
                majority_count / minority_count if minority_count else None
            ),
            "balanced": counts["ham"] == counts["spam"],
        }

    audit = {
        "records_loaded": len(records),
        "label_mapping": LABEL_TO_ID,
        "raw_label_counts": raw_label_counts,
        "raw_class_balance": class_balance(raw_label_counts),
        "empty_messages_dropped": empty_count,
        "nonempty_records": len(nonempty_records),
        "unique_nonempty_texts": len(labels_by_text),
        "duplicate_records_removed": len(nonempty_records) - len(labels_by_text),
        "same_label_duplicate_groups": same_label_duplicate_groups,
        "conflicting_duplicate_text_groups_dropped": conflicting_duplicate_groups,
        "clean_records": len(clean_records),
        "clean_label_counts": clean_label_counts,
        "clean_class_balance": class_balance(clean_label_counts),
        "duplicate_policy": (
            "Remove whitespace-only messages. Before splitting, collapse "
            "case-sensitive exact duplicate texts with a single label to one "
            "record; discard any text whose duplicate records have conflicting "
            "labels. No text can occur in both train and test."
        ),
    }
    if not clean_records:
        raise ValueError("No usable messages remain after data quality handling.")
    if min(audit["clean_label_counts"].values()) < 5:
        raise ValueError("Each class needs at least five records for 5-fold CV.")
    return clean_records, audit


def save_eda(
    records: list[tuple[str, str]],
    figures_dir: Path,
) -> dict[str, Any]:
    """Save class-balance and message-length plots and class-wise summaries."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    labels = [label for label, _ in records]
    lengths = np.asarray([len(text) for _, text in records], dtype=int)
    ham_lengths = np.asarray(
        [len(text) for label, text in records if label == "ham"], dtype=int
    )
    spam_lengths = np.asarray(
        [len(text) for label, text in records if label == "spam"], dtype=int
    )
    counts = {label: labels.count(label) for label in LABEL_TO_ID}

    fig, axis = plt.subplots(figsize=(6, 4))
    bars = axis.bar(
        ["Ham", "Spam"],
        [counts["ham"], counts["spam"]],
        color=["#4C78A8", "#F58518"],
    )
    axis.set(title="SMS class balance", ylabel="Number of messages")
    axis.bar_label(bars, padding=3)
    fig.tight_layout()
    fig.savefig(figures_dir / "class_balance.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(ham_lengths, bins=35, alpha=0.65, label="Ham", color="#4C78A8")
    axis.hist(spam_lengths, bins=35, alpha=0.65, label="Spam", color="#F58518")
    axis.set(
        title="SMS message-length distributions",
        xlabel="Message length (characters)",
        ylabel="Number of messages",
    )
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "message_lengths.png", dpi=160)
    plt.close(fig)

    return {
        "class_counts": counts,
        "message_length_characters": {
            "overall": {
                "mean": float(np.mean(lengths)),
                "median": float(np.median(lengths)),
            },
            "ham": {
                "mean": float(np.mean(ham_lengths)),
                "median": float(np.median(ham_lengths)),
            },
            "spam": {
                "mean": float(np.mean(spam_lengths)),
                "median": float(np.median(spam_lengths)),
            },
        },
    }


def build_pipeline(classifier: Any) -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
            ("classifier", classifier),
        ]
    )


def build_models() -> dict[str, Any]:
    return {
        "Dummy (most frequent)": DummyClassifier(strategy="most_frequent"),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    }


def mask_sensitive_substrings(text: str) -> str:
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b",
        "[EMAIL]",
        text,
    )
    text = re.sub(
        r"https?://\S+|www\.\S+|\b(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/[^\s]*)?",
        "[URL]",
        text,
        flags=re.IGNORECASE,
    )

    def mask_long_number(match: re.Match[str]) -> str:
        digit_count = sum(character.isdigit() for character in match.group())
        return "[NUMBER]" if digit_count >= 4 else match.group()

    return re.sub(
        r"(?<!\w)\+?\d(?:[\d\s().-]*\d)?(?!\d)",
        mask_long_number,
        text,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to the tab-delimited label/message dataset.",
    )
    args = parser.parse_args()

    records = load_records(args.dataset)
    eda = save_eda(records, FIGURES_DIR)
    clean_records, audit = prepare_records(records)
    audit["exploratory_data_analysis"] = eda
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORTS_DIR / "data_audit.json").open("w", encoding="utf-8") as report:
        json.dump(audit, report, indent=2)

    texts = [text for text, _ in clean_records]
    targets = np.asarray([label_id for _, label_id in clean_records], dtype=int)
    x_train, x_test, y_train, y_test = train_test_split(
        texts,
        targets,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=targets,
    )
    if set(x_train).intersection(x_test):
        raise RuntimeError("Exact duplicate texts were found across train and test.")

    scoring = {
        "accuracy": "accuracy",
        "spam_precision": make_scorer(
            precision_score, pos_label=LABEL_TO_ID["spam"], zero_division=0
        ),
        "spam_recall": make_scorer(
            recall_score, pos_label=LABEL_TO_ID["spam"], zero_division=0
        ),
        "spam_f1": make_scorer(
            f1_score, pos_label=LABEL_TO_ID["spam"], zero_division=0
        ),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = build_models()
    cv_results: dict[str, dict[str, float]] = {}
    for model_name, classifier in models.items():
        scores = cross_validate(
            build_pipeline(classifier),
            x_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
        )
        cv_results[model_name] = {
            metric: float(np.mean(scores[f"test_{metric}"]))
            for metric in scoring
        }
        cv_results[model_name].update(
            {
                f"{metric}_std": float(np.std(scores[f"test_{metric}"], ddof=1))
                for metric in scoring
            }
        )

    selected_name = max(
        cv_results,
        key=lambda name: (
            cv_results[name]["spam_f1"],
            cv_results[name]["spam_recall"],
            cv_results[name]["spam_precision"],
        ),
    )
    selected_classifier = models[selected_name]
    evaluation_pipeline = build_pipeline(clone(selected_classifier))
    evaluation_pipeline.fit(x_train, y_train)
    predictions = evaluation_pipeline.predict(x_test)
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[LABEL_TO_ID["ham"], LABEL_TO_ID["spam"]],
    )
    final_metrics = {
        "selected_model": selected_name,
        "selection_rule": (
            "Highest mean 5-fold spam F1 on the training partition; ties are "
            "broken by spam recall, then spam precision."
        ),
        "train_set_size": len(y_train),
        "test_set_size": len(y_test),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "spam_precision": float(
            precision_score(
                y_test, predictions, pos_label=LABEL_TO_ID["spam"], zero_division=0
            )
        ),
        "spam_recall": float(
            recall_score(
                y_test, predictions, pos_label=LABEL_TO_ID["spam"], zero_division=0
            )
        ),
        "spam_f1": float(
            f1_score(
                y_test, predictions, pos_label=LABEL_TO_ID["spam"], zero_division=0
            )
        ),
        "confusion_matrix": {
            "rows_true_ham_spam_columns_predicted_ham_spam": matrix.tolist(),
            "true_ham_predicted_ham": int(matrix[0, 0]),
            "false_positives_ham_blocked": int(matrix[0, 1]),
            "false_negatives_spam_allowed": int(matrix[1, 0]),
            "true_spam_predicted_spam": int(matrix[1, 1]),
        },
    }

    with (REPORTS_DIR / "cv_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as metrics_file:
        fieldnames = ["model"] + list(next(iter(cv_results.values())).keys())
        writer = csv.DictWriter(metrics_file, fieldnames=fieldnames)
        writer.writeheader()
        for model_name, values in cv_results.items():
            writer.writerow({"model": model_name, **values})

    with (REPORTS_DIR / "evaluation.json").open("w", encoding="utf-8") as report:
        json.dump(
            {"cross_validation": cv_results, "holdout_evaluation": final_metrics},
            report,
            indent=2,
        )

    error_lines = [
        "# Misclassified test messages",
        "",
        "Examples are from the held-out test set. URLs, email addresses, and "
        "phone-like or long numeric substrings are masked.",
        "",
    ]
    errors_written = 0
    for true_id, predicted_id, text in zip(y_test, predictions, x_test):
        if true_id == predicted_id:
            continue
        error_lines.extend(
            [
                f"- **Actual:** {ID_TO_LABEL[int(true_id)]}; "
                f"**predicted:** {ID_TO_LABEL[int(predicted_id)]} — "
                f"{mask_sensitive_substrings(text)}",
            ]
        )
        errors_written += 1
        if errors_written == 5:
            break
    if errors_written == 0:
        error_lines.append("No misclassified messages in the held-out test set.")
    (REPORTS_DIR / "error_examples.md").write_text(
        "\n".join(error_lines) + "\n", encoding="utf-8"
    )

    # Keep the held-out test partition out of every model-fitting step.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    dump(evaluation_pipeline, MODEL_PATH)

    print(f"Dataset rows: {len(records)}")
    print(f"Usable unique messages: {len(clean_records)}")
    print(f"Empty messages dropped: {audit['empty_messages_dropped']}")
    print(f"Duplicate records removed: {audit['duplicate_records_removed']}")
    print(
        "Class balance after deduplication: "
        f"ham={audit['clean_label_counts']['ham']} "
        f"({audit['clean_class_balance']['ham_percent']:.1f}%), "
        f"spam={audit['clean_label_counts']['spam']} "
        f"({audit['clean_class_balance']['spam_percent']:.1f}%)"
    )
    print("\nClass-wise message length (characters):")
    for label in ("ham", "spam"):
        stats = eda["message_length_characters"][label]
        print(f"  {label}: mean={stats['mean']:.2f}, median={stats['median']:.2f}")
    print("\n5-fold CV:")
    for model_name, values in cv_results.items():
        print(
            f"  {model_name}: spam precision={values['spam_precision']:.3f}, "
            f"recall={values['spam_recall']:.3f}, f1={values['spam_f1']:.3f}"
        )
    print(f"\nSelected model: {selected_name}")
    print(
        "Holdout: "
        f"accuracy={final_metrics['accuracy']:.3f}, "
        f"spam precision={final_metrics['spam_precision']:.3f}, "
        f"spam recall={final_metrics['spam_recall']:.3f}, "
        f"spam F1={final_metrics['spam_f1']:.3f}"
    )
    print("Confusion matrix (rows=true ham, spam; columns=predicted ham, spam):")
    print(matrix)
    print(f"Saved training-partition pipeline: {MODEL_PATH}")
    print(f"Saved plots and reports: {FIGURES_DIR} and {REPORTS_DIR}")


if __name__ == "__main__":
    main()
