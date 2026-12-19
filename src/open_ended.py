
import os
import json
import re
from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd



#CUSTOMER SEGMENTATION

#Load model predictions
df = pd.read_csv("results/submission_full.csv")

#Define segmentation thresholds
with open("models/threshold.json", encoding="utf-8") as f:
    probability_threshold = float(json.load(f)["threshold"])

spending_threshold = df["spend_if_returns"].median()

#Assign segments
conditions = [
    (df["repeat_probability"] >= probability_threshold)
    & (df["spend_if_returns"] >= spending_threshold),

    (df["repeat_probability"] >= probability_threshold)
    & (df["spend_if_returns"] < spending_threshold),

    (df["repeat_probability"] < probability_threshold)
    & (df["spend_if_returns"] >= spending_threshold),

    (df["repeat_probability"] < probability_threshold)
    & (df["spend_if_returns"] < spending_threshold),
]

segments = [
    "High Value",
    "Growth Potential",
    "At Risk",
    "Low Priority",
]

df["segment"] = np.select(
    conditions,
    segments,
    default="Unknown",
)

#Segment summary
summary = (
    df.groupby("segment")
    .agg(
        n_purchases=("ID", "count"),
        avg_return_probability=("repeat_probability", "mean"),
        avg_spend_if_returns=("spend_if_returns", "mean"),
        avg_expected_spend=("expected_spend", "mean"),
    )
    .reindex(segments)
)

summary["percentage"] = (
    summary["n_purchases"] / len(df) * 100
)

summary = summary.round(2)

print("\n========== CUSTOMER SEGMENTATION ==========")
print(f"Total purchase occasions: {len(df)}")
print(f"Probability threshold: {probability_threshold:.2f}")
print(f"Spending threshold: EUR {spending_threshold:.2f}")
print("\n", summary.to_string())

#Save results
os.makedirs("results/open_ended", exist_ok=True)

df.to_csv(
    "results/open_ended/customer_segments.csv",
    index=False,
)

summary.to_csv(
    "results/open_ended/segment_summary.csv",
)

#Segmentation scatter plot
fig, ax = plt.subplots(figsize=(11, 7))

colors = {
    "High Value": "tab:blue",
    "Growth Potential": "tab:orange",
    "At Risk": "tab:green",
    "Low Priority": "tab:red",
}

for segment in segments:
    subset = df[df["segment"] == segment]
    n = len(subset)
    percentage = n / len(df) * 100

    ax.scatter(
        subset["repeat_probability"],
        subset["spend_if_returns"],
        label=f"{segment} ({n}; {percentage:.1f}%)",
        color=colors[segment],
        alpha=0.5,
        s=22,
    )

ax.axvline(
    probability_threshold,
    linestyle="--",
    color="gray",
)

ax.axhline(
    spending_threshold,
    linestyle="--",
    color="gray",
)

ax.set_xlabel("Predicted Repeat Purchase Probability")
ax.set_ylabel("Predicted Spending if Returning (EUR)")
ax.set_title("Purchase Occasion Segmentation")

ax.text(
    probability_threshold + 0.01,
    0.98,
    f"Probability threshold = {probability_threshold:.2f}",
    transform=ax.get_xaxis_transform(),
    fontsize=9,
    va="top",
)

ax.text(
    0.98,
    spending_threshold + 80,
    f"Spending threshold = EUR {spending_threshold:,.0f}",
    transform=ax.get_yaxis_transform(),
    fontsize=9,
    ha="right",
)

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    borderaxespad=0,
    title="Customer Segments",
)
ax.grid(alpha=0.15)

plt.tight_layout()
plt.savefig(
    "results/open_ended/customer_segmentation.png",
    dpi=300,
)
plt.close()

print("\nSegmentation completed.")
print("Note: Results refer to purchase occasions, not unique customers.")


#MODEL RELIABILITY BY CUSTOMER TYPE

#Find the latest report for each model
def latest_report(task):
    files = glob(f"results/run_{task}_*.txt")

    if not files:
        raise FileNotFoundError(
            f"No report found for {task} in results/"
        )

    return max(files, key=os.path.getmtime)


#Extract out-of-fold metrics by customer type
def read_group_metrics(task):
    path = latest_report(task)

    with open(path, encoding="utf-8") as f:
        report = f.read()

    heading = (
        "Performance by is_first_purchase "
        "(development set, out-of-fold)"
    )

    if heading not in report:
        raise ValueError(
            f"Customer-type metrics not found in {path}"
        )

    section = report.rsplit(heading, 1)[-1]

    metric_name = "AUC" if task == "classification" else "RMSE"
    rows = []

    for line in section.splitlines():
        if rows and not line.strip():
            break

        match = re.match(r"\s*([01])\s+n=(\d+)", line)

        if not match:
            continue

        group = int(match.group(1))
        n = int(match.group(2))

        metric_match = re.search(
            rf"{metric_name}=([\d.]+)",
            line,
        )

        if not metric_match:
            continue

        row = {
            "customer_type": (
                "First Purchase" if group == 1
                else "Returning Customer"
            ),
            "n": n,
            "metric": float(metric_match.group(1)),
        }

        if task == "regression":
            mae_match = re.search(r"MAE=([\d.]+)", line)
            spend_match = re.search(r"mean spend=([\d.]+)", line)

            if not mae_match or not spend_match:
                raise ValueError(
                    f"Missing regression metrics in {path}"
                )

            row["MAE"] = float(mae_match.group(1))
            row["mean_spend"] = float(spend_match.group(1))

        rows.append(row)

    if len(rows) != 2:
        raise ValueError(
            f"Could not read both customer groups from {path}"
        )

    print(f"\nSource report: {path}")
    return pd.DataFrame(rows)



#Classification reliability
classification = read_group_metrics("classification")

print("\n========== CLASSIFICATION RELIABILITY ==========")
print(classification.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    classification["customer_type"],
    classification["metric"],
    color=["steelblue", "orange"],
)

ax.set_ylabel("ROC AUC")
ax.set_title("Classification Performance by Customer Type")
ax.set_ylim(0, 1)

for bar, value in zip(bars, classification["metric"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.02,
        f"{value:.3f}",
        ha="center",
    )

plt.tight_layout()
plt.savefig(
    "results/open_ended/classification_by_customer_type.png",
    dpi=300,
)
plt.close()

classification.to_csv(
    "results/open_ended/classification_reliability.csv",
    index=False,
)


#Regression reliability
regression = read_group_metrics("regression")

print("\n========== REGRESSION RELIABILITY ==========")
print(regression.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 5))

bars = ax.bar(
    regression["customer_type"],
    regression["metric"],
    color=["steelblue", "orange"],
)

ax.set_ylabel("RMSE (EUR)")
ax.set_title("Regression Performance by Customer Type")

ax.set_ylim(
    0,
    regression["metric"].max() * 1.2,
)

for bar, value in zip(bars, regression["metric"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:,.0f}",
        ha="center",
        va="bottom",
    )

plt.tight_layout()
plt.savefig(
    "results/open_ended/regression_by_customer_type.png",
    dpi=300,
)
plt.close()

regression.to_csv(
    "results/open_ended/regression_reliability.csv",
    index=False,
)

print("\n========== OPEN-ENDED COMPLETED ==========")
print("All results saved to results/open_ended/")