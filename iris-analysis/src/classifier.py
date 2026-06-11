"""
classifier.py
-------------
Simple rule-based classifier for the Iris dataset.
Mimics the first two splits of a Decision Tree.
"""

import pandas as pd


def rule_based_classifier(petal_length, petal_width):
    """
    Predict iris species using hand-crafted decision rules.

    Rules derived by inspecting feature distributions:
      - Setosa:     petal_length < 2.5
      - Versicolor: petal_length < 4.9  OR  petal_width < 1.7
      - Virginica:  everything else
    """
    if petal_length < 2.5:
        return "Iris-setosa"
    elif petal_length < 4.9 or petal_width < 1.7:
        return "Iris-versicolor"
    else:
        return "Iris-virginica"


def evaluate(df):
    """Run classifier on full dataset and report accuracy."""
    predictions = df.apply(
        lambda row: rule_based_classifier(row["petal_length"], row["petal_width"]),
        axis=1
    )

    correct = (predictions == df["species"]).sum()
    total   = len(df)
    accuracy = correct / total * 100

    print("=" * 40)
    print("CLASSIFIER EVALUATION")
    print("=" * 40)
    print(f"Correct predictions : {correct} / {total}")
    print(f"Accuracy            : {accuracy:.1f}%")

    # per-class breakdown
    df = df.copy()
    df["predicted"] = predictions
    df["correct"]   = predictions == df["species"]

    print("\nPer-class accuracy:")
    for sp in df["species"].unique():
        sub = df[df["species"] == sp]
        acc = sub["correct"].sum() / len(sub) * 100
        print(f"  {sp:<22} {acc:.0f}%")

    return accuracy


def predict_single(sepal_length, sepal_width, petal_length, petal_width):
    """Convenience wrapper to predict one flower."""
    result = rule_based_classifier(petal_length, petal_width)
    print(f"\nInput  : sl={sepal_length}, sw={sepal_width}, pl={petal_length}, pw={petal_width}")
    print(f"Prediction → {result}")
    return result


if __name__ == "__main__":
    # load data
    df = pd.read_csv("data/iris.csv",
                     names=["sepal_length","sepal_width","petal_length","petal_width","species"])
    evaluate(df)

    # example single predictions
    predict_single(5.1, 3.5, 1.4, 0.2)   # expected: setosa
    predict_single(6.0, 2.9, 4.5, 1.5)   # expected: versicolor
    predict_single(6.5, 3.0, 5.8, 2.2)   # expected: virginica
