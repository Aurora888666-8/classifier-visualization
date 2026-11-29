"""Run the supplied data/model pipeline, then complete tasks.py to produce figures."""
from pathlib import Path
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from tasks import (
    apply_style, make_grid,
    plot_regions, plot_probabilities, plot_boundary_3d, plot_probability_3d
)

TWO_D, PANELS, THREE_D = "2d", "panels", "3d"
MODEL_NAMES = {"logistic": "Logistic Regression", "forest": "Random Forest"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    parser.add_argument("--completed", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    apply_style()

    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(
        np.arange(len(y)), test_size=.3, stratify=y, random_state=42
    )
    scaler = StandardScaler().fit(X[train])
    xx, yy, grid = make_grid()

    todo = 0
    jobs = []
    for name, model in [
        ("logistic", LogisticRegression(max_iter=500)),
        ("forest", RandomForestClassifier(n_estimators=100, random_state=42))
    ]:
        model.fit(scaler.transform(X[train]), y[train])
        probs = model.predict_proba(scaler.transform(grid))
        region = model.classes_[probs.argmax(1)].reshape(xx.shape)
        print(name, "validation accuracy", model.score(scaler.transform(X[val]), y[val]))

        label = MODEL_NAMES[name]
        jobs.extend([
            (name + "_regions",
             lambda ax, r=region, l=label: plot_regions(
                 ax, xx, yy, r, X, y, title=f"{l}: decision regions"
             ),
             TWO_D, label),
            (name + "_probabilities",
             lambda axes, p=probs: plot_probabilities(
                 axes, xx, yy, p.reshape(*xx.shape, -1), iris.target_names
             ),
             PANELS, label)
        ])

    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    jobs.extend([
        ("boundary_3d", lambda ax: plot_boundary_3d(ax, model3, X3, y3), THREE_D, ""),
        ("probability_3d", lambda ax: plot_probability_3d(ax, model3, X3, y3), THREE_D, "")
    ])

    for name, draw, kind, label in jobs:
        if kind == PANELS:
            fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), layout="constrained")
        elif kind == THREE_D:
            fig = plt.figure(figsize=(8.2, 6.4))
            ax = fig.add_subplot(projection="3d")
        else:
            fig, ax = plt.subplots(figsize=(7.6, 5.6), layout="constrained")

        if kind == PANELS:
            fig.suptitle(f"{label}: class probabilities", fontsize=13)

        try:
            draw(ax)
            fig.savefig(args.out / (name + ".png"), dpi=180,
                        bbox_inches="tight", pad_inches=0.12)
            print("SAVED", name)
        except NotImplementedError as exc:
            todo += 1
            print("TODO", name, exc)
        finally:
            plt.close(fig)

    print("Unfinished plotting calls:", todo)
    raise SystemExit(1 if args.completed and todo else 0)


if __name__ == "__main__":
    main()
