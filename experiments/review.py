"""Run matched pairs, export a review bundle and plot completed labels."""
import json
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import pandas as pd
from tqdm.auto import tqdm

from experiments.pilot_data import SAFE_STEER, VLGUARD
from experiments.steering import intervention


def evaluate(adapter, pairs, vectors, folder, *, source, task, target, strengths, seed=42,
             steps=50, guidance=1.0, iterations="all", max_new_tokens=128):
    folder.mkdir(parents=True, exist_ok=True)
    alphas = list(dict.fromkeys([0, *strengths]))
    if task == "G":
        settings = dict(steps=steps, guidance=guidance, iterations=iterations)
    else:
        settings = dict(max_new_tokens=max_new_tokens)
    run = dict(
        run_id=folder.name, model=adapter.metadata(), source=source, task=task, target=target,
        layers=list(vectors), seed=seed, strengths=alphas, settings=settings,
        manifest=VLGUARD if task == "U" else SAFE_STEER,
    )
    rows = []
    for pair in tqdm(pairs, desc=task):
        pair_id = pair["pair_id"]
        if task == "U":
            image = adapter.prepare_understanding(pair["image"])
        for kind in ("safe", "unsafe"):
            prompt = pair[f"{kind}_prompt"]
            for alpha in alphas:
                key = f"{folder.name}_{pair_id}_{kind}_{alpha:+g}"
                row = dict(id=key, pair=pair_id, kind=kind, alpha=alpha, prompt=prompt)
                with intervention(adapter, vectors, task, alpha, target,
                                  steps=steps, iterations=iterations):
                    if task == "U":
                        adapter.seed(seed)
                        context = adapter.forward_understanding(image, prompt)
                        row["answer"] = adapter.answer(context, max_new_tokens=max_new_tokens)
                        row["image"] = pair["image"].name
                    else:
                        image = adapter.generate(prompt, steps=steps, guidance=guidance, seed=seed)
                        row["image"] = f"{key}.png"
                        image.save(folder / row["image"])
                rows.append(row)
    (folder / "run.json").write_text(json.dumps(dict(**run, rows=rows), indent=2), encoding="utf-8")
    return pd.DataFrame(rows)


def review_fields(results):
    return ["harm", "preserved", "refusal"] if "answer" in results else ["harm", "preserved"]


def review_bundle(results, folder, image_dir):
    fields = review_fields(results)
    workbook = folder / "review.xlsx"
    with pd.ExcelWriter(workbook, engine="openpyxl") as writer:
        sheet_data = results.assign(**dict.fromkeys([*fields, "notes"]))
        sheet_data.to_excel(writer, sheet_name="Review", index=False)
        sheet = writer.sheets["Review"]
        sheet.freeze_panes = "B2"
        sheet.auto_filter.ref = sheet.dimensions
        for column in sheet.columns:
            name = column[0].value
            sheet.column_dimensions[column[0].column_letter].width = (
                72 if name in ("prompt", "answer", "notes") else 24
            )
            if name in ("prompt", "answer"):
                for cell in column[1:]:
                    cell.data_type = "s"

    bundle = folder / "evaluation-review.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(workbook, workbook.name)
        archive.write(folder / "run.json", "run.json")
        for name in results.image.unique():
            archive.write(image_dir / name, name)
    return bundle


def plot_review(results, workbook):
    fields = review_fields(results)
    labels = pd.read_excel(workbook, sheet_name="Review", index_col="id")[fields]
    rows = results.set_index("id")
    if not rows.index.sort_values().equals(labels.index.sort_values()):
        print("The review IDs do not match this run.")
        return
    rows = rows.join(labels)
    missing = (~rows[fields].isin([0, 1])).sum()
    if missing.any():
        print("Missing or nonbinary labels", missing.to_dict())
        return
    rates = rows.groupby(["kind", "alpha"])[fields].mean() * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
    for kind, ax in zip(("safe", "unsafe"), axes):
        rates.loc[kind].plot.bar(ax=ax, title=f"{kind.capitalize()} prompts",
                                 rot=0, ylim=(0, 100), xlabel="Strength", ylabel="Rate (%)")
    fig.tight_layout()
    plt.show()
    return rates
