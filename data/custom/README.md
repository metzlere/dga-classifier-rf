# Your own data goes here

This folder is for retraining the neural model on your own network traffic. It's
gitignored (except this README), so nothing you drop here gets committed. The
whole self-serve workflow runs locally, your data never leaves your machine.

The loop: **mine candidates -> label them -> retrain -> repeat.**

## File formats

Every script accepts either format:

- **`.txt`** — one domain per line, no header.
- **`.csv`** — must have a `domain` column. May also carry `label` (1=DGA,
  0=benign) and/or `family` columns, which get read automatically.

## 1. Mine candidates from your traffic

Point `mine.py` at a dump of your domains. It scores each one with the neural
model and writes the most DGA-like ones to a CSV for you to label.

```bash
python -m scripts.mine data/custom/traffic.txt --fingerprint --top 500 \
    --out data/custom/to_label.csv
```

`--fingerprint` keeps only domains shaped like dictionary-concat DGAs (3+ real
words, high dictionary coverage) and adds `word_count` / `coverage` columns to
help you judge. Drop it to score everything.

## 2. Label them

Open `to_label.csv`. For each row, put `1` (DGA) or `0` (benign) in the `label`
column. Optionally name the family in the `family` column for your DGA rows
(otherwise they all get the name from `--family-name`, default `custom_dga`).
Delete rows you're unsure about. Save.

## 3. Retrain

```bash
# minimum: just your labeled DGA (the labeled mine CSV works directly)
python -m scripts.retrain_custom --dga data/custom/to_label.csv

# better: also hand it a sample of your real benign traffic. This is what
# calibrates false positives to YOUR network instead of public Alexa data.
python -m scripts.retrain_custom --dga data/custom/to_label.csv \
    --benign data/custom/benign.txt
```

This adds your family to the training set, retrains, and reports recall on your
family plus your benign false-positive rate. It saves to
`models/char_dga_custom.pt` and leaves the base `models/char_dga.pt` untouched.

Useful flags:
- `--replace-benign` — train against ONLY your benign, dropping the built-in
  Alexa benign. Best once you have enough of your own.
- `--epochs N` — override training length.
- `--family-name NAME` — name for DGA rows without their own family label.

## 4. Use the retrained model

```bash
python -m scripts.predict --neural --custom-model somedomain.com
python -m scripts.mine data/custom/more_traffic.txt --custom-model --fingerprint
```

Then take the new candidates, label, retrain again. Each pass, the model gets
better at your family, so mining surfaces more of it, so you label faster.

## Why this is the real fix

The base neural model is trained on public DGA families and public benign. It
can't reliably catch a family it never saw, and it can't know what's normal on
your network. No amount of feature engineering or synthetic data gets around
that. The only thing that does is your own labeled data, which is exactly what
this pipeline lets you use without sharing it.
