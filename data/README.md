# German Credit dataset

Source: https://raw.githubusercontent.com/probabl-ai/scikit-learn-central/refs/heads/main/data/use-cases/datasets/german_credit.csv

A simplified version of the classic Statlog (German Credit) dataset:
classify a loan applicant as a **good** or **bad** credit risk.

- File: `german_credit.csv`
- Rows: 1000
- Target: `target` — binary, `good` (700) / `bad` (300). Imbalanced ~70/30.

## Columns

| Column | Type | Notes |
|---|---|---|
| `checking_status` | categorical (str) | Status of existing checking account (e.g. `<0`, `0<=X<200`). |
| `credit_amount` | numeric (int) | Credit amount requested. |
| `duration` | numeric (int) | Duration of the credit in months. |
| `personal_status` | categorical (str) | Personal status & sex (e.g. `male single`). |
| `other_payment_plans` | categorical (str) | Other installment plans (e.g. `none`, `bank`). |
| `target` | categorical (str) | **Label**: `good` / `bad`. |

## Task framing

Binary classification. The positive class of interest is typically
`bad` (the costly error is approving a bad risk), so cost-sensitive
metrics matter — but the baseline starts with skore defaults.
