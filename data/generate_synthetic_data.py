"""Synthetic loan data generator.

This script generates a synthetic dataset of consumer loans for credit risk modelling.  It
creates features commonly used in Probability of Default (PD) models—credit score, annual
income, debt-to-income ratio, loan term—and a binary default outcome.  The relationships
between features and default are loosely based on typical patterns observed in Canadian
lending: higher credit scores and lower debt-to-income ratios reduce default risk.

Running this script will produce a CSV file called ``loan_data.csv`` in the same
directory.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path


def generate_synthetic_data(n_samples: int = 10_000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic credit risk dataset.

    Parameters
    ----------
    n_samples: int
        Number of samples (rows) to generate.
    random_state: int
        Seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the synthetic features and default indicator.
    """
    rng = np.random.default_rng(random_state)

    # Credit score: Normally distributed around 650 with std 70, clipped to [300, 900]
    credit_score = np.clip(rng.normal(loc=650, scale=70, size=n_samples), 300, 900)

    # Annual income: log-normal distribution with median ~60k CAD
    annual_income = np.exp(rng.normal(loc=np.log(60_000), scale=0.5, size=n_samples))
    annual_income = np.clip(annual_income, 15_000, 300_000)

    # Debt-to-income ratio: beta distribution scaled to 0–1
    dti = rng.beta(a=2, b=5, size=n_samples)

    # Loan term in years: categorical distribution over {1, 2, 3, 4, 5}
    loan_term = rng.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.3, 0.3, 0.2, 0.1])

    # Define a latent score combining features
    # Higher credit score reduces risk; higher dti increases risk; income and shorter term reduce risk
    latent_score = (
        -0.005 * (credit_score - 650)
        + 2.0 * (dti - 0.3)
        - 0.000005 * (annual_income - 60_000)
        + 0.05 * (loan_term - 3)
    )

    # Transform latent score to probability via logistic function
    pd_probs = 1 / (1 + np.exp(-latent_score))

    # Generate binary default indicator
    default = rng.binomial(n=1, p=pd_probs)

    data = pd.DataFrame({
        "credit_score": credit_score,
        "annual_income": annual_income,
        "debt_to_income": dti,
        "loan_term": loan_term,
        "default": default,
    })

    return data


def main():
    """Generate dataset and save to CSV."""
    df = generate_synthetic_data()
    out_path = Path(__file__).resolve().parent / "loan_data.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved synthetic data to {out_path}")


if __name__ == "__main__":
    main()