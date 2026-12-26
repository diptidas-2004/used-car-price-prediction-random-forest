"""Deterministic dataset generator for Used Car Price Prediction."""

from pathlib import Path
import numpy as np
import pandas as pd


BRAND_BASE_PRICE = {
    "Maruti": 7.5,
    "Tata": 8.8,
    "Hyundai": 9.8,
    "Honda": 11.2,
    "Volkswagen": 12.0,
    "Mahindra": 13.5,
    "Toyota": 16.5,
    "BMW": 42.0,
    "Mercedes": 48.0,
}

BRAND_SEGMENT = {
    "Maruti": ["Hatchback", "Sedan", "SUV"],
    "Tata": ["Hatchback", "Sedan", "SUV"],
    "Hyundai": ["Hatchback", "Sedan", "SUV"],
    "Honda": ["Hatchback", "Sedan", "SUV"],
    "Volkswagen": ["Hatchback", "Sedan", "SUV"],
    "Mahindra": ["SUV"],
    "Toyota": ["Hatchback", "Sedan", "SUV"],
    "BMW": ["Sedan", "SUV", "Luxury"],
    "Mercedes": ["Sedan", "SUV", "Luxury"],
}


def generate_used_cars_dataset(n_samples: int = 3000, seed: int = 42, reference_year: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    brands = list(BRAND_BASE_PRICE.keys())
    brand_probs = [0.22, 0.14, 0.18, 0.11, 0.06, 0.10, 0.09, 0.05, 0.05]

    brand_arr = rng.choice(brands, size=n_samples, p=brand_probs)
    segment_arr = np.array([rng.choice(BRAND_SEGMENT[b]) for b in brand_arr])
    model_year = rng.integers(2010, 2026, size=n_samples)
    car_age = reference_year - model_year

    annual_km = rng.normal(11500, 3800, size=n_samples).clip(3500, 26000)
    km_driven = np.round(car_age * annual_km + rng.integers(500, 5000, size=n_samples)).astype(int)

    fuel_type = rng.choice(["Petrol", "Diesel", "CNG", "Hybrid", "Electric"], size=n_samples, p=[0.46, 0.36, 0.08, 0.05, 0.05])
    transmission = np.where(
        np.isin(brand_arr, ["BMW", "Mercedes"]),
        "Automatic",
        rng.choice(["Manual", "Automatic"], size=n_samples, p=[0.66, 0.34]),
    )
    owner_type = np.where(
        car_age <= 3,
        rng.choice(["First", "Second"], size=n_samples, p=[0.88, 0.12]),
        rng.choice(["First", "Second", "Third"], size=n_samples, p=[0.45, 0.40, 0.15]),
    )
    seller_type = rng.choice(["Individual", "Dealer", "Trustmark Dealer"], size=n_samples, p=[0.58, 0.30, 0.12])

    seg_engine_base = np.where(
        segment_arr == "Hatchback", 1150, np.where(segment_arr == "Sedan", 1500, np.where(segment_arr == "SUV", 1950, 2400))
    )
    engine_cc = np.where(
        fuel_type == "Electric",
        0,
        (seg_engine_base + rng.normal(0, 140, size=n_samples)).clip(800, 3500).round(-1).astype(int),
    )
    max_power_bhp = np.round(
        np.where(fuel_type == "Electric", 145 + (segment_arr == "Luxury") * 110, engine_cc * 0.072)
        + np.where(np.isin(brand_arr, ["BMW", "Mercedes"]), 45.0, 0.0)
        + rng.normal(0, 10.0, size=n_samples),
        1,
    ).clip(55.0, 380.0)

    mileage_kmpl = np.round(
        np.where(
            fuel_type == "Electric",
            0.0,
            23.5
            - 0.0038 * np.maximum(engine_cc - 1000, 0)
            + np.where(fuel_type == "Diesel", 2.8, np.where(fuel_type == "CNG", 4.5, np.where(fuel_type == "Hybrid", 5.2, 0.0)))
            + rng.normal(0, 1.4, size=n_samples),
        ),
        2,
    ).clip(0.0, 33.0)
    seats = np.where(segment_arr == "SUV", rng.choice([5, 7], size=n_samples, p=[0.55, 0.45]), 5)

    base_new = np.array([BRAND_BASE_PRICE[b] for b in brand_arr])
    seg_mult = np.where(segment_arr == "Hatchback", 0.85, np.where(segment_arr == "Sedan", 1.12, np.where(segment_arr == "SUV", 1.35, 1.65)))
    fuel_mult = np.where(fuel_type == "Electric", 1.22, np.where(fuel_type == "Hybrid", 1.16, np.where(fuel_type == "Diesel", 1.07, np.where(fuel_type == "CNG", 0.94, 1.0))))
    trans_mult = np.where(transmission == "Automatic", 1.13, 1.0)
    owner_mult = np.where(owner_type == "First", 1.0, np.where(owner_type == "Second", 0.86, 0.72))
    seller_mult = np.where(seller_type == "Trustmark Dealer", 1.05, np.where(seller_type == "Dealer", 1.02, 1.0))

    depreciation = np.exp(-0.105 * car_age) * np.exp(-0.0000028 * km_driven)
    power_bonus = 0.015 * np.maximum(max_power_bhp - 90.0, 0.0)
    price_lakhs = (base_new * seg_mult * fuel_mult * trans_mult * owner_mult * seller_mult * depreciation + power_bonus * depreciation)
    price_lakhs = np.round((price_lakhs * rng.normal(1.0, 0.055, size=n_samples)).clip(1.2, 85.0), 2)

    return pd.DataFrame(
        {
            "brand": brand_arr,
            "segment": segment_arr,
            "model_year": model_year,
            "car_age": car_age,
            "km_driven": km_driven,
            "fuel_type": fuel_type,
            "transmission": transmission,
            "owner_type": owner_type,
            "seller_type": seller_type,
            "engine_cc": engine_cc,
            "max_power_bhp": max_power_bhp,
            "mileage_kmpl": mileage_kmpl,
            "seats": seats,
            "selling_price_lakhs": price_lakhs,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "used_cars.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_used_cars_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset with shape {df.shape} to {out_path}")


if __name__ == "__main__":
    main()
