import argparse
import os
import pandas as pd


def main(skip_download: bool = False):
    import data_loader
    from features import build_features
    from model import train_outcome_model, PoissonScoreModel

    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    if skip_download and os.path.exists("data/full_clean.csv"):
        print("Skipping download — loading existing data/full_clean.csv")
        data = pd.read_csv("data/full_clean.csv", parse_dates=["Date"])
    else:
        print("="*50)
        print("STEP 1: Downloading match data")
        print("="*50)
        raw = data_loader.download_all()
        data = data_loader.load_and_clean(raw)
        data.to_csv("data/full_clean.csv", index=False)

    print("\n" + "="*50)
    print("STEP 2: Engineering features")
    print("="*50)
    data = build_features(data)
    data.to_csv("data/full_features.csv", index=False)

    print("\n" + "="*50)
    print("STEP 3: Training model")
    print("="*50)
    pipeline, train_acc, test_acc, _, _ = train_outcome_model(data)

    print("\n" + "="*50)
    print("STEP 4: Poisson model")
    print("="*50)
    poisson = PoissonScoreModel()
    poisson.fit(data)
    poisson.save()

    print("\nTraining complete!")
    print(f"Train accuracy: {train_acc*100:.1f}%")
    print(f"Test accuracy: {test_acc*100:.1f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    main(skip_download=args.skip_download)
