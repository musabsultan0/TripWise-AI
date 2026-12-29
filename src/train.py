import argparse
from .model import train_and_save

def main():
    parser = argparse.ArgumentParser(description="Train TripWise AI multi-output ANN.")
    parser.add_argument("--epochs", type=int, default=45)
    args = parser.parse_args()
    _, _, metadata = train_and_save(epochs=args.epochs)
    print("TripWise ANN training completed.")
    print(metadata)

if __name__ == "__main__":
    main()
