from pathlib import Path

from marketpulse.ingestion.fetch_data import fetch_stock_data


def main():
    data = fetch_stock_data(ticker="MSFT", period="15y")

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "MSFT_stock_data.csv"
    data.to_csv(output_path, index=False)

    print(f"Data saved successfully: {output_path}")
    print(f"Total records: {len(data)}")


if __name__ == "__main__":
    main()