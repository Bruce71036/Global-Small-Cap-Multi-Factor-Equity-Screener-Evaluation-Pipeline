from .ingest import ingest
from .clean import clean
from .score import score
from .evaluate import log_and_evaluate


def main() -> None:
    raw_df = ingest()
    clean_df, rejected_df = clean(raw_df)

    if clean_df.empty:
        print("No companies passed the screening filters.")
    else:
        top_picks = score(clean_df, top_n=10)
        print("Top 10 picks:")
        print(top_picks[["ticker", "composite_score", "close_price", "currency"]].to_string(index=False))
        log_and_evaluate(top_picks)

    print(f"Rejected: {len(rejected_df)}")


if __name__ == "__main__":
    main()
