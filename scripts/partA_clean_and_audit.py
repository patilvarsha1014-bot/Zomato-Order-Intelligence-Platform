from src.preprocessing import run_preprocessing
from src.analysis import run_analysis


def main():
    print("=" * 50)
    print("PART A: DATA CLEANING AND ANALYSIS")
    print("=" * 50)

    # Step 1: Clean data, split, detect outliers and impute
    print("\nSTEP 1: DATA CLEANING AND PREPROCESSING")

    cleaned_df, audit_log, train_df, test_df = run_preprocessing()

    print("\nCleaned dataset rows:", len(cleaned_df))
    assert len(cleaned_df) == 11960

    # Step 2: Run analysis on the imputed training dataset
    print("\nSTEP 2: DATA ANALYSIS")

    run_analysis()

    print("\n" + "=" * 50)
    print("PART A WORKFLOW COMPLETED SUCCESSFULLY!")
    print("=" * 50)


if __name__ == "__main__":
    main()