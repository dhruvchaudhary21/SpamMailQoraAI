
from app.ml_model.spam_classifier import train_model


def main():

    print("=" * 50)
    print("       SpamMailQora AI")
    print("       Phase 1 - Foundation")
    print("=" * 50)

    try:

        train_model()

        print("\nTraining completed successfully!")

        print(
            "\nYou can now start the API using:"
        )

        print(
            "uvicorn app.api.routes:app --reload"
        )

    except Exception as error:

        print("\nApplication error:")
        print(error)


if __name__ == "__main__":
    main()
