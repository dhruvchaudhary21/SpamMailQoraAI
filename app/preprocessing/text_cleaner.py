
import re


def clean_text(text):

    try:
        if not isinstance(text, str):
            raise TypeError("Email text must be a string.")

        text = text.lower()

        # Remove HTML tags
        text = re.sub(r"<[^>]+>", " ", text)

        # Remove URLs
        text = re.sub(r"http\S+|www\.\S+", " ", text)

        # Remove email addresses
        text = re.sub(
            r"\b[\w.+-]+@[\w.-]+\.\w+\b",
            " ",
            text
        )

        # Remove special characters
        text = re.sub(r"[^a-z0-9\s]", " ", text)

        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)

        return text.strip()

    except Exception as error:
        raise ValueError(
            f"Text preprocessing failed: {error}"
        ) from error



import re


def clean_text(text):

    try:

        if not isinstance(text, str):

            raise TypeError(
                "Email text must be a string."
            )

        # Convert to lowercase
        text = text.lower()

        # Remove HTML comments
        text = re.sub(
            r"<!--.*?-->",
            " ",
            text,
            flags=re.DOTALL
        )

        # Remove HTML tags
        text = re.sub(
            r"<[^>]*>",
            " ",
            text
        )

        # Remove URLs
        text = re.sub(
            r"(https?://\S+|www\.\S+)",
            " ",
            text
        )

        # Remove email addresses
        text = re.sub(
            r"\b[\w.+-]+@[\w.-]+\.\w+\b",
            " ",
            text
        )

        # Remove unnecessary punctuation
        text = re.sub(
            r"[^a-z0-9\s]",
            " ",
            text
        )

        # Remove extra whitespace
        text = re.sub(
            r"\s+",
            " ",
            text
        )

        return text.strip()

    except Exception as error:

        raise ValueError(
            f"Text preprocessing failed: {error}"
        ) from error


def clean_emails(email_list):

    try:

        if not isinstance(email_list, list):

            raise TypeError(
                "Expected a list of email messages."
            )

        return [
            clean_text(email)
            for email in email_list
        ]

    except Exception as error:

        raise ValueError(
            f"Email batch cleaning failed: {error}"
        ) from error
