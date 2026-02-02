"""Small helper to verify required env vars are present.
This script intentionally does NOT print secret values.
"""
from dotenv import load_dotenv
import os


def main():
    load_dotenv()
    key_present = bool(os.getenv("GOOGLE_API_KEY"))
    if key_present:
        print("OK: GOOGLE_API_KEY is set (value hidden)")
    else:
        print("MISSING: GOOGLE_API_KEY is not set. Add it to .env or export it in your shell.")


if __name__ == "__main__":
    main()
