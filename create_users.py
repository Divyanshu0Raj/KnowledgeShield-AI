
import os
import json

from pathlib import Path
from getpass import getpass

from security import hash_password

os.umask(0o077)

path = Path(__file__).resolve().parent / "users.json"

if path.exists():
    raise SystemExit(
        "users.json already exists. "
        "Remove it intentionally to recreate users."
    )

users = {}

for role in ["employee", "hr", "admin"]:

    print(f"\nCreate {role} account")

    password = getpass("Password: ")
    confirm = getpass("Confirm password: ")

    if password != confirm:
        raise SystemExit(
            "Passwords do not match"
        )

    users[role] = {
        "role": role,
        "password_hash": hash_password(
            password
        )
    }

with path.open("x", encoding="utf-8") as file:

    json.dump(
        users,
        file,
        indent=2
    )

path.chmod(0o600)

print("\nThree demo users created successfully.")
