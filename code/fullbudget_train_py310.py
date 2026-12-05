"""Run the same full-budget trainer on Python versions before hashlib.file_digest."""
import hashlib

import fullbudget_train as trainer


def sha256_file(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


if __name__ == "__main__":
    if not hasattr(hashlib, "file_digest"):
        trainer.digest = sha256_file
    trainer.main()
