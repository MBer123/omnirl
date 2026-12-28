import csv
import os


class _CSVStream:
    """
    Simple append CSV stream.

    Args:
        path: File path of the CSV file to write.
    """

    def __init__(self, path: str):
        self.writer = None
        fieldnames = None
        if os.path.exists(path) and os.path.getsize(path):
            with open(path, "r", newline="", encoding="utf-8") as f:
                fieldnames = csv.DictReader(f).fieldnames

        self.f = open(path, "a", newline="", encoding="utf-8")
        if fieldnames:
            self.writer = csv.DictWriter(self.f, fieldnames, extrasaction="ignore")

    def write(self, row):
        """Write one row of metrics into the CSV file."""
        if not row:
            return

        if self.writer is None:
            self.writer = csv.DictWriter(self.f, list(row), extrasaction="ignore")
            self.writer.writeheader()

        self.writer.writerow(row)
        self.f.flush()

    def close(self):
        """Close the underlying CSV file stream."""
        self.f.close()


class FileWriter:
    """
    Metrics CSV writer.

    Args:
        ckpt_dir: Directory used to save metric CSV files.
        log_name: File name of the metrics CSV.
    """

    def __init__(self, ckpt_dir: str, log_name: str = "log.csv"):
        os.makedirs(ckpt_dir, exist_ok=True)
        self.log_stream = _CSVStream(os.path.join(ckpt_dir, log_name))

    def write(self, row):
        """Write one row of metrics into csv."""
        self.log_stream.write(row)

    def close(self):
        """Close csv file streams."""
        self.log_stream.close()
