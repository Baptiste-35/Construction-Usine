from pathlib import Path

all_entries = []

for entry in Path("D:/.Pycharm/Construction-Usine/data/raw/SKAB").iterdir():
    all_entries.append(entry)

all_csv_paths = {}

for entry in all_entries:
    temp_paths = []
    for sub_entry in entry.iterdir():
        temp_paths.append(sub_entry)

    all_csv_paths[entry.name] = temp_paths

