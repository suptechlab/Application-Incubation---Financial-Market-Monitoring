# %% Setup
import json
import os
import pandas as pd
from dateutil import parser
from datetime import timezone, timedelta


# %% Functions
def as_lima_time(x):
    if x is None:
        out = None
    else:
        y = parser.parse(x, tzinfos={'EDT': 'UTC-4', 'EST': 'UTC-5'})
        if y.tzinfo is None:
            out = y.replace(tzinfo=timezone(timedelta(hours=-5)))
        else:
            out = y.astimezone(tz=timezone(timedelta(hours=-5)))
    return out


def json_to_csv(fj):

    # Read the JSON into a list of dictionaries
    data = json.load(open(fj, encoding="utf8"))

    # Convert it to a DataFrame and expand the nested columns
    df = pd.json_normalize(data, sep="_")

    # Rename posted_at to creation_date
    if "posted_at" in df.columns:
        df.rename(columns={"posted_at": "creation_date"}, inplace=True)

    # Remove any timezone information from datetime columns
    dt_cols = ["creation_date", "metadata_snapshot_date", "metadata_repliedAt"]
    for col in dt_cols:
        if col in df.columns:
            df[col] = df[col].apply(as_lima_time).dt.tz_localize(None)

    # Write to CSV
    fc = fj.replace("json", "csv", 2)
    df.to_csv(fc, index=False)

    # Calculate a few summary statistics
    sd = {"filename": os.path.basename(fj).replace(".json", ""),
          "n_posts": len(df),
          "first_date": min(x for x in df["creation_date"] if x is not None),
          "last_date": max(x for x in df["creation_date"] if x is not None)}

    return df, sd


# %% Apply the function to all files in the json directory
directory = "json"
sl = []

for filename in os.listdir(directory):
    fj = os.path.join(directory, filename)
    if os.path.isfile(fj):
        print("Processing " + fj + "...", end=" ")
        df, sd = json_to_csv(fj)
        sl.append(sd)
        print("Done")

sdf = pd.DataFrame(sl)
sdf.to_csv("csv/stats.csv", index=False)
