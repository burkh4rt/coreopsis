#!/usr/bin/env python3

"""
load data,
select patients' first hospitalizations at age >=18,
restrict to ones >=24h that involve an ICU admission in the first 24h,
and split eICU and NU by the hospital of that first ICU stay
"""

import os
import pathlib
import shutil
import sys

import polars as pl

hm = (
    pathlib.Path("/gpfs/data" if os.uname().nodename.startswith("cri") else "/mnt")
    / "bbj-lab"
)
data_in = hm / "data" / "CLIF"
data_out = hm / "users" / "burkh4rt" / "data-raw"
vers = "2.1"

# datasets named on the command line (e.g. eicu-420-2.1-icu) are the only ones rebuilt;
# with none named, every dataset is
only, done = set(sys.argv[1:]), set()


def get_cohort(df_hosp: pl.LazyFrame, df_adt: pl.LazyFrame, h_name: str):
    return (
        df_hosp.drop("__index_level_0__", strict=False)
        .drop_nulls(subset=["patient_id", "discharge_dttm", "admission_dttm"])
        .filter(pl.col("age_at_admission") >= 18)
        .sort(pl.col("admission_dttm"))
        .group_by("patient_id")
        .first()
        .filter(
            pl.col("discharge_dttm") - pl.col("admission_dttm") >= pl.duration(days=1)
        )
        .join(
            df_adt.filter(pl.col("location_category").str.to_lowercase() == "icu")
            .group_by("hospitalization_id")
            .agg(
                pl.col("in_dttm").min().alias("first_icu_admit"),
                pl.col("hospital_id")
                .get(pl.col("in_dttm").arg_min())
                .alias("first_hosp"),
            ),
            on="hospitalization_id",
            validate="1:1",
        )
        .with_columns(
            (  # eICU's hospital ids are bare integers; NU's start with "nu_"
                pl.lit("eicu-" if h_name == "eICU" else "")
                + pl.col("first_hosp").cast(str)
            ).alias("first_hosp")
        )
        .filter(
            pl.col("first_icu_admit") <= pl.col("admission_dttm") + pl.duration(days=1)
        )
        .select("patient_id", "hospitalization_id", "first_hosp")
        .cast(str)
    )


def prep_file(f: pathlib.Path, df_cohort: pl.LazyFrame, out_dir: pathlib.Path):
    # Patient demographics also pass through to the combined processed data.
    df = (
        pl.scan_parquet(f)
        .drop("__index_level_0__", strict=False)
        .with_columns(pl.selectors.by_dtype(pl.Null).cast(pl.String))
    )
    try:  # hospitalization level
        df.cast({"hospitalization_id": str}).join(
            df_cohort.select("hospitalization_id"),
            on="hospitalization_id",
            validate="m:1",
        ).sink_parquet(out_dir / f.name)
        print(f"Processed {f.name} at hospitalization-level.")
    except pl.exceptions.ColumnNotFoundError:  # patient level
        try:
            df.cast({"patient_id": str}).join(
                df_cohort.select("patient_id"), on="patient_id", validate="m:1"
            ).sink_parquet(out_dir / f.name)
            print(f"Processed {f.name} at patient-level.")
        except pl.exceptions.ColumnNotFoundError:  # a lookup table
            # copyfile, not copy2: copying timestamps raises EPERM under /mnt/bbj-lab
            shutil.copyfile(f, out_dir / f.name)
            print(f"Copied {f.name}.")


for h in ("Amsterdam", "eICU", "MIMIC", "NU", "RUSH", "UCMC"):
    if only and h not in ("eICU", "NU") and f"{h}-{vers}-icu" not in only:
        continue
    data_h = data_in / f"{h}-{vers}-procd"
    df_cohort = (
        get_cohort(
            pl.scan_parquet(data_h / "clif_hospitalization.parquet"),
            pl.scan_parquet(data_h / "clif_adt.parquet"),
            h,
        )
        .collect()  # once, not again for every table joined to it
        .lazy()
    )
    if h in ("eICU", "NU"):  # one dataset per hospital with >=1000 patients
        h_list = sorted(
            df_cohort.group_by("first_hosp")
            .len()
            .filter(pl.col("len") >= 1000)
            .collect()
            .to_series()
            .to_list()
        )
        for hi in h_list:
            if only and f"{hi}-{vers}-icu" not in only:
                continue
            (data_out / f"{hi}-{vers}-icu").mkdir(exist_ok=True)
            for f in data_h.glob("*.parquet"):
                prep_file(
                    f,
                    df_cohort.filter(pl.col("first_hosp") == pl.lit(hi)),
                    data_out / f"{hi}-{vers}-icu",
                )
            done.add(f"{hi}-{vers}-icu")
    else:
        (data_out / f"{h}-{vers}-icu").mkdir(exist_ok=True)
        for f in data_h.glob("*.parquet"):
            prep_file(f, df_cohort, data_out / f"{h}-{vers}-icu")
        done.add(f"{h}-{vers}-icu")

if only - done:
    sys.exit(f"No such dataset: {', '.join(sorted(only - done))}")
