"""
ISM2411 Capstone — IT Helpdesk Analysis
Author: Sonya Thompson
Date:   Dec 2, 2026

Business Questions:
  1. [Your question 1]
  2. [Your question 2]
  3. [Your question 3]

AI Disclosure: [What, if anything, you used AI for]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# ── 1. LOAD ───────────────────────────────────────────────────
df = pd.read_csv("data/capstone_it_helpdesk.csv")
print(df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Ticket ID goes from 50001 to 54960, while total row count is 5000. This confirms that there are 40 exact duplicate rows
# Satisfaction is missing 702 rows, leaving 4,298 valid ratings.
# The median is 4.5 hours and 75% of tickets finish in 12.6 hours or less.
# The mean in 18.61 hours (4x higher than the median) and a massive SD of 282.87, which is caused by the 9999.0 place holder value.
# There are also 0.0 hour tickets 
# Billed amount has $ and , signs. df.describe() skipped it completely-- confirming it loaded as a text (object) column ad needs to be cleaned.

# --- 2. Clean ---

df.columns = df.columns.str.lower().str.replace(" ","_")
# Standarized column names

# print(df.columns.tolist())
# Reason: print columns to verify "opened_date is in the dataframe"

df = df.dropna(subset=["opened_date"])
# Reason:cannot attribute ticket volume or revenue without an opened date

df["opened_date"] = pd.to_datetime(df["opened_date"], format="mixed", errors="coerce")
# Reason: Parse opened_date — coerce bad dates ("TBD", "unknown", "pending", "00/00/0000", "2025-13-01", "2025-02-30") to NaT

df = df.dropna(subset=["opened_date"])
# Drop rows where opened_date became NaT after parsing
# Reason: invalid placeholder strings and impossible calender dates cannot be used in time-series analysis

df["billed_amount"] = df["billed_amount"].str.replace("$", "", regex=False)
df["billed_amount"] = (df["billed_amount"].str.replace(",", "", regex=False).astype(float))
# Fix billed amount: strip "$" and "," convert to float.

df = df[df["billed_amount"] >= 0]
# Exclude credits/refunds (negative billed_amount)
# Reason: question focuses on positive billed revenue and the credits are analyzed separatelt.

df = df[df["resolution_hours"] != 9999]
# remove impossible values that describe() reveals
# Reason: resolution_hours of 9999 is a placeholder someone typed, not a real resolution time

df["satisfaction"] = df["satisfaction"].fillna(df["satisfaction"].median())
# Fill missing satisfaction with median 
# Reason: perserves row count while avoiding skew

df["channel"] = df["channel"].fillna("Unknown")
# Fill missing channel values with "Unknown"
# Reason: keeps billing and ticket records intact

df["category"] = df["category"].str.strip().str.title()
df["category"] = df["category"].replace({"Netwrok": "Network", "Hard Ware": "Hardware"}) 
# Fix category types that value_counts() shows

df = df.drop_duplicates()
# Removes duplicates
print("Clean shape:", df.shape)

# Raw dataset: 5,000 rows x 9 columns (351.7 KB).
# Ticket ID spans 50001 to 54960 (4,960 unique IDs), confirming 40 exact duplicate rows.
# Missing values: Satisfaction = 702 (14.04%), Channel = 120 (2.40%), Opened Date = 27 literal nulls (0.54%) plus invalid strings/dates.
# Data types: Billed Amount and Opened Date loaded as str due to '$', ',', and mixed/invalid date formats.
# Resolution Hours is heavily right-skewed (mean = 18.61 hrs, median = 4.50 hrs, SD = 282.87) due to 9999.0 placeholders; 75% finish <= 12.60 hrs.
# Satisfaction averages 4.24/5.00 across 4,298 valid ratings.
# After cleaning (removing duplicates, bad dates, 9999 placeholders, and negative credits), clean shape is (4167, 9) — 833 rows (16.66%) removed.

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["opened_date"].dt.month
df["quarter"] = df["opened_date"].dt.quarter
# Extract month and quarter from opened_date for time-based trend analysis
# Reason" allows grouping ticket volume, revenue, and resolution times by month and quarter

df["hourly_rate"] = df["billed_amount"] / df["resolution_hours"].replace(0, pd.NA)
# Calculate effective hourly rate (billed_amount / resolution_hours)
# Reason: the dataset arealy has total billed_amount so dividing by resolution_hours shows revenue generated per hour worked (replacing 0 hours with NaN to avoid division-by-sero errors)
