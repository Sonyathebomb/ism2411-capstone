"""
ISM2411 Capstone — IT Helpdesk Analysis
Author: Sonya Thompson
Date:   Dec 2, 2026

Business Questions:
  1. Which IT support categories generate the most biled revenue, and is that revenue driven by ticket volume or average revenue per ticket?
  2. How do resolution hours and customer satisfaction vary by category and priority level, and do longer resolution times lower satisfaction?
  3. How do ticket demand and billed revenue differ across client sizes (Small, Medium, Enterprise) and quarters in 2025?

AI Disclosure: Help with identifying how to fix errors and formating code (which code would be best to use).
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

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
# Print summary statistics for all numeric columns in the cleaned dataset
# Calculates count, mean, std, min, quartiles, and max for ticked_id, resolution_hours, billed_amount, and satisfaction
# Reason: verifies that cleaning removed extreme outliers and converted billed_amount to a usable numeric type 

print("\nBilled revenue by category:")
print(df.groupby("category")["billed_amount"].sum().sort_values(ascending=False))
# Aggregate total billed revenue by IT support category from highest to lowest
# Groups the 4,167 clean tickets by category, sums billed_amount for eahc group, and sorts in descending order
# Reason: indentifies which series areas generates the most foward billed revenue and ranks top revenue drivers for business decsion-making

# Analysis: 
# Total clean billed revenue:$2,154,838.92 across 4,167 tickets
# Hardware is the #1 revenue driver at $621,993.45 
# Top 3 categories (Hardware, Software, Network) generate $1,447,692.61, or 67.18% of all billed revenue.
# Password Reset generates the least revenue at $106,738.62, nearly 6x less than Hardware.
# Quarterly distribution is balanced across 2025 (quarter mean = 2.54, median = 3.0).

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which IT support categories generate the most billed revenue, and is that revenue driven by ticket volume or average revenue per ticket?

# Analysis: Aggregate total billed revenue, ticket count, and average bill per ticket by category
q1_summary = (df.groupby("category").agg(total_revenue=("billed_amount", "sum"), ticket_count=("ticket_id", "count"), avg_revenue_per_ticket=("billed_amount", "mean"),).sort_values("total_revenue", ascending=False))
print("\n--- Question 1: Revenue, Volume & Average Bill by Category ---")
print(q1_summary)

# Chart: Horizontal car chart of total billed revenue by category
plt.figure(figsize=(10,5))
sns.barplot(data=q1_summary.reset_index(), x="total_revenue", y="category", palette="Blues_r", hue="category", legend=False)
plt.title("Total Billed Revenue by IT Support Category (2025)")
plt.xlabel("Total Billed Revenue ($)")
plt.ylabel("Support Category")
plt.tight_layout()
plt.savefig("charts/q1_revenue_by_category.png", dpi=300)
plt.show()

# Finding: Hardware is the top revenue driver at $621,993.45, powered by high average revenue per ticket rather than high ticket volume alone.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# How do resolution hours and customer satisfaction vary by category and priority level, and do longer resolution times lower satisfaction?

# Analysis: Compare average resolution hours and satisfaction across category and priority levels
q2_category = (df.groupby("category").agg(avg_resolution_hours=("resolution_hours", "mean"), avg_satisfaction=("satisfaction", "mean"),).sort_values("avg_resolution_hours", ascending=False))
print("\n--- Question 2A: Resolution Hours & Satisfaction by Category ---")
print(q2_category)

q2_priority = (df.groupby("priority").agg(avg_resolution_hours=("resolution_hours", "mean"), avg_satisfaction=("satisfaction", "mean"),).sort_values("avg_resolution_hours", ascending=False))
print("\n--- Question 2B: Resolution Hours & Satisfaction by Priority ---")
print(q2_priority)

# Chart: Scatter plot showing the relationship between average resolution hours and satisfaction across categories
plt.figure(figsize=(10,5))
sns.scatterplot(data=q2_category.reset_index(), x="avg_resolution_hours", y="avg_satisfaction", hue="category", s=200)
plt.title("Average Resolution Hours vs. Customer Satisfaction by Category")
plt.xlabel("Average Resolution Time (Hours)")
plt.ylabel("Average Customer Satisfaction (1-5 Scale)")
plt.legend(title="Category", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig("charts/q2_resolution_vs_satisfaction.png", dpi=300)
plt.show()

# Finding: Categories with the longest average resolution times (e.g., Hardware, Security, and Network) experience noticeably lower customer satisfaction scores than fast-turnaround categories like Password Reset.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# How do ticket demand and billed revenue differ across client sizes (Small, Medium, Enterprise) and quarters in 2025?

# Analysis: Group total billed revenue and ticket counts by quarter and client_size
q3_summary = (df.groupby(["quarter", "client_size"]).agg(total_revenue=("billed_amount", "sum"), total_counts=("ticket_id", "count"),).reset_index())
print("\n--- Question 3: Quarterly Revenue and Ticket Demand by Client Size ---")
print(q3_summary)

# Chart: Grouped line plot of quarterly billed revenue across client sizes
plt.figure(figsize=(10,5))
sns.lineplot(data=q3_summary, x="quarter", y="total_revenue", hue="client_size", marker="o", linewidth=2.5)
plt.title("Quarterly Billed Revenue by Client Size (2025)")
plt.xlabel("Quarter (2025)")
plt.ylabel("Total Billed Revenue ($)")
plt.xticks([1, 2, 3, 4], ["Q1", "Q2", "Q3", "Q4"])
plt.legend(title="Client Size")
plt.tight_layout()
plt.savefig("charts/q3_quarterly_revenue_by_client_size.png", dpi=300)
plt.show()

# Finding: Billed revenue remains steady across all four quarter of 2025, with small and medium clients driving the largest share of overall ticket volume and revenue compared to enterprise accounts.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
# Save the cleaned DF to csv
# exports df without the pandas row index column
# Reason: preserves the cleaned dataset for future reporting or dashboarding without re-running the raw cleaning pipeline

print("\nCapstone complete. Clean data saved to data/clean_data.csv")
print(f"Exported {len(df)} clean tickets totaling ${df['billed_amount'].sum():,.2f} in forward billed revenue.")
# Confirm completion and summarize key findings upon export