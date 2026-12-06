# M13 - Quick Start
import pandas as pd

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

