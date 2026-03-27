"""
This code demonstrates basic data analysis and visualization using pandas and matplotlib.

The code performs the following steps:
1. Creates a sample dataset with columns for Name, Age, Salary, and Experience.
2. Saves the dataset as a CSV file.
3. Loads the dataset from the CSV file.
4. Displays the first few rows of the dataset.
5. Provides summary information about the dataset.
6. Calculates descriptive statistics for the numerical columns.
7. Prints the count of each unique value in the 'Name' column.
8. Checks for missing values in the dataset.
9. Visualizes the distribution of ages using a histogram.
10. Visualizes the distribution of salaries using a histogram.

Note: The file path and file name used in the code are specific to the user's system and may need to be modified.
"""
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset for demonstration
df = pd.read_csv("/home/duraes/Transferências/air+quality/dataset_triagem_5000.csv")


# Display first few rows
print(df.head())

# Get summary information
print(df.info())

# Descriptive statistics
print(df.describe())

# Checking for missing values
print(df.isnull().mean() * 100)

# Separate columns with no missing values from those with missing values
missing_counts = df.isnull().sum()
cols_no_missing = missing_counts[missing_counts == 0].index.tolist()
cols_with_missing = missing_counts[missing_counts > 0].index.tolist()

print("Columns with no missing values:", cols_no_missing)
print("Columns with missing values:", cols_with_missing)

# Create DataFrames for each group
df_no_missing = df[cols_no_missing].copy()
df_with_missing = df[cols_with_missing].copy()

print("df_no_missing shape:", df_no_missing.shape)
print("df_with_missing shape:", df_with_missing.shape)

# Save separated DataFrames for later inspection
df_no_missing.to_csv("/home/duraes/Transferências/air+quality/df_no_missing.csv", index=False)
df_with_missing.to_csv("/home/duraes/Transferências/air+quality/df_with_missing.csv", index=False)
print("Saved df_no_missing.csv and df_with_missing.csv")


print(df_no_missing.isnull().mean() * 100)
print(df_with_missing.isnull().mean() * 100)


# --- Compute age in years from birth date and attendance date (if present) -----------------
# We try to detect common column name patterns. If multiple candidates exist the first
# reasonable match is used. Dates are parsed with dayfirst=True by default (common in PT-BR).
birth_candidates = [c for c in df.columns if any(k in c.lower() for k in ['birth', 'nasc', 'dob', 'nascimento'])]
attend_candidates = [c for c in df.columns if any(k in c.lower() for k in ['attend', 'atend', 'atendimento', 'attendance', 'visit', 'consulta', 'date', 'data', 'dt'])]

birth_col = birth_candidates[0] if birth_candidates else None
attend_col = None
if attend_candidates:
	# Prefer explicit attendance-like names if present
	for cand in attend_candidates:
		if cand != birth_col and any(k in cand.lower() for k in ['atend', 'attendance', 'atendimento', 'visit', 'consulta']):
			attend_col = cand
			break
	if attend_col is None:
		# fallback to first candidate that isn't the birth column
		attend_col = next((c for c in attend_candidates if c != birth_col), attend_candidates[0])

if birth_col and attend_col:
	print(f"Using birth column '{birth_col}' and attendance column '{attend_col}' to compute ages.")
	# Parse dates (coerce invalids to NaT)
	df[birth_col] = pd.to_datetime(df[birth_col], dayfirst=True, errors='coerce')
	df[attend_col] = pd.to_datetime(df[attend_col], dayfirst=True, errors='coerce')

	# Compute completed years: attendance_year - birth_year, minus 1 if birthday not yet reached
	years = df[attend_col].dt.year - df[birth_col].dt.year
	had_birthday = (
		(df[attend_col].dt.month > df[birth_col].dt.month) |
		((df[attend_col].dt.month == df[birth_col].dt.month) & (df[attend_col].dt.day >= df[birth_col].dt.day))
	)
	years = years - (~had_birthday).astype('Int64')

	# Attach to DataFrame
	df['age_years'] = years
	print("Computed 'age_years' for rows where both dates are valid.")
	print(df['age_years'].describe())

	# Save dataset with new column
	out_path = "/home/duraes/Transferências/air+quality/dataset_with_age.csv"
	df.to_csv(out_path, index=False)
	print(f"Saved dataset with ages to: {out_path}")
else:
	print("Could not automatically find both birth and attendance date columns.")
	print("Candidates for birth columns:", birth_candidates)
	print("Candidates for attendance/date columns:", attend_candidates)
	print("If automatic detection failed, please provide the column names or rename them to include 'nasc', 'birth', 'atend' or 'date'.")


