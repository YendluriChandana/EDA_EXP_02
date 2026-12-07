## Aim
4. Display the first and last five records, dataset shape, column names, data types, and statistical summary.
5. Identify missing values and calculate their percentages.
6. Handle missing values by replacing selected missing entries with "Unknown" and create a separate DataFrame by dropping rows with missing director or country values.
7. Perform data indexing and selection using `loc[]`, `iloc[]`, and conditional filtering.
8. Create new columns to analyze title length, content age, recent content, and primary genre.
9. Perform vectorized string operations such as uppercase, lowercase, and title searching.
10. Perform aggregation and grouping to analyze content types, release years, and ratings.
11. Analyze the frequency of countries, directors, and genres.
12. Create pivot tables to compare content types across countries and release years.
13. Perform hierarchical indexing using a MultiIndex based on country and content type.
14. Combine DataFrames using concatenation and merging.
15. Convert the date-added column into datetime format and analyze monthly and yearly Netflix additions.
16. Generate a summary report and display meaningful observations.
17. Display the results and stop the program.

---

## Q1. Dataset Understanding

**Load the Netflix dataset and display its first five records, last five records, shape, column names, data types, dataset information, and statistical summary.**

```python
import pandas as pd
import numpy as np
from IPython.display import display

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)
pd.set_option("display.width", 120)

DATASET_URL = "https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv"

df = pd.read_csv(DATASET_URL)

print("Netflix dataset loaded successfully.")

# First 5 rows
display(df.head())

# Last 5 rows
display(df.tail())

# Dataset shape
print("Shape (rows, columns):", df.shape)

# Column names
print("Column names:")
print(df.columns.tolist())

# Data types
print("Data types:")
display(df.dtypes)

# Dataset information
df.info()

# Statistical summary
display(df.describe(include="all").T)
```

**Observed Output:** 
<img width="1631" height="517" alt="image" src="https://github.com/user-attachments/assets/ff72db78-ce2b-44b8-8e50-f9a2353f8a66" />
<img width="1647" height="487" alt="image" src="https://github.com/user-attachments/assets/8b52565e-2247-4168-9a27-5f823fcdb9e7" />
<img width="1658" height="567" alt="image" src="https://github.com/user-attachments/assets/bfd3b462-3dbc-4692-a49c-b08dba685aa5" />
<img width="186" height="510" alt="image" src="https://github.com/user-attachments/assets/0c0fd169-6ae0-40dd-b3a7-9abf4cec4f3f" />
<img width="430" height="462" alt="image" src="https://github.com/user-attachments/assets/b2d7feab-b3e3-4001-ae65-49f3204632fb" />
<img width="1613" height="545" alt="image" src="https://github.com/user-attachments/assets/b4e4a360-7b3a-421c-a149-9792b4aabdf4" />

---

## Q2. Data Cleaning – Missing Values Analysis

**Identify missing values in each column, calculate their percentages, replace missing values in selected columns with "Unknown", and remove rows with missing director or country values.**

```python
# Count and percentage of missing values
missing_summary = pd.DataFrame({
    "Missing Values": df.isnull().sum(),
    "Missing Percentage": (
        df.isnull().sum() / len(df) * 100
    ).round(2)
})

display(
    missing_summary.sort_values(
        "Missing Percentage",
        ascending=False
    )
)

# Fill missing values in selected columns
fill_values = {
    "director": "Unknown",
    "country": "Unknown",
    "cast": "Unknown",
    "rating": "Unknown"
}

df_filled = df.copy()
df_filled = df_filled.fillna(value=fill_values)

print("Missing values after filling:")
display(
    df_filled[
        ["director", "country", "cast", "rating"]
    ].isnull().sum()
)

# Drop rows missing director or country
df_drop_director_country = df.dropna(
    subset=["director", "country"]
).copy()

print("Original shape:", df.shape)
print(
    "Shape after dropping missing rows:",
    df_drop_director_country.shape
)

display(df_drop_director_country.head())
```

**Observed Output:**
- Missing values in `director`: 1,969 (31.58%).
- Missing values in `cast`: 570 (9.14%).
- Missing values in `country`: 476 (7.64%).
- Missing values in `date_added`: 11 (0.18%).
- Missing values in `rating`: 10 (0.16%).
- Shape after dropping rows with missing director or country: **(4094, 12)**.

<img width="487" height="533" alt="image" src="https://github.com/user-attachments/assets/cf708c94-4707-40ff-b8f3-bf2f23380a86" />
<img width="1641" height="668" alt="image" src="https://github.com/user-attachments/assets/89c0bd68-b70a-4f90-937f-7a20602e30ca" />

---

## Q3. Data Indexing and Selection
**Perform indexing and filtering operations to select Movies, TV Shows, specific columns, rows, and titles based on different conditions.**
# Select only TV Show records
tv_shows_df = df[df["type"] == "TV Show"]
print("TV Show records:", tv_shows_df.shape[0])
display(tv_shows_df.head())

# Select specific columns
selected_columns = df.loc[
    :, ["title", "country", "release_year"]
]
display(selected_columns.head())

# Select rows using loc[] (inclusive)
rows_100_to_120 = df.loc[100:120]
display(rows_100_to_120)

# Select rows using iloc[] (end-exclusive)
rows_by_position = df.iloc[100:121]
display(rows_by_position)

# Movies released after 2018
movies_after_2018 = df[
    (df["type"] == "Movie") &
    (df["release_year"] > 2018)
]
display(
    movies_after_2018[
        ["title", "release_year", "country"]
    ].head(10)
)

# Titles produced in India
india_titles = df[
    df["country"].str.contains(
        r"(?:^|,)\s*India\s*(?:,|$)",
        case=False,
        na=False,
        regex=True
    )
]
display(
    india_titles[
        ["title", "type", "country", "release_year"]
    ].head(10)
)

# TV Shows from the United States
us_tv_shows = df[
    (df["type"] == "TV Show") &
    df["country"].str.contains(
        r"(?:^|,)\s*United States\s*(?:,|$)",
        case=False,
        na=False,
        regex=True
    )
]
display(
    us_tv_shows[
        ["title", "country", "release_year"]
    ].head(10)
)

# Movies with PG-13 rating
pg13_movies = df[
    (df["type"] == "Movie") &
    (df["rating"] == "PG-13")
]
display(
    pg13_movies[
        ["title", "rating", "release_year"]
    ].head(10)
)
```

**Observed Output:**
<img width="1617" height="478" alt="image" src="https://github.com/user-attachments/assets/1e87a95c-3116-4c17-a6e9-5f2e09f6b94f" />
)

display(
    df_analysis.loc[
        longest_title_index,
        ["title", "Title Length"]
    ]
)

# Shortest title
shortest_title_index = (
    df_analysis["Title Length"].idxmin()
)

display(
    df_analysis.loc[
        shortest_title_index,
        ["title", "Title Length"]
    ]
)

# Average age of Movies
average_movie_age = df_analysis.loc[
    df_analysis["type"] == "Movie",
    "Movie Age"
].mean()

print(f"Average Movie Age: {average_movie_age:.2f} years")

# Oldest and newest content
valid_release_years = df_analysis.dropna(
    subset=["release_year"]
)

oldest_content = valid_release_years.loc[
    valid_release_years["release_year"].idxmin()
]

newest_content = valid_release_years.loc[
    valid_release_years["release_year"].idxmax()
]

print("Oldest content:")
display(
    oldest_content[
        ["title", "type", "release_year"]
    ]
)

print("Newest content:")
display(
    newest_content[
        ["title", "type", "release_year"]
    ]
)
```

**Observed Output:**
- The longest title contains 104 characters.
    .mean()
    .round(2)
)

print("Average release year:")
display(average_release_year)

# Number of titles in each rating category
rating_category_counts = (
    df_filled.groupby("rating")["title"]
    .count()
    .sort_values(ascending=False)
)

print("Rating category counts:")
display(rating_category_counts)
```

**Observed Output:**
- Movies: 4,265.
- TV Shows: 1,969.
- Average release years are calculated separately for Movies and TV Shows.
- Titles are grouped based on their content rating.

---

## Q7. Frequency Analysis

**Identify the most common countries, directors, and genres by splitting comma-separated values and calculating their frequencies.**

```python
# Country frequency
country_series = (
    df["country"]
    .dropna()
    .str.split(",")
    .explode()
    .str.strip()
)
)

print("Country-wise Movie and TV Show distribution:")
display(country_type_pivot.head(20))

# Release-year-wise content distribution
release_year_type_pivot = pd.pivot_table(
    df_analysis,
    index="release_year",
    columns="type",
    values="title",
    aggfunc="count",
    fill_value=0
).sort_index()

print("Content distribution by release year:")
display(release_year_type_pivot.tail(20))
```

**Observed Output:**
- Country-wise distribution of Movies and TV Shows is displayed.
- The top 20 countries are displayed based on total title counts.
- Release-year-wise distribution is displayed for the latest 20 release years present in the dataset.

---

## Q9. Hierarchical Indexing – MultiIndex

**Create a hierarchical index using Country and Type. Retrieve Movies from India and TV Shows from the United States using the MultiIndex.**

```python
# Expand country values
multi_index_data = df_analysis.assign(
    Country=df_analysis["country"].str.split(",")
).explode("Country")

multi_index_data["Country"] = (
    multi_index_data["Country"].str.strip()
)

# Create MultiIndex using Country and Type
netflix_multi_index = (
    multi_index_data
    .set_index(["Country", "type"])
    .sort_index()
)

print("MultiIndex DataFrame:")
display(netflix_multi_index.head(10))

# Movies from India
if ("India", "Movie") in netflix_multi_index.index:
    india_movies_multi = netflix_multi_index.loc[
        ("India", "Movie")
    ]
    display(india_movies_multi.head(20))
else:
    print("No India Movie records were found.")

# TV Shows from the United States
if ("United States", "TV Show") in netflix_multi_index.index:
    us_tv_multi = netflix_multi_index.loc[
        ("United States", "TV Show")
    ]
    display(us_tv_multi.head(20))
else:
    print("No United States TV Show records were found.")
```

**Observed Output:**
- A MultiIndex DataFrame is created using Country and Type.
# Generate key observations
observations = []

if not content_type_percentage.empty:
    dominant_type = content_type_percentage.idxmax()
    dominant_type_pct = content_type_percentage.max()

    observations.append(
        f"{dominant_type} is the dominant content type, "
        f"representing {dominant_type_pct:.2f}% of the dataset."
    )

observations.append(
    f"{highest_country} has the highest number of titles "
    f"({highest_country_count})."
)

observations.append(
    f"{highest_addition_year} is the year with the highest "
    f"Netflix additions ({highest_addition_count})."
)

observations.append(
    f"{most_common_rating} is the most common rating "
    f"({most_common_rating_count} titles)."
)

observations.append(
    f"{most_common_genre} is the most common genre "
    f"({most_common_genre_count} entries)."
)

if not average_release_year.empty:
    oldest_average_type = average_release_year.idxmin()
    newest_average_type = average_release_year.idxmax()

    observations.append(
        f"The average release year is higher for "
        f"{newest_average_type} "
        f"({average_release_year.max():.2f}) than for "
        f"{oldest_average_type} "
        f"({average_release_year.min():.2f})."
    )

print("KEY OBSERVATIONS")

for number, observation in enumerate(observations, start=1):
    print(f"{number}. {observation}")
```

**Observed Summary Report:**
| Metric | Result |
|---|---|
| Country with highest number of titles | United States |
| Number of titles for that country | 2610 |
| Year with highest Netflix additions | 2019 |
| Number of additions in that year | 2349 |
| Most common rating | TV-MA |
| Count of most common rating | 2027 |
| Most common genre | International Movies |
| Count of most common genre | 1927 |

**Content Type Percentage:**

| Content Type | Percentage |
|---|---:|
| Movie | 68.42% |
| TV Show | 31.58% |

**Key Observations:**

1. Movies are the dominant content type, representing 68.42% of the dataset.
2. The United States has the highest number of associated titles (2610).
3. The year 2019 has the highest number of Netflix additions (2349).
4. TV-MA is the most frequently recorded rating (2027 titles).
5. International Movies is the most common genre (1927 entries).
6. The average release year is higher for TV Shows (2015.54) than for Movies (2012.35).

---

## Result

Exploratory Data Analysis was successfully performed on the Netflix titles dataset using Pandas and NumPy.

The experiment covered dataset understanding, missing-value analysis, data indexing and selection, column creation, vectorized string operations, aggregation, frequency analysis, pivot tables, hierarchical indexing, DataFrame concatenation and merging, and date-based analysis.

A final summary report was generated to identify the distribution of Movies and TV Shows, the country with the highest number of titles, the most common rating and genre, and the year with the highest number of Netflix additions.
