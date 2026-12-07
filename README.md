## Netflix Shows & Movies

### Name: CHANDANA YENDLURI
### Register Number: 212223100063

## Aim

To analyze Netflix dataset and compare movies vs TV shows, top producing countries, and release year trends.

## Procedure / Algorithm

Step 1: Load and Explore the Dataset

Step 2: Analyze Missing Values

Step 3: Perform Data Indexing and Selection

Step 4: Create New Columns

Step 5: Perform Vectorized String Operations

Step 6: Perform Aggregation and Grouping

Step 7: Perform Frequency Analysis

Step 8: Create Pivot Tables

Step 9: Perform Hierarchical Indexing (MultiIndex)

Step 10: Combine DataFrames

Step 11: Analyze Netflix Additions Over Time

Step 12: Generate Summary Report

## Program
```
# ============================================================
# NETFLIX SHOWS & MOVIES ANALYSIS
# Name: MERLIN M
# Reg.No: 212225240084
# ============================================================

import pandas as pd

# ============================================================
# 1) LOAD AND EXPLORE THE DATASET
# ============================================================

df = pd.read_csv(
    "https://raw.githubusercontent.com/allenkong221/netflix-titles-dataset/main/netflix_titles.csv"
)

# Display dataset
df

# First 5 rows
df.head()

# Last 5 rows
df.tail()

# Shape
print("Shape:", df.shape)
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Column names
print("Column Names:")
for col in df.columns:
    print(col)

print(df.columns)

# Data types
print(df.dtypes)

# Dataset information
df.info()

# Statistical summary
df.describe()


# ============================================================
# 2) ANALYZE MISSING VALUES
# ============================================================

# Identify missing values
df.isnull()

# Count missing values
df.isnull().sum()

# Missing-value percentage
print((df.isnull().sum() / len(df)) * 100)

# Missing percentage in director
print(
    "Director missing percentage:",
    df['director'].isnull().sum() / len(df['director']) * 100
)

# Replace missing director
df['director'] = df['director'].fillna('Unknown')

print(
    "Director missing percentage after filling:",
    df['director'].isnull().sum() / len(df['director']) * 100
)

# Replace missing country
df['country'] = df['country'].fillna('Unknown')

# Replace missing cast
df['cast'] = df['cast'].fillna('Unknown')

# Replace missing rating
df['rating'] = df['rating'].fillna('Unknown')

# Check missing values after filling
print(df.isnull().sum())

# Remove rows with missing director and country
df_drop = df.dropna(subset=['director', 'country'])

# Display new DataFrame
df_drop.head()


# ============================================================
# 3) DATA INDEXING AND SELECTION
# ============================================================

# Display Movies
movies = df.loc[df['type'] == 'Movie']
print(movies.head())

# Display TV Shows
tv_show = df.loc[df['type'] == 'TV Show']
print(tv_show)

# Display only title, country and release year
print(df[['title', 'country', 'release_year']])

# Display rows from index 100 to 120
print(df.loc[100:120])

# Movies released after 2018
print(
    df.loc[
        (df['type'] == 'Movie') &
        (df['release_year'] > 2018)
    ]
)

# Titles produced in India
print(
    df.loc[
        df['country'].str.contains('India', na=False),
        ['title', 'country']
    ]
)

# TV Shows from United States
print(
    df.loc[
        (df['type'] == 'TV Show') &
        (df['country'].str.contains('United States', na=False))
    ]
)

# Movies with PG-13 rating
print(
    df.loc[
        (df['type'] == 'Movie') &
        (df['rating'] == 'PG-13')
    ]
)


# ============================================================
# 4) CREATE NEW COLUMNS
# ============================================================

# Title Length
df['Title Length'] = df['title'].str.len()

print(df['Title Length'].head())

# Movie Age
df['Movie Age'] = 2026 - df['release_year']

print(df['Movie Age'])

# Recent Content
df['Is Recent Content'] = df['release_year'] > 2018

print(df['Is Recent Content'])

# Display new columns
print(
    df[
        [
            'title',
            'release_year',
            'Title Length',
            'Movie Age',
            'Is Recent Content'
        ]
    ].head()
)

# Longest title
longest_index = df['Title Length'].idxmax()
print("Longest title:", df.loc[longest_index, 'title'])

# Shortest title
shortest_index = df['Title Length'].idxmin()
print("Shortest title:", df.loc[shortest_index, 'title'])

# Average Movie Age
print("Average Movie Age:", df['Movie Age'].mean())

# Oldest content
oldest_index = df['release_year'].idxmin()

print(
    "Oldest content:",
    df.loc[oldest_index, ['title', 'release_year']]
)

# Newest content
newest_index = df['release_year'].idxmax()

print(
    "Newest content:",
    df.loc[newest_index, ['title', 'release_year']]
)


# ============================================================
# 5) VECTORIZED STRING OPERATIONS
# ============================================================

# Titles in uppercase
print(df['title'].str.upper())

# Titles in lowercase
print(df['title'].str.lower())

# Length of each title
print(df['title'].str.len())

# Titles containing Love
print(
    df.loc[
        df['title'].str.contains(
            'Love',
            na=False,
            case=False
        ),
        ['title']
    ]
)

# Titles containing Life
print(
    df.loc[
        df['title'].str.contains(
            'Life',
            na=False,
            case=False
        ),
        ['title']
    ]
)

# Titles starting with The
print(
    df.loc[
        df['title'].str.startswith(
            'The',
            na=False
        ),
        ['title']
    ]
)

# Titles ending with Story
print(
    df.loc[
        df['title'].str.endswith(
            'Story',
            na=False
        ),
        ['title']
    ]
)

# Extract first genre
df['Primary Genre'] = df['listed_in'].str.split(',').str[0]

print(df['Primary Genre'].head())

# Display Primary Genre
print(
    df[
        ['title', 'listed_in', 'Primary Genre']
    ].head()
)


# ============================================================
# 6) AGGREGATION AND GROUPING
# ============================================================

# Number of Movies and TV Shows
print(
    df.groupby('type')['title'].count()
)

# Average release year by content type
print(
    df.groupby('type')['release_year'].mean()
)

# Number of titles in each rating category
print(
    df.groupby('rating')['title'].count()
)


# ============================================================
# 7) FREQUENCY ANALYSIS
# ============================================================

# Top 10 countries
countries = (
    df['country']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

print(
    countries.value_counts().head(10)
)

# Top 10 directors
directors = (
    df['director']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

print(
    directors.value_counts().head(10)
)

# Top 10 genres
genres = (
    df['listed_in']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

print(
    genres.value_counts().head(10)
)


# ============================================================
# 8) CREATE PIVOT TABLES
# ============================================================

# Distribution of Movies and TV Shows across countries

country_data = df.assign(
    country=df['country'].str.split(',')
).explode('country')

country_data['country'] = (
    country_data['country'].str.strip()
)

pivot_country = country_data.pivot_table(
    index='country',
    columns='type',
    values='title',
    aggfunc='count',
    fill_value=0
)

print(pivot_country)


# Distribution by release year

pivot_year = df.pivot_table(
    index='release_year',
    columns='type',
    values='title',
    aggfunc='count',
    fill_value=0
)

print(pivot_year)


# ============================================================
# 9) HIERARCHICAL INDEXING / MULTIINDEX
# ============================================================

# Create MultiIndex
multi_df = df.set_index(['country', 'type'])

# Movies from India
print(
    multi_df.loc['India', 'Movie']
)

# TV Shows from United States
print(
    multi_df.loc['United States', 'TV Show']
)


# ============================================================
# 10) COMBINE DATAFRAMES
# ============================================================

# Split Movies and TV Shows
movies = df[df['type'] == 'Movie']
tv_shows = df[df['type'] == 'TV Show']

# Concatenate
combined_df = pd.concat(
    [movies, tv_shows]
)

print(combined_df.head())

# Title and Director DataFrame
title_director = df[['title', 'director']]

# Title and Country DataFrame
title_country = df[['title', 'country']]

# Merge using title
merged_df = pd.merge(
    title_director,
    title_country,
    on='title'
)

print(merged_df.head())


# ============================================================
# 11) ANALYZE NETFLIX ADDITIONS OVER TIME
# ============================================================

# Convert date_added
df['date_added'] = pd.to_datetime(
    df['date_added'],
    errors='coerce'
)

# Extract year
df['Year Added'] = df['date_added'].dt.year

# Extract month
df['Month Added'] = df['date_added'].dt.month_name()

# Display new columns
print(
    df[
        [
            'title',
            'date_added',
            'Year Added',
            'Month Added'
        ]
    ].head()
)

# Movies and TV Shows added each year
yearly_additions = (
    df.groupby(
        ['Year Added', 'type']
    )
    .size()
    .unstack(fill_value=0)
)

print(yearly_additions)

# Movies and TV Shows added each month
monthly_additions = (
    df.groupby(
        ['Month Added', 'type']
    )
    .size()
    .unstack(fill_value=0)
)

print(monthly_additions)


# ============================================================
# 12) GENERATE SUMMARY REPORT
# ============================================================

# Country with highest Netflix content

countries = (
    df['country']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

top_country = countries.value_counts().idxmax()

print(
    "Country with highest Netflix content:",
    top_country
)

print(
    countries.value_counts().head(10)
)


# Year with highest additions

year_counts = df['Year Added'].value_counts()

highest_year = year_counts.idxmax()
highest_count = year_counts.max()

print(
    "Year with highest additions:",
    highest_year
)

print(
    "Number of additions:",
    highest_count
)


# Most common rating

most_common_rating = (
    df['rating']
    .value_counts()
    .idxmax()
)

print(
    "Most common rating:",
    most_common_rating
)


# Most common genre

genres = (
    df['listed_in']
    .dropna()
    .str.split(',')
    .explode()
    .str.strip()
)

most_common_genre = (
    genres.value_counts().idxmax()
)

print(
    "Most common genre:",
    most_common_genre
)


# Percentage of Movies and TV Shows

type_counts = df['type'].value_counts()

type_percentage = (
    type_counts / len(df)
) * 100

print(type_percentage)


# ============================================================
# MEANINGFUL OBSERVATIONS
# ============================================================

print(
    "Country with highest content:",
    countries.value_counts().idxmax()
)

print(
    "Year with highest additions:",
    df['Year Added'].value_counts().idxmax()
)

print(
    "Most common rating:",
    df['rating'].value_counts().idxmax()
)

print(
    "Most common genre:",
    genres.value_counts().idxmax()
)

print("Content percentage:")

print(
    (df['type'].value_counts() / len(df)) * 100
)
```

## Ouptut
<img width="557" height="727" alt="image" src="https://github.com/user-attachments/assets/53b02d04-a479-4fbc-a33f-7887fb50bdde" />
<img width="495" height="367" alt="image" src="https://github.com/user-attachments/assets/8671c2f0-aaef-4d0c-b41f-4733376d2070" />
<img width="1733" height="517" alt="image" src="https://github.com/user-attachments/assets/28585650-4940-436d-b1e9-9c83a8fd4591" />
<img width="582" height="578" alt="image" src="https://github.com/user-attachments/assets/57cc6504-ed7d-4b7b-85a4-c5bb2db06894" />
<img width="1800" height="486" alt="image" src="https://github.com/user-attachments/assets/90514fef-2981-41e6-af36-e66264c59387" />
<img width="730" height="762" alt="image" src="https://github.com/user-attachments/assets/922a1cca-5e9b-43ef-b62f-29202655434f" />
<img width="1057" height="245" alt="image" src="https://github.com/user-attachments/assets/e554bbe8-5058-4cb8-ad85-32c86d6e1f39" />
<img width="292" height="708" alt="image" src="https://github.com/user-attachments/assets/b6afbbb5-33a7-433c-83e4-7ba857ab473b" />
<img width="432" height="533" alt="image" src="https://github.com/user-attachments/assets/c20f6f54-148a-41d3-96aa-a633da2a3fc5" />
<img width="411" height="668" alt="image" src="https://github.com/user-attachments/assets/c095c5a6-3c94-4a96-917e-5b723444be0a" />
<img width="1782" height="667" alt="image" src="https://github.com/user-attachments/assets/5eec040c-533c-4b1f-a921-dac1f7864570" />
<img width="1783" height="160" alt="image" src="https://github.com/user-attachments/assets/ee040921-262b-4c5b-b638-7671ea7a8b94" />

## Result

Helps Netflix in content planning & investments.
