import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import streamlit as st


# Load the metadata file
df = pd.read_csv('week 8 final project\metadata.csv', low_memory=False,nrows=1000)  # Limiting to first 1000 rows for efficiency

# Display the first few rows
print("🔍 First 5 rows:")
print(df.head())

# Check data structure
print("\n📐 Data types:")
print(df.dtypes)

# Check for missing values
print("\n Missing values per column:")
print(df.isnull().sum())

# Load the dataset
df = pd.read_csv('week 8 final project\metadata.csv', low_memory=False,nrows=1000)  # Limiting to first 1000 rows for efficiency

# 1️⃣ Check DataFrame dimensions
print("📏 Dataset dimensions:")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

# 2️⃣ Identify data types of each column
print("\n📐 Data types:")
print(df.dtypes)

# 3️⃣ Check for missing values in important columns
important_cols = ['title', 'abstract', 'authors', 'publish_time', 'journal']
print("\n Missing values in key columns:")
print(df[important_cols].isnull().sum())

# 4️⃣ Generate basic statistics for numerical columns
print("\n📊 Basic statistics for numerical columns:")
print(df.describe())

# Load the dataset
df = pd.read_csv('week 8 final project/metadata.csv', low_memory=False,nrows=1000)  # Limiting to first 1000 rows for efficiency

# Step 1: Identify columns with many missing values
missing_counts = df.isnull().sum()
missing_percent = (missing_counts / len(df)) * 100

print("📉 Missing value percentage per column:")
print(missing_percent.sort_values(ascending=False))

# Step 2: Decide how to handle missing values
# Drop columns with more than 80% missing values
threshold = 80
columns_to_drop = missing_percent[missing_percent > threshold].index
df_cleaned = df.drop(columns=columns_to_drop)

print(f"\n🧹 Dropped columns with >{threshold}% missing values:")
print(list(columns_to_drop))

# Step 3: Handle missing values in remaining important columns
# Fill missing 'abstract' and 'journal' with placeholder text
df_cleaned['abstract'].fillna('No abstract available', inplace=True)
df_cleaned['journal'].fillna('Unknown journal', inplace=True)

# Drop rows missing 'title' or 'publish_time' (critical for analysis)
df_cleaned.dropna(subset=['title', 'publish_time'], inplace=True)

# Step 4: Save or preview cleaned dataset
print("\n✅ Cleaned dataset preview:")
print(df_cleaned.head())

print(f"\n🧾 Final shape: {df_cleaned.shape}")
df = pd.read_csv('week 8 final project\metadata.csv', low_memory=False,nrows=1000)  # Limiting to first 1000 rows for efficiency

# 1️⃣ Convert publish_time to datetime format
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')

# 2️⃣ Extract year from publish_time
df['publish_year'] = df['publish_time'].dt.year

# 3️⃣ Create abstract word count column
df['abstract_word_count'] = df['abstract'].apply(lambda x: len(str(x).split()))

# Preview the new columns
print("🆕 New columns added:")
print(df[['publish_time', 'publish_year', 'abstract_word_count']].head())

df = pd.read_csv('week 8 final project/metadata.csv', low_memory=False,nrows=1000)  # Limiting to first 1000 rows for efficiency

# Ensure publish_time is datetime
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
df['publish_year'] = df['publish_time'].dt.year

# 1️⃣ Count papers by publication year
year_counts = df['publish_year'].value_counts().sort_index()
print("📅 Papers by Year:")
print(year_counts)

# Optional: Plot publication trend
year_counts.plot(kind='bar', figsize=(10, 5), title='COVID-19 Papers by Year')
plt.xlabel('Year')
plt.ylabel('Number of Papers')
plt.tight_layout()
plt.show()

# 2️⃣ Top journals publishing COVID-19 research
top_journals = df['journal'].value_counts().head(10)
print("\n🏛️ Top Journals:")
print(top_journals)

# 3️⃣ Most frequent words in titles
titles = df['title'].dropna().str.lower().str.replace('[^\w\s]', '', regex=True)
word_list = ' '.join(titles).split()
common_words = Counter(word_list)

# Remove common stopwords (optional)
stopwords = set(['the', 'and', 'of', 'in', 'to', 'for', 'a', 'on', 'with', 'an', 'by', 'from', 'at', 'as', 'is', 'are'])
filtered_words = {word: count for word, count in common_words.items() if word not in stopwords}

# Show top 15 frequent words
top_words = Counter(filtered_words).most_common(15)
print("\n🗣️ Most Frequent Words in Titles:")
for word, count in top_words:
    print(f"{word}: {count}")

df = pd.read_csv('week 8 final project/metadata.csv', low_memory=False,nrows=1000)  # Limiting to first 1000 rows for efficiency

# Ensure publish_time is datetime
df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
df['publish_year'] = df['publish_time'].dt.year

sns.set(style="whitegrid")

# 1️⃣ Plot number of publications over time
plt.figure(figsize=(10, 5))
pubs_per_year = df['publish_year'].value_counts().sort_index()
sns.barplot(x=pubs_per_year.index, y=pubs_per_year.values, palette='Blues_d')
plt.title('📅 Number of Publications Over Time')
plt.xlabel('Year')
plt.ylabel('Number of Papers')
plt.tight_layout()
plt.show()

# 2️⃣ Bar chart of top publishing journals
plt.figure(figsize=(10, 5))
top_journals = df['journal'].value_counts().head(10)
sns.barplot(x=top_journals.values, y=top_journals.index, palette='Greens_d')
plt.title('🏛️ Top Publishing Journals')
plt.xlabel('Number of Papers')
plt.ylabel('Journal')
plt.tight_layout()
plt.show()

# 3️⃣ Word cloud of paper titles
titles = df['title'].dropna().str.lower().str.replace('[^\w\s]', '', regex=True)
text = ' '.join(titles)
wordcloud = WordCloud(width=800, height=400, background_color='white', max_words=100).generate(text)

plt.figure(figsize=(12, 6))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('🗣️ Word Cloud of Paper Titles')
plt.tight_layout()
plt.show()

# 4️⃣ Distribution of paper counts by source
plt.figure(figsize=(10, 5))
source_counts = df['source_x'].value_counts()
sns.barplot(x=source_counts.index, y=source_counts.values, palette='Purples_d')
plt.title('📦 Distribution of Papers by Source')
plt.xlabel('Source')
plt.ylabel('Number of Papers')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Load cleaned dataset
@st.cache_data
def load_data():
    df = pd.read_csv('week 8 final project\metadata.csv', low_memory=False,nrows=1000)  # Limiting to first 1000 rows for efficiency
    df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
    df['publish_year'] = df['publish_time'].dt.year
    df['abstract_word_count'] = df['abstract'].apply(lambda x: len(str(x).split()))
    return df

df = load_data()

# 🎯 Layout
st.title("CORD-19 Metadata Explorer")
st.markdown("""
Explore COVID-19 research trends using the CORD-19 metadata. 
Filter by year, journal, and view visualizations of publication patterns and title keywords.
""")

# 🎛️ Interactive Widgets
year_range = st.slider("Select publication year range", int(df['publish_year'].min()), int(df['publish_year'].max()), (2020, 2022))
selected_journal = st.selectbox("Choose a journal", options=df['journal'].dropna().unique())

# 📊 Filtered Data
filtered_df = df[(df['publish_year'] >= year_range[0]) & (df['publish_year'] <= year_range[1])]
journal_df = df[df['journal'] == selected_journal]

# 📅 Publications Over Time
st.subheader("📅 Publications Over Time")
pubs_per_year = filtered_df['publish_year'].value_counts().sort_index()
fig1, ax1 = plt.subplots()
sns.barplot(x=pubs_per_year.index, y=pubs_per_year.values, ax=ax1, palette='Blues_d')
ax1.set_xlabel("Year")
ax1.set_ylabel("Number of Papers")
st.pyplot(fig1)

# 🏛️ Top Journals
st.subheader("🏛️ Top Journals")
top_journals = filtered_df['journal'].value_counts().head(10)
fig2, ax2 = plt.subplots()
sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax2, palette='Greens_d')
ax2.set_xlabel("Number of Papers")
ax2.set_ylabel("Journal")
st.pyplot(fig2)

# 🗣️ Word Cloud of Titles
st.subheader("🗣️ Word Cloud of Paper Titles")
titles = filtered_df['title'].dropna().str.lower().str.replace(r'[^\w\s]', '', regex=True)
text = ' '.join(titles)

if not text.strip():
    st.warning("⚠️ No valid titles found in the current filter to generate a word cloud.")
else:
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    fig3, ax3 = plt.subplots(figsize=(10, 5))
    ax3.imshow(wordcloud, interpolation='bilinear')
    ax3.axis('off')
    st.pyplot(fig3)


# 📦 Source Distribution
st.subheader("📦 Distribution by Source")
source_counts = filtered_df['source_x'].value_counts()
fig4, ax4 = plt.subplots()
sns.barplot(x=source_counts.index, y=source_counts.values, ax=ax4, palette='Purples_d')
ax4.set_xlabel("Source")
ax4.set_ylabel("Number of Papers")
ax4.set_xticklabels(ax4.get_xticklabels(), rotation=45)
st.pyplot(fig4)

# 🧾 Sample of the Data
st.subheader("🧾 Sample of Filtered Data")
st.dataframe(filtered_df[['title', 'journal', 'publish_time', 'abstract_word_count']].head(10))