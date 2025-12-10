# app.py
# Netflix Movies & TV Shows Data Analysis Dashboard

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Streamlit page config
st.set_page_config(
    page_title="Netflix Data Analysis",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Netflix Movies & TV Shows Data Analysis")
st.markdown(
    """
    This app analyzes the **Netflix Movies & TV Shows dataset** to explore:
    - Which country produces the most content
    - Movies vs TV Shows distribution
    - Popular genres
    - Year-wise content trends
    - Rating distributions
    """
)

# --------------- DATA LOADING FUNCTION ---------------

@st.cache_data
def load_data(uploaded_file=None, path="netflix_titles.csv"):
    """Load Netflix dataset from upload or local file."""
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        if not os.path.exists(path):
            return None
        df = pd.read_csv(path)
    return df

# --------------- SIDEBAR: FILE INPUT ---------------

st.sidebar.header("⚙️ Settings")

uploaded = st.sidebar.file_uploader(
    "netflix_titles.csv",
    type=["csv"]
)

df = load_data(uploaded_file=uploaded)

if df is None:
    st.warning(
        "No dataset found.\n\n"
        "Please upload **netflix_titles.csv** using the sidebar "
        "or place it in the same folder as app.py."
    )
    st.stop()

st.sidebar.success("Dataset loaded successfully ✅")

# --------------- RAW DATA PREVIEW ---------------

with st.expander("👀 View Raw Data (first 10 rows)"):
    st.dataframe(df.head(10))

# --------------- DATA CLEANING ---------------

# Fill missing rating & country
df['rating'] = df['rating'].fillna("Unknown")
df['country'] = df['country'].fillna("Unknown")

# Ensure release_year is integer (drop invalids)
df = df.dropna(subset=['release_year'])
df['release_year'] = df['release_year'].astype(int)
df=df[~df['rating'].str.contains('min',na=False)]
# Extract main country
df['main_country'] = df['country'].str.split(',').str[0].str.strip()

# --------------- MAIN TABS ---------------

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📁 Dataset Info",
    "🎬 Movies vs TV Shows",
    "📈 Year-wise Trend",
    "🌍 Country-wise Content",
    "⭐ Genres & Ratings"
])

# --------------- TAB 1: DATASET INFO ---------------

with tab1:
    st.subheader("📁 Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Basic Info")
        st.write("Number of rows:", df.shape[0])
        st.write("Number of columns:", df.shape[1])

        st.markdown("### Columns")
        st.write(df.columns.tolist())

    with col2:
        st.markdown("### Missing Values (after cleaning)")
        st.dataframe(df.isnull().sum())

    st.markdown("### Sample Records")
    st.dataframe(df.sample(5))

# --------------- TAB 2: MOVIES VS TV SHOWS ---------------

with tab2:
    st.subheader("🎬 Movies vs TV Shows")

    type_counts = df['type'].value_counts()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Count of Movies and TV Shows")
        fig, ax = plt.subplots()
        sns.countplot(x=df['type'], ax=ax)
        ax.set_xlabel("Content Type")
        ax.set_ylabel("Count")
        ax.set_title("Movies vs TV Shows on Netflix")
        st.pyplot(fig)

    with col2:
        st.markdown("#### Numbers")
        st.write(type_counts)

        most_common_type = type_counts.idxmax()
        st.info(f"✅ **Most common type on Netflix:** {most_common_type}")

# --------------- TAB 3: YEAR-WISE TREND ---------------

with tab3:
    st.subheader("📈 Content Release Trend Over the Years")

    years = df['release_year'].value_counts().sort_index()

    st.markdown("#### Number of Titles Released Per Year")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(years.index, years.values, marker='o')
    ax.set_xlabel("Release Year")
    ax.set_ylabel("Number of Titles")
    ax.set_title("Content Release Trend Over the Years")
    ax.grid(True, linestyle="--", alpha=0.4)
    st.pyplot(fig)

    st.info(
        "📌 Observation: Netflix significantly increased its content library "
        "after around **2015**, indicating rapid growth and expansion."
    )

# --------------- TAB 4: COUNTRY-WISE CONTENT ---------------

with tab4:
    st.subheader("🌍 Country-wise Content Production")

    top_n = st.slider("Select number of top countries to display:", 5, 20, 10)

    country_counts = df['main_country'].value_counts().head(top_n)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(f"#### Top {top_n} Countries Producing Netflix Content")
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=country_counts.values,
                    y=country_counts.index,
                    ax=ax)
        ax.set_xlabel("Number of Titles")
        ax.set_ylabel("Country")
        ax.set_title(f"Top {top_n} Content-Producing Countries")
        st.pyplot(fig)

    with col2:
        st.markdown("#### Table View")
        st.dataframe(country_counts.rename("Count"))

        main_country = country_counts.idxmax()
        st.info(f"🏆 **Country with the most titles:** {main_country}")

# --------------- TAB 5: GENRES & RATINGS ---------------

with tab5:
    st.subheader("⭐ Genres & Ratings Analysis")

    subtab1, subtab2 = st.tabs(["🎭 Genres", "🔢 Ratings"])

    with subtab1:
        st.markdown("### Most Common Genres")

        # Split 'listed_in' into individual genres
        genres_series = df['listed_in'].str.split(', ', expand=True).stack()
        top_genres_n = st.slider("Top N genres to show:", 5, 20, 10)
        top_genres = genres_series.value_counts().head(top_genres_n)

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.barplot(x=top_genres.values,
                    y=top_genres.index,
                    ax=ax)
        ax.set_xlabel("Count")
        ax.set_ylabel("Genre")
        ax.set_title(f"Top {top_genres_n} Most Common Genres")
        st.pyplot(fig)

        st.dataframe(top_genres.rename("Count"))

    with subtab2:
        st.markdown("### Rating Distribution (TV-MA, TV-14, etc.)")

        rating_counts = df['rating'].value_counts()

        fig, ax = plt.subplots(figsize=(8, 5))
        sns.countplot(
            y=df['rating'],
            order=rating_counts.index,
            ax=ax
        )
        ax.set_xlabel("Count")
        ax.set_ylabel("Rating")
        ax.set_title("Distribution of Content Ratings on Netflix")
        st.pyplot(fig)

        st.dataframe(rating_counts.rename("Count"))

        top_rating = rating_counts.idxmax()
        st.info(
            f"⭐ **Most common rating:** {top_rating}\n\n"
            "This indicates that a large portion of Netflix content is aimed at "
            "a more mature audience."
        )

