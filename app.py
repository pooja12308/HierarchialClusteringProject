import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import dendrogram, linkage

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="News Topic Discovery Dashboard",
    layout="wide"
)

st.markdown(
    "<h1 style='color:#8E44AD;'>🟣 News Topic Discovery Dashboard</h1>",
    unsafe_allow_html=True
)

st.write(
    "This system uses **Hierarchical Clustering** to automatically group "
    "similar news articles based on textual similarity."
)

st.markdown("👉 *Discover hidden themes without defining categories upfront.*")

# -------------------------------------------------
# Load Dataset (Preloaded: all-data.csv)
# -------------------------------------------------
st.sidebar.header("📂 Dataset")

try:
    df = pd.read_csv("all-data.csv")
    st.sidebar.success("Loaded: all-data.csv")
except:
    uploaded_file = st.sidebar.file_uploader("Upload CSV File", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
    else:
        st.warning("Please upload a dataset.")
        st.stop()

# -------------------------------------------------
# Auto-detect Text Column
# -------------------------------------------------
text_column = None
for col in df.columns:
    if col.lower() in ["text", "news", "headline", "article", "content"]:
        text_column = col
        break

if text_column is None:
    text_column = df.columns[-1]  # fallback: last column

st.sidebar.info(f"Using text column: {text_column}")

# -------------------------------------------------
# Text Vectorization Controls
# -------------------------------------------------
st.sidebar.header("📝 Text Vectorization")

max_features = st.sidebar.slider(
    "Maximum TF-IDF Features",
    100, 2000, 1000
)

remove_stopwords = st.sidebar.checkbox(
    "Use English Stopwords",
    value=True
)

ngram_option = st.sidebar.selectbox(
    "N-gram Range",
    ["Unigrams", "Bigrams", "Unigrams + Bigrams"]
)

if ngram_option == "Unigrams":
    ngram_range = (1, 1)
elif ngram_option == "Bigrams":
    ngram_range = (2, 2)
else:
    ngram_range = (1, 2)

# -------------------------------------------------
# Hierarchical Clustering Controls
# -------------------------------------------------
st.sidebar.header("🌳 Hierarchical Clustering")

linkage_method = st.sidebar.selectbox(
    "Linkage Method",
    ["ward", "complete", "average", "single"]
)

subset_size = st.sidebar.slider(
    "Articles for Dendrogram",
    20, 200, 100
)

# -------------------------------------------------
# TF-IDF Vectorization
# -------------------------------------------------
vectorizer = TfidfVectorizer(
    max_features=max_features,
    stop_words="english" if remove_stopwords else None,
    ngram_range=ngram_range
)

X = vectorizer.fit_transform(df[text_column].astype(str))

# -------------------------------------------------
# Generate Dendrogram
# -------------------------------------------------
if st.sidebar.button("🟦 Generate Dendrogram"):

    st.subheader("🌳 Dendrogram")

    subset = X[:subset_size].toarray()
    linked = linkage(subset, method=linkage_method)

    fig, ax = plt.subplots(figsize=(10, 6))
    dendrogram(linked, ax=ax)
    ax.set_title("Hierarchical Clustering Dendrogram")
    ax.set_xlabel("Article Index")
    ax.set_ylabel("Distance")

    st.pyplot(fig)

    st.info(
        "Large vertical gaps indicate strong topic separation. "
        "Choose number of clusters based on these gaps."
    )

# -------------------------------------------------
# Apply Clustering
# -------------------------------------------------
st.sidebar.header("🟩 Apply Clustering")

n_clusters = st.sidebar.slider(
    "Number of Clusters",
    2, 10, 5
)

if st.sidebar.button("🟩 Apply Clustering"):

    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage_method
    )

    clusters = model.fit_predict(X.toarray())
    df["Cluster"] = clusters

    # -------------------------------------------------
    # PCA Visualization
    # -------------------------------------------------
    st.subheader("📊 Cluster Visualization (PCA Projection)")

    pca = PCA(n_components=2)
    X_reduced = pca.fit_transform(X.toarray())

    plot_df = pd.DataFrame({
        "PCA1": X_reduced[:, 0],
        "PCA2": X_reduced[:, 1],
        "Cluster": clusters,
        "Snippet": df[text_column].astype(str).str[:120]
    })

    fig = px.scatter(
        plot_df,
        x="PCA1",
        y="PCA2",
        color="Cluster",
        hover_data=["Snippet"],
        color_continuous_scale="plasma"
    )

    st.plotly_chart(fig, use_container_width=True)

    # -------------------------------------------------
    # Cluster Summary
    # -------------------------------------------------
    st.subheader("📋 Cluster Summary")

    terms = vectorizer.get_feature_names_out()
    summary_data = []

    for i in range(n_clusters):
        indices = np.where(clusters == i)[0]
        cluster_matrix = X[indices]
        mean_tfidf = np.asarray(cluster_matrix.mean(axis=0)).flatten()
        top_indices = mean_tfidf.argsort()[-10:][::-1]
        top_keywords = [terms[j] for j in top_indices]

        snippet = df.iloc[indices[0]][text_column][:150]

        summary_data.append([
            i,
            len(indices),
            ", ".join(top_keywords),
            snippet
        ])

    summary_df = pd.DataFrame(
        summary_data,
        columns=["Cluster ID", "Number of Articles", "Top Keywords", "Sample Snippet"]
    )

    st.dataframe(summary_df)

    # -------------------------------------------------
    # Silhouette Score
    # -------------------------------------------------
    st.subheader("📊 Silhouette Score")

    score = silhouette_score(X, clusters)
    st.metric("Silhouette Score", round(score, 3))

    if score > 0.5:
        st.success("Clusters are well separated.")
    elif score > 0.2:
        st.info("Clusters show moderate separation.")
    else:
        st.warning("Clusters may overlap significantly.")

    # -------------------------------------------------
    # Editorial Insights
    # -------------------------------------------------
    st.subheader("📰 Editorial Insights")

    for row in summary_df.itertuples():
        first_keyword = row[3].split(",")[0]
        st.markdown(
            f"🟣 **Cluster {row[1]}** focuses on themes related to **{first_keyword}** and similar topics."
        )

    # -------------------------------------------------
    # Guidance Box
    # -------------------------------------------------
    st.info(
        "Articles grouped in the same cluster share similar vocabulary and themes. "
        "These clusters can support automatic tagging, content recommendations, "
        "and structured newsroom organization."
    )
