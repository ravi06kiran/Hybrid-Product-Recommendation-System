import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

# -----------------------------
# 1. REALISTIC DATA GENERATOR
# -----------------------------
CATEGORIES = ['Electronics', 'Books', 'Clothing', 'Beauty', 'Home', 'Toys']
INTERACTION_WEIGHTS = {'view': 1.0, 'add_to_cart': 3.0, 'purchase': 5.0}


def generate_realistic_data(num_users=50, num_products=40, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    # Create Products with unique IDs
    product_ids = random.sample(range(1000, 9999), num_products)
    products = []
    for pid in product_ids:
        cat = random.choice(CATEGORIES)
        price = round(random.uniform(10, 1000), 2)
        rating = round(random.uniform(2.5, 5.0), 1)
        popularity = random.randint(10, 100)
        products.append({
            'product_id': pid,
            'product_name': f"{cat} Item {pid}",
            'category': cat,
            'price': price,
            'rating': rating,
            'popularity_score': popularity
        })
    products_df = pd.DataFrame(products)

    # Create Users
    users = []
    for uid in range(1, num_users + 1):
        users.append({
            'user_id': uid,
            'age': random.randint(18, 65),
            'location': random.choice(['Delhi', 'Mumbai', 'Chennai', 'Hyderabad', 'Bengaluru']),
            'preferred_categories': random.sample(CATEGORIES, k=random.randint(1, 2))
        })
    users_df = pd.DataFrame(users)

    # Create Interactions with 80% Preference Affinity (so Collaborative Filtering learns real patterns)
    interactions = []
    start_dt = datetime(2025, 1, 1)
    for _, user in users_df.iterrows():
        pref_prods = products_df[products_df['category'].isin(user['preferred_categories'])]['product_id'].tolist()
        other_prods = products_df[~products_df['category'].isin(user['preferred_categories'])]['product_id'].tolist()

        num_events = random.randint(6, 18)
        for _ in range(num_events):
            # 80% chance to pick from preferred categories
            if pref_prods and (random.random() < 0.8 or not other_prods):
                pid = random.choice(pref_prods)
            else:
                pid = random.choice(other_prods)

            itype = random.choices(['view', 'add_to_cart', 'purchase'], weights=[0.6, 0.25, 0.15])[0]
            ts = start_dt + timedelta(days=random.randint(0, 360))
            interactions.append({
                'user_id': user['user_id'],
                'product_id': pid,
                'interaction_type': itype,
                'weight': INTERACTION_WEIGHTS[itype],
                'timestamp': ts
            })

    interactions_df = pd.DataFrame(interactions)
    return users_df, products_df, interactions_df


# -----------------------------
# 2. CONTENT-BASED ENGINE
# -----------------------------
def build_content_similarity(products_df):
    df = products_df.copy()
    # Combine category text with normalized price and rating
    tfidf = TfidfVectorizer()
    cat_matrix = tfidf.fit_transform(df['category']).toarray()

    scaler = MinMaxScaler()
    num_features = scaler.fit_transform(df[['price', 'rating']])

    feature_matrix = np.hstack([cat_matrix, num_features])
    sim_matrix = cosine_similarity(feature_matrix)
    return pd.DataFrame(sim_matrix, index=df['product_id'], columns=df['product_id'])


# -----------------------------
# 3. ITEM-BASED COLLABORATIVE ENGINE
# -----------------------------
def build_collaborative_similarity(interactions_df, all_product_ids):
    # Aggregate weighted interactions per (user, product)
    user_item = interactions_df.pivot_table(
        index='user_id',
        columns='product_id',
        values='weight',
        aggfunc='sum',
        fill_value=0.0
    )
    # Ensure all products exist as columns even if zero interactions yet
    user_item = user_item.reindex(columns=all_product_ids, fill_value=0.0)

    # Item-Item Cosine Similarity (transpose so rows = products)
    item_sim = cosine_similarity(user_item.T)
    item_sim_df = pd.DataFrame(item_sim, index=all_product_ids, columns=all_product_ids)
    return user_item, item_sim_df


# -----------------------------
# 4. HYBRID RECOMMENDER + COLD START
# -----------------------------
def recommend_products(user_id, users_df, products_df, user_item, content_sim, collab_sim, top_n=5, alpha=0.7):
    user_row = users_df[users_df['user_id'] == user_id].iloc[0]

    # Check if user has interaction history
    if user_id not in user_item.index or user_item.loc[user_id].sum() == 0:
        # Cold-Start Fallback: Preferred categories + popularity * rating
        candidates = products_df[products_df['category'].isin(user_row['preferred_categories'])].copy()
        candidates['score'] = candidates['popularity_score'] * candidates['rating']
        return candidates.sort_values('score', ascending=False).head(top_n), "Cold-Start (Preference + Popularity)"

    user_ratings = user_item.loc[user_id]
    interacted_items = user_ratings[user_ratings > 0]

    # Weighted sum of similarities to items the user already liked
    collab_scores = collab_sim[interacted_items.index].dot(interacted_items)
    content_scores = content_sim[interacted_items.index].dot(interacted_items)

    # Normalize both score vectors to [0, 1] before blending
    if collab_scores.max() > 0:
        collab_scores = collab_scores / collab_scores.max()
    if content_scores.max() > 0:
        content_scores = content_scores / content_scores.max()

    hybrid_scores = alpha * collab_scores + (1 - alpha) * content_scores

    # Filter out products the user already purchased/interacted with
    hybrid_scores = hybrid_scores.drop(index=interacted_items.index, errors='ignore')
    top_ids = hybrid_scores.sort_values(ascending=False).head(top_n).index

    recs = products_df[products_df['product_id'].isin(top_ids)].copy()
    recs['match_score'] = recs['product_id'].map(hybrid_scores).round(3)
    return recs.sort_values('match_score', ascending=False), f"Hybrid (Alpha={alpha})"


# -----------------------------
# 5. STREAMLIT UI
# -----------------------------
if __name__ == '__main__':
    st.title("Hybrid Product Recommendation Engine")
    users_df, products_df, interactions_df = generate_realistic_data()

    content_sim = build_content_similarity(products_df)
    user_item, collab_sim = build_collaborative_similarity(interactions_df, products_df['product_id'].tolist())

    selected_user = st.selectbox("Select User ID:", users_df['user_id'].tolist())
    alpha = st.slider("Collaborative vs Content Weight (Alpha):", 0.0, 1.0, 0.7)

    user_info = users_df[users_df['user_id'] == selected_user].iloc[0]
    st.write(f"**Preferred Categories:** {', '.join(user_info['preferred_categories'])}")

    recs, mode = recommend_products(selected_user, users_df, products_df, user_item, content_sim, collab_sim, alpha=alpha)
    st.subheader(f"Top Recommendations ({mode})")
    st.dataframe(recs)
    
