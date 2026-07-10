import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

user_product_matrix = pd.read_csv(
    "data/user_product_matrix.csv",
    index_col=0
)

user_similarity = cosine_similarity(
    user_product_matrix
)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_product_matrix.index,
    columns=user_product_matrix.index
)

print(user_similarity_df.iloc[:5, :5])

user_similarity_df.to_csv(
    "data/user_similarity.csv"
)

# -----------------------------------
# Find similar users
# -----------------------------------

def get_similar_users(user_id, top_n=5):
    similar_users = (
        user_similarity_df.loc[user_id]
        .sort_values(ascending=False)
        .iloc[1:top_n+1]
    )

    return similar_users

print("\nUsers similar to User 1:\n")
print(get_similar_users(1)) 