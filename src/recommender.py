import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load data
user_product_matrix = pd.read_csv(
    "data/user_product_matrix.csv",
    index_col=0
)

products = pd.read_csv(
    "data/products.csv"
)

# Ensure indices are integers
user_product_matrix.index = user_product_matrix.index.astype(int)
user_product_matrix.columns = user_product_matrix.columns.astype(int)

# Compute similarity directly
user_similarity = cosine_similarity(user_product_matrix)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_product_matrix.index,
    columns=user_product_matrix.index
)


def recommend_products(user_id, top_n=10, neighbors=5):

    # Most similar users excluding self
    similar_users = (
        user_similarity_df.loc[user_id]
        .sort_values(ascending=False)
        .iloc[1:neighbors + 1]
        .index
    )

    # Products already interacted with
    user_products = set(
        user_product_matrix.loc[user_id][
            user_product_matrix.loc[user_id] > 0
        ].index
    )

    recommendation_scores = {}

    # Aggregate scores from similar users
    for similar_user in similar_users:

        for product_id, interaction_score in (
            user_product_matrix.loc[similar_user].items()
        ):

            if interaction_score > 0 and product_id not in user_products:

                similarity_weight = user_similarity_df.loc[
                    user_id,
                    similar_user
                ]

                recommendation_scores[product_id] = (
                    recommendation_scores.get(product_id, 0)
                    + interaction_score * similarity_weight
                )

    recommendations = sorted(
        recommendation_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    return recommendations


def show_recommendations(user_id):

    recommendations = recommend_products(user_id)

    print("\n" + "=" * 50)
    print(f"Recommendations for User {user_id}")
    print("=" * 50)

    for rank, (product_id, score) in enumerate(
        recommendations,
        start=1
    ):

        product = products[
            products["product_id"] == product_id
        ].iloc[0]

        print(
            f"{rank}. "
            f"{product['name']} | "
            f"{product['category']} | "
            f"{product['brand']} | "
            f"Score: {score:.2f}"
        )


show_recommendations(1)
