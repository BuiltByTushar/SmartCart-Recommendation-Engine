import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# ---------------------------
# Load data
# ---------------------------

products = pd.read_csv("data/products.csv")
user_product_matrix = pd.read_csv(
    "data/user_product_matrix.csv",
    index_col=0
)

user_product_matrix.index = (
    user_product_matrix.index.astype(int)
)

user_product_matrix.columns = (
    user_product_matrix.columns.astype(int)
)

# ---------------------------
# Collaborative Filtering
# ---------------------------

user_similarity = cosine_similarity(
    user_product_matrix
)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_product_matrix.index,
    columns=user_product_matrix.index
)

# ---------------------------
# Content Features
# ---------------------------

products["price_bucket"] = pd.cut(
    products["price"],
    bins=[0, 2000, 10000, 50000, 100000],
    labels=[
        "budget",
        "midrange",
        "premium",
        "luxury"
    ]
)

products["rating_bucket"] = (
    products["rating"]
    .round()
    .astype(int)
)

products["features"] = (
    products["name"].astype(str)
    + " "
    + products["category"].astype(str)
    + " "
    + products["brand"].astype(str)
    + " "
    + products["price_bucket"].astype(str)
    + " rating_"
    + products["rating_bucket"].astype(str)
)

vectorizer = TfidfVectorizer()

feature_matrix = vectorizer.fit_transform(
    products["features"]
)

content_similarity = cosine_similarity(
    feature_matrix
)

content_similarity_df = pd.DataFrame(
    content_similarity,
    index=products["product_id"],
    columns=products["product_id"]
)

def hybrid_recommend(
    user_id,
    top_n=10,
    collaborative_weight=0.7,
    content_weight=0.3
):

    collaborative_scores = {}

    similar_users = (
        user_similarity_df.loc[user_id]
        .sort_values(ascending=False)
        .iloc[1:6]
        .index
    )

    user_products = set(
        user_product_matrix.loc[user_id][
            user_product_matrix.loc[user_id] > 0
        ].index
    )

    # Collaborative scores
    for similar_user in similar_users:

        similarity = user_similarity_df.loc[
            user_id,
            similar_user
        ]

        for product_id, score in (
            user_product_matrix.loc[
                similar_user
            ].items()
        ):

            if (
                score > 0 and
                product_id not in user_products
            ):

                collaborative_scores[
                    product_id
                ] = (
                    collaborative_scores.get(
                        product_id,
                        0
                    )
                    + similarity * score
                )

    # Content scores
    content_scores = {}

    for purchased_product in user_products:

        similar_products = (
            content_similarity_df[
                purchased_product
            ]
            .sort_values(
                ascending=False
            )
            .iloc[1:11]
        )

        for pid, similarity in (
            similar_products.items()
        ):

            if pid not in user_products:

                content_scores[pid] = (
                    content_scores.get(
                        pid,
                        0
                    )
                    + similarity
                )

    # Merge scores
    final_scores = {}

    all_products = (
        set(collaborative_scores.keys())
        |
        set(content_scores.keys())
    )

    for pid in all_products:

        final_scores[pid] = (
            collaborative_weight
            * collaborative_scores.get(
                pid,
                0
            )
            +
            content_weight
            * content_scores.get(
                pid,
                0
            )
        )

    recommendations = sorted(
        final_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    return recommendations

def show_hybrid_recommendations(
    user_id
):

    print("\nHybrid Recommendations\n")

    recommendations = hybrid_recommend(
        user_id
    )

    for rank, (
        pid,
        score
    ) in enumerate(
        recommendations,
        start=1
    ):

        product = products[
            products["product_id"] == pid
        ].iloc[0]

        print(
            f"{rank}. "
            f"{product['name']} | "
            f"{product['category']} | "
            f"{product['brand']} | "
            f"{score:.2f}"
        )


show_hybrid_recommendations(1)