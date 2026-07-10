import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

products = pd.read_csv("data/products.csv")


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
    .astype(str)
)

products["features"] = (
    products["category"].astype(str)
    + " "
    + products["brand"].astype(str)
    + " "
    + products["price_bucket"].astype(str)
    + " rating_"
    + products["rating_bucket"]
)

vectorizer = TfidfVectorizer()

feature_matrix = vectorizer.fit_transform(
    products["features"]
)

similarity_matrix = cosine_similarity(
    feature_matrix
)

similarity_df = pd.DataFrame(
    similarity_matrix,
    index=products["product_id"],
    columns=products["product_id"]
)

def get_similar_products(product_id, top_n=5):

    similar_products = (
        similarity_df.loc[product_id]
        .sort_values(ascending=False)
        .iloc[1:top_n + 1]
    )

    return similar_products

def show_similar_products(product_id):

    target = products[
        products["product_id"] == product_id
    ].iloc[0]

    print("\nTarget Product:")
    print(
        f"{target['name']} | "
        f"{target['category']} | "
        f"{target['brand']}"
    )

    print("\nSimilar Products:\n")

    for pid, score in get_similar_products(product_id).items():

        product = products[
            products["product_id"] == pid
        ].iloc[0]

        print(
            f"{product['name']} | "
            f"{product['category']} | "
            f"{product['brand']} | "
            f"Similarity: {score:.2f}"
        )


show_similar_products(1)