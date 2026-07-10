import pandas as pd

users = pd.read_csv("data/users.csv")
products = pd.read_csv("data/products.csv")
interactions = pd.read_csv("data/interactions.csv")

weights = {
    "view": 1,
    "click": 2,
    "wishlist": 3,
    "cart": 4,
    "purchase": 5
}

interactions["rating"] = interactions[
    "interaction_type"
].map(weights)

interaction_matrix_data = (
    interactions
    .groupby(
        ["user_id", "product_id"]
    )["rating"]
    .sum()
    .reset_index()
)

user_product_matrix = interaction_matrix_data.pivot(
    index="user_id",
    columns="product_id",
    values="rating"
).fillna(0)

user_product_matrix.to_csv(
    "data/user_product_matrix.csv"
)

print(
    "Matrix Shape:",
    user_product_matrix.shape
)