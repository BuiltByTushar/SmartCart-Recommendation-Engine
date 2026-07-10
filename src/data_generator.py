import pandas as pd
import random
from datetime import datetime, timedelta
import os

os.makedirs("data", exist_ok=True)

# ----------------------------
# CONFIGURATION
# ----------------------------

NUM_USERS = 1000
NUM_PRODUCTS = 500
NUM_INTERACTIONS = 50000

categories = [
    "Electronics",
    "Fashion",
    "Books",
    "Sports",
    "Home",
    "Beauty"
]

cities = [
    "Delhi",
    "Mumbai",
    "Bangalore",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "Ahmedabad"
]

brands = {
    "Electronics": ["Samsung", "Apple", "Sony", "HP", "Dell", "Lenovo"],
    "Fashion": ["Nike", "Adidas", "Puma", "Levis", "Zara"],
    "Books": ["Penguin", "Harper", "OReilly", "Pearson"],
    "Sports": ["Nike", "Adidas", "Yonex", "Cosco"],
    "Home": ["Philips", "Prestige", "Ikea", "Havells"],
    "Beauty": ["Loreal", "Lakme", "Maybelline", "Nivea"]
}

product_catalog = {
    "Electronics": [
        "Gaming Laptop",
        "Wireless Mouse",
        "Mechanical Keyboard",
        "Bluetooth Speaker",
        "Smartphone",
        "Smart Watch",
        "Noise Cancelling Headphones",
        "Gaming Monitor",
        "Tablet",
        "External SSD"
    ],

    "Books": [
        "Python Programming",
        "Machine Learning Basics",
        "Data Structures Guide",
        "Algorithms Handbook",
        "Database Systems",
        "Operating Systems",
        "Computer Networks",
        "Deep Learning Fundamentals",
        "System Design Interview",
        "Competitive Programming Guide"
    ],

    "Sports": [
        "Cricket Bat",
        "Football",
        "Basketball",
        "Tennis Racket",
        "Running Shoes",
        "Gym Gloves",
        "Yoga Mat",
        "Dumbbell Set",
        "Skipping Rope",
        "Badminton Racket"
    ],

    "Home": [
        "Microwave Oven",
        "Air Fryer",
        "Vacuum Cleaner",
        "Coffee Maker",
        "Water Purifier",
        "Dining Table",
        "Office Chair",
        "Study Table",
        "Mattress",
        "LED Lamp"
    ],

    "Fashion": [
        "Jeans",
        "T Shirt",
        "Jacket",
        "Sneakers",
        "Formal Shirt",
        "Hoodie",
        "Backpack",
        "Watch",
        "Sunglasses",
        "Cargo Pants"
    ],

    "Beauty": [
        "Face Wash",
        "Shampoo",
        "Moisturizer",
        "Lipstick",
        "Perfume",
        "Hair Oil",
        "Sunscreen",
        "Body Lotion",
        "Conditioner",
        "Serum"
    ]
}

interaction_types = [
    "view",
    "click",
    "wishlist",
    "cart",
    "purchase"
]

# ----------------------------
# USERS
# ----------------------------

users = []

for user_id in range(1, NUM_USERS + 1):
    users.append({
        "user_id": user_id,
        "age": random.randint(18, 60),
        "city": random.choice(cities),
        "preferred_category": random.choice(categories)
    })

users_df = pd.DataFrame(users)

# ----------------------------
# PRODUCTS
# ----------------------------

products = []

for product_id in range(1, NUM_PRODUCTS + 1):

    category = random.choice(categories)

    products.append({
        "product_id": product_id,
        "name": (
            random.choice(product_catalog[category])
            + f" {product_id}"
        ),
        "category": category,
        "brand": random.choice(brands[category]),
        "price": random.randint(500, 100000),
        "rating": round(random.uniform(3.0, 5.0), 1)
    })

products_df = pd.DataFrame(products)

# ----------------------------
# INTERACTIONS
# ----------------------------

interactions = []

for _ in range(NUM_INTERACTIONS):

    user = users_df.sample(1).iloc[0]

    # Users mostly interact with preferred category
    if random.random() < 0.8:
        candidate_products = products_df[
            products_df["category"] == user["preferred_category"]
        ]
    else:
        candidate_products = products_df

    product = candidate_products.sample(1).iloc[0]

    timestamp = (
        datetime.now()
        - timedelta(days=random.randint(0, 365))
    )

    interaction = random.choices(
        interaction_types,
        weights=[50, 25, 10, 10, 5],
        k=1
    )[0]

    interactions.append({
        "user_id": user["user_id"],
        "product_id": product["product_id"],
        "interaction_type": interaction,
        "timestamp": timestamp.strftime("%Y-%m-%d %H:%M:%S")
    })

interactions_df = pd.DataFrame(interactions)

# ----------------------------
# SAVE DATASETS
# ----------------------------

users_df.to_csv(
    "data/users.csv",
    index=False
)

products_df.to_csv(
    "data/products.csv",
    index=False
)

interactions_df.to_csv(
    "data/interactions.csv",
    index=False
)

print("\nDataset Generated Successfully\n")
print(f"Users        : {len(users_df)}")
print(f"Products     : {len(products_df)}")
print(f"Interactions : {len(interactions_df)}")