from content_based import show_similar_products
from recommender import show_recommendations
from src.hybrid_recommender import show_hybrid_recommendations


def main():
    while True:
        print("\nSmartCart Recommendation Engine")
        print("1. Collaborative Recommendations")
        print("2. Content-Based Similar Products")
        print("3. Hybrid Recommendations")
        print("4. Exit")

        choice = input("\nChoose option: ")

        if choice == "1":
            user_id = int(input("User ID: "))
            show_recommendations(user_id)

        elif choice == "2":
            product_id = int(input("Product ID: "))
            show_similar_products(product_id)

        elif choice == "3":
            user_id = int(input("User ID: "))
            show_hybrid_recommendations(user_id)

        elif choice == "4":
            break


if __name__ == "__main__":
    main()