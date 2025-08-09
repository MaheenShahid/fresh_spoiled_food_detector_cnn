import os
import shutil
from icrawler.builtin import BingImageCrawler

# ✅ Updated keywords for each category
categories = {
    "fresh_fruits": [
        "fresh ripe apples", "bright red apples", "apple orchard harvest",
        "fresh yellow bananas", "bunch of ripe bananas", "bananas in kitchen",
        "fresh green grapes", "grapevine with grapes", "bunch of green grapes",
        "fresh oranges on tree", "orange fruit with leaves", "peeled orange slices",
        "ripe mango closeup", "fresh sliced mango", "mango fruit on tree"
    ],
    "spoiled_fruits": [
        "rotten apples close up", "apple with mold", "banana with black spots",
        "rotten bananas bunch", "grapes with fungus", "spoiled grape bunch",
        "orange with mold", "spoiled mango fruit", "mango with black spots"
    ],
    "fresh_vegetables": [
        "fresh green spinach leaves", "spinach bundle", "fresh ripe tomatoes",
        "red tomato bunch", "fresh orange carrots", "carrot bunch from farm",
        "green bell peppers", "red bell pepper fresh", "green broccoli closeup"
    ],
    "spoiled_vegetables": [
        "spoiled spinach leaves", "rotten tomato close up", "carrots with mold",
        "spoiled bell pepper", "broccoli turning yellow", "cabbage with brown spots"
    ],
    "fresh_bread": [
        "freshly baked bread loaf", "crispy toast bread", "soft sandwich bread",
        "white bread sliced", "fresh french baguette", "multigrain bread loaf"
    ],
    "spoiled_bread": [
        "bread with green mold", "moldy slice of bread", "stale burnt toast",
        "spoiled baguette", "old bread with fungus", "moldy sandwich bread"
    ],
    "fresh_dairy": [
        "fresh milk in glass", "fresh block of cheese", "mozzarella cheese slice",
        "yogurt in ceramic bowl", "fresh paneer cubes", "soft yellow butter"
    ],
    "spoiled_dairy": [
        "milk gone bad", "curdled spoiled milk", "cheese with mold",
        "expired yogurt cup", "rotten butter slice", "sour cream spoiled"
    ]
}

images_per_keyword = 30
base_dir = "dataset"

for category, keywords in categories.items():
    category_dir = os.path.join(base_dir, category)
    os.makedirs(category_dir, exist_ok=True)
    existing_images = len(os.listdir(category_dir))

    print(f"\n📂 Category: {category} ({existing_images} existing images)")

    # Skip category if already has enough images
    if existing_images >= images_per_keyword * len(keywords):
        print(f"✔️ Skipping {category} — already has enough images.\n")
        continue

    for keyword in keywords:
        print(f"   🔍 {keyword}")

        # Stop if category is full
        if len(os.listdir(category_dir)) >= images_per_keyword * len(keywords):
            print("   ✅ Category full. Skipping rest of keywords.\n")
            break

        temp_dir = os.path.join(category_dir, "__temp__")
        os.makedirs(temp_dir, exist_ok=True)

        try:
            crawler = BingImageCrawler(storage={"root_dir": temp_dir})
            crawler.crawl(keyword=keyword, max_num=images_per_keyword)

            for i, filename in enumerate(os.listdir(temp_dir)):
                src_path = os.path.join(temp_dir, filename)
                dst_filename = f"{keyword.replace(' ', '_')}_{i+1}.jpg"
                dst_path = os.path.join(category_dir, dst_filename)

                if not os.path.exists(dst_path):
                    shutil.move(src_path, dst_path)

        except Exception as e:
            print(f"❌ Error downloading '{keyword}': {e}")

        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"✅ Finished category: {category}")

print("\n🎉 All done! Dataset updated with new images.")
