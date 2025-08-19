import os
from typing import List
import pandas as pd
import numpy as np


SEED = 42

NEW_CATEGORIES = {
    "bed_bath_table": ["bed_bath_table"],
    "health_beauty": ["health_beauty"],
    "sports_leisure": ["sports_leisure"],
    "furniture_decor": ["furniture_decor", "furniture_mattress_and_upholstery"],
    "computers_accessories": ["computers_accessories", "computers", "tablets_printing_image"],
    "housewares": ["housewares", "kitchen_dining_laundry_garden_furniture", "flowers"],
    "watches_gifts": ["watches_gifts"],
    "telephony": ["telephony", "fixed_telephony"],
    "garden_tools": ["garden_tools"],
    "auto": ["auto"],
    "toys_party": ["toys", "party_supplies"],
    "cool_stuff": ["cool_stuff"],
    "perfumery": ["perfumery"],
    "baby": ["baby", "diapers_and_hygiene"],
    "electronics": ["electronics"],
    "office_and_business_supplies": ["stationery", "industry_commerce_and_business"],
    "fashion_bags_accessories": ["fashion_bags_accessories"],
    "pet_shop": ["pet_shop"],
    "office_furniture": ["office_furniture"],
    "consoles_games": ["consoles_games"],
    "luggage_accessories": ["luggage_accessories"],
    "construction_tools": ["construction_tools_construction", "construction_tools_lights", "home_construction",
                           "costruction_tools_tools", "costruction_tools_garden", "construction_tools_safety"],
    "home_appliances": ["home_appliances", "home_appliances_2",
                        "small_appliances_home_oven_and_coffee", "small_appliances"],
    "musical_instruments": ["musical_instruments"],
    "books": ["books_general_interest", "books_imported", "books_technical"],
    "home_furniture": ["furniture_living_room", "furniture_bedroom"],
    "home_comfort": ["home_confort", "home_comfort_2"],
    "audiovisual_entertainment": ["audio", "cds_dvds_musicals", "music", "dvds_blu_ray"],
    "air_conditioning": ["air_conditioning"],
    "food_drinks": ["food_drink", "food", "drinks", "la_cuisine"],
    "fashion_shoes": ["fashion_shoes"],
    "agro_industry_and_commerce": ["agro_industry_and_commerce"],
    "art": ["art", "cine_photo", "arts_and_craftmanship"],
    "security": ["signaling_and_security", "security_and_services"],
    "christmas_supplies": ["christmas_supplies"],
    "fashion_clothes": ["fashion_male_clothing", "fashio_female_clothing",
                        "fashion_childrens_clothes", "fashion_underwear_beach", "fashion_sport"],
    "others": ["market_place", np.nan]
}


def load_merged_data(cols_to_return: List[str] = None) -> pd.DataFrame:
    """
    Merge data from multiple CSV files and return a DataFrame.
    
    Parameters:
    - cols_to_return (List[str], optional): List of column names to return. If None, return all columns.
    
    Returns:
    - pd.DataFrame: Merged DataFrame containing data from various CSV files.
    """
    sellers = pd.read_csv("data/sellers.csv")
    products = pd.read_csv("data/products.csv")
    orders = pd.read_csv("data/orders.csv")
    order_items = pd.read_csv("data/order_items.csv")
    order_payments = pd.read_csv("data/order_payments.csv")
    order_reviews = pd.read_csv("data/order_reviews.csv")
    customers = pd.read_csv("data/customers.csv")
    
    cat_names_translations = pd.read_csv("data/product_category_name_translation.csv")
    translations = (cat_names_translations
                    .set_index("product_category_name")
                    .to_dict(orient="dict")["product_category_name_english"])
    
    data = pd.merge(order_items, orders, on="order_id")
    data = pd.merge(data, order_payments, on="order_id")
    data = pd.merge(data, sellers, on="seller_id")
    data = pd.merge(data, products, on="product_id")
    data = pd.merge(data, order_reviews, on="order_id")
    data = pd.merge(data, customers, on="customer_id")

    data["en_product_category_name"] = data["product_category_name"].map(translations)
    data["approx_prod_size_cm3"] = (data.product_length_cm * data.product_height_cm
                                    * data.product_width_cm)

    return data[cols_to_return] if cols_to_return else data


def print_project_structure_tree(root_dir: str, indent: str = '',
                                 ignored: List[str] = [".ipynb_checkpoints","pycache", "dicts"]):
    """
    Print the directory structure of a project.
    
    Parameters:
    - root_dir (str): Root directory to start printing structure from.
    - indent (str, optional): Indentation for printing directory structure.
    - ignored (List[str], optional): List of directory names to ignore while printing structure.
    """
    print(indent + os.path.basename(root_dir) + '/')
    for item in sorted(os.listdir(root_dir)):
        item_path = os.path.join(root_dir, item)
        if any(substring in item_path for substring in ignored):
            continue
        else:
            if os.path.isdir(item_path):
                print_project_structure_tree(item_path, indent + '  ')
            else:
                print(indent + '  - ' + item)


def add_suffixes(col_names: List[str], stats_list: List[str]) -> List[str]:
    """
    Generate new column names by adding suffixes to given column names.
    
    Parameters:
    - col_names (List[str]): List of column names.
    - stats_list (List[str]): List of suffixes to add to column names.
    
    Returns:
    - List[str]: New column names with suffixes added.
    """
    new_column_names = []
    for col_name in col_names:
        for stat in stats_list:
            new_column_names.append(f"{col_name}_{stat}")
    return new_column_names


def reorganize_categories(data: pd.DataFrame, new_categories: dict = NEW_CATEGORIES
                         ) -> pd.DataFrame:
    """
    Reorganize categories in a DataFrame based on provided mappings.
    
    Parameters:
    - data (pd.DataFrame): Input DataFrame containing category information.
    - new_categories (dict, optional): Dictionary mapping old categories to new categories.
                                      If None, uses predefined NEW_CATEGORIES.
    
    Returns:
    - pd.DataFrame: DataFrame with categories reorganized based on the provided mappings.
    """
        
    for new_category, categories in new_categories.items():
        data.loc[data["en_product_category_name"].isin(categories), "new_category"] = new_category
    return data