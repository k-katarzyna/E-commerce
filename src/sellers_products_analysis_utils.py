from random import sample
from typing import List
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.spines.right'] = False

__all__ = [
    "aggregate_sellers_data",
    "top_and_bottom_sellers",
    "leaders_outsiders_by_state",
    "sale_by_states",
    "sale_by_city",
    "sale_by_category",
    "sellers_vs_ratings",
    "aggregate_category_data",
    "get_best_products_data",
    "plot_share_charts",
    "compare_features",
    "get_products_data"
]

PALETTE = sns.color_palette("Set2")


def unsuccessful_orders_percent(status_counts: pd.Series) -> float:
    """Calculate the percentage of unsuccessful orders out of total orders."""   
    canceled_or_unavailable = status_counts.get("canceled", 0) + status_counts.get("unavailable", 0)
    total_orders = status_counts.sum()
    if total_orders == 0:
        return 0
    return canceled_or_unavailable / total_orders


def aggregate_sellers_data(data: pd.DataFrame):
    """
    Aggregate data for sellers, calculating various statistics such as turnover,
    number of products sold and average review score.
    """
    data = data.copy()
    
    sellers_agg_data = (data
                        .groupby(["seller_state", "seller_city", "seller_id"])
                        .agg({"seller_id": lambda x: x.iloc[0][-6:],
                              "price": ["sum", "min", "max", "mean"],
                              "product_id": ["size", "nunique"],
                              "order_id": "nunique",
                              "customer_id": "nunique",
                              "review_score": "mean",
                              "order_status": lambda x: unsuccessful_orders_percent(x.value_counts()),
                              "en_product_category_name": ["nunique", lambda x: pd.Series.mode(x, dropna=False).iloc[0]],
                              "product_description_lenght": "mean",
                              "product_photos_qty": "mean",
                              "product_weight_g": ["min", "max", "mean", "std"],
                              "approx_prod_size_cm3": ["min", "max", "mean", "std"],
                              })
                        .set_axis(["short_seller_id", "total_turnover", "min_prod_price", "max_prod_price",
                                   "mean_prod_price", "total_prod_sold", "n_unique_prod_sold", "total_orders",
                                   "total_customers", "average_score", "unsuccesful_orders", "n_unique_categories",
                                   "main_category", "av_prod_descr_lenght", "av_prod_photos_qty", "min_prod_weight",
                                   "max_prod_weight", "av_prod_weight", "std_prod_weight", "min_prod_size", "max_prod_size",
                                   "av_prod_size", "std_prod_size"],
                                   axis=1)
                        .reset_index()
                       )
    return sellers_agg_data


def top_and_bottom_sellers(sellers_data: pd.DataFrame):
    """Visualize the top and bottom 10 sellers by turnover using bar plots."""    
    sorted_data = sellers_data.sort_values(by="total_turnover", ascending=False)
    top_sellers = sorted_data.head(10)
    bottom_sellers = sorted_data.tail(10)
    state_colors = {state: PALETTE[i] for i, state in enumerate(["BA", "SP", "SC", "PR", "RJ", "MG"])}
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    
    sns.barplot(x="short_seller_id", y="total_turnover", data=top_sellers,
                hue="seller_state", ax=axes[0], palette=state_colors)
    axes[0].set_title("Top 10 Sellers by Turnover")
    axes[0].set_xlabel("Seller short Id (last 6 characters)")
    axes[0].set_ylabel("Turnover")
    axes[0].tick_params(axis="x", rotation=45)
    
    sns.barplot(x="short_seller_id", y="total_turnover", data=bottom_sellers,
                hue="seller_state", ax=axes[1], palette=state_colors)
    axes[1].set_title("Bottom 10 Sellers by Turnover")
    axes[1].set_xlabel("Seller short Id (last 6 characters)")
    axes[1].set_ylabel("Turnover")
    axes[1].tick_params(axis="x", rotation=45)
    
    plt.tight_layout()
    plt.show()


def leaders_outsiders_by_state(sellers_data: pd.DataFrame):
    """Visualize the sales leaders and outsiders by state using bar plots."""
    sellers_data = sellers_data.copy()
    
    leaders = sellers_data.groupby("seller_state_agg").apply(lambda x: x.nlargest(3, "total_turnover")).reset_index(drop=True)
    outsiders = sellers_data.groupby("seller_state_agg").apply(lambda x: x.nsmallest(3, "total_turnover")).reset_index(drop=True)
    
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=True)
    
    bar_width = 0.3
    bar_space = 0.01
    group_space = 0.1
    
    ax0 = axes[0]
    states = leaders["seller_state_agg"].unique()
    num_states = len(states)
    x_leader = np.arange(num_states) * ((3 * bar_width + 2 * bar_space) + group_space) + bar_width / 2
    for i, state in enumerate(states):
        data = leaders[leaders["seller_state_agg"] == state]
        positions = x_leader[i] + np.arange(3) * (bar_width + bar_space)
        ax0.bar(positions, data["total_turnover"], bar_width, label=f"{state}", color=PALETTE[i])
        for j, short_seller_id in enumerate(data["short_seller_id"]):
            ax0.annotate(short_seller_id, xy=(positions[j], data["total_turnover"].iloc[j]), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=9,
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.5))
    ax0.set_title("Sale leaders by states")
    ax0.set_ylabel("Total turnover")
    ax0.set_xticks([])
    ax0.legend()
    ax0.grid(True, linestyle=':', linewidth=0.4)
    
    ax1 = axes[1]
    states = outsiders["seller_state_agg"].unique()
    num_states = len(states)
    x_outsider = np.arange(num_states) * ((3 * bar_width + 2 * bar_space) + group_space) + bar_width / 2
    for i, state in enumerate(states):
        data = outsiders[outsiders["seller_state_agg"] == state]
        positions = x_outsider[i] + np.arange(3) * (bar_width + bar_space)
        ax1.bar(positions, data["total_turnover"], bar_width, label=f"{state}", color=PALETTE[i])
        for j, short_seller_id in enumerate(data["short_seller_id"]):
            ax1.annotate(short_seller_id, xy=(positions[j], data["total_turnover"].iloc[j]), xytext=(0, 3),
                         textcoords="offset points", ha='center', va='bottom', fontsize=9,
                         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.5))
    ax1.set_title("Sale outsiders by states")
    ax1.set_ylabel("Total turnover")
    ax1.set_xticks([])
    ax1.legend()
    ax1.grid(True, linestyle=':', linewidth=0.4)
    
    plt.tight_layout()
    plt.show()


def sale_by_states(sellers_data: pd.DataFrame):
    """Visualize the total turnover and total number of sold products by state using bar plots."""
    sellers_data = sellers_data.copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    grouped_by_state = sellers_data.groupby("seller_state_agg").sum().sort_values(by="total_turnover", ascending=False)
    charts_params = {"xlabel": "State", "color": PALETTE,
                     "width": 0.8, "legend": False}
    grouped_by_state.plot.bar(y="total_turnover", ax=axes[0], ylabel="Total turnover",
                              **charts_params)
    axes[0].ticklabel_format(style='plain', axis='y')
    axes[0].set_title("Total Turnover by State")
    axes[0].tick_params(axis="x", rotation=45)
    grouped_by_state.plot.bar(y="total_prod_sold", ax=axes[1], ylabel="Total number of sold products",
                              **charts_params)
    axes[1].set_title("Total Number of Sold Products by State")
    axes[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.show()


def sale_by_city(sellers_data: pd.DataFrame):
    """Visualize the top cities in sales within the state of São Paulo using bar plots."""
    sellers_data = sellers_data.copy()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    plt.suptitle("Leader cities in sale (SP state)")
    grouped_by_city = sellers_data[sellers_data.seller_state == "SP"].groupby("seller_city").sum()
    turnovers = grouped_by_city.sort_values(by="total_turnover", ascending=False).head(10)
    sold_products = grouped_by_city.sort_values(by="total_prod_sold", ascending=False).head(10)
    palette = sns.color_palette("Set2")
    charts_params = {"xlabel": "City", "color": PALETTE,
                     "width": 0.8, "legend": False}
    turnovers.plot.bar(y="total_turnover", ax=axes[0], ylabel="Total turnover",
                              **charts_params)
    axes[0].ticklabel_format(style='plain', axis='y')
    axes[0].set_title("Total Turnover by City")
    axes[0].set_xticklabels(labels=turnovers.index, rotation=45)
    sold_products.plot.bar(y="total_prod_sold", ax=axes[1],
                           ylabel="Total number of sold products",
                              **charts_params)
    axes[1].set_title("Total Number of Sold Products by City")
    axes[1].set_xticklabels(labels=sold_products.index, rotation=45)
    plt.tight_layout()
    plt.show()


def sellers_vs_ratings(data: pd.DataFrame):
    """
    Visualize the distribution of average seller scores and the relationship between average
    seller score and the percentage of failed orders.
    """
    fig, ax = plt.subplots(1, 2, figsize=(14, 4))
    ax[0].hist(data.average_score, color="steelblue")
    ax[0].set_title("Distribution of average seller scores.")
    ax[0].set_ylabel("Counts")
    ax[0].set_xlabel("Average score")
    ax[1].scatter(data.unsuccesful_orders, data.average_score, color="steelblue")
    ax[1].set_xscale("log")
    ax[1].set_title("Average seller score vs percent of failed orders.")
    ax[1].set_ylabel("Average score")
    ax[1].set_xlabel("% of unsuccesful (canceled or unavailable) orders")
    plt.tight_layout()
    plt.show()


def aggregate_category_data(data: pd.DataFrame,
                            category_names_col: str = "new_category"
                           ) -> pd.DataFrame:
    """
    Aggregate data for categories, calculating various statistics such as turnover, number
    of products sold and average product weight.
    
    Parameters:
    - data (pd.DataFrame): DataFrame containing category data.
    - category_names_col (str, optional): Column name specifying category names.
    
    Returns:
    - pd.DataFrame: DataFrame containing aggregated statistics for each category.
    """
    statistics = ["min", "max", "mean", "median", "std"]
    data = data.copy()
    
    category_statistics = (data
                           .groupby(category_names_col, dropna=False)
                           .agg({"price": ["size", "sum"] + statistics,
                                 "product_id": ["nunique", lambda x: pd.Series.mode(x, dropna=False).iloc[0]],
                                 "order_id": "size",
                                 "product_description_lenght": "mean",
                                 "product_photos_qty": "mean",
                                 "product_weight_g": statistics,
                                 "approx_prod_size_cm3": statistics})
                           .set_axis(["total_n_prod", "total_turnover", "std_prod_price", "min_prod_price",
                                      "max_prod_price", "av_prod_price", "median_prod_price", "n_unique_products",
                                      "1st_product_id", "n_orders", "av_prod_descr_lenght", "av_prod_photos_qty",
                                      "min_prod_weight", "max_prod_weight", "av_prod_weight", "median_prod_weight",
                                      "std_prod_weight", "min_prod_size", "max_prod_size", "av_prod_size",
                                      "median_prod_size", "std_prod_size"],
                                     axis=1))
    return category_statistics


def sale_by_category(category_data: pd.DataFrame):
    """
    Visualize the top 25 categories by total turnover and total number of sold products
    using bar plots.
    """
    top_25_categories = category_data.sort_values(by='total_turnover', ascending=False).head(25)
    
    fig, axes = plt.subplots(2, 1, figsize=(18, 10))
    charts_params = {"xlabel": "", "color": PALETTE,
                     "width": 0.8, "legend": False}
    top_25_categories.plot.bar(y="total_turnover", ax=axes[0], ylabel="Total turnover",
                              **charts_params)
    axes[0].ticklabel_format(style="plain", axis="y")
    axes[0].set_xticklabels(labels=top_25_categories.index, rotation=60)
    axes[0].set_title("Total Turnover by Categories")
    top_25_categories.plot.bar(y="total_n_prod", ax=axes[1], ylabel="Total number of sold products",
                              **charts_params)
    axes[1].set_title("Total Number of Sold Products by Category")
    axes[1].set_xticklabels(labels=top_25_categories.index, rotation=60)
    plt.tight_layout()
    plt.show()


def get_best_products_data(data: pd.DataFrame, best_product_ids: list
                          ) -> pd.DataFrame:
    """
    Extract data for the best selling products from the provided DataFrame.
    
    Parameters:
    - data (pd.DataFrame): DataFrame containing product data.
    - best_product_ids (list): List of product IDs for the best selling products.
    
    Returns:
    - pd.DataFrame: DataFrame containing data for the best selling products.
    """
    data = data.copy()
    best_products_data = (
        data[data.product_id.isin(best_product_ids)]
        .groupby(["product_id", "new_category"])
        .agg({
            "order_id": ["size", "nunique"],
            "price": ["mean", "sum"],
            "freight_value": "mean",
            "product_description_lenght": "mean",
            "product_photos_qty": "mean",
            "product_weight_g": "mean",
            "approx_prod_size_cm3": "mean",
            "review_score": "mean"
        })
        .set_axis(["n_sold", "n_orders", "price", "turnover", "freight_value",
                   "product_description_lenght", "product_photos_qty",
                   "product_weight_g", "approx_prod_size_cm3", "mean_score"],
                  axis=1)
        .sort_values(by="price")
    )
    return best_products_data


def plot_share_charts(best_prod_data: pd.DataFrame, category_data: pd.DataFrame,
                      selected_categories: List[str] = None):
    """
    Plot pie charts to visualize the share in category turnover/total number of products
    for the best selling products in 4 randomly selected categories.
    """
    fig, axes = plt.subplots(2, 4, figsize=(12, 8))
    if selected_categories is None:
        selected_categories = sample(list(category_data.index), 4)

    for i, category in enumerate(selected_categories):
        product_turnover = best_prod_data.loc[(slice(None), category), "turnover"].sum()
        category_turnover = category_data.loc[category, "total_turnover"]
        percentage = (product_turnover / category_turnover) * 100

        ax = axes[0, i]
        ax.pie([percentage, 100 - percentage], autopct="%1.1f%%", startangle=90, colors=PALETTE[1:])
        ax.set_title(category, fontsize=8.5)

    for i, category in enumerate(selected_categories):
        product_sold_share = best_prod_data.loc[(slice(None), category), "n_sold"].sum()
        category_sold_share = category_data.loc[category, "total_n_prod"]
        percentage = (product_sold_share / category_sold_share) * 100

        ax = axes[1, i]
        ax.pie([percentage, 100 - percentage], autopct="%1.1f%%", startangle=90, colors=PALETTE[1:])
        ax.set_title(category, fontsize=8.5)

    fig.legend(["Best product", "Other products"], loc="center right", bbox_to_anchor=(1.1, 0.55))

    fig.text(0.5, 0.97, "Share in Category Turnover for Best Selling Product",
             ha='center', va='center', fontsize=11)
    fig.text(0.5, 0.52, "Share in Category Total Sold Count for Best Selling Product",
             ha='center', va='center', fontsize=11)

    plt.tight_layout()
    plt.show()

    return selected_categories


def compare_features(best_prod_data: pd.DataFrame, category_data: pd.DataFrame, categories: List[str]):
    """
    Compare features between best selling products and category averages for given categories.

    Parameters:
        best_prod_data (pd.DataFrame): DataFrame containing data for best selling products.
        category_data (pd.DataFrame): DataFrame containing data for product categories.
        categories (List[str]): List of categories to compare.
    """
    legend_labels = ['Category Avg', 'Best Selling']
    for category in categories:
        fig, axes = plt.subplots(1, 3, figsize=(12, 2.5))
        fig.suptitle(category, fontsize=11)

        cat_avg_price = category_data.loc[category, "av_prod_price"]
        cat_avg_weight = category_data.loc[category, "av_prod_weight"]
        cat_avg_size = category_data.loc[category, "av_prod_size"]

        best_prod_price = best_prod_data.loc[(slice(None), category), "price"]
        best_prod_weight = best_prod_data.loc[(slice(None), category), "product_weight_g"]
        best_prod_size = best_prod_data.loc[(slice(None), category), "approx_prod_size_cm3"]

        colors = sample(PALETTE, 2)

        for ax, category_avg, best_selling, title in zip(axes, 
                                                         [cat_avg_price, cat_avg_weight, cat_avg_size], 
                                                         [best_prod_price.mean(), best_prod_weight.mean(), best_prod_size.mean()], 
                                                         ['Price', 'Weight [g]', 'Size [cm3]']):
            ax.bar(legend_labels, [category_avg, best_selling], color=colors)
            ax.set_title(title, fontsize=8)
            ax.set_xticklabels("")
            
        legend_patches = [mpatches.Patch(color=color, label=label) for color, label in zip(colors, legend_labels)]
        fig.legend(handles=legend_patches, loc="upper right", fontsize=9)

        plt.tight_layout()
        plt.show()


def get_products_data(data: pd.DataFrame) -> pd.DataFrame:
    """Extract aggregated data for products from the provided DataFrame."""
    data = data.copy()
    product_data = (data
                   .groupby(["product_id"])
                   .agg({"price":["mean", "sum", "size"],
                         "product_name_lenght": "mean",
                         "product_description_lenght": "mean",
                         "product_photos_qty": "mean",
                         "product_weight_g": "mean",
                         "approx_prod_size_cm3": "mean",
                         "review_score": "mean"})
                   .set_axis(["mean_price", "turnover", "n_prod_sold", "product_name_lenght",
                             "product_description_lenght", "product_photos_qty",
                             "product_weight_g", "approx_prod_size_cm3", "av_rating"],
                             axis=1))
    return product_data