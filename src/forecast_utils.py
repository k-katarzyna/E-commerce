from typing import List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsforecast import StatsForecast
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False


def autocorrelation_plot(time_series: pd.Series, lags: int):
    """
    Plot the Autocorrelation Function (ACF) and Partial Autocorrelation Function (PACF)
    of a time series.
    """    
    plt.figure(figsize=(20, 8))
    plt.subplot(221)
    plot_acf(time_series, ax=plt.gca(), lags=lags)
    plt.title(f"ACF for {time_series.name}")
    plt.subplot(222)
    plot_pacf(time_series, ax=plt.gca(), lags=lags)
    plt.title(f"PACF for {time_series.name}")
    plt.tight_layout()
    plt.show()


def split_ts_data(data: pd.DataFrame, train_cutoff_date: str, val_cutoff_date: str):
    """
    Split time series data into training and validation sets.

    Args:
        data (DataFrame): The time series data to split.
        train_cutoff_date (str): The cutoff date for the training set.
        val_cutoff_date (str): The cutoff date for the validation set.

    Returns:
        tuple: A tuple containing training set, test set, validation training set,
        validation test set, test set length, and validation test set length.
    """
    train = data.loc[lambda x: x["ds"] < train_cutoff_date]
    test = data.loc[lambda x: x["ds"] >= train_cutoff_date]
    val_train = train.loc[lambda x: x["ds"] < val_cutoff_date]
    val_test = train.loc[lambda x: x["ds"] >= val_cutoff_date]
    h_test = test["ds"].nunique()
    h_val = val_test["ds"].nunique()
    
    print(f"Full dataset: {data['ds'].nunique()} weeks.")
    print(f"Test size: {h_test} weeks, {len(test)/len(data):.1%} of data.")
    print(f"Validation size: {h_val} weeks, {len(val_test)/len(train):.1%} of training data.")

    return train, test, val_train, val_test, h_test, h_val


def validate_automodels(auto_models: list, val_train: pd.DataFrame, val_test: pd.DataFrame, h_val: int):
    """
    Validate autoML models.

    Args:
        auto_models (list): List of autoML models to validate.
        val_train (DataFrame): Training data for validation.
        val_test (DataFrame): Test data for validation.
        h_val (int): Length of the validation test set.

    Returns:
        DataFrame: Validation results of the autoML models.
    """
    model = StatsForecast(models=auto_models,
                          freq="7D", n_jobs=-1)
    
    model.fit(df=val_train)
    results = model.predict(h_val, level=[90])
    
    auto_models_results = {}
    for model in auto_models:
        name = model.__class__.__name__
        mae = mean_absolute_error(val_test["y"].values,
                                  results[name].values)
        rmse = root_mean_squared_error(val_test["y"].values,
                                       results[name].values)
        auto_models_results[name] = [mae, rmse]
        
    val_results = pd.DataFrame(auto_models_results, index=["MAE", "RMSE"]).T
    
    print("Validation mean models' results:")
    return val_results


def evaluate_model(model, train: pd.DataFrame, test: pd.DataFrame,
                   horizon: int, end_test_date, model_name: str):
    """
    Evaluate the performance of a model on the test set.

    Args:
        model: The StatsForecast model to evaluate.
        train (DataFrame): The training data.
        test (DataFrame): The test data.
        horizon (int): The forecasting horizon.
        end_test_date (str): The end date of the test set.
        model_name (str): The name of the model.

    Returns:
        tuple: A tuple containing the forecast results and the trained model.
    """
    model.fit(df=train)
    results = model.predict(horizon, level=[90])
    
    mae = mean_absolute_error(test["y"].values,
                              results.loc[lambda x: x["ds"] <= end_test_date][model_name].values)
    rmse = root_mean_squared_error(test["y"].values,
                                   results.loc[lambda x: x["ds"] <= end_test_date][model_name].values)
    print("Mean model's results on test set:")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

    return results, model


def shift_data(data: pd.DataFrame, target_shift: int,
               target_lags: List[int] = None,
               rolling: List[int] = None
              ) -> pd.DataFrame:
    """
    Shift data to predict a specified number of steps ahead.
    
    Parameters:
    data
    target_shift: Number of steps ahead to predict. Category statistics will be shifted by the appropriate number of steps.
    target_lags: The lagged target variable you want to obtain. The smallest value should be equal to or larger than
            the target shift to avoid data leakage. It should align with the values of columns with category statistics.
    rolling: Magnitude of moving sum windows, starting from the first column of target lags.
    """
    shifted_dataframes = []

    for unique_id in data.unique_id.unique():
        category_data = data[data.unique_id == unique_id].copy()
        
        category_data.iloc[:, 2:] = category_data.iloc[:, 2:].shift(target_shift)

        if target_lags:
            lagged_demand_columns = [category_data["y"]
                                     .shift(lag)
                                     .rename(f"lag_y_{lag}")
                                     for lag in target_lags]
            
            if rolling:
                moving_sum_columns = [lagged_demand_columns[0]
                                     .rolling(window).sum()
                                     .rename(f"mov_sum_{window}")
                                     for window in rolling]
        
        shifted_data = pd.concat([category_data] + lagged_demand_columns + moving_sum_columns, axis=1)
        shifted_dataframes.append(shifted_data)

    shifted_data = pd.concat(shifted_dataframes)
    
    return shifted_data


def get_datetime_features(dates: pd.DatetimeIndex
                         )-> pd.DataFrame:
    """
    Extract cyclic features (week_sin, week_cos, month_sin, month_cos) from a DatetimeIndex.
    
    Parameters:
    - dates (pd.DatetimeIndex): DatetimeIndex containing dates.
    
    Returns:
    - pd.DataFrame: DataFrame containing cyclic features derived from the input dates.
                    - week_sin: Sine of the week of the year (normalized).
                    - week_cos: Cosine of the week of the year (normalized).
                    - month_sin: Sine of the month (normalized).
                    - month_cos: Cosine of the month (normalized).
    """
    week_of_year = dates.isocalendar().week
    month = dates.month
    frame = pd.DataFrame(index=dates)
    
    frame['week_sin'] = np.sin(2 * np.pi * week_of_year / 52)
    frame['week_cos'] = np.cos(2 * np.pi * week_of_year / 52)
    frame['month_sin'] = np.sin(2 * np.pi * month / 12)
    frame['month_cos'] = np.cos(2 * np.pi * month / 12)
    
    return frame


def split_and_prepare_data(split_date: str, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split the data into train and test sets based on the given split date.

    Parameters:
    split_date: The date to split the data into train and test sets.
    data: The DataFrame containing the data.

    Returns:
    X_train: The features of the training set.
    X_test: The features of the test set.
    y_train: The target variable of the training set.
    y_test: The target variable of the test set.
    """
    train_indexer = lambda x: x.index < split_date
    test_indexer = lambda x: x.index >= split_date

    data = data.copy()

    train = data.loc[train_indexer]
    train.dropna(inplace=True)
    X_train, y_train = train.drop("y", axis=1), train.y

    test = data.loc[test_indexer]
    X_test, y_test = test.drop("y", axis=1), test.y
    y_test.dropna(inplace=True)
    
    X_train = pd.get_dummies(X_train, dtype="int8")
    X_test = pd.get_dummies(X_test, dtype="int8")
    
    print(f"Test size: {(len(y_test)/len(data)):.1%}")

    return X_train, X_test, y_train, y_test, test_indexer


def plot_predictions(y_test: np.array, y_pred: np.array,
                     categories: pd.Series, test_end_date="2018-08-20"):
    """Plot actual and predicted values for 4 randomly selected categories."""
    
    selected_categories = np.random.choice(categories.unique(), 4, replace=False)
    
    fig, axs = plt.subplots(2, 2, figsize=(18, 8))

    for i, category in enumerate(selected_categories):
        
        category_indices_preds = np.where(categories == category)[0]
        y_pred_category = y_pred[category_indices_preds]

        category_indices_test = np.where(categories.loc[lambda x: x.index <= test_end_date] == category)[0]
        y_test_category = y_test[category_indices_test]
        
        ax = axs[i // 2, i % 2]
        ax.plot(range(len(y_test_category)), y_test_category, label="Actual")
        ax.plot(range(len(y_pred_category)), y_pred_category, label="Predicted")
        ax.set_title(f"Category: {category}")
        ax.legend()

        xticks_indices = np.arange(0, len(y_pred_category), 4)
        ax.set_xticks(xticks_indices)
        ax.set_xticklabels(categories[category_indices_preds].index[xticks_indices].date)

    plt.tight_layout()
    plt.show()