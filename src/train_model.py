from pathlib import Path

import pandas as pd


def input_float(prompt, minimum=None, maximum=None):
    while True:
        try:
            value = float(input(prompt).strip())
            if minimum is not None and value < minimum:
                print(f"Invalid input. Please enter a value greater than or equal to {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Invalid input. Please enter a value less than or equal to {maximum}.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a number.")


def input_int(prompt, minimum=None, maximum=None):
    while True:
        try:
            value = int(input(prompt).strip())
            if minimum is not None and value < minimum:
                print(f"Invalid input. Please enter a value greater than or equal to {minimum}.")
                continue
            if maximum is not None and value > maximum:
                print(f"Invalid input. Please enter a value less than or equal to {maximum}.")
                continue
            return value
        except ValueError:
            print("Invalid input. Please enter a whole number.")


def input_choice(prompt, choices):
    normalized_choices = [choice.lower() for choice in choices]
    while True:
        value = input(prompt).strip().lower()
        if value in normalized_choices:
            return value
        print(f"Invalid input. Please enter one of: {', '.join(normalized_choices)}")


PROJECT_DIR = Path(__file__).resolve().parent
ROOT_DIR = PROJECT_DIR.parent

DATASET_CANDIDATES = (
    ROOT_DIR / "dataset" / "Housing.csv",
    ROOT_DIR / "Housing.csv",
)

dataset_path = next(
    (path for path in DATASET_CANDIDATES if path.is_file() and path.stat().st_size > 0),
    None,
)

if dataset_path is None:
    raise FileNotFoundError(
        "Valid Housing.csv nahi mila. "
        f"Expected: {PROJECT_DIR / 'dataset' / 'Housing.csv'}"
    )

df = pd.read_csv(dataset_path)

print("House Price Dataset")
print(df.head())

print("\n--- First 5 Records ---")
print(df.head(5))

print(("\n--- Dataset shape ---"))
print(df.shape)

print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Statistical Summary ---")
print(df.describe())

print("\n--- Missing Values ---")
print(df.isnull().sum())

print("\n--- Missing Values Percentage ---")
missing_percentage = (df.isnull().sum() / len(df)) * 100
print(missing_percentage)

print("\n--- Duplicate Records ---")
print(f"Total duplicates: {df.duplicated().sum()}")

print("\n--- Data Types ---")
print(df.dtypes)

import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(8, 9))
sns.histplot(df['price'], bins=30, kde=True)

plt.title("House Price Distribution")
plt.xlabel("House Price")
plt.ylabel("Frequency")
plt.show()

# for Area vs Price

plt.figure(figsize=(8, 5))
sns.scatterplot(
    x='area', y='price',
    data=df
)

plt.title("Area vs House Price")
plt.xlabel("Area (sq feet)")
plt.ylabel("House Price")
plt.grid(alpha=0.3)
plt.show()




numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(10, 7))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Feature Correlation Heatmap")
plt.show()


df_processed = df.copy()

binary_columns = [
    "mainroad",
    "guestroom",
    "basement",
    "hotwaterheating",
    "airconditioning",
    "prefarea"
]

for col in binary_columns:
    df_processed[col] = df_processed[col].map({
        "yes": 1,
        "no": 0
    })

df_processed["furnishingstatus"] = df_processed["furnishingstatus"].map({
    "furnished": 2,
    "semi-furnished": 1,
    "unfurnished": 0
})

print("\n--- Encoded DataSet ---")
print(df_processed.head())

print("\n--- Updated Data Types ---")
print(df_processed.dtypes)




df_processed["total_rooms"] = (
    df_processed["bedrooms"] + df_processed["bathrooms"]
)

print("\n--- New Feature ---")
print(df_processed[["bedrooms", "bathrooms", "total_rooms"]].head())


X = df_processed.drop("price", axis=1)
y = df_processed["price"]

print("\n--- Features ---")
print(X.head())

print("\n--- Target Price ---")
print(y.head())


# Train-test split with NumPy
import numpy as np

X = df_processed.drop("price", axis=1).to_numpy(dtype=float)
y = df_processed["price"].to_numpy(dtype=float)

rng = np.random.default_rng(42)
indices = rng.permutation(len(X))

test_count = int(np.ceil(len(X) * 0.2))
test_indices = indices[:test_count]
train_indices = indices[test_count:]

X_train = X[train_indices]
X_test = X[test_indices]
y_train = y[train_indices]
y_test = y[test_indices]

print("\n--- Dataset Split ---")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Add intercept column
X_train_bias = np.column_stack(
    [np.ones(len(X_train)), X_train]
)
X_test_bias = np.column_stack(
    [np.ones(len(X_test)), X_test]
)


coefficients = np.linalg.lstsq(
    X_train_bias, y_train, rcond=None
)[0]

print("\nModel Training Completed!")

# Prediction
y_pred = X_test_bias @ coefficients

# Evaluation
mae = np.mean(np.abs(y_test - y_pred))
mse = np.mean((y_test - y_pred) ** 2)
rmse = np.sqrt(mse)

ss_total = np.sum((y_test - np.mean(y_test)) ** 2)
ss_residual = np.sum((y_test - y_pred) ** 2)
r2 = 1 - (ss_residual / ss_total)

print("\n--- Model Performance ---")
print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))
print("R2 Percentage:", round(r2 * 100, 2), "%")


print("\n========== GHARNAZAR ==========")
print("     House Price Predictor")
print("==============================")


area = input_float("Enter the Area (sq. ft.): ", minimum=1)
bedrooms = input_int("Enter the number of bedrooms: ", minimum=0)
bathrooms = input_int("Enter the number of bathrooms: ", minimum=0)
stories = input_int("Enter the number of stories: ", minimum=1)

mainroad = input_choice("Main Road access (yes/no): ", ["yes", "no"])
guestroom = input_choice("Guest Room (yes/no): ", ["yes", "no"])
basement = input_choice("Basement (yes/no): ", ["yes", "no"])
hotwaterheating = input_choice("Hot Water Heating (yes/no): ", ["yes", "no"])
airconditioning = input_choice("Air Conditioning (yes/no): ", ["yes", "no"])
prefarea = input_choice("Preferred Area (yes/no): ", ["yes", "no"])
parking = input_int("Parking spaces: ", minimum=0)

furnishingstatus = input_choice(
    "furnishing (furnished/semi-furnished/unfurnished): ",
    ["furnished", "semi-furnished", "unfurnished"]
)


binary_mapping = {"yes": 1, "no": 0}

mainroad = binary_mapping[mainroad]
guestroom = binary_mapping[guestroom]
basement = binary_mapping[basement]
hotwaterheating = binary_mapping[hotwaterheating]
airconditioning = binary_mapping[airconditioning]
prefarea = binary_mapping[prefarea]

furnishing_mapping = {
    "furnished": 2,
    "semi-furnished": 1,
    "unfurnished": 0
}
furnishingstatus = furnishing_mapping[furnishingstatus]

total_rooms = bedrooms + bathrooms

new_house = np.array([[
    area, bedrooms, bathrooms, stories,
    mainroad, guestroom, basement, hotwaterheating,
    airconditioning, parking, prefarea, furnishingstatus, total_rooms
]], dtype=float)

new_house_bias = np.column_stack([np.ones(len(new_house)), new_house])

predicted_price = new_house_bias @ coefficients

print("\n--- Predicted House price ---")
print("Estimated House Price:", f"{predicted_price[0]:,.2f} (Dataset Currency Units)")
print("Thank you for visiting Us! We hope you found our service helpful.")



# Step 9: Actual vs Predicted Price Comparison

comparison = pd.DataFrame({
    "Actual Price": y_test,
    "Predicted Price": y_pred
})

comparison["Difference"] = (
    comparison["Actual Price"] - comparison["Predicted Price"]
)

comparison["Error Percentage"] = (
    abs(comparison["Difference"]) / comparison["Actual Price"]
) * 100

print("\n--- Actual vs Predicted House Prices ---")
print(comparison.head(10).round(2).to_string(index=False))





import matplotlib.pyplot as plt

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    y_pred,
    alpha=0.7
)

# Perfect prediction reference line
min_price = min(y_test.min(), y_pred.min())
max_price = max(y_test.max(), y_pred.max())

plt.plot(
    [min_price, max_price],
    [min_price, max_price],
    linestyle="--"
)

plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()


residuals = y_test - y_pred

plt.figure(figsize=(8, 5))

plt.scatter(
    y_pred,
    residuals,
    alpha=0.7
)
plt.axhline(0, color='red', linestyle='--')
plt.title("Residuals vs Predicted Prices")
plt.xlabel("Predicted Price")
plt.ylabel("Residuals Error")
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()

print("\n--- Residuals statistics ---")
print("Mean of Residuals:", round(np.mean(residuals), 2))
print("Maximum Error:", round(np.max(np.abs(residuals)), 2))


feature_names = df_processed.drop(
    "price", axis=1

).columns.tolist()

baseline_mse = np.mean((y_test - y_pred) ** 2)

importance_scores = []
rng = np.random.default_rng(42)

for i, feature in enumerate(feature_names):
    shuffled_X = X_test.copy()

    shuffled_X[:, i] = rng.permutation(shuffled_X[:, i])

    shuffled_X_bias = np.column_stack([np.ones(len(shuffled_X)), shuffled_X])

    shuffled_predictions = (
        shuffled_X_bias @ coefficients
    )

    shuffled_mse = np.mean(
        (y_test - shuffled_predictions) ** 2
    )

    importance = shuffled_mse - baseline_mse

    importance_scores.append(importance)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_scores
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
)

print("\n--- Feature Importance ---")
print(importance_df.to_string(index=False))

plt.figure(figsize=(10, 6))

plt.barh(
    importance_df["Feature"],
    importance_df["Importance"],
    color="skyblue"
)
plt.xlabel("Increase in MSE after Shuffling")
plt.ylabel("Feature")
plt.title("House Price Feature Importance")
plt.gca().invert_yaxis()
plt.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.show()  

baseline_pred = np.full(
    len(y_test),
    np.mean(y_train)
)

linear_pred = y_pred

identity = np.eye(X_train_bias.shape[1])
identity[0, 0] = 0

alpha = 1.0

ridge_coefficients = np.linalg.solve(
    X_train_bias.T @ X_train_bias + alpha * identity,
    X_train_bias.T @ y_train
)

ridge_pred = X_test_bias @ ridge_coefficients

# Evaluation function
def evaluate_model(actual, predicted):
    mae = np.mean(np.abs(actual - predicted))
    rmse = np.sqrt(np.mean((actual - predicted) ** 2))

    ss_total = np.sum((actual - np.mean(actual)) ** 2)
    ss_residual = np.sum((actual - predicted) ** 2)

    r2 = 1 - (ss_residual / ss_total)

    return round(mae, 2), round(rmse, 2), round(r2, 4)

models = {
    "Baseline": baseline_pred,
    "Linear Regression": linear_pred,
    "Ridge Regression": ridge_pred
}

results = []

for name, prediction in models.items():
    mae, rmse, r2 = evaluate_model(y_test, prediction)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

results_df = pd.DataFrame(results)

print("\n--- Model Comparison Results ---")
print(results_df.to_string(index=False))





best_model_name = results_df.sort_values(
    by="RMSE"
).iloc[0]["Model"]

print("\n--- Best Model Selection ---")
print("Best Model:", best_model_name)

if best_model_name == "Baseline":
    best_predictions = baseline_pred
elif best_model_name == "Ridge Regression":
    best_predictions = ridge_pred
else:
    best_predictions = linear_pred

best_mae, best_rmse, best_r2 = evaluate_model(
    y_test, best_predictions
)

print("Best Model MAE:", best_mae)
print("Best Model RMSE:", best_rmse)
print("Best Model R2:", best_r2)



print("\n========== GHARNAZAR MODEL REPORT ==========")

print("Dataset Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

print("Selected Model:", best_model_name)
print("MAE:", best_mae)
print("RMSE:", best_rmse)
print("R2 Score:", best_r2)

print("\nPhase 2 Evaluation Completed!")
print("============================================")





print("\n========== WHY THIS PRICE? ==========")

feature_names = df_processed.drop(
    "price", axis=1
).columns.tolist()


contributions = new_house[0] * coefficients[1:]

explanation_df = pd.DataFrame({
    "Feature": feature_names,
    "Value": new_house[0],
    "Price Impact": contributions
})

# Sort by absolute impact
explanation_df["Absolute Impact"] = (
    explanation_df["Price Impact"].abs()
)

explanation_df = explanation_df.sort_values(
    by="Absolute Impact",
    ascending=False
)

print(explanation_df[
    ["Feature", "Value", "Price Impact"]
].round(2).to_string(index=False))

print("\nPositive impact: Increases predicted price")
print("Negative impact: Decreases predicted price")
print("=====================================")




print("\n========== WHY THIS PRICE? ==========")

feature_names = df_processed.drop(
    "price", axis=1
).columns.tolist()


contributions = new_house[0] * coefficients[1:]

explanation_df = pd.DataFrame({
    "Feature": feature_names,
    "Value": new_house[0],
    "Price Impact": contributions
})


explanation_df["Absolute Impact"] = (
    explanation_df["Price Impact"].abs()
)

explanation_df = explanation_df.sort_values(
    by="Absolute Impact",
    ascending=False
)

print(explanation_df[
    ["Feature", "Value", "Price Impact"]
].round(2).to_string(index=False))

print("\nPositive impact: Increases predicted price")
print("Negative impact: Decreases predicted price")
print("=====================================")



print("\n========== WHAT-IF PROPERTY SIMULATOR ==========")

# Current house prediction
current_prediction = float(
    (np.column_stack([np.ones(1), new_house]) @ coefficients)[0]
)

print("Current Area:", new_house[0][0])
print("Current Estimated Price:", round(current_prediction, 2))

# Ask for a new area
new_area = input_float("\nEnter new area (sq. ft.): ", minimum=1)


simulated_house = new_house.copy()
simulated_house[0][0] = new_area

# Predict price for the changed area
simulated_house_bias = np.column_stack([
    np.ones(1), simulated_house
])

simulated_prediction = float(
    (simulated_house_bias @ coefficients)[0]
)

price_difference = simulated_prediction - current_prediction

print("\n========== SIMULATION RESULT ==========")
print("Original Area:", new_house[0][0])
print("New Area:", new_area)
print("Original Estimated Price:", round(current_prediction, 2))
print("New Estimated Price:", round(simulated_prediction, 2))
print("Price Difference:", round(price_difference, 2))

if price_difference > 0:
    print("Result: Estimated price increased.")
elif price_difference < 0:
    print("Result: Estimated price decreased.")
else:
    print("Result: No change in estimated price.")

print("=======================================")



print("\n========== PROPERTY QUALITY SCORE ==========")

quality_score = 0

# Area score (maximum 25)
if new_house[0][0] >= 5000:
    quality_score += 25
elif new_house[0][0] >= 3000:
    quality_score += 20
elif new_house[0][0] >= 2000:
    quality_score += 15
else:
    quality_score += 10

# Bedrooms score (maximum 10)
quality_score += min(new_house[0][1] * 2, 10)

# Bathrooms score (maximum 10)
quality_score += min(new_house[0][2] * 5, 10)

# Stories score (maximum 10)
quality_score += min(new_house[0][3] * 3, 10)

# Facilities score (maximum 30)
facility_indices = [4, 5, 6, 7, 8, 10]

for index in facility_indices:
    if new_house[0][index] == 1:
        quality_score += 5

# Parking score (maximum 5)
quality_score += min(new_house[0][9] * 2, 5)

# Furnishing score (maximum 10)
quality_score += new_house[0][11] * 5

quality_score = min(quality_score, 100)

print("Property Quality Score:", quality_score, "/100")

if quality_score >= 80:
    print("Property Rating: Excellent")
elif quality_score >= 60:
    print("Property Rating: Good")
elif quality_score >= 40:
    print("Property Rating: Average")
else:
    print("Property Rating: Basic")

print("============================================")


print("\n========== GHARNAZAR SMART LOAN ANALYZER ==========")

property_price = input_float("Enter the property price: ", minimum=1)

# Credit Score input
credit_score = input_int("Enter your credit score (300-850): ", minimum=300, maximum=850)

if credit_score < 600:
    print("\n========== CREDIT CHECK ==========")
    print("Credit Score:", credit_score)
    print("Credit Status: Not Eligible")
    print("Sorry, you are not eligible for a loan with your current credit score.")
else:
    # credit-based eligibility
    if credit_score >= 750:
        max_tenure = 30
        interest_rate = 6.5
        credit_status = "Excellent"

    elif credit_score >= 700:
        max_tenure = 25
        interest_rate = 7.5
        credit_status = "Good"

    elif credit_score >= 600:
        max_tenure = 20
        interest_rate = 9.5
        credit_status = "Fair"
    print("\n========== CREDIT CHECK ==========")
    print("Credit Score:", credit_score)
    print("Credit Status:", credit_status)

    if max_tenure == 0:
        print("Loan status: Not eligible under this demo policy.")

    else:
        print("Maximum Suggested Tenure:", max_tenure, "years")
        print("Interest Rate:", interest_rate, "%")

    # Advance Payments
    advance_payment = input_float(
        "\nEnter your advance amount: ",
        minimum=0.01,
        maximum=property_price - 0.01
    )

    loan_amount = property_price - advance_payment

    print("\nAvailable Loan tenure")
    available_tenures = [year for year in [5, 10, 15, 20, 25, 30, 35] if year <= max_tenure]
    for year in available_tenures:
        print(year, "years")

    loan_years = input_int("\nChoose loan tenure (years): ")
    while loan_years not in available_tenures:
        print("Selected tenure is not eligible!")
        loan_years = input_int("Choose one of the available loan tenures (years): ")

    # EMI Calculation
    monthly_rate = interest_rate / (12 * 100)
    total_months = loan_years * 12

    emi = (
        loan_amount * monthly_rate *
        (1 + monthly_rate) ** total_months
    ) / (
        (1 + monthly_rate) ** total_months - 1
    )

    total_payment = emi * total_months
    total_interest = total_payment - loan_amount

    print("\n========== LOAN APPROVAL ESTIMATE ==========")
    print("Property price:", round(property_price, 2))
    print("Credit Status:", credit_status)
    print("Advance Payment:", round(advance_payment, 2))
    print("Loan Amount:", round(loan_amount, 2))
    print("Interset_rate:", interest_rate, "%")
    print("Loan Tenure:", loan_years, "years")
    print("Monthly EMI:", round(emi, 2))
    print("Total Interest:", round(total_interest, 2))
    print("Total Loan Repayment:", round(total_payment, 2))
    print("Total Cost:", round(
        advance_payment + total_payment, 2
    ))
    print("===============================================")

print("\nLoan analysis completed.")

