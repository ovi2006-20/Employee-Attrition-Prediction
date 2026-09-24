import joblib

model = joblib.load("attrition_model.pkl")

print("\nMODEL STEPS")
print("=" * 50)

print(model.named_steps.keys())


# Get the preprocessing step
preprocessor = model.named_steps["preprocessor"]

# Get the logistic regression model
classifier = model.named_steps["classifier"]


print("\nNUMERIC FEATURES")
print("=" * 50)

numeric_features = preprocessor.transformers_[0][2]

for feature in numeric_features:
    print(feature)


print("\nCATEGORICAL FEATURES")
print("=" * 50)

categorical_features = preprocessor.transformers_[1][2]

for feature in categorical_features:
    print(feature)


print("\nTRANSFORMED FEATURES")
print("=" * 50)

feature_names = preprocessor.get_feature_names_out()

for i, feature in enumerate(feature_names):
    print(i, feature)


print("\nCOEFFICIENTS")
print("=" * 50)

coefficients = classifier.coef_[0]

for feature, coefficient in zip(feature_names, coefficients):

    print(
        f"{feature:50s} "
        f"{coefficient: .4f}"
    )
    