import joblib

model = joblib.load("attrition_model.pkl")

print("MODEL TYPE:")
print(type(model))

print("\nMODEL DETAILS:")
print(model)

print("\nFEATURE INFORMATION:")

if hasattr(model, "feature_names_in_"):
    print(model.feature_names_in_)

elif hasattr(model, "named_steps"):
    print("Pipeline steps:")
    print(model.named_steps)

    for name, step in model.named_steps.items():

        if hasattr(step, "feature_names_in_"):
            print(f"\n{name}:")
            print(step.feature_names_in_)

        if hasattr(step, "transformers_"):
            print(f"\n{name} transformers:")

            for transformer in step.transformers_:
                print(transformer[0], "->", transformer[2])

else:
    print("Could not automatically find feature names.")
    