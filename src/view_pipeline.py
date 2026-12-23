import joblib

pipeline = joblib.load("final_pipeline.joblib")

print("\n========== PIPELINE INFORMATION ==========")

print("\nPipeline steps:")
for name, step in pipeline.steps:
    print(name, ":", step)

print("\n========== MODEL INFORMATION ==========")

print("Final model:")
print(pipeline.steps[-1][1])

model = pipeline.steps[-1][1]

if hasattr(model, "get_depth"):
    print("Tree depth:", model.get_depth())

if hasattr(model, "get_n_leaves"):
    print("Number of leaves:", model.get_n_leaves())

print("\n========== FEATURE IMPORTANCE ==========")

if hasattr(model, "feature_importances_"):
    print(model.feature_importances_)