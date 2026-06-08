from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(name, model, X_test, y_test_enc, label_names, cmap="Blues"):
    print(f"\n{name} Test Results")

    preds = model.predict(X_test)
    acc = accuracy_score(y_test_enc, preds)

    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_enc, preds, target_names=label_names))

    plt.figure(figsize=(10, 8))
    cm = confusion_matrix(y_test_enc, preds)

    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap=cmap,
        xticklabels=label_names,
        yticklabels=label_names
    )

    plt.title(f"{name} Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    return acc