from pathlib import Path
from typing import Dict
import pandas as pd
from data_loader import load_single_dataset, prepare_dataset_split
from Proposed.qrnn_predictor import (
    evaluate_network_classification_metrics,
    predict_qrnn,
    train_qrnn_with_hahoa,
)
from vanet_routing import build_vanet_topology, run_hahoa_vanet_routing


def run_pipeline_for_dataset(
    dataset_name: str,
    dataset_path: str,
    seed: int = 42,
    max_rows: int = 4000,
    pop_size: int = 10,
    max_iter: int = 12,
) -> Dict[str, object]:
    """Runs the complete workflow independently on a single dataset."""
    print(f"\n================ [{dataset_name}] ================")
    print("1. Loading dataset & splitting train/test...")
    X, y = load_single_dataset(dataset_dir=dataset_path, max_rows=max_rows)
    split = prepare_dataset_split(X=X, y=y, test_size=0.2, random_state=seed)
    print(f"   Samples -> Train: {len(split['X_train'])} | Test: {len(split['X_test'])}")

    print("2. Training QRNN with HaHOA...")
    qrnn_weights, best_loss = train_qrnn_with_hahoa(
        X_train=split["X_train"],
        y_train=split["y_train"],
        num_classes=4,
        pop_size=pop_size,
        max_iter=max_iter,
        seed=seed,
    )
    print(f"   Best HaHOA-QRNN loss: {best_loss:.4f}")

    print("3. Predicting driving behavior & computing network classification metrics...")
    y_pred, _ = predict_qrnn(split["X_test"], qrnn_weights, num_classes=4)
    net_metrics = evaluate_network_classification_metrics(split["y_test"], y_pred)

    print("4. Transmitting neighbor driving statuses & running HaHOA VANET routing...")
    vanet_graph = build_vanet_topology(
        predicted_behaviors=y_pred,
        num_vehicles=25,
        area_size=500.0,
        comm_range=220.0,
        seed=seed,
    )
    routing_metrics = run_hahoa_vanet_routing(
        vanet_graph=vanet_graph,
        num_flows=10,
        seed=seed,
    )

    print(f"\n--- [{dataset_name}] Routing Metrics ---")
    for key in ["Delay", "Distance", "Throughput", "Latency", "PDR"]:
        print(f"  {key}: {routing_metrics[key]:.4f}")

    print(f"\n--- [{dataset_name}] Network / Classification Metrics ---")
    for key in ["Accuracy", "TPR", "TNR", "F1-Score"]:
        print(f"  {key}: {net_metrics[key]:.4f}")

    row = {"Dataset": dataset_name, "Train_Loss": best_loss}
    row.update(routing_metrics)
    row.update(net_metrics)
    return row


def main() -> None:
    datasets = [
        {
            "name": "driving_behavior_dataset",
            "path": str(Path("Dataset/driving_behavior_dataset")),
            "seed": 42,
        },
        {
            "name": "levin_vehicle_telematics",
            "path": str(Path("Dataset/levin_vehicle_telematics")),
            "seed": 104,
        },
    ]

    results = []
    for ds in datasets:
        summary = run_pipeline_for_dataset(
            dataset_name=ds["name"],
            dataset_path=ds["path"],
            seed=ds["seed"],
            max_rows=4000,
            pop_size=10,
            max_iter=12,
        )
        results.append(summary)

    results_df = pd.DataFrame(results)
    output_csv = Path("separate_dataset_results.csv")
    results_df.to_csv(output_csv, index=False)
    print(f"\nSaved separate dataset metrics to: {output_csv}")


if __name__ == "__main__":
    main()