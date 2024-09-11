"""Module to train BERT based models"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import json
import argparse
import torch

from transformers import (
    AutoModelForSequenceClassification,
    EarlyStoppingCallback,
    TrainingArguments,
    Trainer
)

from torch.utils.data import DataLoader

from auto_nli.model.bert_based.dataset import BERTDataset
from auto_nli.model.bert_based.utils import seed_everything
from auto_nli.model.evaluation.config import AVERAGING, METRICS

from auto_nli.model.evaluation.metric_generation import MetricGenerator

def eval_model(
    pred
):
    predicted = torch.tensor(pred.predictions)
    gold_standard = torch.tensor(pred.label_ids)
    metric_values = {}
    with torch.no_grad():
        y_true = torch.argmax(gold_standard, axis=1).to("cpu")
        y_pred = torch.argmax(predicted, axis=1).to("cpu")
        metric_values = {}
        for metric_name, metric in METRICS.items():
            try:
                metric_values[metric_name] = metric(
                    y_true,
                    y_pred,
                    average=AVERAGING
                )
            except:
                metric_values[metric_name] = metric(
                    y_true,
                    y_pred
                )
    return metric_values

def write_split_result(output_folder, metrics):
    for path, df_result in metrics.items():
        saving_path = os.path.join(output_folder, f"{path}.csv")
        saving_folder = "/".join(saving_path.split("/")[:-1])
        if not os.path.exists(saving_folder):
            os.makedirs(saving_folder)
        df_result.to_csv(saving_path)

def evaluate_test_splits(output_folder, test_loaders):
    for test_split, test_loader in test_loaders.items():
        print(f"Evaluating split {test_split}")
        model_output = trainer.predict(test_loader)
        metric_generator = MetricGenerator(
            model_output.label_ids.argmax(axis=1),
            model_output.predictions.argmax(axis=1),
            test_loader.datasets,
            test_loader.genres,
            test_loader.domains,
            test_split,
            test_loader.classes
        )
        metrics = metric_generator.run()
        write_split_result(output_folder, metrics)


class WeightedTrainer(Trainer):

    def __init__(self, *args, class_weights, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        # forward pass
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = torch.nn.CrossEntropyLoss(
            weight=torch.tensor(self.class_weights, device=model.device)
        )
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

if __name__ == '__main__':
    print("Starting model training and evaluation")
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", help="Configuration file path")
    args = parser.parse_args()
    config_file = args.config_file
    with open(config_file, "r") as f:
        params = json.load(f)

    dataset_folder = params.get("dataset_folder")
    model_type = params.get("model_type")
    n_epochs = params.get("n_epochs")
    max_len = params.get("max_len")
    output_folder = params.get("output_folder")
    monitoring_metric = params.get("monitor")
    patience = params.get("patience")
    batch_size=params.get("batch_size")
    only_hypothesis = params.get("only_hypothesis", False)
    warmup_steps = params.get("warmup_steps")
    random_seed = params.get("random_seed")
    learning_rate = params.get("learning_rate")
    device = params.get("device")
    max_samples = params.get("max_samples", None)

    seed_everything(random_seed)

    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    train_loader = BERTDataset(
        os.path.join(dataset_folder, "train.json"),
        max_len,
        model_type,
        only_hypothesis,
        max_samples
    )

    val_loader = BERTDataset(
        os.path.join(dataset_folder, "val.json"),
        max_len,
        model_type,
        only_hypothesis,
        max_samples
    )

    test_loaders = {
        test_file.split("/")[-1].replace(".json", ""): BERTDataset(
            os.path.join(dataset_folder, test_file),
            max_len,
            model_type,
            only_hypothesis,
            max_samples
        )
        for test_file in os.listdir(dataset_folder)
        if ("test" in test_file) and (".json" in test_file)
    }

    n_classes = train_loader.n_classes
    class_weights = train_loader.class_weights

    training_args = TrainingArguments(
        warmup_steps=warmup_steps,
        output_dir=output_folder,
        overwrite_output_dir=True,
        num_train_epochs=n_epochs,
        per_device_train_batch_size=batch_size,
        save_total_limit=1,
        seed=random_seed,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        metric_for_best_model=monitoring_metric,
        load_best_model_at_end=True,
        report_to=["tensorboard"],
        learning_rate=learning_rate
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        model_type,
        num_labels=n_classes
    )
    model.to(device)

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_loader,
        eval_dataset=val_loader,
        compute_metrics=eval_model,
        callbacks = [EarlyStoppingCallback(early_stopping_patience=patience)],
        class_weights=class_weights
    )

    print("Training model")
    trainer.train()

    print("Evaluating in test")
    evaluate_test_splits(output_folder, test_loaders)
    print("Saving model")
    trainer.save_model(os.path.join(output_folder, "model"))
