import os
import pandas as pd
import numpy as np
from tabulate import tabulate
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar
)
from pytorch_lightning.loggers import WandbLogger
from tqdm import tqdm
from huggingface_hub import snapshot_download, hf_hub_download
import zipfile
import shutil

# import required functions
from compute_cost import CLASSES as TARGET_CLASSES
from compute_cost import (
    aggregate_targets,
    get_ground_truth_df,
    get_segment_prediction_df,
    check_dataframe,
    total_cost
)

# THIS IS BASICALLY A COPY OF THE NOTEBOOK. I RAN THE CODE HERE BECAUSE THE NOTEBOOK HAD ISSUES WITH MULTI PROCESSING (num_workers > 0)

# =========================== Functions ===========================

    
device = torch.device("mps")

# for the evaluation setup, we used the dataset from the classification task.
DATASET_PATH = "data"
FEATURES_DIR = os.path.join(DATASET_PATH, "audio_features")
METADATA_CSV = os.path.join(DATASET_PATH, "metadata.csv")
ANNOTATIONS_CSV = os.path.join(DATASET_PATH, 'annotations.csv')
AUDIO_DIR = os.path.join(DATASET_PATH, 'audio')
AUDIO_FEATURES_DIR = os.path.join(DATASET_PATH, 'audio_features')
LABELS_DIR = os.path.join(DATASET_PATH, 'labels')

METADATA = pd.read_csv(METADATA_CSV)
DEV_SET_FILES = METADATA["filename"]

CUSTOMER_DATASET_PATH = "customer_data"
CUSTOMER_AUDIO_DIR = os.path.join(CUSTOMER_DATASET_PATH, 'audio')
CUSTOMER_AUDIO_FEATURES_DIR = os.path.join(CUSTOMER_DATASET_PATH, 'audio_features')
CUSTOMER_METADATA_CSV = os.path.join(CUSTOMER_DATASET_PATH, 'metadata.csv')
CUSTOMER_METADATA = pd.read_csv(CUSTOMER_METADATA_CSV)

DATA_SUBSAMPLE = 3000  # works with available RAM in Colab

def read_files(file_names, classes, features_dir=AUDIO_FEATURES_DIR, labels_dir=LABELS_DIR):
    X = [] #list of np.ndarrays, each of shape (num_frames, num_features)
    Y = {c: [] for c in classes} if labels_dir is not None else None #dict of lists of np.ndarrays, each of shape (num_frames,)

    for fname in file_names:
        base = os.path.splitext(fname)[0]

        # Load features
        feat_path = os.path.join(features_dir, base + '.npz')
        features = np.load(feat_path)['embeddings']  # shape: (T, D)
        X.append(features)

        if labels_dir is not None:
            # Load labels
            label_path = os.path.join(labels_dir, base + '_labels.npz')
            labels = np.load(label_path)

            for c in classes:
                label_array = labels[c]  # shape: (T, num_annotators)
                binary_labels = (np.max(label_array, axis=1) > 0).astype(int)
                Y[c].append(binary_labels)  # shape: (T,)

    return X, Y

def evaluate_cost(
    val_files: list[str],
    dataset_path: str,
    classes: list[str],
    X_val: list[np.ndarray] = None,
    inference_funcs: dict[str, callable] = None,
    Y_pred: dict[str, list[np.ndarray]] = None
):
    """
    Computes segment-level cost based on predictions and ground truth.
    Uses either computed predictions or given inference functions.

    Args:
        val_files: List of filenames corresponding to X_val.
        dataset_path: Path to dataset root (used for loading ground truth).
        classes: List of class names to evaluate.
        X_val: List of input feature arrays, one per validation file. Required if Y_pred not given.
        inference_funcs: Dict mapping class names to binary inference functions.
        Y_pred: Dict with precomputed predictions (class → list of (T,) arrays).

    Returns:
        total: Total cost across all validation files.
        breakdown: Dict[class → segment-level cost].
    """

    if Y_pred is None:
        assert inference_funcs is not None and X_val is not None, "If 'Y_pred' is not given, 'inference_funcs' \
                                                                    and 'X_val' must be given."

    # 0) frame-wise predictions (per class)
    if Y_pred is None:
        Y_pred = {
            cls: [infer(x_file) for x_file in X_val]
            for cls, infer in inference_funcs.items()
        }

    # 1) restructure to filename -> class -> (T,) array
    preds_by_file = {}
    for i, fname in enumerate(val_files):
        preds_by_file[fname] = {
            cls: Y_pred[cls][i] for cls in classes
        }

    # 2) segment-level aggregation using compute_cost
    pred_df = get_segment_prediction_df(
        predictions=preds_by_file,
        class_names=classes
    )

    # 3) load & aggregate ground truth using compute_cost
    gt_df = get_ground_truth_df(val_files, dataset_path)

    # 4) sanity checks from compute_cost
    check_dataframe(pred_df, dataset_path)
    check_dataframe(gt_df, dataset_path)

    # 5) compute cost
    total, breakdown = total_cost(pred_df, gt_df)

    return total, breakdown

def evaluate_classifiers(
    classes: list[str],
    Y_val: dict[str, list[np.ndarray]],
    X_val: list[np.ndarray] = None,
    inference_funcs: dict[str, callable] = None,
    Y_pred: dict[str, list[np.ndarray]] = None
) -> tuple[dict[str, list[np.ndarray]], dict[str, dict]]:
    """
    Evaluates per-frame binary classifiers and computes metrics per class.
    Uses either computed predictions or given inference functions.

    Args:
        classes: List of class names to evaluate.
        Y_val: Dict mapping class names to lists of ground-truth (T,) binary arrays.
        X_val: List of input feature arrays, one per validation file. Required if Y_pred not given.
        inference_funcs: Dict mapping class names to binary inference functions.
        Y_pred: Dict with precomputed predictions (same format as Y_val).

    Returns:
        metrics: Dict[class → {'balanced_accuracy', 'precision', 'recall', 'f1'}].
    """

    if Y_pred is None:
        assert inference_funcs is not None and X_val is not None, "If 'Y_pred' is not given, 'inference_funcs' \
                                                                    and 'X_val' must be given."

    Y_val_preds = {}
    metrics     = {}

    for cls in classes:
        # use predictions if given, else infer
        if Y_pred and cls in Y_pred:
            preds_per_file = Y_pred[cls]
        else:
            infer = inference_funcs[cls]
            preds_per_file = [infer(x_file) for x_file in X_val]
        Y_val_preds[cls] = preds_per_file

        # flatten to compute metrics
        y_true = np.concatenate(Y_val[cls])
        y_pred = np.concatenate(preds_per_file)

        metrics[cls] = {
            "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
            "precision":         precision_score(y_true, y_pred, zero_division=0),
            "recall":            recall_score(y_true, y_pred, zero_division=0),
            "f1":                f1_score(y_true, y_pred, zero_division=0),
        }

    return metrics

class SequenceDataset(Dataset):
    """
    Dataset for sequence modeling tasks with optional per-frame binary labels.

    Args:
        X: List of input feature arrays (T_i, D), one per file.
        Y: Optional dict[class → list of (T_i,) label arrays], one per file and class.
        classes: List of class names to extract from Y.
        filenames: List of filenames corresponding to each input.

    Returns:
        Each item is a tuple:
        - (features, labels, filename): if Y is provided
        - (features, filename): if Y is None
    """
    def __init__(self, X, Y, classes, filenames):
      # in colab with limited RAM, we convert our files to
      # tensors only in __getitem__
      self.X = X  # Keep X as a list of np.ndarrays
      self.Y = Y
      self.classes = classes
      self.filenames = filenames

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        x_tensor = torch.tensor(self.X[idx], dtype=torch.float32)  # Convert on access
        if self.Y is not None:
            y_tensor = torch.stack([
                torch.tensor(self.Y[c][idx], dtype=torch.long) for c in self.classes
            ], dim=1)
            return x_tensor, y_tensor, self.filenames[idx]
        else:
            return x_tensor, self.filenames[idx]

        
        
def collate_fn(batch):
    if len(batch[0]) == 3:
        Xs, Ys, filenames = zip(*batch)
        lengths = torch.tensor([x.size(0) for x in Xs], dtype=torch.long)
        X_padded = pad_sequence(Xs, batch_first=True)
        Y_padded = pad_sequence(Ys, batch_first=True)
        return X_padded, Y_padded, lengths, list(filenames)
    elif len(batch[0]) == 2:
        Xs, filenames = zip(*batch)
        lengths = torch.tensor([x.size(0) for x in Xs], dtype=torch.long)
        X_padded = pad_sequence(Xs, batch_first=True)
        return X_padded, lengths, list(filenames) 
    else:
        raise ValueError("Unexpected batch format: expected 2 or 3 elements per item.")
    
    
# DataModule is used by pytorch lightning
class SEDDataModule(pl.LightningDataModule):
    def __init__(self,
                 X_train, Y_train, train_files,
                 X_val,   Y_val,   val_files,
                 X_test,  Y_test,  test_files,
                 classes,
                 batch_size=32,
                 num_workers=4):
        super().__init__()
        self.X_train, self.Y_train, self.train_files = X_train, Y_train, train_files
        self.X_val,   self.Y_val,   self.val_files   = X_val,   Y_val,   val_files
        self.X_test,  self.Y_test,  self.test_files  = X_test,  Y_test,  test_files
        self.classes     = classes
        self.batch_size  = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        self.train_ds = SequenceDataset(self.X_train, self.Y_train, self.classes, self.train_files)
        self.val_ds   = SequenceDataset(self.X_val,   self.Y_val,   self.classes, self.val_files)
        self.test_ds  = SequenceDataset(self.X_test,  self.Y_test,  self.classes, self.test_files)

    def train_dataloader(self):
        return DataLoader(self.train_ds,
                          batch_size=self.batch_size,
                          shuffle=True,
                          collate_fn=collate_fn,
                          num_workers=self.num_workers, persistent_workers= True)

    def val_dataloader(self):
        return DataLoader(self.val_ds,
                          batch_size=self.batch_size,
                          shuffle=False,
                          collate_fn=collate_fn,
                          num_workers=self.num_workers, persistent_workers= True)

    def test_dataloader(self):
        return DataLoader(self.test_ds,
                          batch_size=self.batch_size,
                          shuffle=False,
                          collate_fn=collate_fn,
                          num_workers=self.num_workers, persistent_workers= True)
        
class BiGRUClassifier(nn.Module):
    """
    Bidirectional GRU classifier with a linear output layer.

    Args:
        input_dim: Input feature dimension (D).
        hidden_dim: Hidden size per GRU direction.
        num_layers: Number of stacked GRU layers.
        num_classes: Number of output classes (C).

    Input:
        x: Tensor of shape (B, T, D) — batch of padded sequences.
        lengths: Tensor of shape (B,) — actual lengths before padding.

    Returns:
        logits: Tensor of shape (B, T, C) — class scores for each time step.
    """
    def __init__(self, input_dim, hidden_dim, num_layers, num_classes):
        super().__init__()
        self.dropout = nn.Dropout(0.3)
        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            dropout=0.3 if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True
        )
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, lengths):
        # x: (B, T, D), lengths: (B,)
        length_cpu = lengths.to("cpu")
        packed = nn.utils.rnn.pack_padded_sequence(
            x, length_cpu, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)
        # out: (B, T, 2*hidden_dim)
        out = self.dropout(out)
        logits = self.classifier(out)  # (B, T, num_classes)
        return logits
    
    
class SEDLightningModule(pl.LightningModule):
    def __init__(self, input_dim, hidden_dim, num_layers, classes, lr=1e-4, threshold=0.5):
        super().__init__()
        # Core model
        self.model = BiGRUClassifier(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_classes=len(classes)
        )
        
        self.class_thresholds = {
            "Speech":        0.50,
            "Dog Bark":      0.50,
            "Rooster Crow":  0.45,
            "Shout":         0.40,
            "Lawn Mower":    0.35,
            "Chainsaw":      0.35,
            "Jackhammer":    0.30,
            "Power Drill":   0.35,
            "Horn Honk":     0.40,
            "Siren":         0.40
        }

        self.classes = classes

        # Loss (we'll apply masking later, thus reduction='none')
        self.criterion = nn.BCEWithLogitsLoss(reduction='none')
        self.lr = lr
        self.threshold = threshold

        self._val_preds   = {c: [] for c in self.classes}
        self._val_targets = {c: [] for c in self.classes}
        self._val_filenames = []

    def forward(self, x, lengths):
        return self.model(x, lengths)

    def predict_step(self, batch, batch_idx):
        # unpack batch (with or without labels)
        if len(batch) == 4:
            X, _, lengths, filenames = batch
        else:
            X, lengths, filenames = batch

        threshold_tensor = torch.tensor(
            [self.class_thresholds[c] for c in self.classes],
            device=device
        ).view(1, 1, -1)
        
        # 1) raw logits → probs → binary preds
        logits = self.model(X, lengths)
        probs  = torch.sigmoid(logits)
        preds  = (probs > threshold_tensor).int() # (B, T_max, C)

        # 2) remove padding
        batch_preds = [preds[b, :lengths[b]].cpu()
                      for b in range(X.size(0))]

        return {"filenames": filenames, "preds": batch_preds}

    # we will implement the processing steps one after the other in the following
    def training_step(self, batch, batch_idx):
        return self.process_training_step(batch, batch_idx)

    def validation_step(self, batch, batch_idx):
        return self.process_validation_step(batch, batch_idx)

    def on_validation_epoch_end(self):
        return self.process_validation_epoch_end()

    def test_step(self, batch, batch_idx):
        return self.process_test_step(batch, batch_idx)

    def on_test_epoch_end(self):
        return self.process_test_epoch_end()

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

def process_training_step(self, batch, batch_idx):
    X, Y, lengths, _ = batch      # X: (B, T, D), Y: (B, T, C), lengths: (B,)
    logits = self(X, lengths)     # calls self.forward, results in logits of shape (B, T, C)

    # raw per-element loss
    loss_raw = self.criterion(logits, Y.float())  # (B, T, C)

    # build mask to zero out padded frames
    mask = torch.arange(logits.size(1), device=device)[None, :] < lengths[:, None]
    mask = mask.unsqueeze(-1).float()     # (B, T, 1)

    # apply mask and average
    loss = (loss_raw * mask).sum() / mask.sum()

    self.log('train/loss', loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=X.size(0))
    return loss

SEDLightningModule.process_training_step = process_training_step

def process_validation_step(self, batch, batch_idx):
    X, Y, lengths, filenames = batch      # X: (B, T, D), Y: (B, T, C), lengths: (B,)
    logits = self(X, lengths)             # calls self.forward, results in logits of shape (B, T, C)

    # Determine logging prefix
    prefix = "test" if self.trainer.testing else "val"

    # compute masked BCE loss
    loss_raw = self.criterion(logits, Y.float())     # (B, T, C)
    mask = torch.arange(logits.size(1), device=device)[None, :] < lengths[:, None]
    mask = mask.unsqueeze(-1).float()                # (B, T, 1)
    loss = (loss_raw * mask).sum() / mask.sum()

    self.log(f'{prefix}/loss', loss, prog_bar=True, on_step=False, on_epoch=True, batch_size=X.size(0))

    # store frame-wise preds & targets for epoch_end
    # frame-wise logits are thresholded here
    preds = (torch.sigmoid(logits) > self.threshold).long()     # (B, T, C)
    self._val_filenames.extend(filenames)

    for i, c in enumerate(self.classes):
        for b in range(X.size(0)):
            T = lengths[b]
            self._val_preds[c].append(preds[b, :T, i])
            self._val_targets[c].append(Y[b, :T, i])

    return loss

SEDLightningModule.process_validation_step = process_validation_step

def process_validation_epoch_end(self):
    # Determine current mode
    prefix = "test" if self.trainer.testing else "val"

    # --- 1) Convert buffered tensors to NumPy arrays ---
    preds_numpy = {
        cls: [p.cpu().numpy() for p in self._val_preds[cls]]
        for cls in self.classes
    }
    targets_numpy = {
        cls: [t.cpu().numpy() for t in self._val_targets[cls]]
        for cls in self.classes
    }

    # --- 2) Frame‐level metrics ---
    frame_metrics = evaluate_classifiers(
        classes=self.classes,
        Y_val=targets_numpy,
        Y_pred=preds_numpy
    )

    for cls, m in frame_metrics.items():
        self.log(f'{prefix}/{cls}_bacc',     m['balanced_accuracy'])
        self.log(f'{prefix}/{cls}_precision',m['precision'])
        self.log(f'{prefix}/{cls}_recall',   m['recall'])
        self.log(f'{prefix}/{cls}_f1',       m['f1'])

    # --- 3) Segment‐level cost ---
    total_cost, cost_breakdown = evaluate_cost(
        val_files=self._val_filenames,
        dataset_path=DATASET_PATH,
        classes=self.classes,
        Y_pred=preds_numpy
    )
    self.log(f'{prefix}/total_cost', total_cost, prog_bar=True)
    for cls, cls_cost in cost_breakdown.items():
        self.log(f"{prefix}/cost/{cls}", cls_cost["cost"], prog_bar=False)

    # --- 4) Clear buffers ---
    self._val_preds     = {c: [] for c in self.classes}
    self._val_targets   = {c: [] for c in self.classes}
    self._val_filenames = []


SEDLightningModule.process_validation_epoch_end = process_validation_epoch_end

# After you’ve attached the validation logic, simply reuse it for testing:

# Reuse the same step‐logic
SEDLightningModule.process_test_step = SEDLightningModule.process_validation_step

# Reuse the same epoch‐end logic
SEDLightningModule.process_test_epoch_end = SEDLightningModule.process_validation_epoch_end

# =================================================================

def main():
    
    # DATA SPLIT ==================================================
    all_files = DEV_SET_FILES.unique() #split based on filenames

    # 1st split: 60% train, 40% temp (val + test)
    train_files, temp_files = train_test_split(all_files, test_size=0.4, random_state=42, shuffle=True)

    # 2nd split: 50% val, 50% test from the remaining 40%
    val_files, test_files = train_test_split(temp_files, test_size=0.5, random_state=42, shuffle=True)

    print(f"Train: {len(train_files)}, Val: {len(val_files)}, Test: {len(test_files)}")

    X_train, Y_train = read_files(train_files, TARGET_CLASSES)
    X_val, Y_val = read_files(val_files, TARGET_CLASSES)
    X_test, Y_test = read_files(test_files, TARGET_CLASSES)
    
   

    # Baseline ==================================================
    naive_infer = lambda x: np.zeros(x.shape[0], dtype=int)
    naive_inference_funcs = {cls: naive_infer for cls in TARGET_CLASSES}


    naive_cost, cost_breakdown = evaluate_cost(val_files=val_files, dataset_path=DATASET_PATH, classes=TARGET_CLASSES,
                                            X_val=X_val, inference_funcs=naive_inference_funcs)
    print(naive_cost)
    df = pd.DataFrame({cls: {"Avg. Cost per minute": round(m["cost"], 4)} for cls, m in cost_breakdown.items()}).T
    print(tabulate(df, headers="keys", tablefmt="github"))
    # metrics for baseline
    val_metrics = evaluate_classifiers(
        classes=TARGET_CLASSES,
        X_val=X_val,
        Y_val=Y_val,
        inference_funcs=naive_inference_funcs
    )

    df = pd.DataFrame(val_metrics).T.round(3)
    df.columns = ["BAcc", "Precision", "Recall", "F1"]
    print(tabulate(df, headers='keys', tablefmt='github'))

    # Model creation + training ==================================================

    ds = SequenceDataset(X_train, Y_train, TARGET_CLASSES, train_files)
    feat0, label0, file0 = ds[0]
    print("SequenceDataset[0] -> feature shape:", feat0.shape,
        "\nlabel shape:", label0.shape,
        "\nfile[0]:", file0)


    batch = [ds[i] for i in range(32)]
    X_pad, Y_pad, lengths, filenames = collate_fn(batch)

    print("collate_fn -> X_padded:", X_pad.shape,
        "\nY_padded:", Y_pad.shape,
        "\nlengths:", lengths,
        "\nfilenames:", filenames[:3], "...")


    dm = SEDDataModule(
        X_train=X_train, Y_train=Y_train, train_files=train_files,
        X_val=X_val,     Y_val=Y_val,     val_files=val_files,
        X_test=X_test,   Y_test=Y_test,   test_files=test_files,
        classes=TARGET_CLASSES,
        batch_size=32,
        num_workers=2
    )

    dm.setup()
    loader = dm.train_dataloader()
    X_batch, Y_batch, len_batch, filenames = next(iter(loader))
    print("DataModule batch -> X:", X_batch.shape,
        "\nY:", Y_batch.shape,
        "\nlengths:", len_batch,
        "\nfilenames:", filenames[:3], "...")


    # Instantiate model
    model = BiGRUClassifier(
        input_dim=X_batch.shape[-1],
        hidden_dim=1024,
        num_layers=2,
        num_classes=Y_batch.shape[-1]
    )

    # Forward pass
    logits = model(X_batch, len_batch)

    # Print shapes
    print("Input X_batch shape:", X_batch.shape)       # (B, T_max, F)
    print("Output logits shape:", logits.shape)     # (B, T_max, C)

    hparams = dict(
        # not tuned by us - used out of the box
        input_dim      = X_batch.shape[-1],
        hidden_dim     = 1024,
        num_layers     = 2,
        lr             = 1e-4,
        batch_size     = 64,
        max_epochs     = 50,
        threshold      = 0.5,
        patience       = 5,         # Early-stopping patience
    )

    checkpoint_cb = ModelCheckpoint(
        monitor    = "val/total_cost",   # minimize cost
        mode       = "min",
        save_top_k = 1,                  # save top model on validation data
        filename   = "best-{epoch:02d}"
    )

    early_stop_cb = EarlyStopping(
        monitor  = "val/total_cost",
        mode     = "min",
        patience = hparams["patience"],
        verbose  = True
    )

    lr_monitor_cb = LearningRateMonitor(logging_interval="epoch")

    # RichProgressBar generates minimal output compared to 'tqdm'
    progress_bar_cb = RichProgressBar()

    callbacks = [checkpoint_cb, early_stop_cb, lr_monitor_cb, progress_bar_cb]


    wandb_logger = WandbLogger(
        project     = "mlpc2025",
        name        = f"BiGRU-{hparams['hidden_dim']}x{hparams['num_layers']}",
        config      = hparams
    )

    dm = SEDDataModule(
        X_train=X_train, Y_train=Y_train, train_files=train_files,
        X_val=X_val,     Y_val=Y_val,     val_files=val_files,
        X_test=X_test,   Y_test=Y_test,   test_files=test_files,
        classes=TARGET_CLASSES,
        batch_size=hparams["batch_size"],
        num_workers=2
    )

    model = SEDLightningModule(
        input_dim  = hparams["input_dim"],
        hidden_dim = hparams["hidden_dim"],
        num_layers = hparams["num_layers"],
        classes    = TARGET_CLASSES,
        lr         = hparams["lr"]
    )

    trainer = pl.Trainer(
        accelerator             = "gpu",
        devices                 = "auto",
        max_epochs              = hparams["max_epochs"],
        callbacks               = callbacks,
        logger                  = wandb_logger,
        log_every_n_steps       = 10,
        deterministic           = True,
        check_val_every_n_epoch = 1,
        num_sanity_val_steps    = 0
    )

    trainer.fit(model, datamodule=dm)   # train and validate


if __name__ == "__main__":
    main()


















