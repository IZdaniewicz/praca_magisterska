import torch
import torch.nn.functional as F


class MetricAccumulator:
    """Zlicza klasyfikację i przybliżone AUC bez gromadzenia predykcji."""

    def __init__(
        self,
        bins: int = 2048,
        threshold: float = 0.5,
        pos_weight: torch.Tensor | None = None,
        ):
        self.count = self.tp = self.fp = self.fn = self.tn = 0
        self.loss_sum = 0.0
        self.positive_hist = torch.zeros(bins, dtype=torch.long)
        self.negative_hist = torch.zeros(bins, dtype=torch.long)
        self.threshold = threshold
        self.pos_weight = pos_weight.detach().cpu() if pos_weight is not None else None

    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        """Dodaje jedną partię logitów i etykiet do statystyk."""
        logits = logits.detach().cpu().flatten()
        labels = labels.detach().cpu().bool().flatten()
        if not len(labels):
            return
        self.count += len(labels)
        self.loss_sum += F.binary_cross_entropy_with_logits(
            logits, labels.float(), reduction="sum", pos_weight=self.pos_weight).item()
        predicted = torch.sigmoid(logits) >= self.threshold
        self.tp += int((predicted & labels).sum())
        self.fp += int((predicted & ~labels).sum())
        self.fn += int((~predicted & labels).sum())
        self.tn += int((~predicted & ~labels).sum())
        indices = (torch.sigmoid(logits) * (len(self.positive_hist) - 1)).long()
        self.positive_hist += torch.bincount(indices[labels], minlength=len(self.positive_hist))
        self.negative_hist += torch.bincount(indices[~labels], minlength=len(self.negative_hist))

    def result(self) -> dict:
        """Zwraca accuracy, balanced accuracy, F1, stratę i przybliżone ROC AUC."""
        if not self.count:
            raise ValueError("Pusty podzbiór danych.")
        positive = self.tp + self.fn
        negative = self.tn + self.fp
        precision = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        recall = self.tp / positive if positive else 0.0
        specificity = self.tn / negative if negative else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        lower_negatives = torch.cumsum(self.negative_hist, 0) - self.negative_hist
        auc_pairs = (self.positive_hist.double() *
                     (lower_negatives.double() + 0.5 * self.negative_hist)).sum().item()
        auc = auc_pairs / (positive * negative) if positive and negative else None
        # Step-wise AP over the same quantized scores; not trapezoidal PR-AUC.
        high_positives = self.positive_hist.flip(0).double()
        cumulative_positive = high_positives.cumsum(0)
        cumulative_count = cumulative_positive + self.negative_hist.flip(0).double().cumsum(0)
        ap = ((high_positives * cumulative_positive / cumulative_count.clamp_min(1)).sum().item()
              / positive) if positive else None
        return {
            "count": self.count, "positive": positive, "negative": negative,
            "loss": self.loss_sum / self.count,
            "accuracy": (self.tp + self.tn) / self.count,
            "balanced_accuracy": (recall + specificity) / 2 if positive and negative else None,
            "precision": precision, "recall": recall, "f1": f1,
            "roc_auc_approx": auc,
            "average_precision_approx": ap,
            "tp": self.tp, "fp": self.fp, "fn": self.fn, "tn": self.tn,
        }
