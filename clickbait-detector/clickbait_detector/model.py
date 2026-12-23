"""Tiny transformer encoder and its LightningModule."""

import torch
from lightning.pytorch import LightningModule
from torch import nn
from torch.nn.functional import cross_entropy, scaled_dot_product_attention
from torchmetrics import MetricCollection
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassF1Score,
)


class SelfAttention(nn.Module):
    """Multi-head self-attention on top of torch SDPA.

    On CUDA, scaled_dot_product_attention dispatches to fused kernels
    (FlashAttention or memory-efficient attention), which is what makes AMP
    training fast here.
    """

    def __init__(self, embedding_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if embedding_dim % num_heads != 0:
            raise ValueError("embedding_dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.dropout = dropout
        self.qkv_projection = nn.Linear(embedding_dim, 3 * embedding_dim)
        self.output_projection = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, embedding_dim = hidden.shape
        qkv = self.qkv_projection(hidden).reshape(batch_size, seq_len, 3, self.num_heads, -1)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        attended = scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, seq_len, embedding_dim)
        return self.output_projection(attended)


class EncoderBlock(nn.Module):
    """Pre-norm transformer block: attention + feed-forward, both residual."""

    def __init__(
        self, embedding_dim: int, num_heads: int, feedforward_dim: int, dropout: float
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(embedding_dim)
        self.attention = SelfAttention(embedding_dim, num_heads, dropout)
        self.feedforward_norm = nn.LayerNorm(embedding_dim)
        self.feedforward = nn.Sequential(
            nn.Linear(embedding_dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, embedding_dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = hidden + self.dropout(self.attention(self.attention_norm(hidden), attention_mask))
        return hidden + self.dropout(self.feedforward(self.feedforward_norm(hidden)))


class TransformerClassifier(nn.Module):
    """Token + position embeddings -> encoder blocks -> masked mean pooling -> logits."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        max_length: int,
        pad_id: int,
        embedding_dim: int,
        num_heads: int,
        num_layers: int,
        feedforward_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_length, embedding_dim)
        self.blocks = nn.ModuleList(
            EncoderBlock(embedding_dim, num_heads, feedforward_dim, dropout)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(embedding_dim, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        token_mask = input_ids != self.pad_id
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.token_embedding(input_ids) + self.position_embedding(positions)
        hidden = self.dropout(hidden)
        attention_mask = token_mask[:, None, None, :]
        for block in self.blocks:
            hidden = block(hidden, attention_mask)
        hidden = self.final_norm(hidden)
        weights = token_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


class ClickbaitClassifier(LightningModule):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        max_length: int,
        class_names: list[str],
        model_config: dict,
        optimizer_config: dict,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        num_classes = len(class_names)
        self.model = TransformerClassifier(
            vocab_size=vocab_size,
            num_classes=num_classes,
            max_length=max_length,
            pad_id=pad_id,
            **model_config,
        )
        base_metrics = MetricCollection(
            {
                "accuracy": MulticlassAccuracy(num_classes=num_classes),
                "f1": MulticlassF1Score(num_classes=num_classes, average="macro"),
            }
        )
        self.train_metrics = base_metrics.clone(prefix="train_")
        self.val_metrics = base_metrics.clone(prefix="val_")
        self.val_metrics.add_metrics({"auroc": MulticlassAUROC(num_classes=num_classes)})
        self.test_metrics = self.val_metrics.clone(prefix="test_")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids)

    def shared_step(
        self, batch: tuple[torch.Tensor, torch.Tensor], metrics: MetricCollection
    ) -> torch.Tensor:
        input_ids, labels = batch
        logits = self(input_ids)
        loss = cross_entropy(logits, labels)
        metrics.update(logits.float(), labels)
        return loss

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        loss = self.shared_step(batch, self.train_metrics)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log_dict(self.train_metrics, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        loss = self.shared_step(batch, self.val_metrics)
        self.log("val_loss", loss, on_epoch=True, prog_bar=True)
        self.log_dict(self.val_metrics, on_epoch=True, prog_bar=True)

    def test_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int):
        loss = self.shared_step(batch, self.test_metrics)
        self.log("test_loss", loss, on_epoch=True)
        self.log_dict(self.test_metrics, on_epoch=True)

    def configure_optimizers(self):
        config = self.hparams.optimizer_config
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config["learning_rate"],
            total_steps=int(self.trainer.estimated_stepping_batches),
            pct_start=config["warmup_fraction"],
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }
