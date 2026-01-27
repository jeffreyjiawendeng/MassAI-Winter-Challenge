import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
from lightning.pytorch import LightningModule, Trainer
from transformers import AutoModelForSequenceClassification, AutoConfig, AutoTokenizer, DataCollatorWithPadding
from .base_model import BaseModel
from .utils import normalize_text

class TransformerDataset(Dataset):
    """
    Dataset class to load text data for Transformer models.
    """
    def __init__(self, texts, tokenizer, labels=None, max_length=256):
        self.texts = texts
        
        if labels is not None and hasattr(labels, "tolist"):
            self.labels = labels.tolist()
        else:
            self.labels = labels
            
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        
        # Tokenizer
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding=False, 
            truncation=True,
            return_token_type_ids=False
        )
        
        # Data Item
        item = {
            "input_ids": encoding["input_ids"],
            "attention_mask": encoding["attention_mask"]
        }

        # Labels
        if self.labels is not None:
            item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
            
        return item

class LightningTransformer(LightningModule):
    """
    PyTorch Lightning Module encapsulating the Transformer model.
    """
    def __init__(self, model_name: str, num_classes: int = 2, learning_rate: float = 2e-5):
        super().__init__()
        self.save_hyperparameters()
        self.config = AutoConfig.from_pretrained(model_name, num_labels=num_classes)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name, config=self.config)
        
    def forward(self, input_ids, attention_mask, labels=None):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    def training_step(self, batch, batch_idx):
        outputs = self(**batch)
        loss = outputs.loss
        self.log("train_loss", loss)
        return loss

    def validation_step(self, batch, batch_idx):
        outputs = self(**batch)
        val_loss = outputs.loss
        self.log("val_loss", val_loss)
        return val_loss

    def configure_optimizers(self):
        # AdamW Optimizer
        return torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate) # type: ignore

class TransformerModel(BaseModel):
    def __init__(self, model_name="microsoft/deberta-v3-large", learning_rate=2e-5, 
                 batch_size=8, max_epochs=3, max_length=256, num_workers=0):
        super().__init__(model_name=f"Transformer: {model_name}")
        self.hf_model_name = model_name
        
        # Hyperparameters
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.max_length = max_length
        self.num_workers = num_workers

        # Tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
        self.classifier = None
        self.pl_module = None 

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X["msg_content"].apply(normalize_text).tolist()
        return [normalize_text(x) for x in X]

    def fit(self, X, y):
        """
        Custom fit loop using Pytorch Lightning.
        """
        X_texts = self.transform(X)
        
        # Dataset
        train_dataset = TransformerDataset(
            X_texts, 
            tokenizer=self.tokenizer, 
            labels=y,
            max_length=self.max_length
        )
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True, 
            collate_fn=data_collator,
            num_workers=self.num_workers
        )

        # Model
        self.pl_module = LightningTransformer(
            model_name=self.hf_model_name,
            learning_rate=self.learning_rate
        )

        # Trainer
        trainer = Trainer(
            max_epochs=self.max_epochs,
            accelerator="auto",
            devices=1,
            enable_checkpointing=False, 
            logger=False
        )
        
        trainer.fit(self.pl_module, train_loader)
        self.classifier = trainer 
        return self

    def predict_proba(self, X):
        if self.pl_module is None:
            raise ValueError("Model not fitted.")
            
        # Evaluation Mode
        self.pl_module.eval()
        self.pl_module.freeze()
        
        X_texts = self.transform(X)
        dataset = TransformerDataset(
            X_texts, 
            tokenizer=self.tokenizer, 
            labels=None,
            max_length=self.max_length
        )
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        loader = DataLoader(
            dataset, 
            batch_size=self.batch_size * 2,
            shuffle=False, 
            collate_fn=data_collator,
            num_workers=self.num_workers
        )
        
        all_probs = []
        device = self.pl_module.device
        
        # Inference
        with torch.no_grad():
            for batch in loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                
                outputs = self.pl_module(input_ids, attention_mask)
                probs = torch.softmax(outputs.logits, dim=1)
                all_probs.append(probs.cpu().numpy())
                
        return np.vstack(all_probs)

    def predict(self, X):
        probs = self.predict_proba(X)
        return np.argmax(probs, axis=1)

    def score(self, X, y):
        """
        Return the mean accuracy on the given test data and labels.
        """
        preds = self.predict(X)
        
        if hasattr(y, "values"):
            y = y.values
            
        return np.mean(preds == y)

    def save_checkpoint(self, path):
        """
        Save the model checkpoint.
        """
        if self.pl_module is None:
            raise ValueError("Model not fitted.")
        torch.save(self.pl_module.state_dict(), path)

    def load_checkpoint(self, path):
        """
        Load a model checkpoint into the transformer.
        """
        if self.pl_module is None:
            self.pl_module = LightningTransformer(
                model_name=self.hf_model_name,
                learning_rate=self.learning_rate
            )
            
        self.pl_module.load_state_dict(torch.load(path))
        self.pl_module.eval()
        self.classifier = "Loaded"

