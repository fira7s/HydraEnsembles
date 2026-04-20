from prune_bert import *
from torch_uncertainty.datamodules import Sst2DataModule
from torch_uncertainty.routines import ClassificationRoutine
from torch_uncertainty import TUTrainer
import torch
import torch.nn as nn
from collections import OrderedDict
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch_uncertainty.models import deep_ensembles

class HFClassifier(nn.Module):
    def __init__(self, model_name: str, num_labels: int = 2, local_files_only: bool = False):
        super().__init__()
        self.backbone = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels, local_files_only=local_files_only
        )
    def forward(self, *args, **kwargs):
        inputs = args[0] if (len(args)==1 and isinstance(args[0], dict)) else kwargs
        return self.backbone(**inputs).logits

dm = Sst2DataModule(
    batch_size=64,
    eval_ood=True,  
)
dm.prepare_data()
dm.setup("fit")
val_loader = dm.val_dataloader()
trainer = TUTrainer(accelerator="gpu",enable_progress_bar=True,devices=1,precision="bf16-mixed")

accuracy_circuit = heads_from_log("circuits/acc.json")
ood_circuit = heads_from_log("circuits/ood.json")
average_circuit = heads_from_log("circuits/avg.json")


net1 = HFClassifier("bert-base-uncased", num_labels=2)
net2 = HFClassifier("bert-base-uncased", num_labels=2)
net3 = HFClassifier("bert-base-uncased", num_labels=2)


print("Loading deep ensemble members")

net1.backbone = load_model(
    net1.backbone,
    ckpt_path="Bert/deep_ensemble (downstream)/model1.ckpt",
)

net2.backbone = load_model(
    net2.backbone,
    ckpt_path="Bert/deep_ensemble (downstream)/model2.ckpt",
)

net3.backbone = load_model(
    net3.backbone,
    ckpt_path="Bert/deep_ensemble (downstream)/model3.ckpt",
)


deep = deep_ensembles([net1, net2, net3])

print("Deep ensemble results:")

routine = ClassificationRoutine(
    num_classes=2,
    model=deep,
    loss=nn.CrossEntropyLoss(),
    eval_ood=True,
)

results = trainer.test(routine, datamodule=dm)

print("Loading Hydra Ensembles")

#we should use gradient strategy here if pruning by we are loading the model from the checkpoint
net1.backbone = load_pruned_model(
    net1.backbone,
    ckpt_path="Bert/hydra-circuit/model1.ckpt",
    num_heads_to_prune=accuracy_circuit,
    strategy="predefined",        
        )
net2.backbone = load_pruned_model(
    net2.backbone,
    ckpt_path="Bert/hydra-circuit/model2.ckpt",
    num_heads_to_prune=average_circuit,
    strategy="predefined",
)
net3.backbone = load_pruned_model(
    net3.backbone,
    ckpt_path="Bert/hydra-circuit/model3.ckpt",
    num_heads_to_prune=ood_circuit,
    strategy="predefined",
)

hydra = deep_ensembles([net1, net2, net3])

print("Hydra Ensemble results:")

routine = ClassificationRoutine(
    num_classes=2,
    model=hydra,
    loss=nn.CrossEntropyLoss(),
    eval_ood=True,
)

results = trainer.test(routine,datamodule=dm)

