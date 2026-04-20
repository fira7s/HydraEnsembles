import torch
from im1k_utils import *
from torch_uncertainty.routines import ClassificationRoutine
from torch_uncertainty import TUTrainer
from torch_uncertainty.datamodules import ImageNetDataModule
from torch_uncertainty.models import deep_ensembles

if torch.cuda.is_available():
    torch.set_float32_matmul_precision("medium")
    try:
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
    except Exception:
        try:
            torch.backends.cuda.sdp_kernel(enable_flash=True, enable_mem_efficient=True, enable_math=False)
        except Exception:
            pass


path = "data"

dm = ImageNetDataModule(
    root=path,
    batch_size=4,
    num_workers=4,
    interpolation="bicubic",
    pin_memory=True,
    eval_ood=True,
)

dm.setup("fit")
val_loader = dm.val_dataloader()
device = torch.device("cuda")

trainer = TUTrainer(accelerator="gpu",enable_progress_bar=True,devices=1,precision="bf16-mixed")

accuracy_circuit = heads_from_log("circuits/acc.json")
ood_circuit = heads_from_log("circuits/ood.json")
average_circuit = heads_from_log("circuits/avg.json")

print("Loading deep ensemble")

model1 = load_model(
            ckpt_path="ViT/Imagenet1k/deep_ensemble/model1.ckpt",
            device=device,
        )

model2 = load_model(
            ckpt_path="ViT/Imagenet1k/deep_ensemble/model2.ckpt",
            device=device,
        )

model3 = load_model(
            ckpt_path="ViT/Imagenet1k/deep_ensemble/model3.ckpt",
            device=device,
        )
        

deep = deep_ensembles([model1, model2, model3])

print("Deep ensemble results:")

routine = ClassificationRoutine(
    num_classes=1000,
    model=deep,
    loss=nn.CrossEntropyLoss(),
    eval_ood=True,
    )


results = trainer.test(routine,datamodule=dm)



print("Loading Hydra Ensembles")

model1 = load_pruned_model(
            ckpt_path="ViT/Imagenet1k/hydra-circuit/model1.ckpt",
            device=device,
            num_heads_to_prune=accuracy_circuit,
            prune_loader=val_loader,
            prune_strategy="predefined", 
        )


model2 = load_pruned_model(
            ckpt_path="ViT/Imagenet1k/hydra-circuit/model2.ckpt",
            device=device,
            num_heads_to_prune=ood_circuit,
            prune_loader=val_loader,
            prune_strategy="predefined", 
        )

model3 = load_pruned_model(
            ckpt_path="ViT/Imagenet1k/hydra-circuit/model3.ckpt",
            device=device,
            num_heads_to_prune=average_circuit,
            prune_loader=val_loader,
            prune_strategy="predefined", 
        )
        

hydra = build_hydra_ensemble([model1, model2, model3], gfc_impl="einsum", copy_global_from=0)

print("HydraEnsemble results:")

routine = ClassificationRoutine(
    num_classes=1000,
    model=hydra,
    loss=nn.CrossEntropyLoss(),
    eval_ood=True,
)
results = trainer.test(routine,datamodule=dm)