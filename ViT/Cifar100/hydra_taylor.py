import torch
from cif100_utils import *
from torch_uncertainty.routines import ClassificationRoutine
from torch_uncertainty import TUTrainer
from torch_uncertainty.datamodules import CIFAR100DataModule
from torch_uncertainty.models import deep_ensembles
from torchvision import transforms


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


norm = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
val_tfms = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            norm,
        ])

dm = CIFAR100DataModule(
    test_transform=val_tfms,
    root=path,
    batch_size=4,
    num_workers=4,
    eval_ood=True,
)

dm.setup("fit")
val_loader = dm.val_dataloader()
device = torch.device("cuda")

trainer = TUTrainer(accelerator="gpu",enable_progress_bar=True,devices=1,precision="bf16-mixed")

print("Loading deep ensemble members")

model1 = load_model(
            ckpt_path="ViT/Cifar100/deep_ensemble/model1.ckpt",
            device=device,
        )

model2 = load_model(
            ckpt_path="ViT/Cifar100/deep_ensemble/model2.ckpt",
            device=device,
        )

model3 = load_model(
            ckpt_path="ViT/Cifar100/deep_ensemble/model3.ckpt",
            device=device,
        )
        
        
deep = deep_ensembles([model1, model2, model3])

print("Deep ensemble results:")

routine = ClassificationRoutine(
    num_classes=100,
    model=deep,
    loss=nn.CrossEntropyLoss(),
    eval_ood=True,
)
results = trainer.test(routine,datamodule=dm)


print("Loading Hydra Ensembles")

model1 = load_pruned_model(
            ckpt_path="ViT/Cifar100/hydra-taylor/model1.ckpt",
            device=device,
            num_heads_to_prune=2,
            prune_loader=val_loader,
            prune_strategy="gradient", 
        )


model2 = load_pruned_model(
            ckpt_path="ViT/Cifar100/hydra-taylor/model2.ckpt",
            device=device,
            num_heads_to_prune=2,
            prune_loader=val_loader,
            prune_strategy="gradient", 
        )

model3 = load_pruned_model(
            ckpt_path="ViT/Cifar100/hydra-taylor/model3.ckpt",
            device=device,
            num_heads_to_prune=2,
            prune_loader=val_loader,
            prune_strategy="gradient", 
        )


hydra = build_hydra_ensemble([model1, model2, model3], gfc_impl="einsum", copy_global_from=0)

print("Hydra Ensemble results:")
routine = ClassificationRoutine(
    num_classes=100,
    model=hydra,
    loss=nn.CrossEntropyLoss(),
    eval_ood=True,
)
results = trainer.test(routine,datamodule=dm)
