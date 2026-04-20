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
            ckpt_path="ViT/Cifar100/hydra-circuit/model1.ckpt",
            device=device,
            num_heads_to_prune={8: [4, 5, 7, 8, 9, 11], 10: [1, 2, 3, 6, 8],  9: [0, 4, 10, 11],11: [1, 5, 6, 10], 7: [0, 2, 3, 9, 10]},
            prune_loader=val_loader,
            prune_strategy="predefined", 
        )



model2 = load_pruned_model(
            ckpt_path="ViT/Cifar100/hydra-circuit/model2.ckpt",
            device=device,
            num_heads_to_prune={8: [0, 4, 7, 8, 10], 7: [0, 1, 2, 6, 10], 10: [0, 1, 3, 8, 10], 11: [0, 2, 4, 7, 10], 9: [1, 4, 8, 9, 10, 11]},
            prune_loader=val_loader,
            prune_strategy="predefined", 
        )

model3 = load_pruned_model(
            ckpt_path="ViT/Cifar100/hydra-circuit/model3.ckpt",
            device=device,
            num_heads_to_prune={11: [4, 10, 11], 8: [0, 4, 9], 9: [1, 3, 6, 7, 10], 10: [0, 1, 2, 3, 4, 6, 8, 9, 11], 7: [0, 2, 6, 7]},
            prune_loader=val_loader,
            prune_strategy="predefined", 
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