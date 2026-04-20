import os, math, argparse, torch, torch.nn as nn
from torch.optim import SGD
from torch.optim.lr_scheduler import LambdaLR
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode
from torchvision.models import vit_b_16
import lightning as L
from lightning.pytorch import loggers as pl_loggers, callbacks as pl_cb
from torchvision.transforms import RandAugment
import torchmetrics
from models.utils import print_detailed_vit_summary
from im1k_utils import *


# ─────────────────────────── Argument Parsing ────────────────────────────
def get_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--train_dir',    default=None)
    p.add_argument('--val_dir',      default=None)
    p.add_argument('--log_dir',      default='log_exp1')
    p.add_argument('--num_heads_to_prune', type=int, default=6, help='Number of heads to prune')
    p.add_argument('--per_device_batch',   type=int, default=512, help='Batch size per GPU')
    p.add_argument('--num_nodes',          type=int, default=1)
    p.add_argument('--warmup_steps',       type=int, default=5000)
    p.add_argument('--max_steps',          type=int, default=120000)
    p.add_argument('--num_workers',        type=int, default=16)
    p.add_argument('--seed',               type=int, default=1)
    p.add_argument('--lr_floor_frac',      type=float, default=1e-5) 
    p.add_argument('--weight_decay',       type=float, default=0)
    p.add_argument("--ckpt-path", dest="ckpt_path", type=str, default=None)
    p.add_argument(
        '--lr_sweep',
        nargs='+',
        type=float,
 )
    return p.parse_args()

def load_model(ckpt_path: str, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    new_state = {}
    for k, v in state.items():
        name = k[len('model.'):] if k.startswith('model.') else k
        new_state[name] = v
    renamed = {}
    for k, v in new_state.items():
        if k == 'heads.weight':
            renamed['heads.head.weight'] = v
        elif k == 'heads.bias':
            renamed['heads.head.bias'] = v
        else:
            renamed[k] = v
    model = vit_b_16(weights=None, num_classes=1000, image_size=224)
    model.load_state_dict(renamed, strict=True)
    model.eval().to(device)
    return model

# ────────────────────────── DataModule ─────────────────────────────
IMAGE_SIZE = 224   

class ImageNetFolders(L.LightningDataModule):
    def __init__(
        self,
        train_dir: str,
        val_dir: str,
        bs: int,
        nw: int,
        seed: int = 1,
    ):
        super().__init__()
        self.train_dir, self.val_dir = train_dir, val_dir
        self.bs, self.nw, self.seed = bs, nw, seed


        self.norm = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])

    # ──────────────────────────────────────────────────────────────
    def setup(self, stage: str | None = None):

        train_tfms = transforms.Compose([
            transforms.RandomResizedCrop(
                IMAGE_SIZE, scale=(0.08, 1.0),
                interpolation=InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            RandAugment(num_ops=2, magnitude=12),
            transforms.ToTensor(),
            self.norm,
        ])

        val_tfms = transforms.Compose([
            transforms.Resize(256, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            self.norm,
        ])

        self.train_set = datasets.ImageFolder(self.train_dir, train_tfms)
        self.val_set   = datasets.ImageFolder(self.val_dir,   val_tfms)
        self.test_set  = self.val_set

    # ──────────────────────────────────────────────────────────────
    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_set,
            batch_size=self.bs,
            shuffle=True,
            num_workers=self.nw,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_set,
            batch_size=self.bs,
            shuffle=False,
            num_workers=self.nw,
            pin_memory=True,
        )

    def test_dataloader(self):
        return torch.utils.data.DataLoader(
            self.test_set,
            batch_size=self.bs,
            shuffle=False,
            num_workers=self.nw,
            pin_memory=True,
        )

    def calib_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_set,
            batch_size=32,
            shuffle=True,
            num_workers=self.nw,
            pin_memory=True,
        )
# ─────────────────────────── LightningModule ─────────────────────────────
class ViTPruneFinetune(L.LightningModule):
    def __init__(self, model, lr, warmup_steps,lr_floor_frac, weight_decay):
        super().__init__()
        self.save_hyperparameters()
        self.model = model


        for p in self.model.parameters():
            p.requires_grad = False

        for block in self.model.encoder.layers:
            attn: nn.MultiheadAttention = block.self_attention
            for p in (attn.in_proj_weight, attn.in_proj_bias,
                      attn.out_proj.weight, attn.out_proj.bias):
                p.requires_grad = True

            for ln in (block.ln_1, block.ln_2):
                ln.weight.requires_grad = True
                ln.bias  .requires_grad = True
            for idx in (0, 3):                      
                block.mlp[idx].weight.requires_grad = True
                block.mlp[idx].bias.requires_grad   = True
            
            block.dropout.p = 0.1                          

            for sub in block.mlp.modules():
                if isinstance(sub, nn.Dropout):
                    sub.p = 0.1
        

        self.model.heads.head.weight.requires_grad = True
        self.model.heads.head.bias.requires_grad = True



        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        self.train_acc = torchmetrics.classification.MulticlassAccuracy(num_classes=1000)
        self.val_acc   = torchmetrics.classification.MulticlassAccuracy(num_classes=1000)
        self.test_acc  = torchmetrics.classification.MulticlassAccuracy(num_classes=1000)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)
        self.train_acc.update(torch.argmax(logits, 1), y)
        self.log('train/loss', loss, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('train/acc',  self.train_acc, on_step=True, on_epoch=True, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss   = self.criterion(logits, y)
        preds  = torch.argmax(logits, dim=1)
        self.val_acc.update(preds, y)
        self.log('val_loss', loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('val_acc',  self.val_acc, on_epoch=True, prog_bar=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        x, y = batch
        logits = self(x)
        loss   = self.criterion(logits, y)
        preds  = torch.argmax(logits, dim=1)
        self.test_acc.update(preds, y)
        self.log('test_loss', loss, on_epoch=True, prog_bar=True, sync_dist=True)
        self.log('test_acc',  self.test_acc, on_epoch=True, prog_bar=True, sync_dist=True)

    def configure_optimizers(self):
        params = filter(lambda p: p.requires_grad, self.parameters())
        opt = SGD(params, lr=self.hparams.lr, momentum=0.9,
                  weight_decay=self.hparams.weight_decay)

        total_steps = self.trainer.estimated_stepping_batches
        floor = self.hparams.lr_floor_frac
        warm = self.hparams.warmup_steps

        def lr_lambda(step):
            if step < warm:
                return step / float(max(1, warm))                      # linear warm-up
            progress = (step - warm) / float(max(1, total_steps - warm))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return floor + (1 - floor) * cosine                       # cosine w/ floor

        sched = LambdaLR(opt, lr_lambda=lr_lambda)
        return {"optimizer": opt,
                "lr_scheduler": {"scheduler": sched, "interval": "step",
                                 "name": "lr"}}

# ─────────────────────────────────── Main ─────────────────────────────────────
def main():
    cfg = get_args()
    print(cfg)
    L.seed_everything(cfg.seed, workers=True)

    # Sweep over learning rates (test multiple)
    lr_sweep = cfg.lr_sweep
    for lr in lr_sweep:
        print(f"\n=== Starting run with LR = {lr} ===\n")
        L.seed_everything(cfg.seed, workers=True)


        dm  = ImageNetFolders(cfg.train_dir, cfg.val_dir,
                              cfg.per_device_batch, cfg.num_workers, seed=cfg.seed)
        dm.setup()
        calib = dm.calib_dataloader()


        model = load_model(cfg.ckpt_path, torch.device('cuda'))


        #Here is an example where we fine tune a pruned model using an extracted circuit
        new_model = structurally_prune_attention_heads(
            model,
            num_heads_to_prune={11: [1, 2, 5, 8, 11], 10: [0, 3, 4], 9: [1, 2, 3, 6, 8, 9, 10, 11], 1: [2, 7, 11], 0: [1, 2, 3, 4, 5, 6, 7, 10, 11], 2: [0, 5, 7, 9, 10], 4: [1, 3], 7: [2, 7], 8: [5, 7, 8, 11], 3: [6], 6: [0, 1, 6], 5: [5, 9, 11]},
            strategy = "predefined",
            dataloader = calib,
            device = torch.device('cuda')
        )


        #To use gradient pruning you can use the below code:
        '''
        new_model = structurally_prune_attention_heads(
            model,
            num_heads_to_prune=4,
            strategy = "gradient",
            dataloader = calib,
            device = torch.device('cuda')
        )
        '''

        print_detailed_vit_summary(new_model)

        net = ViTPruneFinetune(new_model, lr, cfg.warmup_steps,cfg.lr_floor_frac, cfg.weight_decay)


        tb_dir   = os.path.join(cfg.log_dir, f"lr_{lr}", "tb")
        ckpt_dir = os.path.join(cfg.log_dir, f"lr_{lr}", "ckpt")
        os.makedirs(tb_dir, exist_ok=True); os.makedirs(ckpt_dir, exist_ok=True)
        logger   = pl_loggers.TensorBoardLogger(tb_dir, name=f"vit_b16_prune_lr{lr}")
        ckpt_cb  = pl_cb.ModelCheckpoint(dirpath=ckpt_dir,
                                         filename=f"vit-b16-prune-lr{lr}" + "-{epoch:02d}-{val_acc:.4f}",
                                         monitor="val_acc", mode="max", save_top_k=-1)
        lr_mon   = pl_cb.LearningRateMonitor(logging_interval="step")

        trainer = L.Trainer(
            accelerator="gpu", devices="auto", strategy="ddp", num_nodes=cfg.num_nodes,
            max_steps=cfg.max_steps, log_every_n_steps=50,
            gradient_clip_val=1.0, gradient_clip_algorithm="norm",
            logger=logger, callbacks=[ckpt_cb, lr_mon]
        )

        trainer.test(net, datamodule=dm)
        trainer.fit(net, datamodule=dm)
        trainer.test(net, datamodule=dm)

if __name__ == "__main__":
    main()
