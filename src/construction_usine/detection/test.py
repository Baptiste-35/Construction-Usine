import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2 as T
from construction_usine.data_loader.data_controller import DataLoader

class OversampledClassAug(Dataset):
    def __init__(self, base_ds, aug, target_class, factor=3, labels_per_image=None):
        """
        factor : multiplicateur du nombre d'images contenant la classe cible
                 (factor=3 -> chaque image apparait 3 fois par epoque)
        labels_per_image : liste de tenseurs de labels (évite de charger les images)
        """
        self.base_ds = base_ds
        self.aug = aug
        self.target_class = target_class

        if labels_per_image is None:
            labels_per_image = [base_ds[i][1]["labels"] for i in range(len(base_ds))]

        # (indice_image, est_une_copie_augmentee)
        self.index_map = []
        for i, labels in enumerate(labels_per_image):
            self.index_map.append((i, False))                 # l'original
            if (labels == target_class).any():
                self.index_map.extend([(i, True)] * (factor - 1))  # les copies

    def __len__(self):
        return len(self.index_map)

    def __getitem__(self, idx):
        real_idx, augment = self.index_map[idx]
        img, target = self.base_ds[real_idx]
        if augment:
            img, target = self.aug(img, target)
            target["area"] = (
                (target["boxes"][:, 2] - target["boxes"][:, 0])
                * (target["boxes"][:, 3] - target["boxes"][:, 1])
            )
        return img, target

def data_augmentation(loaders : DataLoader, target_class : int = 4, factor : int = 3):
    aug = T.Compose([
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
        T.SanitizeBoundingBoxes(),   # retire les boxes dégénérées (et leurs labels)
    ])
    base_train_ds = loaders["train"]
    train_ds = OversampledClassAug(base_train_ds, aug, target_class = target_class, factor = factor)
    print(len(base_train_ds), "->", len(train_ds))
    return train_ds


