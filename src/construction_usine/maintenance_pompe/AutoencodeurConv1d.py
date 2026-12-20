import torch.nn as nn

class AutoencodeurConv1D(nn.Module):
    """Autoencodeur convolutif 1D : (B, C, T) -> (B, 2*canaux, T/4) -> (B, C, T).

    Note : les couches `ConvTranspose1d` utilisent `output_padding=1`, ce qui suppose
    en pratique une longueur temporelle `T` paire divisible par 4 (ex. `T = 32`).

    Args:
        n_capteurs (int): Nombre de canaux en entrée (capteurs).
        canaux (int, optional): Nombre de canaux de la première couche convolutive, pas défaut 8
    """
    def __init__(self, n_capteurs: int, canaux: int = 8):
        super().__init__()
        self.n_capteurs = n_capteurs
        self.canaux = canaux
        self.encodeur = nn.Sequential(
            nn.Conv1d(n_capteurs, canaux, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv1d(canaux, canaux * 2, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decodeur = nn.Sequential(
            nn.ConvTranspose1d(
                canaux * 2, canaux, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose1d(
                canaux, n_capteurs, kernel_size=3, stride=2, padding=1, output_padding=1
            ),
        )

    def forward(self, x):
        return self.decodeur(self.encodeur(x))