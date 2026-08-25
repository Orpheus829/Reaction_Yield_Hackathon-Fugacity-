"""
Grey-box rate laws: Arrhenius base (physically fixed functional form,initialized from the mechanistic fit) + small MLP residual correction in log-k space. 
The correction lets the model capture deviations from pure first-order Arrhenius kinetics (e.g. concentration dependence) without throwing away the physical structure entirely.
"""
import torch
import torch.nn as nn

R_GAS = 8.314


class RateLawNet(nn.Module):
    def __init__(self, logA1_0, Ea1_0, logA2_0, Ea2_0, hidden=32, corr_scale=0.3,
                 weight_decay_init_std=0.05, activation="tanh"):
        super().__init__()
        self.logA1 = nn.Parameter(torch.tensor(float(logA1_0)))
        self.Ea1 = nn.Parameter(torch.tensor(float(Ea1_0)))  # kJ/mol
        self.logA2 = nn.Parameter(torch.tensor(float(logA2_0)))
        self.Ea2 = nn.Parameter(torch.tensor(float(Ea2_0)))  # kJ/mol
        self.corr_scale = corr_scale

        act_layer = {"tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[activation]

        self.mlp1 = nn.Sequential(nn.Linear(2, hidden), act_layer(), nn.Linear(hidden, 1))
        self.mlp2 = nn.Sequential(nn.Linear(2, hidden), act_layer(), nn.Linear(hidden, 1))
        # small init so the network starts close to pure Arrhenius
        for mlp in (self.mlp1, self.mlp2):
            for layer in mlp:
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=weight_decay_init_std)
                    nn.init.zeros_(layer.bias)

    def forward(self, T, conc):
        # normalized inputs for the residual net
        x = torch.stack([(T - 420.0) / 60.0, (conc - 2.2) / 1.0], dim=-1)
        corr1 = torch.tanh(self.mlp1(x).squeeze(-1)) * self.corr_scale
        corr2 = torch.tanh(self.mlp2(x).squeeze(-1)) * self.corr_scale

        k1 = torch.exp(self.logA1 - (self.Ea1 * 1000.0) / (R_GAS * T) + corr1)
        k2 = torch.exp(self.logA2 - (self.Ea2 * 1000.0) / (R_GAS * T) + corr2)
        return k1, k2
