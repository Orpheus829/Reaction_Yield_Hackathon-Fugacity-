"""
Fast non-isothermal PFR integration.

dT/dtau = -h*(T - T_jacket)  has closed form on its own (doesn't depend on C_A, C_B): T(tau) = T_jacket + (T_inlet - T_jacket) * exp(-h*tau)

So instead of numerically solving the full coupled 3D system, we:
  1. Get T(tau) at each of N segment boundaries analytically (exact, cheap)
  2. Within each small segment, treat T as constant (segment midpoint temp) and apply the *exact* closed-form two-step kinetics update (same formula validated as stable/fast in the isothermal Layer 1 model)
  3. Chain segments together (sequential, but each step is simple vectorized tensor ops across the whole batch -- fast)

This converges to the true coupled-ODE solution as N grows, without ever invoking an adaptive stiff solver.
"""
import torch
import torch.nn as nn

from rate_laws import RateLawNet


class NonIsothermalPFR(nn.Module):
    def __init__(self, logA1_0, Ea1_0, logA2_0, Ea2_0, h0_init=2.0, p_init=0.3, hidden=32,
                 corr_scale=0.3, activation="tanh"):
        super().__init__()
        self.rate_law = RateLawNet(logA1_0, Ea1_0, logA2_0, Ea2_0, hidden=hidden,
                                    corr_scale=corr_scale, activation=activation)
        # h(flow) = softplus(h0_raw) * (flow / flow_ref)^p
        # p > 0 means higher flow -> better heat transfer (higher Reynolds number,
        # more turbulence); p is learnable rather than assumed, flow_ref = 40 L/min
        # (roughly the median flow rate, just for numerical conditioning)
        self._h0_raw = nn.Parameter(torch.tensor(float(h0_init)))
        self.p = nn.Parameter(torch.tensor(float(p_init)))
        self.flow_ref = 40.0

    def h(self, flow_rate):
        h0 = torch.nn.functional.softplus(self._h0_raw)
        return h0 * (flow_rate / self.flow_ref) ** self.p


def integrate_nonisothermal(model: NonIsothermalPFR, tau, T_inlet, T_jacket, conc, flow_rate, n_steps=25):
    h = model.h(flow_rate)  # (batch,) now, one h per row based on its flow rate
    device, dtype = tau.device, tau.dtype
    batch = tau.shape[0]

    s = torch.linspace(0.0, 1.0, n_steps + 1, device=device, dtype=dtype)
    tau_grid = s.unsqueeze(0) * tau.unsqueeze(1)  # (batch, n_steps+1)

    T_grid = T_jacket.unsqueeze(1) + (T_inlet - T_jacket).unsqueeze(1) * torch.exp(-h.unsqueeze(1) * tau_grid)

    CA = torch.ones(batch, device=device, dtype=dtype)
    CB = torch.zeros(batch, device=device, dtype=dtype)

    for i in range(n_steps):
        dtau = tau_grid[:, i + 1] - tau_grid[:, i]
        T_mid = 0.5 * (T_grid[:, i] + T_grid[:, i + 1])
        k1, k2 = model.rate_law(T_mid, conc)
        denom = torch.where(torch.abs(k2 - k1) < 1e-6, torch.full_like(k1, 1e-6), k2 - k1)
        exp_k1 = torch.exp(-k1 * dtau)
        exp_k2 = torch.exp(-k2 * dtau)
        CA_new = CA * exp_k1
        CB_new = CB * exp_k2 + (k1 / denom) * CA * (exp_k1 - exp_k2)
        CA, CB = CA_new, CB_new

    return 100.0 * torch.clamp(CB, min=0.0)
