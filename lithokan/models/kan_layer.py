"""B-spline KAN layer.

For input i and output o the edge function is

    phi_{o,i}(x) = w^b_{o,i} * silu(x)  +  w^s_{o,i} * sum_{m=1}^{G+k} c_{o,i,m} B_m(x)

* B_m are order-k B-splines on a FIXED uniform grid: G intervals covering
  ``grid_range`` = [a, b], extended by k knots on each side, i.e. G + 2k + 1
  knots and G + k basis functions / coefficients per edge.
* w^b = ``base_weight``, w^s = ``spline_scaler``, c = ``spline_weight``.
* Init: c fitted (least squares) to small uniform noise of amplitude
  scale_noise / G; w^b, w^s Kaiming-uniform (as in efficient-KAN).
* The grid is never updated during training, so coefficients are never
  re-initialised and inference uses exactly the training grid.
* Outside [a, b] all B-splines vanish and phi reduces to the base branch.
  ``track_domain`` records the fraction of inputs falling outside [a, b].
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    def __init__(self, in_features, out_features, grid_size=12, spline_order=3, grid_range=(-1.0, 1.0),
                 scale_noise=0.1, scale_base=1.0, scale_spline=1.0, base_activation=nn.SiLU):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.grid_size, self.spline_order = grid_size, spline_order
        self.grid_range = tuple(float(v) for v in grid_range)
        h = (self.grid_range[1] - self.grid_range[0]) / grid_size
        grid = torch.arange(-spline_order, grid_size + spline_order + 1, dtype=torch.float32) * h + self.grid_range[0]
        self.register_buffer("grid", grid.expand(in_features, -1).contiguous())
        self.base_weight = nn.Parameter(torch.empty(out_features, in_features))
        self.spline_weight = nn.Parameter(torch.empty(out_features, in_features, grid_size + spline_order))
        self.spline_scaler = nn.Parameter(torch.empty(out_features, in_features))
        self.base_activation = base_activation()
        self.scale_noise, self.scale_base, self.scale_spline = scale_noise, scale_base, scale_spline
        self.track_domain = False
        self.register_buffer("n_seen", torch.zeros((), dtype=torch.float64), persistent=False)
        self.register_buffer("n_outside", torch.zeros(in_features, dtype=torch.float64), persistent=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=math.sqrt(5) * self.scale_base)
        with torch.no_grad():
            a, b = self.grid_range
            x = torch.linspace(a, b, self.grid_size + 1).unsqueeze(1).expand(-1, self.in_features)
            noise = (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 0.5) \
                * self.scale_noise / self.grid_size
            A = self.b_splines(x).permute(1, 0, 2)                  # [in, n, coef]
            sol = torch.linalg.lstsq(A, noise.permute(1, 0, 2)).solution   # [in, coef, out]
            self.spline_weight.copy_(sol.permute(2, 0, 1))
        nn.init.kaiming_uniform_(self.spline_scaler, a=math.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor) -> torch.Tensor:
        """x: [N, in] -> [N, in, G + k] (Cox-de Boor recursion)."""
        g = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= g[:, :-1]) & (x < g[:, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (x - g[:, :-(k + 1)]) / (g[:, k:-1] - g[:, :-(k + 1)]) * bases[..., :-1] \
                + (g[:, k + 1:] - x) / (g[:, k + 1:] - g[:, 1:-k]) * bases[..., 1:]
        return bases

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        x = x.reshape(-1, self.in_features)
        if self.track_domain:
            with torch.no_grad():
                a, b = self.grid_range
                self.n_seen += x.shape[0]
                self.n_outside += ((x < a) | (x > b)).sum(0).double()
        base = F.linear(self.base_activation(x), self.base_weight)
        w = (self.spline_weight * self.spline_scaler.unsqueeze(-1)).reshape(self.out_features, -1)
        spline = F.linear(self.b_splines(x).reshape(x.shape[0], -1), w)
        return (base + spline).reshape(*shape[:-1], self.out_features)

    def outside_fraction(self) -> torch.Tensor:
        return self.n_outside / self.n_seen.clamp_min(1)

    @torch.no_grad()
    def edge_curve(self, i: int, o: int, n: int = 200, margin: float = 0.0):
        """phi_{o,i} over the grid range (for spline plots)."""
        a, b = self.grid_range
        xs = torch.linspace(a - margin, b + margin, n, device=self.grid.device)
        x = torch.zeros(n, self.in_features, device=self.grid.device)
        x[:, i] = xs
        bases = self.b_splines(x)[:, i]                              # [n, coef]
        spline = bases @ self.spline_weight[o, i] * self.spline_scaler[o, i]
        base = self.base_activation(xs) * self.base_weight[o, i]
        return xs.cpu().numpy(), (base + spline).cpu().numpy()
