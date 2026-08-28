"""B-spline KAN layer (Kolmogorov-Arnold Network linear layer).

"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class KANLinear(nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        grid_size=10,
        spline_order=3,
        scale_noise=0.1,
        scale_base=1.0,
        scale_spline=1.0,
        enable_standalone_scale_spline=True,
        base_activation=nn.SiLU,
        grid_eps=0.02,
        grid_range=(-1, 1),
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.grid_size = grid_size
        self.spline_order = spline_order

        h = (grid_range[1] - grid_range[0]) / grid_size
        grid = (
            (torch.arange(-spline_order, grid_size + spline_order + 1) * h + grid_range[0])
            .float()
            .unsqueeze(0)
            .expand(in_features, -1)
            .contiguous()  # materialize real memory; .expand() shares storage across rows,
        )                  # which breaks in-place copy_ (e.g. during state_dict load/restore)
        self.register_buffer("grid", grid)

        self.base_weight = nn.Parameter(torch.Tensor(out_features, in_features))
        self.spline_weight = nn.Parameter(
            torch.Tensor(out_features, in_features * (grid_size + spline_order))
        )
        if enable_standalone_scale_spline:
            self.spline_scaler = nn.Parameter(torch.Tensor(out_features, in_features))

        self.scale_noise = scale_noise
        self.scale_base = scale_base
        self.scale_spline = scale_spline
        self.enable_standalone_scale_spline = enable_standalone_scale_spline
        self.base_activation = base_activation()
        self.grid_eps = grid_eps

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.base_weight, a=np.sqrt(5) * self.scale_base)
        with torch.no_grad():
            noise = (
                (torch.rand(self.grid_size + 1, self.in_features, self.out_features) - 1 / 2)
                * self.scale_noise
                / self.grid_size
            )
            x_fit = (
                torch.linspace(-1, 1, steps=self.grid_size + 1)
                .to(self.base_weight.device)
                .unsqueeze(1)
                .expand(-1, self.in_features)
            )
            coeff = self.curve2coeff(x_fit, noise)
            self.spline_weight.data.copy_(
                (self.scale_spline if not self.enable_standalone_scale_spline else 1.0) * coeff
            )
            if self.enable_standalone_scale_spline:
                nn.init.kaiming_uniform_(self.spline_scaler, a=np.sqrt(5) * self.scale_spline)

    def b_splines(self, x: torch.Tensor):
        assert x.dim() == 2 and x.size(1) == self.in_features
        grid: torch.Tensor = self.grid
        x = x.unsqueeze(2)
        grid = grid.unsqueeze(0)

        bases = ((x >= grid[:, :, :-1]) & (x < grid[:, :, 1:])).to(x.dtype)
        for k in range(1, self.spline_order + 1):
            bases = (
                (x - grid[:, :, : -(k + 1)])
                / (grid[:, :, k:-1] - grid[:, :, : -(k + 1)])
                * bases[:, :, :-1]
            ) + (
                (grid[:, :, k + 1 :] - x)
                / (grid[:, :, k + 1 :] - grid[:, :, 1:(-k)])
                * bases[:, :, 1:]
            )

        return bases.contiguous()

    def curve2coeff(self, x: torch.Tensor, y: torch.Tensor):
        A = self.b_splines(x).permute(1, 0, 2)
        B = y.permute(1, 0, 2)
        solution = torch.linalg.lstsq(A, B).solution
        return solution.permute(2, 0, 1).contiguous().view(self.out_features, -1)

    def forward(self, x: torch.Tensor):
        base_output = F.linear(self.base_activation(x), self.base_weight)
        bases = self.b_splines(x)
        spline_weight_view = self.spline_weight.view(self.out_features, self.in_features, -1)
        spline_part = torch.einsum("big, oig -> bio", bases, spline_weight_view)
        if self.enable_standalone_scale_spline:
            spline_part = spline_part * self.spline_scaler.t()
        spline_output = spline_part.sum(dim=1)
        return base_output + spline_output
