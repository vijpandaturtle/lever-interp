import matplotlib

matplotlib.use("Agg")

import torch  # noqa: E402

from lever import viz  # noqa: E402


def test_plots_render():
    ax = viz.heatmap(torch.randn(3, 2), ["a", "b", "c"], ["x", "y"], title="t")
    assert ax.get_title() == "t"
    fig = viz.patch_maps([torch.rand(4, 4), torch.rand(4, 4)], ["L0", "L1"], image=torch.rand(8, 8, 3).numpy())
    assert len(fig.axes) == 3
