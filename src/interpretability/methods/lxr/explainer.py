from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from src.capabilities import Capability, Family
from src.interpretability.base import BaseExplainer
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.methods.lxr.architectures import build_lxr_net
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender

# Arch kwargs accepted by build_lxr_net; stored in the checkpoint cfg so eval can
# rebuild the exact net standalone.
ARCH_KEYS = ("n_head", "num_layers", "dropout", "freeze_item_embedding", "expl_dim")


class LXRExplainer(BaseExplainer):
    """LXR — learned counterfactual explainer (Barkan et al., WWW 2024).

    A small per-family net (transformer for SEQUENTIAL, MLP for HISTORY_VECTOR)
    produces a soft importance mask over the user's history, trained so that
    keeping the masked-in items preserves the recommendation and removing them
    destroys it. This class is the inference wrapper: it holds the trained net
    and turns a batch into :class:`Attributions`. Training lives in
    :class:`src.interpretability.methods.lxr.trainer.LxrTrainer`.
    """

    name = "lxr"
    supported_families = frozenset({Family.SEQUENTIAL, Family.HISTORY_VECTOR})
    required_capabilities = frozenset({Capability.SUPPORTS_EMBEDDING_INPUT})
    is_dynamic = False
    requires_training = True

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        net: nn.Module,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__(recommender, device=device)
        self.recommender.freeze()
        self._net_device = next(self.recommender.parameters()).device
        self.net = net.to(self._net_device)

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        """Return the LXR mask, with ``-inf`` on non-explainable positions.

        ``ke`` is ignored — LXR is static (``is_dynamic=False``).
        """
        self.net.eval()
        with torch.no_grad():
            mask = self._mask(inp)  # [B, L] or [B, V]
        importance = mask.masked_fill(~inp.explainable_mask.to(mask.device), float("-inf"))
        return Attributions(importance=importance)

    def _mask(self, inp: ExplainInput) -> torch.Tensor:
        items = inp.items_to_explain.to(self._net_device)
        if inp.family is Family.SEQUENTIAL:
            assert inp.input_ids is not None and inp.attention_mask is not None
            return self.net(
                inp.input_ids.to(self._net_device),
                inp.attention_mask.to(self._net_device),
                items,
            )
        assert inp.history is not None
        return self.net(inp.history.to(self._net_device), items)

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.net.load_state_dict(state)

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.net.state_dict()


def _arch_kwargs(params: dict) -> dict[str, Any]:
    return {k: params[k] for k in ARCH_KEYS if k in params}


def load_lxr_checkpoint(
    *,
    checkpoint_path: str | None,
    wandb_path: str | None,
    device: torch.device | str,
) -> dict[str, Any]:
    """Load an LXR checkpoint dict ``{"state_dict", "cfg"}`` from disk or W&B."""
    if checkpoint_path is not None:
        return torch.load(Path(checkpoint_path), map_location=device, weights_only=False)
    if wandb_path is None:
        raise ValueError(
            "LXR needs a trained checkpoint: set 'checkpoint_path' or 'wandb_path' "
        )
    import wandb  # noqa: PLC0415

    artifact = wandb.Api().artifact(wandb_path, type="model")
    ckpt_dir = Path(artifact.download())
    pts = list(ckpt_dir.glob("*.pt"))
    if not pts:
        raise FileNotFoundError(f"no .pt file in LXR artifact {wandb_path!r}")
    return torch.load(pts[0], map_location=device, weights_only=False)


@register_explainer("lxr")
def _build_lxr(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> LXRExplainer:
    ckpt = load_lxr_checkpoint(
        checkpoint_path=params.get("checkpoint_path") or None,
        wandb_path=params.get("wandb_path") or None,
        device=device,
    )
    net = build_lxr_net(recommender, **_arch_kwargs(ckpt["cfg"].get("arch", {})))
    net.load_state_dict(ckpt["state_dict"])
    return LXRExplainer(recommender, net=net, device=device)


__all__ = ["ARCH_KEYS", "LXRExplainer", "load_lxr_checkpoint"]
