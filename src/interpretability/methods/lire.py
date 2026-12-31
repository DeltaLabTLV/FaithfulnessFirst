from __future__ import annotations

import warnings
from typing import List, Optional, Tuple

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LassoCV, LassoLarsCV, LassoLarsIC

from src.capabilities import Capability, Family
from src.interpretability.base import BaseExplainer
from src.interpretability.inputs import Attributions, ExplainInput
from src.interpretability.registry import register_explainer
from src.recommenders.base import BaseRecommender
from src.recommenders.sequential.base import BaseSequentialRecommender


class LIREExplainer(BaseExplainer):
    """LIRE explainer for HISTORY_VECTOR and SEQUENTIAL recommenders.

    HISTORY_VECTOR branch: binary drop-mask perturbation. Each history item
    is independently dropped (set to 0) with probability ``proba``, then fits
    an L1 LASSO surrogate (paper §5.2 Eq. 8, no intercept, unweighted); λ
    selected via cross-validation (``bounded_budget=True``, default) or via
    BIC along the LARS path (legacy ``bounded_budget=False`` path — see
    ``bounded_budget`` below). L1 sparsity replaces explicit feature selection.

    SEQUENTIAL branch: removal-mask adaptation.
    Perturbations remove each history item independently with
    probability ``proba_seq``; the surrogate is the same L1 LASSO over the
    binary keep-mask matrix.

    Args:
        recommender: Frozen recommender (HISTORY_VECTOR or SEQUENTIAL).
        device: Device for perturbation tensors and forwards.
        proba: HV — probability each history item receives noise per
            perturbation row.
        proba_seq: SEQ — probability each history item is removed per
            perturbation row.
        num_of_perturbations: HV — perturbation rows per user; clamped to
            ``max(., min_perturbations)``.
        num_samples_seq: SEQ — perturbation rows per user; clamped to
            ``max(., min_perturbations)``.
        max_forward_batch: Cap on perturbed rows scored per recommender
            forward pass (bounds activation memory). Both families.
        min_perturbations: Floor on perturbation rows regardless of budget
            (bounded_budget=True path). Same default (10) as the legacy
            hard floor, now independent of history size H.
        bounded_budget: ``True`` (default) — cost is exactly
            ``max(num_of_perturbations, min_perturbations) + 1`` forwards,
            independent of H; surrogate fit via ``LassoLarsCV`` (LARS path,
            like the legacy estimator, but cross-validated instead of
            BIC-selected — valid for any n_samples vs n_features, no crash
            at n<=H, and no coordinate-descent convergence cost: measured
            ~25-100x faster than ``LassoCV`` at large H, e.g. 3.3s vs a
            90s+ timeout at n=1000, H=816). ``False`` — legacy behavior:
            cost floors at ``max(., sample_factor*H, 10) + 1`` (unbounded in
            H) and the surrogate is fit via ``LassoLarsIC(criterion="bic")``,
            which requires n_samples > H. Kept only to reproduce prior
            published numbers.
        sample_factor: SEQ/HV — legacy-path (bounded_budget=False) only.
            Perturbation rows scale as ``sample_factor * H`` so
            ``LassoLarsIC``'s n_samples > n_features requirement holds.
        seed: Base seed; each user's generator is seeded ``seed +
            user_id``, so masks don't depend on batch order or DDP world
            size. ``None`` → global RNG.
            Not consulted by ``LassoLarsCV`` (LARS path is deterministic;
            no ``random_state`` parameter exists).
        max_explainable_positions: SEQ only. When set, ``_explain_seq``
            restricts ``expl_positions`` to the last N before building the
            keep-mask (mirrors ``brute_force``'s ``max_seq_len`` truncation
            to the last N explainable positions). ``None`` (default) — no
            truncation, unchanged behavior. Not consulted by the
            HISTORY_VECTOR branch.
    """

    name = "lire"
    supported_families = frozenset({Family.HISTORY_VECTOR, Family.SEQUENTIAL})
    is_dynamic: bool = False

    def __init__(
        self,
        recommender: BaseRecommender,
        *,
        device: torch.device | str = "cpu",
        proba: float = 0.1,
        proba_seq: float = 0.5,
        num_of_perturbations: int = 20,
        num_samples_seq: int = 20,
        max_forward_batch: int = 512,
        sample_factor: int = 2,
        min_perturbations: int = 10,
        bounded_budget: bool = True,
        max_explainable_positions: int | None = None,
        seed: int | None = None,
    ) -> None:
        super().__init__(recommender, device=device)
        self.proba = proba
        self.proba_seq = proba_seq
        self.num_of_perturbations = num_of_perturbations
        self.num_samples_seq = num_samples_seq
        self.max_forward_batch = max_forward_batch
        self.sample_factor = sample_factor
        self.min_perturbations = min_perturbations
        self.bounded_budget = bounded_budget
        self.max_explainable_positions = max_explainable_positions
        self.seed = seed

    # ── Public interface ──────────────────────────────────────────────────────

    def explain(self, inp: ExplainInput, *, ke: int | None = None) -> Attributions:
        if inp.family is Family.HISTORY_VECTOR:
            return self._explain_hv(inp)
        return self._explain_seq(inp)

    def _maybe_generator(self, device: torch.device, user_id: int) -> torch.Generator | None:
        """Per-user seeded generator, or ``None`` → global RNG.
        Seeding by ``user_id`` (not a call counter) gives each user the same
        masks whatever batch/DDP rank they land in; ``None`` defers to the
        global RNG the trainer already seeds.
        """
        if self.seed is None:
            return None
        gen = torch.Generator(device=device)
        gen.manual_seed(self.seed + user_id)
        return gen

    # Above this magnitude a coefficient is numerical noise, not signal — real
    # recommender scores/probabilities and their LASSO coefficients are O(1);
    # anything past this is LARS having silently blown up on a near-singular
    # design (see _fit_surrogate), not a legitimate large effect.
    _MAX_SANE_COEF = 1e6

    @classmethod
    def _bad_coef(cls, coef: np.ndarray) -> bool:
        """True if a fitted coefficient vector is unusable: non-finite, or
        so large it later overflows Python's ``float()`` cast (lire.py's
        scatter-back step). A "successful" ``model.fit()`` can still return
        this — it does not raise, so callers must check explicitly."""
        return not np.all(np.isfinite(coef)) or np.max(np.abs(coef)) > cls._MAX_SANE_COEF

    def _fit_surrogate(self, data: np.ndarray, labels: np.ndarray):
        """Fit the L1 LASSO surrogate (paper §5.2 Eq. 8). Shared by both
        branches so the estimator selection + fallback logic lives in one
        place.

        bounded_budget=True (default): LassoLarsCV (LARS path, CV-selected
        lambda). Its internal LARS solver has two distinct, rare (~0.1-0.2%
        each, measured) numerical failure modes with near-degenerate
        keep-mask columns at small n relative to H: (1) it raises a
        ValueError from an internal Cholesky-based active-set update, or
        (2) it returns *without* raising but with a coefficient that has
        silently blown up to an extreme (non-finite, or ~1e11+) magnitude —
        both seen on the cluster on real data (case 2 at Q=50) after
        passing extensive synthetic testing. Both fall back to
        coordinate-descent LassoCV, which is immune to this failure class
        (verified on the actual failing inputs for both cases) — slower,
        but this path is rare, and correctness beats speed here. If even
        the fallback returns a bad coefficient (not observed, but LassoCV
        is coordinate descent, not immune by construction), it's sanitized
        to 0 rather than propagating a garbage value.
        bounded_budget=False: legacy LassoLarsIC(bic), unchanged.

        ConvergenceWarning (LARS legitimately exhausting the design
        matrix's rank at small n, not an error) is suppressed on both
        paths.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            if self.bounded_budget:
                try:
                    model = LassoLarsCV(cv=min(5, data.shape[0]), fit_intercept=False)
                    model.fit(data, labels)
                    if self._bad_coef(model.coef_):
                        raise ValueError("LassoLarsCV returned a non-finite/overflowing coefficient")
                except ValueError:
                    model = LassoCV(cv=min(5, data.shape[0]), fit_intercept=False, random_state=self.seed)
                    model.fit(data, labels)
                    if self._bad_coef(model.coef_):
                        model.coef_ = np.nan_to_num(model.coef_, nan=0.0, posinf=0.0, neginf=0.0)
                        model.coef_[np.abs(model.coef_) > self._MAX_SANE_COEF] = 0.0
            else:
                model = LassoLarsIC(criterion="bic", fit_intercept=False)
                model.fit(data, labels)
        return model

    # ── HISTORY_VECTOR branch ─────────────────────────────────────────────────

    def _explain_hv(self, inp: ExplainInput) -> Attributions:
        history = inp.history.to(self.device)               # [B, D]
        targets = inp.items_to_explain.to(self.device)      # [B]
        explainable = inp.explainable_mask.to(self.device)  # [B, D] bool
        B, D = history.shape

        importance = torch.full((B, D), float("-inf"), device=self.device)

        self.recommender.eval()
        with torch.no_grad():
            for b in range(B):
                hist_b = history[b].clone()
                target_b = int(targets[b].item())

                explainable_b = explainable[b]
                if not explainable_b.any():
                    continue

                gen = self._maybe_generator(self.device, int(inp.user_ids[b]))
                coefs = self._explain_one_hv(hist_b, target_b, D, gen)

                for idx in explainable_b.nonzero(as_tuple=False).squeeze(1).tolist():
                    importance[b, idx] = float(coefs[idx])

        return Attributions(importance=importance)

    def _explain_one_hv(
        self,
        hist: torch.Tensor,
        target: int,
        D: int,
        gen: torch.Generator | None,
    ) -> np.ndarray:
        """LIRE for one HV user, binary drop-mask perturbation. Returns [D].
        Each history item is independently dropped (set to 0) with probability
        ``proba``; rows dropping everything keep one generator-chosen item; the
        original all-kept row is prepended. The surrogate is an unweighted L1
        LASSO over the H history columns, no intercept; λ via CV
        (bounded_budget=True) or BIC along the LARS path (legacy path).
        """
        hist_idx = (hist > 0).nonzero(as_tuple=False).squeeze(1)   # [H] history cols
        H = int(hist_idx.numel())
        if H == 0:
            return np.zeros(D, dtype=np.float64)

        if self.bounded_budget:
            n_pert = max(self.num_of_perturbations, self.min_perturbations)
        else:
            n_pert = max(self.num_of_perturbations, self.sample_factor * H, 10)   # L1 needs n_samples > H

        keep = torch.rand(n_pert, H, generator=gen, device=self.device) >= self.proba
        empty = (keep.sum(dim=1) == 0).nonzero(as_tuple=False).squeeze(1)
        if empty.numel() > 0:
            forced = torch.randint(0, H, (empty.numel(),), generator=gen, device=self.device)
            keep[empty, forced] = True
        keep = torch.vstack(
            (torch.ones(1, H, dtype=torch.bool, device=self.device), keep)
        )                                                          # [n_pert+1, H]

        neighborhood = hist.unsqueeze(0).repeat(keep.shape[0], 1).clone()  # [n_pert+1, D]
        neighborhood[:, hist_idx] = keep.to(neighborhood.dtype)

        out: list[torch.Tensor] = []
        for start in range(0, neighborhood.shape[0], self.max_forward_batch):
            chunk = neighborhood[start: start + self.max_forward_batch]
            s = self.recommender(chunk)
            if isinstance(s, tuple):
                s = s[0]
            out.append(s[:, target])
        labels = torch.cat(out).cpu().numpy().astype(np.float64)       # [n_pert+1]

        # L1 LASSO surrogate over the H history columns (paper §5.2 Eq. 8);
        # see _fit_surrogate for the bounded_budget/legacy estimator choice
        # and the LassoLarsCV -> LassoCV fallback on rare LARS degeneracy.
        data = neighborhood[:, hist_idx].cpu().numpy().astype(np.float64)  # [n_pert+1, H]
        model = self._fit_surrogate(data, labels)

        coefs = np.zeros(D, dtype=np.float64)
        coefs[hist_idx.cpu().numpy()] = model.coef_
        return coefs

    # ── SEQUENTIAL branch ─────────────────────────────────────────────────────

    def _explain_seq(self, inp: ExplainInput) -> Attributions:
        input_ids = inp.input_ids.to(self.device)        # [B, L]
        attn_mask = inp.attention_mask.to(self.device)   # [B, L]
        expl_mask = inp.explainable_mask.to(self.device)  # [B, L] bool
        targets = inp.items_to_explain.to(self.device)   # [B]
        B, L = input_ids.shape

        importance = torch.full((B, L), float("-inf"), device=self.device)
        has_mask_token = Capability.HAS_MASK_TOKEN in self.recommender.capabilities

        self.recommender.eval()
        with torch.no_grad():
            for b in range(B):
                seq_b, attn_b, expl_b = input_ids[b], attn_mask[b], expl_mask[b]

                expl_positions = expl_b.nonzero(as_tuple=False).squeeze(1)  # [H_b]
                if (
                    self.max_explainable_positions is not None
                    and expl_positions.shape[0] > self.max_explainable_positions
                ):
                    expl_positions = expl_positions[-self.max_explainable_positions:]
                H_b = expl_positions.shape[0]
                if H_b == 0:
                    continue

                history_tensor = seq_b[expl_positions]

                mask_token: Optional[int] = None
                if has_mask_token:
                    query_pos = (attn_b.bool() & ~expl_b).nonzero(as_tuple=False)
                    if query_pos.numel() > 0:
                        mask_token = int(seq_b[query_pos[0]].item())

                gen = self._maybe_generator(self.device, int(inp.user_ids[b]))
                coefs = self._explain_one_seq(
                    history_tensor, mask_token, int(targets[b].item()), L, H_b, gen
                )
                # Vectorized assignment
                importance[b, expl_positions] = torch.from_numpy(coefs).to(self.device, dtype=torch.float)

        return Attributions(importance=importance)

    def _explain_one_seq(
        self,
        history_tensor: torch.Tensor,
        mask_token: Optional[int],
        target: int,
        L: int,
        H_b: int,
        gen: torch.Generator | None,
    ) -> np.ndarray:
        """LIRE removal-mask surrogate for one sequential user. Returns [H_b].

        Keep-masks: each item removed independently with prob ``proba_seq``;
        rows that would remove everything keep one generator-chosen item.
        The surrogate is an unweighted L1 LASSO over the binary keep-mask,
        no intercept, λ via CV (bounded_budget=True) or BIC along the LARS
        path (legacy path); L1 sparsity selects the features.
        """
        if self.bounded_budget:
            n_pert = max(self.num_samples_seq, self.min_perturbations)
        else:
            n_pert = max(self.num_samples_seq, self.sample_factor * H_b, 10)

        keep = (
            torch.rand(n_pert, H_b, generator=gen, device=self.device) >= self.proba_seq
        )
        empty_rows = (keep.sum(dim=1) == 0).nonzero(as_tuple=False).squeeze(1)
        if empty_rows.numel() > 0:
            forced = torch.randint(
                0, H_b, (empty_rows.numel(),), generator=gen, device=self.device
            )
            keep[empty_rows, forced] = True
        keep = torch.vstack(
            (torch.ones(1, H_b, dtype=torch.bool, device=self.device), keep)
        )                                                       # [n_pert+1, H_b]

        labels = self._score_target_seq(
            keep, history_tensor, mask_token, target, L
        )  # [n_pert+1]

        # L1 LASSO surrogate over the keep-mask (paper §5.2 Eq. 8); see
        # _fit_surrogate for the estimator choice and fallback.
        data = keep.cpu().numpy().astype(np.float64)
        model = self._fit_surrogate(data, labels)
        return model.coef_.astype(np.float64)                   # [H_b]

    def _score_target_seq(
            self,
            keep: torch.Tensor,
            history_tensor: torch.Tensor,
            mask_token: Optional[int],
            target: int,
            L: int,
    ) -> np.ndarray:
        """Raw target logit per perturbed sequence (no softmax — the L1
        surrogate consumes scores directly). Returns [N].

        Builds all perturbed sequences vectorised, then scores them in chunks
        of ``max_forward_batch`` to bound the ``[chunk, L, V]`` activation
        memory.
        """
        ids, attn = self._perturb_sequential_masks(keep, history_tensor, mask_token, L)
        N = ids.shape[0]
        out: List[float] = []
        for start in range(0, N, self.max_forward_batch):
            id_chunk = ids[start: start + self.max_forward_batch]
            attn_chunk = attn[start: start + self.max_forward_batch]
            logits = self.recommender(id_chunk, attn_chunk)                       # [C, L, V]
            scores = BaseSequentialRecommender.gather_last_hidden(logits, attn_chunk)  # [C, V]
            out.extend(scores[:, target].cpu().tolist())
        return np.array(out, dtype=np.float64)

    def _perturb_sequential_masks(
        self,
        keep: torch.Tensor,              # [N, H_b] bool — kept history items
        history_tensor: torch.Tensor,
        mask_token: Optional[int],
        L: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Vectorised delete-and-shift + left-pad for all masks at once.

        Per row: keep the chosen history tokens (original order), append the
        BERT4Rec ``[MASK]`` query token if present, right-align, left-pad with
        PAD=0, then keep the last ``L`` tokens. Output equals the previous
        per-row delete-and-shift loop.
        """
        N = keep.shape[0]
        H_b = history_tensor.shape[0]
        tok = history_tensor.unsqueeze(0).expand(N, H_b)                               # [N, H_b]

        # Stable argsort pushes kept (1) to the right, preserving original order.
        order = torch.argsort(keep.to(torch.int8), dim=1, stable=True)           # [N, H_b]
        sorted_keep = torch.gather(keep, 1, order)
        gathered = torch.gather(tok, 1, order)
        right = torch.where(sorted_keep, gathered, torch.zeros_like(gathered))    # [N, H_b]

        if mask_token is not None:
            mask_col = torch.full(
                (N, 1), mask_token, dtype=torch.long, device=self.device
            )
            seq = torch.cat([right, mask_col], dim=1)                            # [N, H_b+1]
        else:
            seq = right

        W = seq.shape[1]
        if W >= L:
            ids = seq[:, W - L:]                                                 # keep last L
        else:
            pad = torch.zeros(N, L - W, dtype=torch.long, device=self.device)
            ids = torch.cat([pad, seq], dim=1)                                   # left-pad to L
        attn = (ids != 0).long()
        return ids, attn


# ── Registry builder ──────────────────────────────────────────────────────────

@register_explainer("lire")
def _build_lire(
    recommender: BaseRecommender,
    params: dict,
    device: torch.device,
) -> LIREExplainer:
    return LIREExplainer(
        recommender,
        device=device,
        proba=params.get("proba", 0.1),
        proba_seq=params.get("proba_seq", 0.5),
        num_of_perturbations=params.get("num_of_perturbations", 20),
        num_samples_seq=params.get("num_samples_seq", 20),
        max_forward_batch=params.get("max_forward_batch", 512),
        sample_factor=params.get("sample_factor", 2),
        min_perturbations=params.get("min_perturbations", 10),
        bounded_budget=params.get("bounded_budget", True),
        max_explainable_positions=params.get("max_explainable_positions"),
        seed=params.get("seed"),
    )


__all__ = ["LIREExplainer"]
